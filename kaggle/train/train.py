# Trains the LoRA adapters of notes/adapter-plan.md on the PyTorch copy of the ternary model, one process per GPU,
# then exports each to a llama.cpp GGUF adapter. student.py, swap.py and distill.py come from the private dataset
# <kaggle-user>/az-1bit-code, tokens and teacher targets from the output of kernel <kaggle-user>/az-1bit-teacher.
import json, math, os, re, shutil, subprocess, sys, time
from pathlib import Path

SMOKE = False  # CPU, fp32, 4 steps on one repeated batch of short sequences
RUNS = ["C"]  # C: the targets of B with next-token loss instead of distillation
OUT, W = "/kaggle/working", "/tmp/w"
PINS = "numpy==2.5.5 transformers==5.16.1 peft==0.20.0 accelerate==1.14.0"
LINEAR = r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate|up|down)_proj"
B = (rf".*layers\.\d+\.({LINEAR}|self_attn\.[qkvo]_proj)", 8, 24 * 6 + 8 * 7, 15_237_120)
# adapter: (target regex, rank, number of modules, trainable parameters)
ADAPTERS = {"A": (rf".*layers\.[0-2]\.({LINEAR})", 85, 3 * 6, 15_144_960), "B": B, "C": B}
SEED, ALPHA, LR, WARMUP, CLIP = 0, 16, 2e-4, 30, 1.0
SEQUENCES, MICRO = 8, 2  # per optimiser step, per forward/backward
EVAL_EVERY, MONITOR = 100, {"dev_az": 64, "dev_en": 32}


def imports():
    code = next(Path("/kaggle/input").rglob("distill.py")).parent
    sys.path.insert(0, str(code))
    return code


def llama_nll(model, text, threads, lora):
    """Mean NLL over the NTREX windows from the running perplexity that llama-perplexity prints."""
    import distill
    from swap import CTX
    r = subprocess.run([f"{W}/llama.cpp/build/bin/llama-perplexity", "-m", model, "-f", text, "-c", str(CTX), "-b", str(CTX),
                        "--chunks", str(distill.CHUNKS), "-t", str(threads), "--lora", lora],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    running = [float(v) for _, v in re.findall(r"\[(\d+)\](\d+\.\d+),", r.stdout)]
    assert r.returncode == 0 and len(running) == distill.CHUNKS, r.stdout[-3000:]
    return math.log(running[-1])


def train(name, parallel):
    imports()
    import torch
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    import distill, student
    from swap import sh

    run = json.loads(Path(f"{W}/run.json").read_text())
    teacher, smoke = Path(run["teacher"]), run["smoke"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    targets, rank, n_modules, n_params = ADAPTERS[name]
    length = 128 if smoke else None  # the model is causal: the targets of a prefix are the prefix of the targets
    world = len(run["teacher_info"]["workers"])
    tokens = {s: t[:, :length] for s, t in load_file(teacher / "tokens.safetensors").items()}
    data = {}
    for split, t in tokens.items():
        parts = [load_file(teacher / f"targets_{split}_{r}.safetensors") for r in range(world)]
        data[split] = [t] + [torch.cat([p[k] for p in parts])[:, :length] for k in ("ids", "logp", "tail")]
        assert all(x.shape[:2] == t.shape for x in data[split]), split
    info = {"run": name, "smoke": smoke, "rank": rank, "alpha": ALPHA, "lr": LR, "sequences_per_step": 2 if smoke else SEQUENCES,
            "micro_batch": MICRO, "g4": {}, "steps": [], "dev": []}

    def save():
        Path(f"{OUT}/train_{name}.json").write_text(json.dumps(info, indent=1))

    os.makedirs(f"{W}/{name}", exist_ok=True)
    windows = distill.ntrex_windows(Tokenizer.from_file(f"{run['snap']}/tokenizer.json"), f"{W}/{name}")
    model, dtype = distill.gate_dtype(lambda d: student.load_student(run["ternary"], run["snap"], d),
                                      "student", windows, device, info["g4"])
    info["dtype"] = str(dtype)

    torch.manual_seed(SEED)
    model.requires_grad_(False)
    peft = get_peft_model(model, LoraConfig(r=rank, lora_alpha=ALPHA, use_rslora=True, lora_dropout=0, target_modules=targets))
    params = [p for p in peft.parameters() if p.requires_grad]
    info["trainable"] = sum(p.numel() for p in params)
    modules = sum("lora_B" in n for n, _ in peft.named_parameters())
    print(name, "LoRA modules", modules, "trainable", info["trainable"], flush=True)
    assert (modules, info["trainable"]) == (n_modules, n_params) and all(p.dtype == torch.float32 for p in params)
    base = peft.get_base_model()
    base.gradient_checkpointing_enable({"use_reentrant": False})
    weight = base.model.embed_tokens.weight

    def loss_of(split, idx):
        t, ids, logp, tail = (x[idx].to(device) for x in data[split])
        hidden = base.model(input_ids=t.long(), use_cache=False).last_hidden_state
        if name == "C" and split == "train":
            return distill.ce_loss(hidden[:, :-1], weight, t[:, 1:])
        return distill.kl_loss(hidden, weight, ids, logp, tail)

    def evaluate(step, counts):
        """KL to the teacher on dev, also for C."""
        peft.eval()
        row = {"step": step}
        with torch.no_grad():
            for split, count in counts.items():
                count = min(count, len(data[split][0]))
                row[split] = sum(loss_of(split, range(i, min(i + MICRO, count))).item() * (min(i + MICRO, count) - i)
                                 for i in range(0, count, MICRO)) / count
                row[f"{split}_sequences"] = count
        peft.train()
        info["dev"].append(row)
        print(name, "dev", row, flush=True)
        save()

    per_step = info["sequences_per_step"]
    steps = 4 if smoke else math.ceil(len(data["train"][0]) / per_step)
    monitor = dict.fromkeys(MONITOR, 1) if smoke else MONITOR  # smoke: 2 dev sequences
    optimiser = torch.optim.AdamW(params, lr=LR)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: (s + 1) / WARMUP if s < WARMUP else 0.5 * (1 + math.cos(math.pi * (s - WARMUP) / (steps - WARMUP))))
    scaler = torch.amp.GradScaler(enabled=dtype == torch.float16)  # fp16 activation gradients would underflow
    peft.train()
    t0 = time.time()
    # no autocast: it would run the fp32 recurrence of the GDN blocks in fp16, unlike the model that passed G4
    for step in range(steps):
        batch = range(per_step) if smoke else range(step * per_step, min((step + 1) * per_step, len(data["train"][0])))
        total = 0.0
        for i in range(0, len(batch), MICRO):
            idx = batch[i:i + MICRO]
            loss = loss_of("train", idx) * (len(idx) / len(batch))
            scaler.scale(loss).backward()
            total += loss.item()
        scaler.unscale_(optimiser)
        norm = torch.nn.utils.clip_grad_norm_(params, CLIP).item()
        lr = schedule.get_last_lr()[0]
        scaler.step(optimiser)
        scaler.update()
        optimiser.zero_grad(set_to_none=True)
        schedule.step()
        info["steps"].append({"step": step + 1, "loss": total, "grad_norm": norm, "lr": lr, "seconds": round(time.time() - t0)})
        if (step + 1) % 10 == 0 or smoke:
            memory = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None
            print(name, f"{step + 1}/{steps}", info["steps"][-1], "peak GiB", memory, flush=True)
            info["peak_gpu_gib"] = memory
            save()
        if (step + 1) % EVAL_EVERY == 0 and step + 1 < steps:
            peft.save_pretrained(f"{OUT}/adapter_{name}", save_embedding_layers=False)
            evaluate(step + 1, monitor)
    if smoke:
        losses = [s["loss"] for s in info["steps"]]
        assert losses[-1] < losses[0], losses
    evaluate(steps, monitor)
    if not smoke:
        evaluate(steps, dict.fromkeys(MONITOR, 10**9))  # all of dev: A or B is chosen on the az value

    peft.save_pretrained(f"{OUT}/adapter_{name}", save_embedding_layers=False)
    shutil.copytree(f"{OUT}/adapter_{name}", f"{W}/{name}/adapter", dirs_exist_ok=True)
    distill.llama_lora_config(f"{W}/{name}/adapter")
    lora = f"{OUT}/lora_{name}.gguf"
    sh(f"{sys.executable} {W}/llama.cpp/convert_lora_to_gguf.py --base {run['snap']} --outtype f16 --outfile {lora} "
       f"{W}/{name}/adapter > {OUT}/convert_lora_{name}.log 2>&1")
    size, limit = os.path.getsize(lora), 0.05 * os.path.getsize(run["ternary"])
    info["export"] = {"gguf_bytes": size, "limit_bytes": limit, "size_passed": size < limit, "sha256": distill.sha256(lora),
                      "peft_bytes": os.path.getsize(f"{OUT}/adapter_{name}/adapter_model.safetensors")}
    save()
    peft.eval()
    threads = os.cpu_count() // parallel
    info["export"]["ntrex_nll"] = {}
    for lang, w in windows.items():
        ours, theirs = distill.window_nll(base, w), llama_nll(run["ternary"], f"{W}/{name}/{lang}.txt", threads, lora)
        info["export"]["ntrex_nll"][lang] = {"torch": ours, "llama": theirs, "diff": ours - theirs}
        save()
    print(name, "export", info["export"], flush=True)


def main():
    code = imports()
    # nothing may import numpy before the pinned versions are in place
    subprocess.run(f"pip install -q {PINS} && pip uninstall -q -y torchao", shell=True, check=True)
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    import distill
    from swap import BASE, BASE_REV, FORK, FORK_COMMIT, TERNARY, sh

    smoke = SMOKE or not torch.cuda.is_available()
    teacher = next(Path("/kaggle/input").rglob("teacher.json")).parent
    teacher_info = json.loads((teacher / "teacher.json").read_text())
    assert smoke or not teacher_info["smoke"], "the teacher output is from a smoke run"
    for name, sha in teacher_info["sha256"].items():
        assert distill.sha256(teacher / name) == sha, name

    os.makedirs(W, exist_ok=True)
    sh(f"git clone -q {FORK} {W}/llama.cpp && git -C {W}/llama.cpp checkout -q {FORK_COMMIT} && pip install -q {PINS} {W}/llama.cpp/gguf-py")
    sh(f"cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF && cmake --build build -j{os.cpu_count()} "
       "--target llama-perplexity", cwd=f"{W}/llama.cpp")
    ternary = hf_hub_download(*TERNARY[:2], local_dir=W)
    assert distill.sha256(ternary) == TERNARY[2]
    snap = snapshot_download(BASE, revision=BASE_REV, local_dir=f"{W}/base")  # weights: convert_lora_to_gguf reads base tensor shapes
    Path(f"{W}/run.json").write_text(json.dumps(
        {"snap": snap, "ternary": ternary, "teacher": str(teacher), "teacher_info": teacher_info, "smoke": smoke}))
    Path(f"{OUT}/run.json").write_text(json.dumps(
        {"base": f"{BASE}@{BASE_REV}", "fork_commit": FORK_COMMIT, "pins": PINS, "smoke": smoke, "runs": RUNS,
         "teacher_sha256": teacher_info["sha256"],
         "code_sha256": {f: distill.sha256(code / f) for f in ("distill.py", "student.py", "swap.py")}}, indent=1))

    world = 1 if smoke else torch.cuda.device_count()
    failed = []
    for i in range(0, len(RUNS), world):
        group = RUNS[i:i + world]
        env = os.environ | {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        procs = [subprocess.Popen([sys.executable, __file__, name, str(len(group))],
                                  env=env | {"CUDA_VISIBLE_DEVICES": "" if smoke else str(gpu)}) for gpu, name in enumerate(group)]
        failed += [name for name, p in zip(group, procs) if p.wait()]
    assert not failed, failed


if __name__ == "__main__":
    if sys.argv[1:]:
        train(sys.argv[1], int(sys.argv[2]))
    else:
        main()
