# Teacher targets for the adapter (notes/adapter-plan.md): Qwen3.5-4B's top 32 log-probabilities and tail mass per position.
# student.py, swap.py and distill.py come from the private dataset <kaggle-user>/az-1bit-code,
# the text from the output of kernel <kaggle-user>/az-1bit-text.
import json, os, subprocess, sys, time
from pathlib import Path

SMOKE = False  # CPU, fp32, a few short sequences
OUT, W = "/kaggle/working", "/tmp/w"
PINS = "numpy==2.5.5 transformers==5.16.1 peft==0.20.0 accelerate==1.14.0"
SEED, K, SEQ, BATCH, HEAD_CHUNK = 0, 32, 1024, 8, 128
SIZES = {"train": {"az": 4_800_000, "en": 1_200_000}, "dev": {"az": 200_000, "en": 100_000}}  # tokens
PLAIN_SHA256 = {  # decompressed text of results/text/*.jsonl.gz
    "az_train": "592e607e82de4d5077c4de3f2d4890429d977b6fa53537094d7a662204a12490",
    "az_dev": "07c1c3a6cd46994e3940913125eb5c0f8d74fc4202636b0e79cfb6efc6cc3b37",
    "en_train": "6d930f958b7db3a45d46b0d5d5f02da4c0126cbf190547af9d33149b82d9841e",
    "en_dev": "577e2c206a51dacf27fb17d7df8321271f1a6219d3196ba56a1c48dac104cedf"}
SMOKE_SEQ, SMOKE_SEQUENCES = 128, {"train": {"az": 13, "en": 3}, "dev": {"az": 4, "en": 4}}


def imports():
    code = next(Path("/kaggle/input").rglob("distill.py")).parent
    sys.path.insert(0, str(code))
    return code


def worker(rank, world):
    imports()
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file, save_file
    from tokenizers import Tokenizer
    import distill, student

    run = json.loads(Path(f"{W}/run.json").read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(f"{W}/{rank}", exist_ok=True)
    windows = distill.ntrex_windows(Tokenizer.from_file(f"{run['snap']}/tokenizer.json"), f"{W}/{rank}")
    info = {"g4": {}, "seconds": {}}
    model, dtype = distill.gate_dtype(lambda d: student.build_model(run["snap"], student.original(run["snap"]), d),
                                      "teacher", windows, device, info["g4"])
    info["dtype"] = str(dtype)
    for split, seqs in load_file(f"{OUT}/tokens.safetensors").items():
        t0 = time.time()
        rows = seqs[len(seqs) * rank // world:len(seqs) * (rank + 1) // world]
        out = {"ids": torch.empty(*rows.shape, K, dtype=torch.int32), "logp": torch.empty(*rows.shape, K, dtype=torch.float16),
               "tail": torch.empty(rows.shape, dtype=torch.float16)}
        for i in range(0, len(rows), BATCH):
            with torch.inference_mode():
                hidden = model.model(input_ids=rows[i:i + BATCH].long().to(device), use_cache=False).last_hidden_state
                flat = hidden.flatten(0, 1)
                parts = [distill.topk_targets(F.linear(flat[j:j + HEAD_CHUNK], model.lm_head.weight), K)
                         for j in range(0, len(flat), HEAD_CHUNK)]
            for name, part in zip(out, zip(*parts)):
                t = torch.cat(part).cpu()
                out[name][i:i + BATCH] = t.reshape(*hidden.shape[:2], *t.shape[1:])
            if i // BATCH % 20 == 0:
                print(rank, split, f"{i}/{len(rows)}", f"{time.time() - t0:.0f} s", flush=True)
        assert torch.isfinite(out["logp"]).all() and not torch.isnan(out["tail"]).any()
        save_file(out, f"{OUT}/targets_{split}_{rank}.safetensors")
        info["seconds"][split] = round(time.time() - t0)
    Path(f"{OUT}/worker_{rank}.json").write_text(json.dumps(info))


def main():
    code = imports()
    # nothing may import numpy before the pinned versions are in place
    subprocess.run(f"pip install -q {PINS} && pip uninstall -q -y torchao", shell=True, check=True)
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file
    from tokenizers import Tokenizer
    import distill
    from swap import BASE, BASE_REV

    smoke = SMOKE or not torch.cuda.is_available()
    world = 1 if smoke else torch.cuda.device_count()
    seq = SMOKE_SEQ if smoke else SEQ
    sizes = {s: {lang: n * seq for lang, n in v.items()} for s, v in SMOKE_SEQUENCES.items()} if smoke else SIZES
    os.makedirs(W, exist_ok=True)
    snap = snapshot_download(BASE, revision=BASE_REV, local_dir=f"{W}/base")
    tokenizer = Tokenizer.from_file(f"{snap}/tokenizer.json")
    text = next(Path("/kaggle/input").rglob("text_info.json")).parent
    splits = json.loads((text / "text_info.json").read_text())["splits"]
    info = {"base": f"{BASE}@{BASE_REV}", "smoke": smoke, "seed": SEED, "k": K, "seq_len": seq, "tokens": sizes,
            "gpus": 0 if smoke else world, "dtypes": {"ids": "int32", "logp": "float16", "tail": "float16"},
            "code_sha256": {f: distill.sha256(code / f) for f in ("distill.py", "student.py", "swap.py")}}

    seqs = {}
    for split, per_lang in sizes.items():
        for lang, n in per_lang.items():
            path = text / f"{lang}_{split}.jsonl.gz"
            if path.exists():  # kernel output keeps .gz
                assert distill.sha256(path) == splits[f"{lang}_{split}"]["sha256"], path
            else:  # an uploaded dataset is stored decompressed
                path = path.with_suffix("")
                assert distill.sha256(path) == PLAIN_SHA256[f"{lang}_{split}"], path
            seqs[f"{split}_{lang}"] = distill.sequences([path], tokenizer, n, seq)
    train = torch.cat([seqs.pop("train_az"), seqs.pop("train_en")])
    seqs["train"] = train[torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED))]
    info["sequences"] = {s: len(v) for s, v in seqs.items()}
    print(info, flush=True)
    save_file(seqs, f"{OUT}/tokens.safetensors")
    Path(f"{W}/run.json").write_text(json.dumps({"snap": snap}))

    t0 = time.time()
    env = os.environ | ({"CUDA_VISIBLE_DEVICES": ""} if smoke else {})
    procs = [subprocess.Popen([sys.executable, __file__, str(rank), str(world)],
                              env=env if smoke else env | {"CUDA_VISIBLE_DEVICES": str(rank)}) for rank in range(world)]
    codes = [p.wait() for p in procs]
    assert not any(codes), codes
    info["seconds"] = round(time.time() - t0)
    info["workers"] = [json.loads(Path(f"{OUT}/worker_{r}.json").read_text()) for r in range(world)]
    info["sha256"] = {p.name: distill.sha256(p) for p in sorted(Path(OUT).glob("*.safetensors"))}
    assert len(info["sha256"]) == 1 + world * len(seqs), info["sha256"]
    Path(f"{OUT}/teacher.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    if sys.argv[1:]:
        worker(*map(int, sys.argv[1:]))
    else:
        main()
