# Gates G1-G3 of notes/adapter-plan.md: does the PyTorch copy of the ternary model agree with llama.cpp?
# student.py and swap.py come from the private dataset <kaggle-user>/az-1bit-code.
import gc, hashlib, json, os, re, subprocess, sys, traceback, urllib.request
from pathlib import Path

OUT, W = "/kaggle/working", "/tmp/w"
PINS = "numpy==2.5.5 transformers==5.16.1 peft==0.20.0 accelerate==1.14.0"
LANGS = {"az": "ref.aze-Latn", "en": "src.eng"}
CHUNKS, RANK = 4, 4
MOVE = (0.6, 1.2)  # NLL change of the random LoRA on the first window of each language; v2 calibrated on az only and the means fell below 0.3
LINEAR = r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate|up|down)_proj"
# adapter: (target regex, number of modules)
ADAPTERS = {"A": (rf".*layers\.[0-2]\.({LINEAR})", 3 * 6),
            "B": (rf".*layers\.\d+\.({LINEAR}|self_attn\.[qkvo]_proj)", 24 * 6 + 8 * 7)}
info = {"text_sha256": {}, "code_sha256": {}, "g1": [], "g1_failed": [], "nll": {}, "g2": {}, "g3": {}, "errors": []}


def save():
    with open(f"{OUT}/check.json", "w") as f:
        json.dump(info, f, indent=1)


def main():
    os.makedirs(W, exist_ok=True)
    code = next(Path("/kaggle/input").rglob("student.py")).parent
    for name in ("student.py", "swap.py"):
        info["code_sha256"][name] = hashlib.sha256((code / name).read_bytes()).hexdigest()
    sys.path.insert(0, str(code))
    # nothing may import numpy before the pinned versions are in place
    subprocess.run(f"pip install -q {PINS} && pip uninstall -q -y torchao", shell=True, check=True)  # v1: peft refuses the preinstalled torchao 0.10
    from swap import BASE, BASE_REV, CTX, FORK, FORK_COMMIT, NTREX, SKIP, TERNARY, sh
    info.update(base=f"{BASE}@{BASE_REV}", fork_commit=FORK_COMMIT, pins=PINS, ctx=CTX, chunks=CHUNKS, skip=SKIP)
    for lang, name in LANGS.items():
        data = urllib.request.urlopen(f"{NTREX}{name}.txt", timeout=60).read()
        info["text_sha256"][lang] = hashlib.sha256(data).hexdigest()
        lines = data.decode().splitlines()
        assert len(lines) == 1997, (lang, len(lines))
        Path(f"{W}/{lang}.txt").write_text("\n".join(lines[SKIP:]))
    sh(f"git clone -q {FORK} {W}/llama.cpp && git -C {W}/llama.cpp checkout -q {FORK_COMMIT} && pip install -q {PINS} {W}/llama.cpp/gguf-py")
    sh(f"cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF && cmake --build build -j{os.cpu_count()} "
       "--target llama-perplexity llama-tokenize", cwd=f"{W}/llama.cpp")

    import numpy as np
    import torch
    from gguf import GGUFReader
    from huggingface_hub import hf_hub_download, snapshot_download
    from peft import LoraConfig, get_peft_model
    import student

    ternary = hf_hub_download(*TERNARY[:2], local_dir=W)
    with open(ternary, "rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == TERNARY[2]
    snap = snapshot_download(BASE, revision=BASE_REV, local_dir=f"{W}/base")
    bf16 = f"{W}/bf16.gguf"
    sh(f"{sys.executable} {W}/llama.cpp/convert_hf_to_gguf.py {snap} --outtype bf16 --outfile {bf16} > {OUT}/convert.log 2>&1")

    fields = GGUFReader(ternary).fields
    add_bos = bool(fields["tokenizer.ggml.add_bos_token"].contents())
    bos = fields["tokenizer.ggml.bos_token_id"].contents() if add_bos else None
    info["add_bos"] = add_bos

    # the windows of llama-perplexity: consecutive CTX tokens of the whole text, tokenized by llama.cpp itself
    windows = {}
    for lang in LANGS:
        ids = [json.loads(subprocess.run([f"{W}/llama.cpp/build/bin/llama-tokenize", "-m", m, "-f", f"{W}/{lang}.txt", "--ids",
                                          "--no-parse-special", "--log-disable"], capture_output=True, text=True, check=True).stdout) for m in (ternary, bf16)]
        assert ids[0] == ids[1] and len(ids[0]) >= CHUNKS * CTX, (lang, len(ids[0]), len(ids[1]))
        windows[lang] = torch.tensor(ids[0][:CHUNKS * CTX]).reshape(CHUNKS, CTX)
        info["nll"][lang] = {}

    def llama_nll(model, lang, lora=None):
        r = subprocess.run([f"{W}/llama.cpp/build/bin/llama-perplexity", "-m", model, "-f", f"{W}/{lang}.txt", "-c", str(CTX),
                            "-b", str(CTX), "--chunks", str(CHUNKS), "-t", str(os.cpu_count())] + (["--lora", lora] if lora else []),
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        running = [float(v) for _, v in re.findall(r"\[(\d+)\](\d+\.\d+),", r.stdout)]
        assert r.returncode == 0 and len(running) == CHUNKS, r.stdout[-3000:]
        return np.diff(np.log(running) * np.arange(1, CHUNKS + 1), prepend=0).tolist()

    @torch.inference_mode()
    def torch_nll(model, ws):
        """As llama-perplexity: BOS (if the model adds one) replaces the first token, only the second half is scored."""
        out = []
        for w in ws:
            x = w.clone()
            if add_bos:
                x[0] = bos
            logits = model(input_ids=x[None], use_cache=False, logits_to_keep=CTX // 2).logits[0, :-1]
            out.append(torch.nn.functional.cross_entropy(logits.float(), w[CTX // 2 + 1:]).item())
            print("nll", out[-1], flush=True)
        return out

    def gate(name, run):
        try:
            run()
        except Exception:
            info["errors"].append(f"{name}: {traceback.format_exc()[-3000:]}")
        save()

    def reference():
        for lang in LANGS:
            info["nll"][lang]["llama_bf16"] = llama_nll(bf16, lang)
            info["nll"][lang]["llama_ternary"] = llama_nll(ternary, lang)
            save()
        teacher = student.build_model(snap, student.original(snap))
        for lang in LANGS:
            info["nll"][lang]["torch_bf16"] = torch_nll(teacher, windows[lang])

    gate("reference", reference)
    gc.collect()
    model = student.load_student(ternary, snap)

    def g1():
        state, seen = model.state_dict(), {"lm_head.weight"}
        for name, b in student.original(snap):
            a, b = state[name].float(), b.float()
            seen.add(name)
            is_ternary = bool(re.search(r"(q|k|v|o|gate|up|down)_proj|in_proj_qkv|in_proj_z|out_proj|embed_tokens", name))
            norm = a.norm() * b.norm()
            row = {"name": name, "ternary": is_ternary, "cos": float((a * b).sum() / norm),
                   "cos_control": float((a * b.roll(1, -1)).sum() / norm)}
            info["g1"].append(row)
            if not (row["cos"] >= 0.7 and abs(row["cos_control"]) < 0.05 if is_ternary else row["cos"] >= 0.9):  # plan, G1 as amended
                info["g1_failed"].append(row)
        assert seen == set(state), set(state) ^ seen

    def g2():
        for lang in LANGS:
            n = info["nll"][lang]
            n["torch_student"] = torch_nll(model, windows[lang])
            for key, ours, theirs, tol in (("teacher", "torch_bf16", "llama_bf16", 0.02), ("student", "torch_student", "llama_ternary", 0.03)):
                diff = float(np.mean(n[ours]) - np.mean(n[theirs]))
                info["g2"][f"{lang}_{key}"] = {"diff": diff, "tolerance": tol, "passed": abs(diff) <= tol}
            save()

    gate("g1", g1)
    gate("g2", g2)

    for name, (targets, n_modules) in ADAPTERS.items():
        def g3():
            nonlocal model
            torch.manual_seed(0)
            peft = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=RANK, target_modules=targets))
            try:
                lora_b = [p for n, p in peft.named_parameters() if "lora_B" in n]
                assert len(lora_b) == n_modules, len(lora_b)
                for p in lora_b:
                    p.data.normal_(0, 0.01)
                res = info["g3"][name] = {"calibration": [], "lang": {}}
                for _ in range(12):
                    moved = min(torch_nll(peft, windows[l][:1])[0] - info["nll"][l]["torch_student"][0] for l in LANGS)
                    res["calibration"].append(moved)
                    if MOVE[0] <= moved <= MOVE[1]:
                        break
                    factor = float(np.clip(np.sqrt(np.mean(MOVE) / max(moved, 0.01)), 0.5, 3))
                    for p in lora_b:
                        p.data *= factor
                peft.save_pretrained(f"{W}/lora_{name}", save_embedding_layers=False)
                gguf_lora = f"{W}/lora_{name}.gguf"
                sh(f"{sys.executable} {W}/llama.cpp/convert_lora_to_gguf.py --base {snap} --outfile {gguf_lora} {W}/lora_{name} "
                   f"> {OUT}/convert_lora_{name}.log 2>&1")
                for lang in LANGS:
                    n = info["nll"][lang]
                    ours, theirs = torch_nll(peft, windows[lang]), llama_nll(ternary, lang, gguf_lora)
                    diff = float(np.mean(ours) - np.mean(theirs))
                    moved = float(np.mean(ours) - np.mean(n["torch_student"]))
                    res["lang"][lang] = {"torch": ours, "llama": theirs, "diff": diff, "moved": moved,
                                         "moved_llama": float(np.mean(theirs) - np.mean(n["llama_ternary"])),
                                         "passed": abs(diff) <= 0.03 and moved >= 0.3}  # plan: 10 x the tolerance
                    save()
            finally:
                model = peft.unload()

        gate(f"g3_{name}", g3)


if __name__ == "__main__":
    try:
        main()
    finally:
        save()
