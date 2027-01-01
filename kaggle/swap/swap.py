# Which blocks of Ternary-Bonsai-2-4B hurt which language? Swaps blocks between it and Qwen3.5-4B (BF16).
# Version 1 (commit 1dae047) was the feasibility run; version 3 (988fe3e) the check with 12 languages
# (notes/swap-check.md). This one takes the first 8 blocks apart (notes/swap-plan.md, part 2).
# The ternary weights are stored rotated, W_f = W*D*H (prism.hadamard.* metadata). A tensor whose name is left out of
# weight_names is used as is, so BF16 tensors can go in unrotated.
# Text is NTREX-128 (news), not FLORES, so Belebele stays unseen when layers are chosen.
import hashlib, json, os, re, subprocess, sys, time, traceback, urllib.request
import numpy as np

OUT, W = "/kaggle/working", "/tmp/w"
FORK, FORK_COMMIT = "https://github.com/PrismML-Eng/llama.cpp", "30256a29ac568755d53fc5ee2eea3facd0a780a9"
BASE, BASE_REV = "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
TERNARY = ("prism-ml/Ternary-Bonsai-2-4B-gguf", "Ternary-Bonsai-2-4B-PQ2_0.gguf",
           "d406b1e912c0d2a4c124ad10bf38a76ae662fdc4d24b176451403dc7b7f30409")
NTREX = "https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/468c6b69c7f6a75d31d4743d9daba2af566cc18d/NTREX-128/newstest2019-"
LANGS = {"az": "ref.aze-Latn", "ky": "ref.kir", "tr": "ref.tur", "en": "src.eng",
         "ka": "ref.kat", "et": "ref.est", "is": "ref.isl"}
CTX, CHUNKS = 512, 8
SKIP = 200  # the feasibility run used lines from the start (at most 2,048 tokens)
# config name: which tensors stay ternary, the rest is BF16
CONFIGS = {"break_b0-7_ffn": r"blk\.[0-7]\.ffn_", "break_b0-7_mixer": r"blk\.[0-7]\.(?!ffn_)",
           **{f"break_b{i}": rf"blk\.{i}\." for i in range(8)}, "bf16": None}
info = {"base": f"{BASE}@{BASE_REV}", "fork_commit": FORK_COMMIT, "ntrex": NTREX, "ctx": CTX, "chunks": CHUNKS,
        "skip": SKIP, "text_sha256": {}, "tokens_per_line": {}, "tensors": [], "ppl": {}, "errors": []}


def sh(cmd, cwd=None):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)


def save():
    with open(f"{OUT}/swap.json", "w") as f:
        json.dump(info, f, indent=1)


def hadamard(n):
    h = np.ones((1, 1), np.float32)
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(np.float32(n))


def unrotate(w, signs, grouped):
    """W = W_f*H*D; ssm_out also reads its 32 value heads of size 128 as [group][repeat] instead of [repeat][group]."""
    n = w.shape[1]
    w = (w.reshape(-1, 512) @ hadamard(512)).reshape(-1, n) * signs
    return w.reshape(-1, 16, 2, 128).transpose(0, 2, 1, 3).reshape(-1, n) if grouped else w


def compare_tensors(tern, bf16):
    from gguf import GGMLQuantizationType as T
    from gguf.quants import Q2_0, dequantize
    kv = {k: tern.fields[f"prism.hadamard.{k}"].contents() for k in ("sign_widths", "sign_values")}
    signs = dict(zip(kv["sign_widths"], np.split(np.array(kv["sign_values"], np.float32), np.cumsum(kv["sign_widths"])[:-1])))
    base = {t.name: t for t in bf16.tensors}
    for t in tern.tensors:
        b = dequantize(base[t.name].data, base[t.name].tensor_type).astype(np.float32)
        if t.tensor_type == T.PQ2_0:  # same codec as Q2_0, group 128 instead of 64
            w = Q2_0.dequantize_blocks(t.data.reshape(-1, 34)).reshape(b.shape)
            raw = float((w * b).sum() / np.linalg.norm(w) / np.linalg.norm(b))
            w = unrotate(w, signs[b.shape[1]], ".ssm_out." in t.name)
        else:
            w, raw = dequantize(t.data, t.tensor_type).astype(np.float32), None
        nw, nb = float(np.linalg.norm(w)), float(np.linalg.norm(b))
        info["tensors"].append({"name": t.name, "ternary": raw is not None, "cos": float((w * b).sum()) / (nw * nb), "cos_rotated": raw,
                                "cos_control": float((w * np.roll(b, 1)).sum()) / (nw * nb), "norm_ratio": nw / nb})


def hybrid(tern, bf16, keep, path):
    """Ternary GGUF with every tensor that does not match `keep`, the embedding among them, taken from the BF16 file."""
    import gguf
    names = [n for n in tern.fields["prism.hadamard.weight_names"].contents() if re.match(keep, n)]
    writer = gguf.GGUFWriter(path, tern.fields["general.architecture"].contents())
    for f in tern.fields.values():
        key, value = f.name.removeprefix("prism.hadamard."), f.contents()
        if f.name.startswith("GGUF.") or f.name == "general.architecture":
            continue
        if key in ("tied_output", "inverse_weight_names"):
            continue
        value = {"weight_names": names, "version": 1}.get(key, value)  # version 2 means that the embedding is rotated and tied
        is_array = f.types[0] == gguf.GGUFValueType.ARRAY
        writer.add_key_value(f.name, value, f.types[0], sub_type=f.types[-1] if is_array else None)
    base = {t.name: t for t in bf16.tensors}
    for t in tern.tensors:
        t = t if re.match(keep, t.name) else base[t.name]
        writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def perplexity(path, lang):
    """NLL per token of each chunk, from the running perplexity that llama-perplexity prints."""
    r = subprocess.run([f"{W}/llama.cpp/build/bin/llama-perplexity", "-m", path, "-f", f"{W}/{lang}.txt", "-c", str(CTX), "-b", str(CTX),
                        "--chunks", str(CHUNKS), "-t", str(os.cpu_count())], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    running = [float(v) for _, v in re.findall(r"\[(\d+)\](\d+\.\d+),", r.stdout)]
    assert r.returncode == 0 and len(running) == CHUNKS, r.stdout[-3000:]
    total = np.log(running) * np.arange(1, CHUNKS + 1)
    return np.diff(total, prepend=0).tolist()


def main():
    from huggingface_hub import hf_hub_download, snapshot_download
    from tokenizers import Tokenizer
    os.makedirs(W, exist_ok=True)
    texts = {}
    for lang, name in LANGS.items():
        data = urllib.request.urlopen(f"{NTREX}{name}.txt", timeout=60).read()
        info["text_sha256"][lang] = hashlib.sha256(data).hexdigest()
        lines = data.decode().splitlines()
        assert len(lines) == 1997, (lang, len(lines))
        texts[lang] = "\n".join(lines[SKIP:])
        open(f"{W}/{lang}.txt", "w").write(texts[lang])
    sh(f"git clone -q {FORK} {W}/llama.cpp && git -C {W}/llama.cpp checkout -q {FORK_COMMIT} && pip install -q numpy==2.5.5 {W}/llama.cpp/gguf-py")
    sh(f"cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF && cmake --build build -j{os.cpu_count()} --target llama-perplexity",
       cwd=f"{W}/llama.cpp")
    ternary = hf_hub_download(*TERNARY[:2], local_dir=W)
    with open(ternary, "rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == TERNARY[2]
    snap = snapshot_download(BASE, revision=BASE_REV, local_dir=f"{W}/base")
    tok = Tokenizer.from_file(f"{snap}/tokenizer.json")
    info["tokens_per_line"] = {lang: len(tok.encode(t).ids) / (1997 - SKIP) for lang, t in texts.items()}
    sh(f"{sys.executable} {W}/llama.cpp/convert_hf_to_gguf.py {snap} --outtype bf16 --outfile {W}/bf16.gguf > {OUT}/convert.log 2>&1")

    from gguf import GGUFReader
    tern, bf16 = GGUFReader(ternary), GGUFReader(f"{W}/bf16.gguf")
    shapes = [{t.name: t.shape.tolist() for t in r.tensors} for r in (tern, bf16)]
    # the BF16 file also has block 32, the multi-token head, which the ternary file leaves out
    assert all(shapes[1].get(n) == s for n, s in shapes[0].items()), "tensor names or shapes differ"
    compare_tensors(tern, bf16)
    save()
    for name, keep in CONFIGS.items():
        t0, path = time.time(), f"{W}/{'hybrid' if keep else 'bf16'}.gguf"
        try:
            if keep:
                hybrid(tern, bf16, keep, path)
            info["ppl"][name] = {lang: perplexity(path, lang) for lang in LANGS} | {"seconds": round(time.time() - t0)}
            print(name, info["ppl"][name], flush=True)
        except Exception:
            info["errors"].append(f"{name}: {traceback.format_exc()[-3000:]}")
        save()


if __name__ == "__main__":
    try:
        main()
    finally:
        save()
