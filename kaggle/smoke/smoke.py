# Phase 0 smoke test: same llama.cpp (PrismML fork), CPU only, 20 AZ-Eval items in AZ and EN.
# Ladder on one base: Qwen3.5-4B BF16 -> Q4_K_M -> Ternary-Bonsai-2-4B; plus Bonsai-4B (1-bit, Qwen3-4B base).
import hashlib, json, os, platform, shutil, subprocess, sys, time, traceback, urllib.request
from huggingface_hub import hf_hub_download, snapshot_download

OUT, W = "/kaggle/working", "/tmp/w"
os.makedirs(W, exist_ok=True)
FORK = "https://github.com/PrismML-Eng/llama.cpp"
FORK_COMMIT = "30256a29ac568755d53fc5ee2eea3facd0a780a9"
QWEN, QWEN_REV = "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
DATA_URL = "https://huggingface.co/spaces/nihatgaribli/az-eval-leaderboard/resolve/main/az_eval_v2.2.jsonl"
DATA_SHA = "231d191315a96cb71c37bfd9bbe732f04140a32bc9e5f1ae88aa8c542cd68cdc"
GGUF = {  # name: (repo, file, sha256)
    "ternary_bonsai2_4b": ("prism-ml/Ternary-Bonsai-2-4B-gguf", "Ternary-Bonsai-2-4B-PQ2_0.gguf",
                           "d406b1e912c0d2a4c124ad10bf38a76ae662fdc4d24b176451403dc7b7f30409"),
    "bonsai_4b_1bit": ("prism-ml/Bonsai-4B-gguf", "Bonsai-4B-Q1_0.gguf",
                       "4524b3f997f0f06444e568d1f26e2efd69effa3218c7ad3047432fb171e42168"),
}
BF16_FALLBACK = ("unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-BF16.gguf",
                 "9e6e2841a75f503ccb330831832fd7861266e187e0dbf149a954219ccb8c197a")
IDS = ["az-1066", "az-580", "az-054", "az-1477", "az-1541", "az-1535", "az-823", "az-810", "az-967", "az-1048",
       "az-1559", "az-987", "az-1178", "az-935", "az-1138", "az-1240", "az-1203", "az-1192", "az-695", "az-1296"]
# Prompts copied verbatim from AZ-Eval src/run_eval.py PROMPT_TEMPLATES (MIT, Nihat Garibli).
PROMPT = {
    "az": ("Suala qısa cavab ver. Yalnız cavabı yaz — cümlə qurma, izahat vermə.\n\n"
           "Sual: Misirin paytaxtı hansı şəhərdir?\nCavab: Qahirə\n\n"
           "Sual: Su molekulunun kimyəvi formulu nədir?\nCavab: H2O\n\n"
           "Sual: {question}\nCavab:"),
    "en": ("Answer the question briefly. Write only the answer — no sentence, no explanation.\n\n"
           "Question: What is the capital city of Egypt?\nAnswer: Cairo\n\n"
           "Question: What is the chemical formula of a water molecule?\nAnswer: H2O\n\n"
           "Question: {question}\nAnswer:"),
}
info = {"cpu": platform.processor(), "nproc": os.cpu_count(), "models": {}, "errors": []}


def sh(cmd, cwd=None):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def pinned(repo, file, sha):
    path = hf_hub_download(repo, file, local_dir=W)
    assert sha256(path) == sha, f"sha256 mismatch: {file}"
    return path


def chat(prompt):
    body = json.dumps({"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 32,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def run_model(name, path, items, out):
    log = open(f"{OUT}/server_{name}.log", "w")
    srv = subprocess.Popen([f"{W}/llama.cpp/build/bin/llama-server", "-m", path, "-c", "2048", "-t", str(os.cpu_count()),
                            "-np", "1", "--port", "8080", "--jinja", "--no-webui"], stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5)
                break
            except Exception:
                assert srv.poll() is None, f"server for {name} exited, see server_{name}.log"
                time.sleep(1)
        t0 = time.time()
        for lang in ("az", "en"):
            for it in items:
                r = chat(PROMPT[lang].format(question=it[f"question_{lang}"]))
                msg, tm = r["choices"][0]["message"], r.get("timings", {})
                out.write(json.dumps({"model": name, "lang": lang, "id": it["id"], "output": msg.get("content"),
                                      "reasoning": msg.get("reasoning_content"),
                                      "finish": r["choices"][0].get("finish_reason"),
                                      "prompt_tps": tm.get("prompt_per_second"),
                                      "gen_tps": tm.get("predicted_per_second")}, ensure_ascii=False) + "\n")
                out.flush()
        info["models"][name] = {"file": os.path.basename(path), "sha256": sha256(path),
                                "gb": round(os.path.getsize(path) / 1e9, 2), "seconds": round(time.time() - t0)}
    finally:
        srv.terminate()
        srv.wait()
        log.close()


def main():
    data = os.path.join(W, "az_eval_v2.2.jsonl")
    urllib.request.urlretrieve(DATA_URL, data)
    assert sha256(data) == DATA_SHA, "AZ-Eval sha256 mismatch"
    rows = {r["id"]: r for r in map(json.loads, open(data, encoding="utf-8"))}
    items = [rows[i] for i in IDS]

    t = time.time()
    sh(f"git clone {FORK} {W}/llama.cpp && git -C {W}/llama.cpp checkout -q {FORK_COMMIT}")
    if not shutil.which("cmake"):
        sh("pip install -q cmake")
    sh(f"cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF "
       f"&& cmake --build build -j{os.cpu_count()} --target llama-server llama-quantize", cwd=f"{W}/llama.cpp")
    info["build_seconds"] = round(time.time() - t)

    bf16 = f"{W}/qwen35_4b_bf16.gguf"
    try:  # our own conversion from the official weights, same converter for every model
        snap = snapshot_download(QWEN, revision=QWEN_REV, local_dir=f"{W}/qwen")
        sh(f"pip install -q {W}/llama.cpp/gguf-py")
        sh(f"{sys.executable} {W}/llama.cpp/convert_hf_to_gguf.py {snap} --outtype bf16 --outfile {bf16}")
        info["bf16_source"] = f"converted {QWEN}@{QWEN_REV}"
        shutil.rmtree(snap)
    except Exception:
        info["errors"].append(traceback.format_exc()[-2000:])
        bf16 = pinned(*BF16_FALLBACK)
        info["bf16_source"] = "fallback " + "/".join(BF16_FALLBACK[:2])
    q4 = f"{W}/qwen35_4b_q4km.gguf"
    sh(f"{W}/llama.cpp/build/bin/llama-quantize {bf16} {q4} Q4_K_M > {OUT}/quantize.log 2>&1")

    models = {"qwen35_4b_bf16": bf16, "qwen35_4b_q4km": q4}
    models.update({n: pinned(*spec) for n, spec in GGUF.items()})
    with open(f"{OUT}/raw.jsonl", "w", encoding="utf-8") as out:
        for name, path in models.items():
            try:
                run_model(name, path, items, out)
            except Exception:
                info["errors"].append(f"{name}: " + traceback.format_exc()[-2000:])


try:
    main()
finally:
    json.dump(info, open(f"{OUT}/run_info.json", "w"), indent=2)
    print(json.dumps(info, indent=2))
