# Phase 1 evaluation on Kaggle GPU: raw outputs only, scoring happens elsewhere.
# Ladder per base: BF16 -> Q4_K_M -> Q2_K -> PrismML ternary -> PrismML 1-bit (same PrismML llama.cpp fork).
import ast, glob, hashlib, json, math, os, queue, shutil, subprocess, sys, time, traceback, urllib.request
from concurrent.futures import ThreadPoolExecutor

FAMILY = "qwen35_4b"
ONLY = []  # run just these models; empty = whole ladder
MULTI = False  # Belebele only, in LANGS as well; one server per GPU (the model must fit on one T4)
FAMILIES = {  # base repo, revision, {name: (repo, file, sha256)}
    "qwen35_4b": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", {
        "ternary": ("prism-ml/Ternary-Bonsai-2-4B-gguf", "Ternary-Bonsai-2-4B-PQ2_0.gguf",
                    "d406b1e912c0d2a4c124ad10bf38a76ae662fdc4d24b176451403dc7b7f30409")}),
    "qwen3_4b": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c", {
        "ternary": ("prism-ml/Ternary-Bonsai-4B-gguf", "Ternary-Bonsai-4B-PQ2_0.gguf",
                    "829abec7eb92f5bf464762be7c9e8a45d777c714543a1474fc90cee20e698beb"),
        "1bit": ("prism-ml/Bonsai-4B-gguf", "Bonsai-4B-Q1_0.gguf",
                 "4524b3f997f0f06444e568d1f26e2efd69effa3218c7ad3047432fb171e42168")}),
    "qwen3_8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", {
        "ternary": ("prism-ml/Ternary-Bonsai-8B-gguf", "Ternary-Bonsai-8B-PQ2_0.gguf",
                    "1376f942aa90e60f7b570c1d81b3916fea1315ff85aa1c4d19006af68fb4b922"),
        "1bit": ("prism-ml/Bonsai-8B-gguf", "Bonsai-8B-Q1_0.gguf",
                 "284a335aa3fb2ced3b1b01fcb40b08aa783e3b70832767f0dd2e3fdfa134bd54")}),
    "qwen35_9b": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", {
        "ternary": ("prism-ml/Ternary-Bonsai-2-9B-gguf", "Ternary-Bonsai-2-9B-PQ2_0.gguf",
                    "7a89ab48f5038c704480f60781f9b8d4035351f5f6beb7d11fad80001fde23f9")}),
}
OUT, W = os.environ.get("OUT", "/kaggle/working"), os.environ.get("W", "/tmp/w")  # env: local runs
BASE_LANGS = {"azj_Latn": "az", "tur_Latn": "tr", "eng_Latn": "en"}
LANGS = ("deu_Latn isl_Latn rus_Cyrl mkd_Cyrl spa_Latn zho_Hans arb_Arab hin_Deva hin_Latn pes_Arab tgk_Cyrl "
         "fin_Latn est_Latn hun_Latn uzn_Latn kaz_Cyrl kir_Cyrl kat_Geor swh_Latn").split()
FORK = "https://github.com/PrismML-Eng/llama.cpp"
FORK_COMMIT = "30256a29ac568755d53fc5ee2eea3facd0a780a9"
BELEBELE, BELEBELE_REV = "facebook/belebele", "c8e56b6fb6e58e7000e648ffb8828375ac7c059b"
TUMLU, TUMLU_REV = "jafarisbarov/TUMLU-mini", "3523de73e1d1d784118d328f40b49d53afd6f334"
DATA_URL = "https://huggingface.co/spaces/nihatgaribli/az-eval-leaderboard/resolve/main/az_eval_v2.2.jsonl"
DATA_SHA = "231d191315a96cb71c37bfd9bbe732f04140a32bc9e5f1ae88aa8c542cd68cdc"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
NO_THINK = {"enable_thinking": False}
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
info = {"family": FAMILY, "fork_commit": FORK_COMMIT, "models": {}, "errors": [],
        "data": {BELEBELE: BELEBELE_REV, TUMLU: TUMLU_REV, "az_eval_sha256": DATA_SHA}}


def mc_prompt(question, options, passage=None):
    intro = "Read the passage and answer the question." if passage else "Answer the question."
    block = f"Passage: {passage}\n\n" if passage else ""
    opts = "".join(f"{letter}. {o}\n" for letter, o in zip(LETTERS, options))
    return (f"{intro} Reply with the letter of the correct option only.\n\n"
            f"{block}Question: {question}\n{opts}\nAnswer:")


def pick_letters(top_probs, n_options):
    probs = {}
    for t in top_probs:
        letter = t["token"].strip()
        if len(letter) == 1 and letter in LETTERS[:n_options]:
            probs[letter] = max(math.exp(t["logprob"]), probs.get(letter, 0))
    return probs


def parse_choices(choices):
    return ast.literal_eval(choices) if isinstance(choices, str) else list(choices)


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
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo, file, local_dir=W)
    assert sha256(path) == sha, f"sha256 mismatch: {file}"
    return path


def load_items():
    """Returns (task, lang, id, gold, n_options, prompt) tuples; n_options is 0 for short answers."""
    from datasets import load_dataset
    items = []
    for config, lang in (BASE_LANGS | (dict(zip(LANGS, LANGS)) if MULTI else {})).items():
        rows = load_dataset(BELEBELE, config, revision=BELEBELE_REV, split="test")
        assert len(rows) == 900, f"belebele {config}: {len(rows)}"
        for r in rows:
            options = [r[f"mc_answer{i}"] for i in range(1, 5)]
            items.append(("belebele", lang, f"{r['link']}|{r['question_number']}",
                          LETTERS[int(r["correct_answer_num"]) - 1], 4,
                          mc_prompt(r["question"], options, r["flores_passage"])))
    if MULTI:
        return items
    for config, lang, size in (("azerbaijani", "az", 700), ("turkish", "tr", 900)):
        rows = load_dataset(TUMLU, config, revision=TUMLU_REV, split="test")
        assert len(rows) == size, f"tumlu {config}: {len(rows)}"
        for i, r in enumerate(rows):
            options = parse_choices(r["choices"])
            gold = r["answer"].strip()
            assert gold in list(LETTERS[:len(options)]), f"tumlu {config} row {i}: answer {gold!r}"
            items.append(("tumlu", lang, i, gold, len(options), mc_prompt(r["question"], options)))
    data = f"{W}/az_eval_v2.2.jsonl"
    urllib.request.urlretrieve(DATA_URL, data)
    assert sha256(data) == DATA_SHA, "AZ-Eval sha256 mismatch"
    with open(data, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == 926, f"az_eval: {len(rows)}"
    for lang in ("az", "en"):
        items += [("az_eval", lang, r["id"], None, 0, PROMPT[lang].format(question=r[f"question_{lang}"]))
                  for r in rows]
    return items


def post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def ask(port, prompt, n_options):
    body = {"messages": [{"role": "user", "content": prompt}], "chat_template_kwargs": NO_THINK}
    if not n_options:
        r = post(port, "/v1/chat/completions", body | {"temperature": 0, "max_tokens": 32})
        return r["choices"][0]["message"].get("content"), None
    rendered = post(port, "/apply-template", body)["prompt"]
    r = post(port, "/completion", {"prompt": rendered, "n_predict": 1, "n_probs": 50, "temperature": 0})
    return r["content"], pick_letters(r["completion_probabilities"][0]["top_logprobs"], n_options)


def run_model(name, path, items, lora=None):
    gpus = ["0", "1"] if MULTI else ["0,1"]
    servers, ports = [], queue.Queue()
    pool = ThreadPoolExecutor(len(gpus))

    def work(item):
        port = ports.get()
        try:
            return ask(port, item[5], item[4])
        finally:
            ports.put(port)

    try:
        for i, gpu in enumerate(gpus):
            with open(f"{OUT}/server_{name}_{i}.log", "w") as log:
                servers.append(subprocess.Popen(
                    [f"{W}/llama.cpp/build/bin/llama-server", "-m", path, "-ngl", "99", "-c", "4096", "-np", "1",
                     "--port", str(8080 + i), "--jinja", "--no-webui", "--cache-ram", "0"] + (["--lora", lora] if lora else []),
                    stdout=log, stderr=subprocess.STDOUT, env=os.environ | {"CUDA_VISIBLE_DEVICES": gpu}))
        for i, srv in enumerate(servers):
            for _ in range(600):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{8080 + i}/health", timeout=5)
                    break
                except Exception:
                    assert srv.poll() is None, f"server {i} for {name} exited, see its log"
                    time.sleep(1)
            else:
                raise TimeoutError(f"server {i} for {name} not healthy after 600 tries")
            ports.put(8080 + i)
        t0 = time.time()
        with open(f"{OUT}/raw_{name}.jsonl", "w", encoding="utf-8") as out:
            for (task, lang, id_, gold, _, _), (output, probs) in zip(items, pool.map(work, items)):
                out.write(json.dumps({"model": name, "task": task, "lang": lang, "id": id_, "gold": gold,
                                      "output": output, "probs": probs}, ensure_ascii=False) + "\n")
                out.flush()
        info["models"][name] = {"file": os.path.basename(path), "sha256": sha256(path),
                                "size": os.path.getsize(path), "seconds": round(time.time() - t0)}
        if lora:
            info["models"][name]["lora"] = {"file": lora, "sha256": sha256(lora), "size": os.path.getsize(lora)}
    finally:
        for srv in servers:
            srv.terminate()
            srv.wait()
        pool.shutdown(cancel_futures=True)


def main():
    os.makedirs(W, exist_ok=True)
    info["gpus"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                           text=True).strip().splitlines()
    assert not MULTI or len(info["gpus"]) == 2, info["gpus"]
    items = load_items()

    t = time.time()
    if not os.path.exists(f"{W}/llama.cpp/build/bin/llama-server"):  # local runs bring their own build
        sh(f"git clone {FORK} {W}/llama.cpp && git -C {W}/llama.cpp checkout -q {FORK_COMMIT}")
        if not shutil.which("cmake"):
            sh("pip install -q cmake")
        arch = subprocess.check_output(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                                       text=True).split()[0].replace(".", "")
        sh(f'cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DGGML_CUDA=ON -DGGML_CUDA_NO_VMM=ON '
           f'-DCMAKE_CUDA_ARCHITECTURES={arch} '
           f'&& cmake --build build -j{os.cpu_count()} --target llama-server llama-quantize', cwd=f"{W}/llama.cpp")
    info["build_seconds"] = round(time.time() - t)

    base, rev, prism = FAMILIES[FAMILY]
    bf16 = f"{W}/bf16.gguf"

    def convert():
        from huggingface_hub import snapshot_download
        snap = snapshot_download(base, revision=rev, local_dir=f"{W}/base")
        sh(f"pip install -q {W}/llama.cpp/gguf-py")
        sh(f"{sys.executable} {W}/llama.cpp/convert_hf_to_gguf.py {snap} --outtype bf16 --outfile {bf16}")
        shutil.rmtree(snap)
        info["bf16_source"] = f"converted {base}@{rev}"
        return bf16

    def quantize(name, kind):
        path = f"{W}/{name}.gguf"
        if not os.path.exists(bf16):  # ONLY without bf16
            convert()
        sh(f"{W}/llama.cpp/build/bin/llama-quantize {bf16} {path} {kind} > {OUT}/quantize_{name}.log 2>&1")
        return path

    makers = {"bf16": convert, "q4km": lambda: quantize("q4km", "Q4_K_M"), "q2k": lambda: quantize("q2k", "Q2_K")}
    makers.update({name: lambda spec=spec: pinned(*spec) for name, spec in prism.items()})
    for name, make in makers.items():
        if ONLY and name not in ONLY:
            continue
        path = f"{W}/{name}.gguf"
        try:
            path = make()
            run_model(name, path, items)
            if name == "ternary":  # adapters from the training kernels attached as kernel_sources (notes/adapter-plan.md)
                for lora in sorted(glob.glob(os.environ.get("LORA_GLOB", "/kaggle/input/**/lora_*.gguf"), recursive=True)):
                    tag = f"ternary_{os.path.basename(lora)[5:-5]}"
                    try:
                        run_model(tag, path, items, lora)
                    except Exception:
                        info["errors"].append(f"{tag}: " + traceback.format_exc()[-2000:])
        except Exception:
            info["errors"].append(f"{name}: " + traceback.format_exc()[-2000:])
        if name != "bf16" and os.path.exists(path):
            os.remove(path)
        if name == "q2k" and os.path.exists(bf16):
            os.remove(bf16)


if __name__ == "__main__":
    try:
        main()
    finally:
        os.makedirs(OUT, exist_ok=True)
        with open(f"{OUT}/run_info.json", "w") as f:
            json.dump(info, f, indent=2)
        print(json.dumps(info, indent=2))
