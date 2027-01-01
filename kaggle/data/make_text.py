# Training and dev text for the adapter (notes/adapter-plan.md, "Text"): FineWeb-2 azj_Latn and FineWeb English,
# without any document that shares a 13-word sequence with an evaluation set, and without exact duplicates.
import gzip, hashlib, json, os, random, re, tarfile, traceback, unicodedata, urllib.request
from itertools import islice

OUT, W = "/kaggle/working", "/tmp/w"
N, SEED, BATCH = 13, 0, 256
PER_GROUP, MAX_TOKENS = 64, 4096  # spread over many row groups and keep long documents from filling a split
MARGIN = 1.2  # collected over the plan's token counts; training cuts to the plan
TARGETS = {"az": {"dev": 200_000, "train": 4_800_000}, "en": {"dev": 100_000, "train": 1_200_000}}
HF = {  # name: (repo type, repo, revision, file, sha256)
    "tokenizer": ("model", "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "tokenizer.json",
                  "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
    "az": ("dataset", "HuggingFaceFW/fineweb-2", "af9c13333eb981300149d5ca60a8e9d659b276b9",
           "data/azj_Latn/train/000_00000.parquet", "230e0b34271f89498f04e82c5b2ff90eca88fc089d3cf47e1208d1657268a4fd"),
    "en": ("dataset", "HuggingFaceFW/fineweb", "9bb295ddab0e05d785b879661af7260fed5140fc",
           "sample/10BT/000_00000.parquet", "6b552ea48424648dc86d00df276f93fdfc55e9ad342ce3e4affc23a3a370792b"),
}
BELEBELE = ("dataset", "facebook/belebele", "c8e56b6fb6e58e7000e648ffb8828375ac7c059b")
TUMLU = ("dataset", "jafarisbarov/TUMLU-mini", "3523de73e1d1d784118d328f40b49d53afd6f334")
HF |= {f"belebele_{lang}": (*BELEBELE, f"data/{lang}.jsonl", sha) for lang, sha in (
    ("azj_Latn", "b5a02d1ab513c7aa59866621a5db9a28640de113879e0e0b0ff0f5b9a11807ac"),
    ("eng_Latn", "15af884c2b5994fdc71199e79d553a1864b08ce1b31894aa87f6be925a064a31"),
    ("tur_Latn", "0a592307498d7999eb7be60b7ac3a037545b6ce400f85c61bdb1b88b790e4567"))}
HF |= {f"tumlu_{split}": (*TUMLU, f"azerbaijani/{split}-00000-of-00001.parquet", sha) for split, sha in (
    ("dev", "0cd24ce5433d36fee6e3a2af14c50c4bd8a3993a586a25dcbdfb4ecbe7fabac3"),
    ("test", "e09483d6539d6a43fcc22dfa8054b37768ea7109b36f9784b96fe4e6b5f4e02b"))}
NTREX = "https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/468c6b69c7f6a75d31d4743d9daba2af566cc18d/NTREX-128/"
URLS = {  # name: (url, sha256)
    "flores": ("https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz",
               "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"),
    "az_eval": ("https://huggingface.co/spaces/nihatgaribli/az-eval-leaderboard/resolve/main/az_eval_v2.2.jsonl",
                "231d191315a96cb71c37bfd9bbe732f04140a32bc9e5f1ae88aa8c542cd68cdc"),
    "ntrex_az": (NTREX + "newstest2019-ref.aze-Latn.txt", "90edee8c16867fbbf777687c4c59a6008aea7af0945bd331843ee69073f749a5"),
    "ntrex_en": (NTREX + "newstest2019-src.eng.txt", "389e8f5796c66db4f646dfad33e1ec622d74767af5ef112b42a1f2cd814df3cc"),
}
info = {"n": N, "seed": SEED, "margin": MARGIN, "per_group": PER_GROUP, "max_tokens": MAX_TOKENS, "targets": TARGETS,
        "sources": {k: {"repo": v[1], "revision": v[2], "file": v[3], "sha256": v[4]} for k, v in HF.items()}
                   | {k: {"url": v[0], "sha256": v[1]} for k, v in URLS.items()},
        "drops": {}, "splits": {}, "errors": []}


def words(text):
    # İ, I, ı and i are one letter here: lower() alone splits "İ" into i + a combining dot, and all-caps text mixes them up.
    text = unicodedata.normalize("NFC", text).replace("İ", "i").lower().replace("ı", "i")
    return re.findall(r"\w+", text)


def ngrams(w):
    return {" ".join(w[i:i + N]) for i in range(len(w) - N + 1)}


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (dict, list)):
        for v in value.values() if isinstance(value, dict) else value:
            yield from strings(v)


def collect(docs, targets, count, banned, seen, drops):
    """Fills the splits in `targets` order from (id, text) docs and stops once each holds its number of tokens."""
    splits, totals = {s: [] for s in targets}, dict.fromkeys(targets, 0)
    docs = iter(docs)
    while batch := list(islice(docs, BATCH)):
        kept = []
        for id_, text in batch:
            w = words(text)
            grams = ngrams(w)
            hits = [name for name, bad in banned.items() if not bad.isdisjoint(grams)]
            key = hashlib.sha256(" ".join(w).encode()).digest()
            reasons = hits or (["duplicate"] if key in seen else [])
            for r in reasons:
                drops[r] = drops.get(r, 0) + 1
            if not reasons:
                seen.add(key)
                kept.append((id_, text))
        for (id_, text), n in zip(kept, count([t for _, t in kept])):
            if n > MAX_TOKENS:
                drops["too_long"] = drops.get("too_long", 0) + 1
                continue
            split = next((s for s in targets if totals[s] < targets[s]), None)
            if split is None:
                break
            splits[split].append({"text": text, "id": id_, "tokens": n})
            totals[split] += n
        if all(totals[s] >= targets[s] for s in targets):
            return splits
    raise AssertionError(f"source ran out: {totals} of {targets}")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name):
    if name in HF:
        from huggingface_hub import hf_hub_download
        kind, repo, rev, file, sha = HF[name]
        path = hf_hub_download(repo, file, revision=rev, repo_type=kind, local_dir=f"{W}/{repo}")
    else:
        url, sha = URLS[name]
        path = f"{W}/{name}"
        urllib.request.urlretrieve(url, path)
    assert sha256(path) == sha, f"sha256 mismatch: {name}"
    return path


def jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def contamination():
    """{source: set of 13-grams} from every text of the evaluation sets."""
    import pyarrow.parquet as pq
    texts = {"belebele": [s for k in HF if k.startswith("belebele") for s in strings(jsonl(fetch(k)))],
             "tumlu": [s for k in HF if k.startswith("tumlu") for s in strings(pq.read_table(fetch(k)).to_pylist())],
             "az_eval": list(strings(jsonl(fetch("az_eval")))),
             "ntrex": [line for k in ("ntrex_az", "ntrex_en") for line in open(fetch(k), encoding="utf-8")],
             "flores": []}
    with tarfile.open(fetch("flores")) as tar:
        for lang in ("azj_Latn", "eng_Latn"):
            for split in ("dev", "devtest"):
                texts["flores"] += tar.extractfile(f"./flores200_dataset/{split}/{lang}.{split}").read().decode().splitlines()
    banned = {name: set().union(*(ngrams(words(t)) for t in ts)) for name, ts in texts.items()}
    info["contamination_13grams"] = {name: len(g) for name, g in banned.items()}
    assert all(banned.values()), info["contamination_13grams"]
    return banned


def documents(path):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path)
    groups = list(range(f.num_row_groups))
    random.Random(SEED).shuffle(groups)
    for g in groups:
        rows = f.read_row_group(g, columns=["id", "text"]).to_pylist()
        for r in random.Random(f"{SEED}-{g}").sample(rows, min(PER_GROUP, len(rows))):
            yield r["id"], r["text"]


def main():
    from tokenizers import Tokenizer
    os.makedirs(W, exist_ok=True)
    tok = Tokenizer.from_file(fetch("tokenizer"))
    count = lambda texts: [len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False)]
    banned, seen = contamination(), set()
    every = set().union(*banned.values())
    for lang, targets in TARGETS.items():
        drops = info["drops"][lang] = {}
        splits = collect(documents(fetch(lang)), {s: round(n * MARGIN) for s, n in targets.items()}, count, banned, seen, drops)
        for split, rows in splits.items():
            path = f"{OUT}/{lang}_{split}.jsonl.gz"
            with gzip.open(path, "wt", encoding="utf-8") as out:
                out.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            with gzip.open(path, "rt", encoding="utf-8") as written:
                assert all(every.isdisjoint(ngrams(words(json.loads(line)["text"]))) for line in written), f"contaminated: {path}"
            info["splits"][f"{lang}_{split}"] = {
                "documents": len(rows), "tokens": sum(r["tokens"] for r in rows), "sha256": sha256(path),
                "samples": [r["text"][:200] for r in random.Random(SEED).sample(rows, 3)]}
            print(lang, split, info["splits"][f"{lang}_{split}"], drops, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        info["errors"].append(traceback.format_exc()[-3000:])
        raise
    finally:
        os.makedirs(OUT, exist_ok=True)
        with open(f"{OUT}/text_info.json", "w", encoding="utf-8") as f:
            json.dump(info, f, indent=1, ensure_ascii=False)
