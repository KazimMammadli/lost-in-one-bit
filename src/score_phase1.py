"""Score Phase 1 raw outputs: accuracy, compression drop against bf16 and extra Azerbaijani loss."""
import argparse, csv, hashlib, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # python -I does not add the script's directory
from score_smoke import norm

OUT = ROOT / "results/phase1"
AZ_SHA = "231d191315a96cb71c37bfd9bbe732f04140a32bc9e5f1ae88aa8c542cd68cdc"
PARALLEL = {"belebele", "az_eval"}  # same item ids in every language
BOOT = 2000
SUMMARY = ("family", "model", "task", "lang", "n", "accuracy", "debiased", "missing", "drop", "drop_lo", "drop_hi")
EXTRA = ("family", "model", "task", "comparison", "estimate", "lo", "hi", "p", "p_holm")


def score(row, gold):
    """Returns (correct, missing, letter probabilities); the last two are None for short answers."""
    if row["task"] == "az_eval":
        item, lang = gold[row["id"]], row["lang"]
        accepted = item[f"accepted_{lang}"] + [item["answer" if lang == "az" else "answer_en"]]
        return norm(row["output"], lang) in {norm(a, lang) for a in accepted}, None, None
    probs = row["probs"]
    vec = np.array([probs.get(k, 0.0) for k in "ABCD"])
    return bool(probs) and max(probs, key=probs.get) == row["gold"], not probs, (vec, "ABCD".index(row["gold"]))


def load(family_dir, gold):
    """Returns (family, {model: {(task, lang): {id: (correct, missing)}}}) for models that finished."""
    info = json.loads((family_dir / "run_info.json").read_text())
    for path in sorted(family_dir.glob("raw_*.jsonl")):
        if path.stem[4:] not in info["models"]:
            print(f"skipped {path}: model not marked as finished in run_info.json", file=sys.stderr)
    models = {}
    for name in info["models"]:
        cells = models[name] = {}
        with open(family_dir / f"raw_{name}.jsonl", encoding="utf-8") as f:
            for row in map(json.loads, f):
                cell = cells.setdefault((row["task"], row["lang"]), {})
                assert row["model"] == name and row["id"] not in cell, f"{name}: foreign or duplicate row {row['id']}"
                cell[row["id"]] = score(row, gold)
    ids = [{key: set(cell) for key, cell in cells.items()} for cells in models.values()]
    assert all(i == ids[0] for i in ids), f"{family_dir}: models were run on different items"
    for task, lang in ids[0] if ids else ():
        first = next(v for (t, _), v in ids[0].items() if t == task)
        assert task not in PARALLEL or ids[0][task, lang] == first, f"{task}: ids differ between languages"
    return info["family"], models


def interval(samples):
    return np.percentile(samples, [2.5, 97.5]).tolist()


def tables(family, models):
    summary, extra = [], []
    base = models.get("bf16")
    for name, cells in models.items():
        for task in sorted({t for t, _ in cells}):
            rng, shared = np.random.default_rng(0), None
            drops, boots = {}, {}
            for lang in sorted(lang for t, lang in cells if t == task):
                cell = cells[task, lang]
                ids = sorted(cell)
                correct = np.array([cell[i][0] for i in ids], int)
                missing = debiased = None
                if task != "az_eval":
                    missing = float(np.mean([cell[i][1] for i in ids]))
                    vecs = np.array([cell[i][2][0] for i in ids])
                    vecs = vecs / vecs.sum(1, keepdims=True).clip(1e-12)
                    golds = np.array([cell[i][2][1] for i in ids])
                    debiased = float(np.mean((vecs / vecs.mean(0).clip(1e-12)).argmax(1) == golds))
                row = [family, name, task, lang, len(ids), float(correct.mean()), debiased, missing, None, None, None]
                if base and name != "bf16":
                    diff = np.array([base[task, lang][i][0] for i in ids], int) - correct
                    idx = shared
                    if idx is None:
                        idx = rng.integers(0, len(ids), (BOOT, len(ids)))
                        shared = idx if task in PARALLEL else None
                    drops[lang], boots[lang] = float(diff.mean()), diff[idx].mean(axis=1)
                    row[8:] = [drops[lang], *interval(boots[lang])]
                summary.append(row)
            for other in ("en", "tr"):
                if "az" in drops and other in drops:
                    samples = boots["az"] - boots[other]
                    extra.append([family, name, task, f"az-{other}", drops["az"] - drops[other],
                                  *interval(samples), float(np.mean(samples <= 0))])
    return summary, extra


def holm(rows):
    """Appends the Holm-adjusted p to every row, whose last value is its p."""
    running = 0.0
    for rank, row in enumerate(sorted(rows, key=lambda r: r[-1])):
        running = max(running, min(1.0, (len(rows) - rank) * row[-1]))
        row.append(running)


def emit(filename, header, rows):
    text = [["" if v is None else f"{v:.4f}" if isinstance(v, float) else str(v) for v in row] for row in rows]
    with open(OUT / filename, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header, *text])
    widths = [max(map(len, column)) for column in zip(header, *text)]
    print(f"\n{filename}")
    for row in [header, *text]:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family_dirs", nargs="+", type=Path, metavar="FAMILY_DIR")
    parser.add_argument("--az-eval", required=True, type=Path)
    args = parser.parse_args(argv)
    data = args.az_eval.read_bytes()
    assert hashlib.sha256(data).hexdigest() == AZ_SHA, "AZ-Eval sha256 mismatch"
    gold = {r["id"]: r for r in map(json.loads, filter(None, data.decode("utf-8").split("\n")))}
    summary, extra = [], []
    for family_dir in args.family_dirs:
        s, e = tables(*load(family_dir, gold))
        summary += s
        extra += e
    holm(extra)
    OUT.mkdir(parents=True, exist_ok=True)
    emit("summary.csv", SUMMARY, summary)
    emit("extra_loss.csv", EXTRA, extra)


if __name__ == "__main__":
    main()
