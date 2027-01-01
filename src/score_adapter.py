"""Score an adapter run against the success rules of notes/adapter-plan.md (ternary, A, B from one local run)."""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_phase1 import BOOT, interval, load

run = Path(sys.argv[1])
gold = {json.loads(l)["id"]: json.loads(l) for l in open(sys.argv[2], encoding="utf-8")}
_, models = load(run, gold)
ref = models["ternary"]
out = {}
for name, cells in models.items():
    for task, lang in sorted(cells):
        ids = sorted(cells[task, lang])
        acc = np.array([cells[task, lang][i][0] for i in ids], int)
        base = np.array([ref[task, lang][i][0] for i in ids], int)
        idx = np.random.default_rng(0).integers(0, len(ids), (BOOT, len(ids)))
        gain = acc - base
        out[f"{name} {task} {lang}"] = {"n": len(ids), "accuracy": acc.mean(), "gain": gain.mean(),
                                        "gain_ci": interval(gain[idx].mean(1))}
if "ternary_A" in models and "ternary_B" in models:
    ids = sorted(models["ternary_A"]["belebele", "az"])
    d = np.array([models["ternary_A"]["belebele", "az"][i][0] - models["ternary_B"]["belebele", "az"][i][0] for i in ids])
    idx = np.random.default_rng(0).integers(0, len(ids), (BOOT, len(ids)))
    out["A-B belebele az"] = {"diff": d.mean(), "ci": interval(d[idx].mean(1))}
for k, v in out.items():
    print(k, {a: (np.round(b, 4).tolist() if not isinstance(b, int) else b) for a, b in v.items()})
(run / "adapter_scores.json").write_text(json.dumps(out, indent=1, default=float))
