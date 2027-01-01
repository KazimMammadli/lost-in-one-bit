"""README figure: Belebele drop per language (Qwen3.5-4B -> ternary) and the adapter repair."""
import csv, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID, GRAY = "#191919", "#666666", "#e7e7e7", "#b4b4b4"
SERIES = ["#257de0", "#f47230", "#00b894"]  # validated default categorical slots 1-3
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False})

drops = [(r["lang"], float(r["drop"])) for r in csv.DictReader(open(ROOT / "results/langs/qwen35_4b/drops.csv"))]
scores = json.loads((ROOT / "results/adapter/belebele_full1/adapter_scores.json").read_text())
full = {r["lang"]: float(r["accuracy"]) for r in csv.DictReader(open(ROOT / "results/phase1/summary.csv"))
        if r["family"] == "qwen35_4b" and r["model"] == "bf16" and r["task"] == "belebele"}

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
names = [l.split("_")[0] if l != "hin_Latn" else "hin (Latn)" for l, _ in drops]  # hin_Deva and hin_Latn
a.bar(names, [d for _, d in drops], color=[SERIES[0] if n == "azj" else GRAY for n in names], width=0.7)
a.set_title("1. Ternary compression: Belebele drop per language", loc="left", fontweight="bold")
a.set_ylabel("accuracy drop (points)")
a.tick_params(axis="x", rotation=60, labelsize=8.5)
a.grid(axis="y", color=GRID, linewidth=0.8); a.set_axisbelow(True)
i = names.index("azj")
a.annotate("Azerbaijani\n-22.9", (i, drops[i][1]), xytext=(-70, 20), textcoords="offset points", ha="center",
           arrowprops={"arrowstyle": "-", "color": MUTED},
           fontweight="bold")

langs, labels = ["az", "tr", "en"], ["Azerbaijani", "Turkish", "English"]
models = [("full model", [100 * full[l] for l in langs]),
          ("ternary", [100 * scores[f"ternary belebele {l}"]["accuracy"] for l in langs]),
          ("ternary + 30 MB adapter", [100 * scores[f"ternary_B belebele {l}"]["accuracy"] for l in langs])]
w = 0.26
for k, (label, vals) in enumerate(models):
    xs = [j + (k - 1) * (w + 0.02) for j in range(3)]
    b.bar(xs, vals, w, color=SERIES[k], label=label)
    for x, v in zip(xs, vals):
        b.text(x, v + 1, f"{v:.1f}", ha="center", fontsize=8.5, color=INK)
b.set_xticks(range(3), labels)
b.set_ylim(0, 112); b.set_ylabel("Belebele accuracy (%)")
b.set_title("2. Repair with a distilled LoRA adapter", loc="left", fontweight="bold")
b.grid(axis="y", color=GRID, linewidth=0.8); b.set_axisbelow(True)
b.legend(frameon=False, loc="upper left", ncol=3, fontsize=8.5, bbox_to_anchor=(0, 1.0))
fig.text(0.01, 0.005, "Qwen3.5-4B vs Ternary-Bonsai-2-4B, 900 questions per language; llama.cpp.", color=MUTED,
         fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1))
(ROOT / "docs").mkdir(exist_ok=True)
fig.savefig(ROOT / "docs/results.png", dpi=160, facecolor="white")
