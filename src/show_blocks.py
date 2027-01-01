"""Part 2 of notes/swap-plan.md: damage per token of single ternary blocks, and the gap between hurt and unhurt languages.
Run from the project root: python3 -I src/show_blocks.py"""
import json

import numpy as np

HURT, OTHER = ["ka", "et", "is", "az"], ["tr", "ky", "en"]
new, old = (json.load(open(f"results/swap/{d}/swap.json")) for d in ("blocks0-7", "langs12"))
assert not new["errors"], new["errors"]
langs = HURT + OTHER
assert all(new["text_sha256"][l] == old["text_sha256"][l] for l in langs)
print("largest bf16 change per window:", max(np.abs(np.subtract(new["ppl"]["bf16"][l], old["ppl"]["bf16"][l])).max() for l in langs))
print("config".ljust(18) + "".join(f"{l:>7}" for l in langs) + "    gap  gap by window  without ka")
for name, nll in {**new["ppl"], "break_b0-7": old["ppl"]["break_b0-7"]}.items():
    if name == "bf16":
        continue
    damage = np.array([np.subtract(nll[l], new["ppl"]["bf16"][l]) for l in langs])
    gap = damage[:4].mean(0) - damage[4:].mean(0)
    print(name.ljust(18) + "".join(f"{x:7.3f}" for x in damage.mean(1)) + f"{gap.mean():7.3f}  {gap.min():.3f}..{gap.max():.3f}  {damage[1:4].mean() - damage[4:].mean():6.3f}")
