# Which checkpoint were the Bonsai models made from? (Kaggle CPU, 2026-12-27)

Kernel `az-1bit-signcheck`; raw numbers in `results/signcheck/signcheck.json`.
Method: share of non-zero weights whose sign matches the candidate base, on q_proj and down_proj of layers 0, 17 and 35.
Control: the same base tensor shifted by one element, which should give 0.50.

| Compressed model | vs Qwen3 post-trained | vs -Base | vs -Instruct-2507 | control |
|---|---|---|---|---|
| Bonsai-4B (1-bit) | 0.649–0.800 | same ±0.1 pt | +0.3 to +0.5 pt higher | 0.500 |
| Ternary-Bonsai-4B | 0.744–0.932 (62–66% of weights non-zero) | same ±0.1 pt | +0.4 to +1.1 pt higher | 0.500 |
| Bonsai-8B (1-bit) | 0.726–0.829 | same ±0.2 pt | n/a | 0.500 |

Conclusions:
- Both Bonsai families clearly come from Qwen3 4B/8B (65–93% agreement against an exact 50% control).
- Signs cannot tell apart Qwen3-4B, its Base and Instruct-2507: they differ by ≤1 pt.
- Open: in every 4B row, Instruct-2507 agrees slightly more than Qwen3-4B, although the ternary card names Qwen3-4B as base.
  Possible causes: initialisation or distillation from Instruct-2507, or training drift. Phase 1 uses the stated base (Qwen3-4B);
  a BF16 Instruct-2507 run is a cheap sensitivity check if the 4B results look borderline.
