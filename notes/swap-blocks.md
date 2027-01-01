# Layer swap, blocks 0-7 one by one (29 Dec 2026)

Plan: part 2 of `notes/swap-plan.md`. Kernel `az-1bit-swap` v4 (5b57e21), Kaggle CPU, 8 h, no errors. Data `results/swap/blocks0-7/`,
table `python3 -I src/show_blocks.py`. bf16 is identical to version 3 in every window. Descriptive, no test (as planned).

Extra NLL per token when only this part is ternary; gap = mean(ka, et, is, az) - mean(tr, ky, en):

| part | az | tr | en | gap | gap without ka |
|---|---|---|---|---|---|
| block 0 | 0.121 | 0.091 | 0.001 | **0.278** | 0.133 |
| block 1 | 0.120 | 0.063 | -0.004 | **0.167** | 0.194 |
| block 2 | 0.131 | 0.061 | 0.028 | **0.112** | 0.138 |
| block 3 | 0.038 | 0.045 | 0.019 | 0.027 | 0.037 |
| blocks 4-7, each | 0.025-0.040 | 0.038-0.051 | 0.016-0.036 | -0.006-0.015 | -0.004-0.019 |
| b0-7, FFN only | 0.464 | 0.274 | 0.197 | 0.368 | 0.410 |
| b0-7, the rest ("mixer") | 0.370 | 0.276 | 0.102 | 0.355 | 0.286 |
| b0-7 whole (v3) | 0.589 | 0.310 | 0.125 | 0.644 | 0.639 |

- **The gap sits in the first three blocks**: they hold 93% of the summed single-block gaps, in every one of the 8 windows above zero. From block 4 on it is about zero.
- Block 0 is mostly Georgian (0.774); without it blocks 1 and 2 matter as much. The conclusion (0-2) stands either way.
- FFN and mixer contribute alike, so there is no reason to adapt only one.

## Limits
- Seven languages picked for being hurt or not; the text was used in the check before. Single-block effects are not additive in general (sum of the
  gaps 0.60, whole 0.64: close here).
- This is damage in an otherwise full model. In the ternary model the later blocks are adapted to the early ones, and b24-31 also hurts (all languages).

## Consequence for step 3
Adapters to compare, equal parameter count: (A) blocks 0-2 only, (B) spread over all 32 blocks. If A matches or beats B, the diagnosis is useful in practice; if B wins, it is only descriptive. Judge on Belebele once, at the end.
