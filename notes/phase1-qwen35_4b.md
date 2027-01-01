# Phase 1 results: Qwen3.5-4B family (Kaggle 2×T4, 2026-12-27)

Kernel `az-1bit-eval-qwen35-4b` v2; tables in `results/phase1/summary.csv` and `extra_loss.csv`
(`python3 -I src/score_phase1.py results/phase1/qwen35_4b --az-eval data/raw/az_eval_v2.2.jsonl`).
Zero-shot, chat template, thinking off. Multiple choice is scored by the highest letter probability.
Bootstrap: 2000 resamples. p = 0 means p < 0.0005.

## Accuracy

| Model (size) | Belebele AZ | EN | TR | TUMLU AZ | TR | AZ-Eval AZ | EN |
|---|---|---|---|---|---|---|---|
| BF16 (8.7 GB) | 72.4 | 91.6 | 79.3 | 52.9 | 64.6 | 39.4 | 64.8 |
| Q4_K_M (2.8 GB) | 71.7 | 90.7 | 80.2 | 52.3 | 62.6 | 36.1 | 63.3 |
| Q2_K, no imatrix (2.0 GB) | 28.3 | 57.4 | 32.0 | 24.6 | 28.1 | 0.0 | 0.8 |
| Ternary-Bonsai-2-4B (1.15 GB) | 49.9 | 86.8 | 70.0 | 42.9 | 50.2 | 16.9 | 56.3 |

## Main finding
Ternary Bonsai keeps English (−4.8 pts) but loses 22.6 pts of Azerbaijani reading comprehension.
- Extra Azerbaijani loss vs English: +17.8 pts [13.7, 21.9], Holm p < 0.001.
- Extra Azerbaijani loss vs Turkish: +13.2 pts [9.2, 17.7]. Turkish is hurt more than English, but much less than Azerbaijani.
- AZ-Eval agrees: +14.0 pts vs English [10.0, 18.0].
- Q4_K_M shows no extra loss: every CI includes 0.
- Q2_K without imatrix is broken in every language: the first token is often `<think>` or "The", and letters get a
  median probability mass of 0.21. AZ-Eval outputs are prompt echoes. Ternary is 1.7× smaller than Q2_K and far better:
  this is quantisation-aware training against plain post-training quantisation.

## Caveats
- TUMLU shows no extra Azerbaijani loss (−4.3 pts vs TR, CI includes 0), but the TUMLU numbers are skewed:
  - The gold answer is D in 42% of Azerbaijani TUMLU items.
  - Ternary picks D 59% of the time (BF16 43%), so a D bias inflates its TUMLU score.
  - Before claiming TUMLU results, rerun with shuffled options or report bias-corrected accuracy.
- Belebele position bias is small: ternary picks D 31% of the time in AZ, BF16 29%, gold 22%. It does not explain the AZ drop.
- TUMLU is a knowledge test and Belebele is reading comprehension, so the difference may be real (language versus facts).
  This is the main question for Phase 2.

## Update: bias-corrected accuracy (`debiased` column)
Each letter's probability is divided by its mean probability over that model, task and language, then argmax.
This is a post-hoc prior correction, so no rerun was needed.
- All models: accuracy changes by ≤ 3 pts.
- TUMLU: AZ and TR move together. Ternary Qwen3.5-4B goes 42.9→40.6 on AZ and 50.2→48.1 on TR.
- So D bias does not explain the "no extra AZ loss on TUMLU" result, but an option-shuffle rerun is still the cleaner test.
