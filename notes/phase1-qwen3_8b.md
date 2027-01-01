# Phase 1 results: Qwen3-8B family (Kaggle 2×T4, 2026-12-27)

Kernel `az-1bit-eval-qwen3-8b`. Tables in `results/phase1/*.csv`. The ternary model did not load
(legacy Q2_0 file, same as Qwen3-4B); its row comes from a separate run with the PQ2_0 file
(kernel `az-1bit-eval-qwen3-8b-rerun`).

| Model (size) | Belebele AZ | EN | TR | TUMLU AZ | TR | AZ-Eval AZ | EN |
|---|---|---|---|---|---|---|---|
| BF16 (16.4 GB) | 69.8 | 89.2 | 81.7 | 54.1 | 61.9 | 33.2 | 67.9 |
| Q4_K_M (5.0 GB) | 70.1 | 89.3 | 80.4 | 52.1 | 61.7 | 33.0 | 67.3 |
| Q2_K, no imatrix (3.3 GB) | 41.9 | 80.4 | 55.0 | 32.1 | 36.2 | 3.7 | 38.0 |
| Ternary-Bonsai-8B (2.18 GB) | 51.2 | 90.3 | 72.2 | 36.6 | 42.9 | 17.2 | 55.5 |
| Bonsai-8B 1-bit (1.16 GB) | 42.7 | 84.9 | 64.6 | 39.4 | 36.8 | 6.2 | 46.5 |

- 1-bit: extra Azerbaijani loss on Belebele is +22.8 pts vs English [18.6, 27.0] and +10.0 vs Turkish [5.4, 14.6];
  Holm p < 0.05 for both (0.017 vs Turkish) over the 44 tests so far.
- Ternary: English does not drop (+1.1 pts, interval includes 0), Azerbaijani drops 18.6 pts. Extra AZ loss +19.7 vs English
  [15.8, 23.8] and +9.1 vs Turkish [4.9, 13.3]; both Holm p < 0.05 (no bootstrap sample at or below 0).
- Caveat (ternary, TUMLU): the first token is often `**` (254 of 900 Turkish items, 73 of 700 Azerbaijani), so little
  probability is left on the letters for some items (5th percentile 0.08 and 0.19). Belebele is fine (0.63 or higher).
- Q2_K works at 8B (unlike 4B) and shows the same pattern: +19.1 pts vs English [14.6, 23.7], but no extra loss vs Turkish.
  So the gap is not specific to Bonsai's training: ordinary 2-bit quantisation has it too.
- Q4_K_M: no measurable loss in any language on Belebele.
- TUMLU does not agree: with 1-bit, Turkish loses more than Azerbaijani (−10.4 pts [−16.7, −4.4]). The two TUMLU sets are not
  parallel and scores are near chance, so this is not evidence of a benefit, but the AZ-vs-TR claim rests on Belebele only.
- Holm p-values change as families are added; the final table must be computed once, over all families.
