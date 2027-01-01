# Phase 1 results: Qwen3.5-9B family (Kaggle T4, 2026-12-28)

Kernel `az-1bit-eval-qwen35-9b-rerun`. Tables in `results/phase1/*.csv`. BF16 and ternary only; Q4_K_M and Q2_K
wait for the quota reset (2027-01-02). PrismML has no 1-bit file in this family's list in `eval.py`.

| Model (size) | Belebele AZ | EN | TR | TUMLU AZ | TR | AZ-Eval AZ | EN |
|---|---|---|---|---|---|---|---|
| BF16 (18.4 GB) | 81.1 | 95.4 | 86.6 | 56.9 | 69.6 | 50.4 | 68.6 |
| Ternary-Bonsai-2-9B (2.42 GB) | 60.8 | 88.4 | 74.2 | 47.6 | 54.4 | 21.9 | 57.7 |

- Ternary drops 20.3 pts in Azerbaijani, 7.0 in English, 12.3 in Turkish on Belebele. Extra AZ loss +13.3 vs English
  [9.9, 16.8] and +8.0 vs Turkish [4.2, 11.7]; both Holm p < 0.05 over the 48 tests so far.
- The smallest extra loss vs English of the six Bonsai models, but the Azerbaijani drop itself is no smaller than at 8B (18.6).
  The gap is smaller partly because English drops here too, which it does not at Qwen3-4B and Qwen3-8B.
- TUMLU again shows no extra loss vs Turkish (-5.8 [-11.6, -0.5]). The ternary model over-picks D there (AZ 347/700, TR 489/900).
- Checks: no errors, no empty probabilities, every first token a letter, items identical to the 4B run.
