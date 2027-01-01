# Phase 1 results: Qwen3-4B family (Kaggle 2×T4, 2026-12-27)

Kernel `az-1bit-eval-qwen3-4b`. Tables in `results/phase1/*.csv`.

The ternary model failed to load: the legacy Prism Q2_0 file (group size 128, type id 42) does not load in the pinned fork.
The ternary row comes from a separate run with `Ternary-Bonsai-4B-PQ2_0.gguf` (kernel `az-1bit-eval-qwen3-4b-rerun`;
same fork commit, data and GPU type). The old load error stays in `run_info.json` `errors`.

| Model (size) | Belebele AZ | EN | TR | TUMLU AZ | TR | AZ-Eval AZ | EN |
|---|---|---|---|---|---|---|---|
| BF16 (8.1 GB) | 67.3 | 89.3 | 77.1 | 44.6 | 55.9 | 29.3 | 58.3 |
| Q4_K_M (2.5 GB) | 64.9 | 88.3 | 76.0 | 44.1 | 53.7 | 23.7 | 55.8 |
| Q2_K, no imatrix (1.7 GB) | 33.2 | 57.0 | 44.2 | 43.6 | 44.1 | 1.0 | 18.5 |
| Ternary-Bonsai-4B (1.07 GB) | 45.4 | 88.6 | 66.4 | 34.0 | 42.6 | 3.2 | 37.7 |
| Bonsai-4B 1-bit (0.57 GB) | 40.9 | 85.3 | 56.2 | 37.0 | 37.7 | 0.4 | 31.8 |

- 1-bit keeps English Belebele (−4.0 pts), but Azerbaijani drops 26.4 pts.
  - Extra Azerbaijani loss vs English: +22.4 pts [18.0, 27.0], Holm p < 0.001.
  - Turkish also drops a lot (−20.9). Extra AZ loss vs TR is +5.6 pts [1.0, 10.2], Holm p = 0.32 over 44 tests.
  - So the 1-bit model loses both Turkic languages. In the Qwen3.5 ternary model, Turkish held up much better.
- Ternary: English is unchanged (−0.8 pts, interval includes 0), Azerbaijani drops 21.9 pts. Extra AZ loss +21.1 vs English
  [16.9, 25.1] and +11.2 vs Turkish [6.4, 15.8]; both Holm p < 0.05 (no bootstrap sample at or below 0).
- AZ-Eval Azerbaijani collapses to 0.4% with 1-bit. Answers drift to Turkish or loop, e.g. "Bir tür yasal soru, Rusiyanın paytaxtını yazır".
  Phase 2 output-language drift analysis should start here.
- Caveat: the 1-bit base is uncertain (sign check: Qwen3-4B, Base and Instruct-2507 are indistinguishable, 2507 slightly higher).
  Drops are measured against Qwen3-4B, the base its ternary sibling names.
- TUMLU again shows no extra AZ loss. The D-bias caveat from `phase1-qwen35_4b.md` applies.
