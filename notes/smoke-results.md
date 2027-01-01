# Phase 0 smoke test (Kaggle CPU, 2026-12-27)

Kernel `az-1bit-smoke`, PrismML llama.cpp `30256a29`, 4 CPU cores. 20 AZ-Eval items in AZ and EN, greedy, thinking off.
BF16 was converted by us from `Qwen/Qwen3.5-4B@851bf6e`. No errors; no thinking leaked into outputs.

| Model | Size | AZ | EN |
|---|---|---|---|
| Qwen3.5-4B BF16 | 8.67 GB | 9/20 | 16/20 |
| Qwen3.5-4B Q4_K_M | 2.78 GB | 10/20 | 14/20 |
| Ternary-Bonsai-2-4B (PQ2_0) | 1.15 GB | 4/20 | 10/20 |
| Bonsai-4B 1-bit (Qwen3-4B base, not comparable to rows above) | 0.57 GB | 0/20 | 8/20 |

n = 20: these numbers test the pipeline, not the hypothesis.

Observations to follow up:
- 1-bit Bonsai-4B ignores the answer format in Azerbaijani (echoes "Sual: ...", writes sentences) and drifts into Turkish
  ("Biraz daha doğru ve doğru bir cevap"). Ternary answers "Türkçe" and "Türkmen". Measure output-language drift in Phase 1.
- Exact match punishes format; the multiple-choice tests with letter probabilities are the primary measure.
- CPU speed: 11–16 prompt tokens/s, so Belebele (~1.6M prompt tokens per model) would take about 30 h per model on Kaggle CPU.
  Phase 1 runs on Kaggle GPU.

Scorer fix after review: strip a leading "Answer:"/"Cavab:" and markdown `*`. It flipped 3 answers, all checked by hand.
