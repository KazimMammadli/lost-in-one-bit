# Layer swap, check (written before the results, 29 Dec 2026)

Question: is damage in the early blocks (b0-7) what separates the languages that lose most, or was it chance in the feasibility run?

- Text: NTREX-128 from line 200 on, not used before. 8 windows of 512 tokens. Same model files.
- 12 languages: az, ka, et, is (Belebele drop 23-32 pts), uz, fi, kk (12-18), ky, tr, de, ru, en (5-9).
- Configs: ternary, bf16, break b0-7 / b8-15 / b16-23 / b24-31.
- Measure: extra NLL against bf16 **per sentence** = extra NLL per token x tokens per line (NTREX is parallel, so sentences match). Per token is reported too.
- Primary test: Spearman correlation over the 12 languages between the b0-7 damage per sentence and the Belebele drop
  (`results/langs/qwen35_4b/drops.csv`), exact or permutation p, one-sided (positive), alpha 0.05.
- Supported if: rho > 0 with p < 0.05 **and** b0-7 has the highest rho of the four quarters. If all quarters correlate alike,
  the damage is general and not located in the early blocks; that is then the result.
- Second check: az b0-7 damage per sentence is above ky and tr (paired windows cannot be used, the texts differ; report window ranges).
- Belebele is used here only as the outcome per language. It is not used to choose single layers or to train anything.
- After this: if supported, single blocks 0-7 one by one; if not, look for the cause elsewhere (embedding, tokens per word, activations).

# Part 2: first 8 blocks apart (written before the results, 29 Dec 2026)

Follows from the supported check (`notes/swap-check.md`). Same text and windows, 7 languages: ka, et, is, az (hurt) and tr, ky, en (not).
- Configs: ternary block 0, 1, ... 7 alone; only the FFN of b0-7; everything else in b0-7 ("mixer": attention/SSM, norms); bf16 again as the reference.
- Report damage per token and the gap: mean(ka, et, is, az) - mean(tr, ky, en). Descriptive, no test: it locates the gap, it does not prove a cause.
- Reading: if one or two blocks carry most of the gap, the adapter gets its rank there; if it is spread evenly, all of b0-7 get it.
  Same for FFN against mixer. The adapter is still compared with an equal-size adapter over all blocks, and judged on Belebele only at the end.
- Validity: bf16 must equal version 3 within 0.01 per window.
