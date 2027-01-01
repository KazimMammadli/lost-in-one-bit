# Layer swap, check with 12 languages (29 Dec 2026)

Plan written before the results: `notes/swap-plan.md`. Kernel `az-1bit-swap` v3 (f28bc9c), Kaggle CPU, no errors.
Data `results/swap/langs12/swap.json`; test `src/score_swap.py` (written before the results); extra checks `src/check_swap.py`.
(v2 stopped before any measurement: numpy was not pinned.)

## Result: SUPPORTED by the planned rule
Putting ternary blocks into the full model, and correlating the damage (extra NLL on NTREX news) with the Belebele drop, 12 languages:

| ternary part | rho per sentence (planned) | p | rho per token |
|---|---|---|---|
| **b0-7** | **+0.98** | < 0.0001 | **+0.96** |
| b8-15 | +0.35 | 0.13 | -0.48 |
| b16-23 | +0.54 | 0.036 | +0.15 |
| b24-31 | +0.94 | < 0.0001 | +0.71 |
| whole model | +0.97 | < 0.0001 | +0.89 |

- b0-7 damage per token: is 1.01, et 0.93, ka 0.86, az 0.59, uz 0.57, fi 0.54, kk 0.34, tr 0.31, de 0.21, ky 0.18, ru 0.15, en 0.13.
- Second check: az b0-7 per sentence 30.3 against tr 12.1 and ky 10.4. Holds.
- Mean of the four worst languages over the five least hurt: b0-7 4.4x, b8-15 0.8x, b16-23 1.0x, b24-31 1.8x.
- The middle blocks hurt all languages about the same.

## Checks (not planned)
- Independent code gives the same rho. Leaving out any language: b0-7 stays at 0.95 or more. Each half of the windows: 0.91 and 0.97 (token).
- Tokens per line alone gives +0.60; b0-7 with that held fixed 0.96-0.97.
- **b0-7 against b24-31 is not settled per sentence**: bootstrap over languages, rho difference [-0.06, 0.23] per sentence, [-0.01, 0.74] per token.
  With the other held fixed, b0-7 keeps 0.83-0.93 and b24-31 falls to 0.25 / -0.30. This favours b0-7 but is post hoc.

## What may and may not be said
- May: ternary early blocks damage some languages far more than others, and that damage orders the languages almost as Belebele does.
- May not: that the early blocks alone cause the Belebele drop. The swap is causal for NLL on news; the link to Belebele is a correlation
  over 12 languages in one model family. In the feasibility run, full b0-7 in the ternary model won back only 14% for az.
- Parts do not add up (sum of the four quarters is 1.3-3.5 times the whole), so shares of damage must not be quoted.
- Not explained by splitting into more tokens: Kyrgyz and Kazakh have more tokens per line (59, 60) than Azerbaijani (51) and are hurt less.
