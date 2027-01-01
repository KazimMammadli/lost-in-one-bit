# Layer swap, feasibility (Qwen3.5-4B, 28 Dec 2026)

Kernel `az-1bit-swap` v1 (commit dc953ea), Kaggle CPU, 3 h, no errors. Data: `results/swap/feasibility/swap.json`.
NTREX-128 text, 4 windows of 512 tokens per language (llama-perplexity scores the second half: about 1,000 tokens). Values are NLL per token.

## Go/no-go
- `all_swapped` = `bf16` exactly, in all 16 windows: the swapping code is right. PASS.
- Un-rotated cosine with Qwen3.5-4B: 0.80-0.93 for the 201 ternary tensors; control at most 0.007 in absolute value. PASS: same basis, Bonsai is a close relative of the original weights.
- Hybrids: PARTLY. Nothing blows up. Putting ternary blocks into the full model ("break") mostly lands between the two models
  (exceptions: ky b16-23, ky and en b24-31). Putting full blocks into the ternary model ("fix") often makes it worse than ternary
  (embedding: all languages; b24-31: ky, tr, en, up to +0.61). So the ternary parts seem adapted to each other. "Break" is the usable probe.

## Damage (change against bf16; higher is worse)
| config | az | ky | tr | en |
|---|---|---|---|---|
| ternary (all) | 1.38 | 0.32 | 0.79 | 0.68 |
| break b0-7 | **0.55** | 0.18 | 0.23 | 0.09 |
| break b8-15 | 0.13 | 0.11 | 0.23 | 0.22 |
| break b16-23 | 0.29 | 0.36 | 0.37 | 0.31 |
| break b24-31 | 1.05 | 0.43 | 0.73 | 0.97 |

- Azerbaijani is hurt most on text it was not measured on before; same direction as Belebele.
- b0-7 is the only quarter where az stands well apart from all three others (every az window is above every window of the others).
  It is also the only quarter where the fix helps az (0.20, i.e. 14% of its damage, 4 of 4 windows) and not ky or tr.
- b24-31 hurts most, but nearly as much in English, so it does not explain the gap.

## Limits
- Seen after looking at 4 quarters: exploratory. Few tokens, one text, one family, 4 languages.
- NLL per token is not comparable between languages with different tokenisation (Kyrgyz is cut into more tokens). Needs a per-sentence measure.
- Single-group effects do not add up to the total (az: 2.02 against 1.38).
- For step 3: putting full blocks back is not a repair. The adapter has to be trained.
