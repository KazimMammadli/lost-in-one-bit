# 22 languages: Qwen3.5-4B, BF16 vs ternary (Belebele, 2026-12-28)

Kernel `az-1bit-eval-qwen35-4b-langs`. Plan written before the results: `notes/langs-analysis-plan.md`.
Script `src/score_langs.py`, tables in `results/langs/qwen35_4b/*.csv`. Drops in points, 95% bootstrap over 488 passages.

| Language | Drop | | Language | Drop |
|---|---|---|---|---|
| Georgian | 31.6 | | Hindi (Devanagari) | 14.6 |
| Estonian | 30.8 | | Kazakh | 12.4 |
| Icelandic | 29.2 | | Persian | 10.2 |
| Tajik | 26.7 | | Arabic | 9.3 |
| **Azerbaijani** | **22.9** [19.2, 26.6] | | Turkish | 9.2 |
| Macedonian | 18.4 | | Kyrgyz | 8.3 |
| Uzbek, Finnish | 17.7 | | German | 6.9 |
| Hungarian | 16.0 | | Spanish | 6.6 |
| Hindi (Latin) | 15.7 | | Russian | 5.4 |
| Swahili | 15.6 | | English / Chinese | 4.6 / 4.0 |

## Planned tests
- Less web text goes with a larger drop: Spearman −0.65 [−0.92, −0.19], Holm p 0.032. More tokens per text too: +0.63 [0.17, 0.88],
  Holm p 0.032. With above-chance share kept as the outcome: +0.75 and −0.71 (Holm p 0.005 and 0.008).
- The two predictors cannot be separated: they correlate at −0.87, and both partial correlations include 0. 20 languages are too few.
- Baseline accuracy (split-half): −0.46, Holm p 0.056 for the drop; +0.59, Holm p 0.008 for the share kept.
- Related pairs, extra drop of the first (Holm p 0.002 for each): Icelandic−German 22.3, Tajik−Persian 16.4, Estonian−Hungarian 14.8,
  Azerbaijani−Turkish 13.7, Estonian−Finnish 13.1, Macedonian−Russian 13.0, Uzbek−Turkish 8.4.
- No difference shown: Kazakh−Turkish 3.2 (p 0.35), Kyrgyz−Turkish −0.9, Hindi Latin−Devanagari 1.1 (script alone changes little there).

## Not planned, seen in the results
- Resources do not explain Azerbaijani inside Turkic. It has more web text than Uzbek, Kazakh and Kyrgyz and fewer tokens per text,
  yet it loses more: +5.2 [0.4, 9.6], +10.4 [6.0, 14.9], +14.6 [10.0, 19.2]. Kyrgyz starts from the same BF16 accuracy (71.9 vs 72.4).
  Cyrillic is not the explanation by itself: Tajik and Macedonian are Cyrillic and lose a lot. The cause is open; this is a question
  for the layer-swap step, with Kyrgyz as the contrast language.
- Leave-one-out range of the resource correlation: −0.59 to −0.78 (Kyrgyz is the biggest exception).

## Checks
- No errors, no empty probabilities, every first token a letter, same items in all languages, max 44% on one letter (Icelandic ternary).
- `az`/`tr`/`en` vs Phase 1: BF16 answers identical, ternary within 0.3 pts.
- Drops, correlations and post-hoc pairs recomputed with separate code without numpy. That found a tie broken by float noise in the
  script (−0.653 instead of −0.647); fixed.

## Choices the plan left open
- English and Latin-script Hindi are left out of all three correlations, not only the resource one (token ratio with all 22: +0.65).
- p-values are two-sided bootstrap. The split-half baseline test uses 2,000 resamples, the rest 10,000.

## Limits
One model family, one translated reading task. FineWeb-2 size is a proxy for Qwen's training data. PrismML's own training data is unknown.
