# Analysis plan: Belebele in 22 languages (written 2026-12-27, before any result of this run was seen)

**Question.** What predicts how much a language loses when Qwen3.5-4B is compressed to ternary?
**Already seen:** Azerbaijani, Turkish and English for this pair (drops 22.6, 9.3, 4.8 pts). The other 19 languages are new.

**Data.** Belebele test @ c8e56b6f, 900 questions per language. Checked: same item ids and gold letters in all 22 files,
no empty options, longest item 1,055 tokens (context is 4,096).
Models: BF16 and Ternary-Bonsai-2-4B, same prompt, fork and scoring as Phase 1.

**Languages.** Chosen for related pairs that differ in resources or script: Turkish vs Azerbaijani, Uzbek, Kazakh, Kyrgyz;
Persian vs Tajik; German vs Icelandic; Russian vs Macedonian; Finnish and Hungarian vs Estonian; Hindi in Devanagari vs Latin.
Others: English, Spanish, Chinese, Arabic, Georgian, Swahili.

**Outcome.** Primary: accuracy drop (BF16 − ternary, pts). Secondary: share of above-chance accuracy kept,
(ternary − 25) / (BF16 − 25), because languages with a low baseline have less to lose.

**Predictors** (`data/belebele_langs.csv`).
- Resources: log10 of FineWeb-2 documents (revision af9c1333). It is a proxy for web text, not Qwen's real training mix.
- Token ratio: Qwen3.5 tokens for the 488 passages, relative to English.
- Baseline: BF16 accuracy.

**Tests.**
1. Spearman correlation of the primary outcome with each predictor, bootstrap over languages, Holm over the three.
   English is left out (not in FineWeb-2) and so is Latin-script Hindi (no corpus size).
2. Baseline and drop share noise. For the baseline test, the baseline comes from one random half of the passages and the drop
   from the other half, averaged over 200 splits.
3. Resources and token ratio are correlated, so partial Spearman for each given the other. With about 20 languages this is weak
   evidence and will be reported as such.
4. Related pairs: difference in drops with a paired bootstrap over passages, Holm over the pairs.

**Expectations.** Fewer resources → larger drop. Within Turkic, Turkish loses least. If the drop follows the token ratio but
not resources, the cause is more likely tokenisation. Latin vs Devanagari Hindi separates script from language.

**Checks before scoring.** No run errors, no empty probabilities, the letter is the usual first token, and `az`/`tr`/`en` rows
agree with the Phase 1 run (accuracy within 1 pt; small differences are expected because one GPU serves the model instead of two).

**Limits.** One model family, one task, translated text. Fluency and generation are not measured.
