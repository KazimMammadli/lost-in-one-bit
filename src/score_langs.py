"""Analyse the 22-language Belebele run as planned in notes/langs-analysis-plan.md."""
import csv, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_phase1 import ROOT, emit, holm, interval, load

CODES = {"az": "azj_Latn", "tr": "tur_Latn", "en": "eng_Latn"}
# (expected to lose more, expected to lose less)
PAIRS = [("azj_Latn", "tur_Latn"), ("uzn_Latn", "tur_Latn"), ("kaz_Cyrl", "tur_Latn"), ("kir_Cyrl", "tur_Latn"),
         ("tgk_Cyrl", "pes_Arab"), ("isl_Latn", "deu_Latn"), ("mkd_Cyrl", "rus_Cyrl"), ("est_Latn", "fin_Latn"),
         ("est_Latn", "hun_Latn"), ("hin_Latn", "hin_Deva")]
BOOT, SPLITS = 10000, 200


def rank(x):
    """Average ranks along the last axis; rounding keeps equal drops tied despite float noise."""
    x = np.round(x, 9)
    return (x[..., None] > x[..., None, :]).sum(-1) + 0.5 * (x[..., None] == x[..., None, :]).sum(-1)


def spearman(x, y):
    a, b = (r - r.mean(-1, keepdims=True) for r in (rank(x), rank(y)))
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))


def partial(x, y, z):
    xy, xz, yz = spearman(x, y), spearman(x, z), spearman(y, z)
    return (xy - xz * yz) / np.sqrt((1 - xz**2) * (1 - yz**2))


def test(estimate, samples):
    """[estimate, lo, hi, two-sided bootstrap p]"""
    tail = min((samples <= 0).sum(), (samples >= 0).sum())
    return [float(estimate), *interval(samples), min(1.0, 2 * float(tail + 1) / (len(samples) + 1))]


def outcomes(base, tern):
    """Drop in points and share of above-chance accuracy kept, from accuracies in percent."""
    return {"drop": base - tern, "kept": (tern - 25) / (base - 25)}


def split_half(acc, passages, rng):
    """Baseline from one half of the passages, outcomes from the other: (SPLITS, languages) arrays."""
    half = rng.permuted(np.tile(np.arange(passages) < passages // 2, (SPLITS, 1)), axis=1).astype(float)
    return acc(half)[0], outcomes(*acc(1 - half))


def main(run_dir):
    _, models = load(run_dir, {})
    table = {r["lang"]: r for r in csv.DictReader(open(ROOT / "data/belebele_langs.csv"))}
    cells = {m: {CODES.get(lang, lang): c for (_, lang), c in models[m].items()} for m in ("bf16", "ternary")}
    langs = sorted(table)
    assert set(cells["bf16"]) == set(langs)
    ids = sorted(cells["bf16"][langs[0]])
    links, passage = np.unique([i.rsplit("|", 1)[0] for i in ids], return_inverse=True)
    onehot = np.eye(len(links))[passage]
    right = [np.array([[c[lang][i][0] for i in ids] for lang in langs], float) @ onehot for c in cells.values()]

    def acc(weights):  # passage weights (n, passages) -> accuracy in percent (n, languages) per model
        return [100 * (weights @ r.T) / (weights @ onehot.sum(0))[:, None] for r in right]

    rng = np.random.default_rng(0)
    point = acc(np.ones((1, len(links))))
    full = {k: v[0] for k, v in outcomes(*point).items()}
    boot = outcomes(*acc(rng.multinomial(len(links), np.full(len(links), 1 / len(links)), BOOT).astype(float)))
    rows = [[lang, table[lang]["group"], float(point[0][0, i]), float(point[1][0, i]),
             float(full["drop"][i]), *interval(boot["drop"][:, i]),
             float(full["kept"][i]), *interval(boot["kept"][:, i])] for i, lang in enumerate(langs)]
    out = run_dir.resolve()
    emit(out / "drops.csv", ("lang", "group", "bf16", "ternary", "drop", "drop_lo", "drop_hi", "kept", "kept_lo", "kept_hi"),
         sorted(rows, key=lambda r: r[4]))

    use = np.array([bool(table[lang]["fineweb2_docs"]) for lang in langs])
    docs = np.log10([float(table[lang]["fineweb2_docs"]) for lang in np.array(langs)[use]])
    tokens = np.array([float(table[lang]["token_ratio"]) for lang in langs])[use]
    pick = rng.integers(0, use.sum(), (BOOT, use.sum()))
    half_base, half_out = split_half(acc, len(links), rng)
    b, tests = half_base[:, use], []
    for name in ("drop", "kept"):
        y, h = full[name][use], half_out[name][:, use]
        split_boot = np.mean([spearman(b[s][pick[:2000]], h[s][pick[:2000]]) for s in range(SPLITS)], 0)
        family = [[name, "log10_docs", *test(spearman(docs, y), spearman(docs[pick], y[pick]))],
                  [name, "token_ratio", *test(spearman(tokens, y), spearman(tokens[pick], y[pick]))],
                  [name, "baseline_split_half", *test(spearman(b, h).mean(), split_boot)]]
        holm(family)
        tests += family
        for label, x, z in (("log10_docs | token_ratio", docs, tokens), ("token_ratio | log10_docs", tokens, docs)):
            tests.append([name, label, *test(partial(x, y, z), partial(x[pick], y[pick], z[pick])), None])
    emit(out / "predictors.csv", ("outcome", "predictor", "rho", "lo", "hi", "p", "p_holm"), tests)

    pairs = []
    for more, less in PAIRS:
        i, j = langs.index(more), langs.index(less)
        pairs.append([f"{more} - {less}", *test(full["drop"][i] - full["drop"][j], boot["drop"][:, i] - boot["drop"][:, j])])
    holm(pairs)
    emit(out / "pairs.csv", ("pair", "extra_drop", "lo", "hi", "p", "p_holm"), pairs)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
