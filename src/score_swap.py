"""Test from notes/swap-plan.md: does the damage of ternary blocks per sentence follow the Belebele drop over languages?
Run: python3 -I src/score_swap.py results/swap/langs12/swap.json results/langs/qwen35_4b/drops.csv"""
import csv, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_langs import spearman

BELEBELE = {"az": "azj_Latn", "ky": "kir_Cyrl", "tr": "tur_Latn", "en": "eng_Latn", "ka": "kat_Geor", "et": "est_Latn",
            "is": "isl_Latn", "ru": "rus_Cyrl", "uz": "uzn_Latn", "fi": "fin_Latn", "kk": "kaz_Cyrl", "de": "deu_Latn"}


def rho_test(x, y, n=100_000):
    """rho and one-sided permutation p (rho > 0)."""
    x, y = np.asarray(x), np.asarray(y)
    rho = float(spearman(x, y))
    perm = spearman(np.random.default_rng(0).permuted(np.tile(x, (n, 1)), axis=1), y)
    return rho, (1 + int((perm >= rho - 1e-9).sum())) / (n + 1)


def main(swap, drops):
    d = json.load(open(swap))
    assert not d["errors"], d["errors"]
    drop_of = {r["lang"]: float(r["drop"]) for r in csv.DictReader(open(drops))}
    langs = sorted(BELEBELE, key=lambda l: -drop_of[BELEBELE[l]])
    drop = [drop_of[BELEBELE[l]] for l in langs]
    print("config          measure     rho      p  " + "".join(f"{l:>7}" for l in langs))
    print(f"{'Belebele drop':39}" + "".join(f"{x:7.1f}" for x in drop))
    for config in [c for c in d["ppl"] if c != "bf16"]:
        windows = np.array([np.subtract(d["ppl"][config][l], d["ppl"]["bf16"][l]) for l in langs])
        for measure, scale in ("sentence", [d["tokens_per_line"][l] for l in langs]), ("token", 1):
            damage = windows.mean(1) * scale
            rho, p = rho_test(damage, drop)
            print(f"{config:15} {measure:9} {rho:+.2f} {p:.4f}  " + "".join(f"{x:7.2f}" for x in damage))
        print(f"{'':16}token, lowest and highest window " + " ".join(f"{l} {a:.2f}..{b:.2f}" for l, a, b in zip(langs, windows.min(1), windows.max(1))))


if __name__ == "__main__":
    main(*sys.argv[1:])
