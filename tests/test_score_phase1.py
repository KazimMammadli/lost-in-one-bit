import contextlib, csv, hashlib, io, json, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import score_phase1 as sp

# AZ-Eval: exercises Azerbaijani casing (İ), an accepted alternative and the main answer.
GOLD = [{"id": "q1", "answer": "İsmayıllı", "answer_en": "Ismayilli", "accepted_az": [], "accepted_en": []},
        {"id": "q2", "answer": "su", "answer_en": "water", "accepted_az": ["H2O"], "accepted_en": ["H2O"]},
        {"id": "q3", "answer": "Bakı", "answer_en": "Baku", "accepted_az": [], "accepted_en": []}]
RIGHT, WRONG, NONE = {"A": 0.9, "B": 0.1}, {"A": 0.1, "B": 0.9}, {}


def rows(model, task, lang, ids, answers):
    key = "output" if task == "az_eval" else "probs"
    return [{"model": model, "task": task, "lang": lang, "id": i, "gold": None if task == "az_eval" else "A",
             "output": "A", "probs": None, key: a} for i, a in zip(ids, answers)]


def write(path, lines):
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")


def fails(argv, message):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            sp.main(argv)
    except AssertionError as e:
        assert message in str(e), e
    else:
        raise RuntimeError(f"no failure: {message}")


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    family, data = tmp / "fam", tmp / "az.jsonl"
    family.mkdir()
    write(data, GOLD)
    items, q = ["i1", "i2", "i3"], ["q1", "q2", "q3"]
    raw = {
        "bf16": rows("bf16", "belebele", "az", items, [RIGHT] * 3) + rows("bf16", "belebele", "en", items, [RIGHT] * 3)
        + rows("bf16", "tumlu", "az", [0, 1], [RIGHT] * 2) + rows("bf16", "tumlu", "tr", [0, 1], [RIGHT] * 2)
        + rows("bf16", "az_eval", "az", q, ["Cavab: İSMAYILLI.", "h2o\nizah", "Bakı"])
        + rows("bf16", "az_eval", "en", q, ["Answer: Ismayilli", "**Water**", "Baku"]),
        "q4km": rows("q4km", "belebele", "az", items, [WRONG, NONE, RIGHT])
        + rows("q4km", "belebele", "en", items, [WRONG, RIGHT, RIGHT])
        + rows("q4km", "tumlu", "az", [0, 1], [WRONG, RIGHT]) + rows("q4km", "tumlu", "tr", [0, 1], [WRONG, RIGHT])
        + rows("q4km", "az_eval", "az", q, ["Ismayıllı", "su", None])
        + rows("q4km", "az_eval", "en", q, ["ismayilli", "H2O", "Baku"]),
    }
    for name, lines in raw.items():
        write(family / f"raw_{name}.jsonl", lines)
    write(family / "raw_q2k.jsonl", rows("q2k", "belebele", "az", ["i1"], [RIGHT]))  # crashed run
    (family / "run_info.json").write_text(json.dumps({"family": "fam", "models": {"bf16": {}, "q4km": {}}}))

    sp.OUT = tmp / "out"
    argv = [str(family), "--az-eval", str(data)]
    fails(argv, "sha256")
    sp.AZ_SHA = hashlib.sha256(data.read_bytes()).hexdigest()
    err = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
        sp.main(argv)
    assert "raw_q2k.jsonl" in err.getvalue()

    def read(name, *keys):
        with open(sp.OUT / name, encoding="utf-8") as f:
            return {tuple(r[k] for k in keys): r for r in csv.DictReader(f)}

    summary = read("summary.csv", "model", "task", "lang")
    extra = read("extra_loss.csv", "model", "task", "comparison")
    assert len(summary) == 12
    expected = {  # (model, task, lang): accuracy, missing, drop
        ("bf16", "belebele", "az"): ("1.0000", "0.0000", ""),
        ("q4km", "belebele", "az"): ("0.3333", "0.3333", "0.6667"),
        ("q4km", "belebele", "en"): ("0.6667", "0.0000", "0.3333"),
        ("q4km", "tumlu", "az"): ("0.5000", "0.0000", "0.5000"),
        ("bf16", "az_eval", "az"): ("1.0000", "", ""),
        ("bf16", "az_eval", "en"): ("1.0000", "", ""),
        ("q4km", "az_eval", "az"): ("0.3333", "", "0.6667"),  # dotless "Ismayıllı" and null output are wrong
        ("q4km", "az_eval", "en"): ("1.0000", "", "0.0000"),
    }
    for key, values in expected.items():
        row = summary[key]
        assert (row["accuracy"], row["missing"], row["drop"]) == values, (key, row)
        if row["drop"]:
            assert float(row["drop_lo"]) <= float(row["drop"]) <= float(row["drop_hi"]), row
    for row in extra.values():
        assert float(row["lo"]) <= float(row["estimate"]) <= float(row["hi"]), row
    assert set(extra) == {("q4km", "az_eval", "az-en"), ("q4km", "belebele", "az-en"), ("q4km", "tumlu", "az-tr")}

    # Paired: per-item drop_az - drop_en is [0, 1, 0], never negative; p = P(i2 never drawn) = (2/3)^3.
    row = extra["q4km", "belebele", "az-en"]
    assert (row["estimate"], row["lo"], row["hi"]) == ("0.3333", "0.0000", "1.0000"), row
    assert abs(float(row["p"]) - 8 / 27) < 0.03, row
    # Independent: identical diffs [1, 0] in az and tr would give a constant 0 if resampled together.
    # X, Y ~ Binomial(2, 1/2): P(X <= Y) = 11/16, and each extreme has probability 1/16.
    row = extra["q4km", "tumlu", "az-tr"]
    assert (row["estimate"], row["lo"], row["hi"]) == ("0.0000", "-1.0000", "1.0000"), row
    assert abs(float(row["p"]) - 11 / 16) < 0.03, row

    write(family / "raw_q4km.jsonl", raw["q4km"][:-1])
    fails(argv, "different items")
    write(family / "raw_q4km.jsonl", raw["q4km"] + raw["q4km"][-1:])
    fails(argv, "duplicate")

print("all tests passed")
