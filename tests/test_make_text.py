import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle/data"))
import make_text as m

text = "İlk gün Ələddin öz şəhərində çox uzun, IŞIQLI bir küçə ilə məktəbə doğru getdi və güldü."
assert m.words("İŞIQ, ışıq; Işıq — işiq!") == ["işiq"] * 4  # no split at İ, one letter for İ/I/ı/i
assert m.words("I\u0307lk") == m.words("İlk") == ["ilk"]  # decomposed input
assert m.words("Ələddin ĞÖÜÇŞ") == ["ələddin", "ğöüçş"]
w = m.words(text)
assert len(w) == 16 and len(m.ngrams(w)) == 4 and not m.ngrams(w[:12])
assert list(m.strings({"a": "x", "b": ["y", {"c": "z"}], "d": 1})) == ["x", "y", "z"]

banned = {"set": m.ngrams(w)}
count = lambda texts: [len(t.split()) for t in texts]
quoted = "Başqa söz. " + text.upper().replace(",", " ...")
short = " ".join(text.split()[:12]) + " başqa"


def docs():
    yield "bad", quoted
    yield "long", "söz " * 5000
    yield "short", short
    yield "dup", short.upper() + "!"
    for i in range(10_000):
        yield f"d{i}", f"sənəd {i} üçün mətn"  # 4 tokens


drops, read = {}, iter(docs())
splits = m.collect(read, {"dev": 20, "train": 30}, count, banned, set(), drops)
assert drops == {"set": 1, "duplicate": 1, "too_long": 1}, drops
ids = {s: [r["id"] for r in rows] for s, rows in splits.items()}
assert ids == {"dev": ["short", "d0", "d1"], "train": [f"d{i}" for i in range(2, 10)]}, ids  # fills dev, then train, then stops
assert [sum(r["tokens"] for r in rows) for rows in splits.values()] == [21, 32]
assert next(read)[0] == f"d{m.BATCH - 4}"  # nothing is read past the batch that filled the targets
try:
    m.collect([("a", "az söz")], {"dev": 5}, count, banned, set(), {})
    raise SystemExit("a short source was accepted")
except AssertionError:
    pass
print("all tests passed")
