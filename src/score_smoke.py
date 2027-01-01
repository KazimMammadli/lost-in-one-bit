"""Score the smoke-test raw.jsonl: exact match against the item's accepted answers, by model and language."""
import json, re, sys, unicodedata
from collections import defaultdict


def norm(s, lang):
    s = (s or "").strip().split("\n")[0].replace("*", "")
    s = re.sub(r"^\s*(answer|cavab)\s*:\s*", "", s, flags=re.I)
    if lang == "az":  # Azerbaijani casing: I -> ı, İ -> i
        s = s.replace("I", "ı").replace("İ", "i")
    s = unicodedata.normalize("NFC", s).lower()
    return re.sub(r"[\s.,;:!?\"'«»()]+", " ", s).strip()


def main(raw, data):
    items = {r["id"]: r for r in map(json.loads, open(data, encoding="utf-8"))}
    score = defaultdict(lambda: [0, 0])
    for r in map(json.loads, open(raw, encoding="utf-8")):
        it, lang = items[r["id"]], r["lang"]
        gold = {norm(a, lang) for a in it[f"accepted_{lang}"] + [it["answer" if lang == "az" else "answer_en"]]}
        ok = norm(r["output"], lang) in gold
        score[r["model"], lang][0] += ok
        score[r["model"], lang][1] += 1
        print(f"{'✓' if ok else '✗'} {r['model']:<20} {lang} {r['id']:<8} {(r['output'] or '')[:40]!r:<44} gold={it['answer'] if lang == 'az' else it['answer_en']}")
    print()
    for (m, lang), (k, n) in sorted(score.items()):
        print(f"{m:<20} {lang}: {k}/{n}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
