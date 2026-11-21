"""Pick the narrator A/B smoke rows (docs/corpus-quality-design.md B) from the round-2 text.

40 rows, seeded, chosen for what listening found wrong in round 1 and what the gates
cannot see: emphatics and qaf (ص ط ض ظ ق), sentence-initial ال, word-final وا (silent
alif), إِلَّا, plus the hard blocks (digits, Latin, classical, poetry, questions).

    PYTHONPATH=src python3 scripts/pick_ab_smoke.py      # -> data/text/ab_smoke_r2.jsonl
"""

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/text/corpus_v2_r2.jsonl"
OUT = ROOT / "data/text/ab_smoke_r2.jsonl"
SEED = 20261122
MARKS = re.compile(r"[ً-ْ]")

# (name, test on the tashkeel-stripped text or the row, how many)
NEEDS = [
    ("emphatic", lambda bare, row: len(re.findall(r"[صطضظ]", bare)) >= 3, 8),
    ("qaf", lambda bare, row: bare.count("ق") >= 2, 4),
    ("initial_al", lambda bare, row: bare.startswith("ال"), 5),
    ("final_waw_alif", lambda bare, row: re.search(r"\Sوا(\s|$|[.،,!؟?])", bare) is not None, 5),
    ("illa", lambda bare, row: re.search(r"(^|\s)[وف]?إلا(\s|$)", bare) is not None, 3),
    ("digits", lambda bare, row: row["category"] in ("phone", "order_id", "otp", "iban"), 4),
    ("latin", lambda bare, row: row["has_latin"], 3),
    ("classical", lambda bare, row: row["block"] == "classical", 3),
    ("poetry", lambda bare, row: row["block"] == "poetry", 2),
    ("question", lambda bare, row: row["category"] in ("question", "exclaim"), 3),
]


def main():
    rows = [json.loads(line) for line in SOURCE.open(encoding="utf-8") if line.strip()]
    pick = random.Random(SEED)
    chosen, seen = [], set()
    for name, test, count in NEEDS:
        pool = [r for r in rows if r["id"] not in seen and test(MARKS.sub("", r["text"]), r)]
        for row in pick.sample(pool, min(count, len(pool))):
            seen.add(row["id"])
            chosen.append({**row, "ab_reason": name})
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chosen), encoding="utf-8")
    print(f"{len(chosen)} rows -> {OUT}", {n: sum(r["ab_reason"] == n for r in chosen) for n, _, _ in NEEDS})


if __name__ == "__main__":
    main()
