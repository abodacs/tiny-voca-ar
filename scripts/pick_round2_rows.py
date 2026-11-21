"""Pick the corpus v2 round-2 render set from data/text/corpus_v2_r2.jsonl (no budget
for all 1,268 rows in both voices: Abdullah kept the 37 USD cap, 2026-11-21).

Stratified by category so no category vanishes (the thin ones are kept whole), seeded.
The 40 A/B smoke rows are always in: their continuation-cloning clips already exist
(work/corpus-v2/ab) and are reused, so they are listed but marked ``rendered``.

    PYTHONPATH=src python3 scripts/pick_round2_rows.py --rows 900
      -> data/text/corpus_v2_r2_render.jsonl (rows still to render)
"""

import argparse
import collections
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/text/corpus_v2_r2.jsonl"
AB = ROOT / "data/text/ab_smoke_r2.jsonl"
OUT = ROOT / "data/text/corpus_v2_r2_render.jsonl"
SEED = 20261123
KEEP_WHOLE = 20          # categories this small are rendered in full


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=900, help="total rows including the A/B rows")
    args = parser.parse_args()
    rows = [json.loads(line) for line in SOURCE.open(encoding="utf-8") if line.strip()]
    ab = {json.loads(line)["id"] for line in AB.open(encoding="utf-8") if line.strip()}
    by_category = collections.defaultdict(list)
    for row in rows:
        if row["id"] not in ab:
            by_category[row["category"]].append(row)
    budget = args.rows - len(ab)
    small = {c: m for c, m in by_category.items() if len(m) <= KEEP_WHOLE}
    large = {c: m for c, m in by_category.items() if len(m) > KEEP_WHOLE}
    chosen = [r for m in small.values() for r in m]
    left = budget - len(chosen)
    total_large = sum(len(m) for m in large.values())
    pick = random.Random(SEED)
    for category, members in sorted(large.items()):
        share = round(left * len(members) / total_large)
        chosen += pick.sample(members, min(share, len(members)))
    validation = [r for r in rows if r["split"] == "validation" and r["id"] not in ab and r not in chosen]
    chosen += validation                     # validation rows always rendered: the eval needs them
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chosen), encoding="utf-8")
    counts = collections.Counter(r["category"] for r in chosen)
    print(f"{len(chosen)} rows to render (+{len(ab)} A/B rows reused) -> {OUT}")
    print(dict(counts.most_common()))


if __name__ == "__main__":
    main()
