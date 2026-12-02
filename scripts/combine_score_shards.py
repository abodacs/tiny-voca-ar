"""Combine the eight score-shard journals into one scored manifest for staging.

    python3 scripts/combine_score_shards.py --dir work/corpus-v2/modal/score-<tag> \
        --out work/corpus-v2/modal/r3-scored.jsonl

The score-scale stage scores disjoint slices of the render. Each slice writes its own file.
Staging needs one manifest. A duplicate key would count the same clip twice in the card, so the
combine step fails loud instead of silently dropping one.
"""

import argparse
import collections
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, keys, files = [], collections.Counter(), sorted(args.dir.glob("score-shard-*.jsonl"))
    if len(files) != 8:
        raise SystemExit(f"expected 8 score shards, found {len(files)} in {args.dir}")
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["text_id"], row["voice_id"], row.get("condition", ""))
            keys[key] += 1
            rows.append(row)
    dupes = [key for key, count in keys.items() if count > 1]
    if dupes:
        raise SystemExit(f"{len(dupes)} duplicate clip keys; refusing to combine ({dupes[:3]})")
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    accepted = sum(r["status"] == "accepted" for r in rows)
    print(json.dumps({"files": len(files), "clips": len(rows), "accepted": accepted,
                      "out": str(args.out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
