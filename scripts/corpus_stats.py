"""Sum the shards of a corpus run into one stats file for the cards.

    for k in $(seq 0 7); do modal volume get tiny-voca-corpus shard-$k/manifest.jsonl work/release/shards/$k/; \
        modal volume get tiny-voca-corpus shard-$k/review.jsonl work/release/shards/$k/; done
    python3 scripts/corpus_stats.py work/release/shards > work/release/corpus_stats.json
"""

import collections
import json
from pathlib import Path
import sys

STRUCTURED = {"phone", "order_id", "otp", "iban", "date", "clock", "numbers", "banking"}


def main(root):
    accepted, rejected = [], []
    for folder in sorted(Path(root).iterdir()):
        for name, bucket in (("manifest.jsonl", accepted), ("review.jsonl", rejected)):
            path = folder / name
            if path.exists():
                bucket += [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    hours = sum(r["duration_seconds"] for r in accepted) / 3600
    by_category = collections.Counter(r["category"] for r in accepted)
    reasons = collections.Counter(reason for r in rejected for reason in r["review_reasons"])
    seconds = sum(r["generation_seconds"] for r in accepted + rejected)
    print(json.dumps({
        "accepted": len(accepted), "rejected": len(rejected), "accepted_hours": round(hours, 2),
        "rejection_rate": round(len(rejected) / max(1, len(accepted) + len(rejected)), 4),
        "classical_share": f"{by_category['classical'] / max(1, len(accepted)):.0%}",
        "structured_share": f"{sum(by_category[c] for c in STRUCTURED) / max(1, len(accepted)):.0%}",
        "validation": sum(r["split"] == "validation" for r in accepted),
        "categories": dict(by_category.most_common()), "rejection_reasons": dict(reasons.most_common()),
        "generation_seconds_final_attempts": round(seconds),
        "mean_wer_accepted": round(sum(r["normalized_wer"] for r in accepted) / max(1, len(accepted)), 4),
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
