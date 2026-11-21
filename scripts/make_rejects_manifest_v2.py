"""Rejects manifest from the scored manifest (pre-registration, step 5): metadata only.

    python3 scripts/make_rejects_manifest_v2.py work/corpus-v2/modal/scored_manifest.jsonl

Writes work/corpus-v2/rejects_manifest.jsonl — one line per rejected clip with metadata,
machine causes, and generation params (no audio copies: metadata-only default). Prints the
top failure bucket (drives round 2) and 20 reject ids per category to eyeball.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "work" / "corpus-v2" / "rejects_manifest.jsonl"


def main(scored_path):
    rejects = []
    for line in Path(scored_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("status") != "review":
            continue
        rejects.append({"id": record["id"], "text_id": record["text_id"], "voice_id": record["voice_id"],
                        "category": record["category"], "block": record["block"], "split": record["split"],
                        "duration_seconds": record["duration_seconds"], "generation_seed": record["generation_seed"],
                        "teacher": record["teacher"], "teacher_commit": "300e426",
                        "review_reasons": record["review_reasons"], "normalized_wer": record["normalized_wer"],
                        "normalized_cer": record["normalized_cer"], "phones_per_second": record["phones_per_second"],
                        "pace_flag": record["pace_flag"], "f0_median_hz": record["f0_median_hz"],
                        "mid_silence_s": record["mid_silence_s"], "clipped_ratio": record["clipped_ratio"],
                        "flatness": record["flatness"], "latin_term_missed": record["latin_term_total"] is not None
                        and record["latin_term_hits"] < record["latin_term_total"],
                        "audio_path": record["audio"]})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rejects), encoding="utf-8")
    causes = Counter(reason for r in rejects for reason in r["review_reasons"])
    by_category = defaultdict(list)
    for r in rejects:
        by_category[r["category"]].append(r["id"])
    print(f"rejects {len(rejects)} → {OUT}")
    print(f"top failure buckets: {dict(causes.most_common())}")
    print(f"eyeball sample (20/category):")
    for category in sorted(by_category):
        print(f"  {category}: {sorted(by_category[category])[:20]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "work/corpus-v2/modal/scored_manifest.jsonl"))
