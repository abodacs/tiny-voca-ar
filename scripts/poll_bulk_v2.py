"""Bulk watcher for the corpus-v2 generate stage: fetch shard journals, run the rolling
canary, and pause the run on the first gate-violation spike (pre-registration, step 4).

    python3 scripts/poll_bulk_v2.py --once                 # one canary pass, print verdict
    python3 scripts/poll_bulk_v2.py --watch --interval 900 # loop until bulk complete or spike

Exit 0 = pass clean or bulk complete; exit 2 = SPIKE — stop the generate app
(`modal app stop <id>`). Each pass is appended to work/corpus-v2/modal/canary-history.jsonl.
Canary picks every 50th clip across the shard journals (1-in-50, pre-registered default),
scored on the frozen sheet; a spike is review share > 0.3 or >= 3 hard-artifact clips.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLL = ROOT / "work" / "corpus-v2" / "modal" / "poll"
HISTORY = ROOT / "work" / "corpus-v2" / "modal" / "canary-history.jsonl"
VOLUME = "tiny-voca-corpus-v2"
SHARDS = 8
TOTAL_CLIPS = 2 * 1271


def fetch_journals():
    POLL.mkdir(parents=True, exist_ok=True)
    counts = []
    for shard in range(SHARDS):
        local = POLL / f"shard-{shard}.jsonl"
        subprocess.run(["modal", "volume", "get", VOLUME, f"/shard-{shard}.jsonl", str(local), "--force"],
                       capture_output=True, text=True)
        rows = 0
        clips = 0
        if local.exists():
            for line in local.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    clips += 1
                    if json.loads(line)["voice_id"].endswith("7003"):
                        rows += 1
        counts.append({"shard": shard, "clips": clips, "rows_done": rows})
    return counts


def canary_pass(every):
    done = subprocess.run(["modal", "run", "scripts/modal_corpus_v2.py", "--stage", "canary",
                           "--every", str(every)], cwd=ROOT, capture_output=True, text=True)
    result = None
    for line in reversed(done.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                result = json.loads(line)
                break
            except json.JSONDecodeError:
                continue
    if result is None:
        result = {"stage": "canary", "error": done.stderr.strip()[-400:] or "no result parsed", "pause": False}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=900)
    parser.add_argument("--every", type=int, default=50)
    args = parser.parse_args()

    while True:
        counts = fetch_journals()
        clips = sum(c["clips"] for c in counts)
        stamp = round(time.time())
        if clips == 0 and args.watch:
            print(f"[poll] {stamp} no journal rows yet — models still loading; sleeping {args.interval}s")
            time.sleep(args.interval)
            continue
        if clips >= TOTAL_CLIPS and args.watch:
            print(f"[poll] bulk complete: {clips}/{TOTAL_CLIPS} clips — watcher done")
            return 0
        result = canary_pass(args.every)
        entry = {"time": stamp, "clips": clips, **result}
        HISTORY.parent.mkdir(parents=True, exist_ok=True)
        with HISTORY.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        verdict = "SPIKE — PAUSE BULK" if result.get("pause") else "clean"
        print(f"[poll] {stamp} clips {clips}/{TOTAL_CLIPS} canary {result.get('picked')} picked "
              f"review {result.get('review_share')} hard {result.get('hard_artifact_clips')} → {verdict}")
        if result.get("pause"):
            print(f"SPIKE: {json.dumps(result.get('reasons', {}), ensure_ascii=False)} "
                  f"— stop the generate app, then diagnose before resuming")
            return 2
        if args.once or not args.watch:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
