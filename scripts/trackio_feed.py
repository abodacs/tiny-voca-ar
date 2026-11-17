"""Feed recorded metrics into trackio and publish them to the tracker Space.

    .venvs/trackio/bin/python scripts/trackio_feed.py --project tiny-voca-ar \
        --metrics runs/pilot/metrics.jsonl --config '{"steps": 60000}'
    .venvs/trackio/bin/python scripts/trackio_feed.py --project tiny-voca-ar-evals \
        --summary work/evals/silma/summary.json --name silma-f2

Why this exists: the free Hugging Face plan has no PRO, so a live Gradio
trackio Space cannot be created (402). Runs record their numbers in
metrics.jsonl / summary.json wherever they happen (the laptop, or a Modal
Volume), and this script replays them into trackio locally, then syncs the
project to the static Space abdullah/tiny-voca-ar-tracker, which is free.
Trackio lives in its own virtualenv (.venvs/trackio) because it needs
huggingface-hub 1.x, which the base environment cannot take.

Replay is not live tracking. It shows the whole run once it has ended; a
PRO subscription would make trackio stream to a live Space instead.
"""

import argparse
import json
from pathlib import Path

SPACE = "abdullah/tiny-voca-ar-tracker"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", required=True)
    parser.add_argument("--metrics", type=Path, help="A metrics.jsonl written by tiny_voca.train: one run")
    parser.add_argument("--summary", type=Path, help="A summary.json written by scripts/run_evals.py: one run per kind table")
    parser.add_argument("--name", default="", help="Run name for the trackio dashboard")
    parser.add_argument("--config", default="{}", help="JSON dict recorded with the run")
    parser.add_argument("--no-sync", action="store_true", help="Keep the run local (view with: trackio show)")
    args = parser.parse_args()
    import trackio
    config = json.loads(args.config or "{}")
    trackio.init(project=args.project, config=config, name=args.name or None)
    if args.metrics:
        for line in args.metrics.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                record = json.loads(line)
                trackio.log({key: value for key, value in record.items() if isinstance(value, (int, float))})
    if args.summary:
        summary = json.loads(args.summary.read_text(encoding="utf-8"))
        flat = {}
        for kind, row in summary["kinds"].items():
            for key, value in row.items():
                if isinstance(value, (int, float)):
                    flat[f"{kind}_{key}"] = value
        trackio.log(flat)
    trackio.finish()
    print(f"fed {args.metrics or args.summary} into trackio project {args.project}")
    if args.no_sync:
        print("local only; view with: .venvs/trackio/bin/trackio show --project " + args.project)
    else:
        trackio.sync(project=args.project, space_id=SPACE, sdk="static")
        print(f"synced to https://huggingface.co/spaces/{SPACE}")


if __name__ == "__main__":
    main()
