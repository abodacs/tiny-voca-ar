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

Near-live during a run: ``--incremental`` feeds only the metrics.jsonl lines added since the last
feed (count kept in ``<metrics>.trackio.json``) into the same trackio run, so a watcher can fetch
and feed every few minutes without duplicate points (``scripts/trackio_watch.sh``):

    .venvs/trackio/bin/python scripts/trackio_feed.py --project tiny-voca-ar-v2 --name v2-a \
        --metrics work/release/runs/v2-a-live/metrics.jsonl --incremental

Single numbers (an eval aggregate, the buzz meter) go in with ``--values '{"hnr_high_db": 4.1}' --step 14000``.
Points are logged at the training step recorded in each line.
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
    parser.add_argument("--incremental", action="store_true",
                        help="Feed only the metrics lines added since the last feed, into the same run (needs --name)")
    parser.add_argument("--values", default="", help="JSON dict of numbers to log once (with --step)")
    parser.add_argument("--step", type=int, help="Training step for --values")
    args = parser.parse_args()
    if args.incremental and not (args.metrics and args.name):
        parser.error("--incremental needs --metrics and --name")
    lines, state_path, fed = [], None, 0
    if args.metrics:
        lines = [line for line in args.metrics.read_text(encoding="utf-8").split("\n") if line.strip()]
        if args.incremental:
            state_path = args.metrics.with_name(args.metrics.name + ".trackio.json")
            if state_path.exists():
                state = json.loads(state_path.read_text(encoding="utf-8"))
                fed = state["fed_lines"] if state.get("run") == args.name and state.get("project") == args.project else 0
            if fed > len(lines):        # the file was replaced (a fresh fetch of a restarted run): start over
                fed = 0
            if fed == len(lines) and not args.values:
                print(f"nothing new in {args.metrics} ({fed} lines fed)")
                return
    import trackio
    config = json.loads(args.config or "{}")
    trackio.init(project=args.project, config=config, name=args.name or None,
                 resume="allow" if args.incremental or args.values else "never")
    for line in lines[fed:]:
        record = json.loads(line)
        numbers = {key: value for key, value in record.items()
                   if isinstance(value, (int, float)) and not isinstance(value, bool) and key != "step"}
        step = record.get("step")
        trackio.log(numbers, step=int(step) if isinstance(step, (int, float)) else None)
    if state_path:
        state_path.write_text(json.dumps({"project": args.project, "run": args.name, "fed_lines": len(lines)}),
                              encoding="utf-8")
    if args.values:
        trackio.log({key: value for key, value in json.loads(args.values).items() if isinstance(value, (int, float))},
                    step=args.step)
    if args.summary:
        summary = json.loads(args.summary.read_text(encoding="utf-8"))
        flat = {}
        for kind, row in summary["kinds"].items():
            for key, value in row.items():
                if isinstance(value, (int, float)):
                    flat[f"{kind}_{key}"] = value
        trackio.log(flat)
    trackio.finish()
    print(f"fed {args.metrics or args.summary or 'values'} into trackio project {args.project} "
          f"({len(lines) - fed} new metric lines)")
    if args.no_sync:
        print("local only; view with: .venvs/trackio/bin/trackio show --project " + args.project)
    else:
        trackio.sync(project=args.project, space_id=SPACE, sdk="static")
        print(f"synced to https://huggingface.co/spaces/{SPACE}")


if __name__ == "__main__":
    main()
