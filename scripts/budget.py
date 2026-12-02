"""Spend ledger for paid runs. Refuses a run that could pass the budget.

    python scripts/budget.py check E3 --cap 5.00       # exit 1 if spent + cap > budget; else records the reservation
    python scripts/budget.py done E3 --gpu L4 --seconds 16200 --note "12.1 h accepted"
    python scripts/budget.py status

The ledger is experiments/ledger.jsonl, one JSON object per line, append only.
A reservation holds its cap until the run is closed with ``done``, so two runs
started together cannot both count on the same money. Rates are Modal's list
prices in USD per hour; a run on the laptop uses ``--gpu local``.
"""

import argparse
import json
from pathlib import Path
import sys
import time

BUDGET = 67.20   # 2026-12-02: aligned to the Modal wallet, which is the real constraint. The ledger counts
                 # lifecycle spend (November 36.85 + December 22.65 = 59.50); Modal's credits meter the billing
                 # period only and showed 7.69 of 30.00 left for December. 59.50 + 7.69 = 67.19, rounded up.
                 # Cross-checked three ways: billing summary 22.43 from credits, billing report 22.55 summed over
                 # 202 app rows, ledger 22.65 for December. Before that 62.0: +4.00 approved 2026-12-01
                 # (Abdullah: "fine with both cases") for v2 from scratch, either A/B winner, about 13.30 with
                 # margin (docs/training.md §10); +6.00 earlier the same day for E30 + E17; before that 52.0: 37
                 # original (35 corpus v2 + training, 2.00 WSP round 1) + 15.00 approved 2026-11-27 for the E23
                 # batched dataset run (gates stay frozen; no quality sacrifice)
RATES = {"local": 0.0, "cpu": 0.15, "T4": 0.59, "L4": 0.80, "A10G": 1.10, "L40S": 1.95, "A100": 2.10, "H100": 3.95}
OVERHEAD = 1.10          # CPU cores and memory billed next to the GPU
LEDGER = Path(__file__).resolve().parents[1] / "experiments" / "ledger.jsonl"


def cost(gpu, seconds):
    return round(RATES[gpu] * OVERHEAD * seconds / 3600, 4)


def read(ledger):
    if not ledger.exists():
        return []
    return [json.loads(line) for line in ledger.read_text(encoding="utf-8").split("\n") if line.strip()]


def committed(rows):
    """``(spent, reserved)``: money of closed runs, and caps of runs still open."""
    spent, open_caps = 0.0, {}
    for row in rows:
        if row["event"] == "reserve":
            open_caps[row["id"]] = row["cap"]
        elif row["event"] == "done":
            open_caps.pop(row["id"], None)
            spent += row["cost"]
    return round(spent, 4), round(sum(open_caps.values()), 4)


def main(argv=None, ledger=LEDGER, budget=BUDGET):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    check.add_argument("id")
    check.add_argument("--cap", type=float, required=True)
    done = commands.add_parser("done")
    done.add_argument("id")
    done.add_argument("--gpu", choices=sorted(RATES), required=True)
    done.add_argument("--seconds", type=float, required=True)
    done.add_argument("--note", default="")
    commands.add_parser("status")
    args = parser.parse_args(argv)
    rows = read(ledger)
    spent, reserved = committed(rows)
    if args.command == "status":
        print(json.dumps({"budget": budget, "spent": spent, "reserved": reserved, "free": round(budget - spent - reserved, 4)}))
        return 0
    if args.command == "check":
        if args.cap <= 0 or spent + reserved + args.cap > budget:
            print(f"REFUSED {args.id}: spent {spent} + reserved {reserved} + cap {args.cap} > budget {budget}", file=sys.stderr)
            return 1
        row = {"event": "reserve", "id": args.id, "cap": args.cap, "time": round(time.time())}
    else:
        row = {"event": "done", "id": args.id, "gpu": args.gpu, "seconds": args.seconds, "cost": cost(args.gpu, args.seconds),
               "note": args.note, "time": round(time.time())}
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(row, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
