"""Blind A/B listening pack for two model arms (E26 / X4, docs/training.md §6 and §9).

Takes two eval folders written by ``scripts/run_evals.py`` for the same voice (same clip names,
``results.jsonl`` beside them) and makes one page where each sentence has two players, X and Y.
Which arm is X is random per sentence, so the listener cannot learn the order. The key stays in
``key.json``: do not open it before the sheet is filled.

    python3 scripts/ab_pack.py --a work/evals/student-v2a-7001 --b work/evals/student-v2b-7001 \\
        --output work/listen-x4-7001

Fill ``verdicts.csv``: ``prefer`` is X, Y or same; ``buzz`` names the buzzier one (X, Y or same).
Then ``python3 scripts/ab_pack.py --score work/listen-x4-7001`` unblinds and counts.
Audio is copied unchanged (never edited, spliced or padded).
"""

import argparse
import csv
import html
import json
import random
import shutil
from collections import Counter
from pathlib import Path

SEED = 20261201


def results(folder):
    rows = [json.loads(line) for line in (folder / "results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return {row["id"]: row for row in rows}


def build(a, b, output, seed=SEED):
    ra, rb = results(a), results(b)
    shared = sorted(set(ra) & set(rb))
    if not shared or set(ra) != set(rb):
        raise SystemExit(f"the arms must cover the same sentences: {len(ra)} vs {len(rb)}, {len(shared)} shared")
    pick = random.Random(seed)
    (output / "audio").mkdir(parents=True, exist_ok=True)
    key, parts, sheet = {}, [], []
    for clip in shared:
        suffix = next(p.suffix for p in a.iterdir() if p.stem == clip and p.suffix in (".flac", ".wav"))
        x_is_a = pick.random() < 0.5
        sides = {"X": a if x_is_a else b, "Y": b if x_is_a else a}
        key[clip] = {"X": "A" if x_is_a else "B", "Y": "B" if x_is_a else "A"}
        players = []
        for label, folder in sides.items():
            name = f"{clip}-{label}{suffix}"
            shutil.copy(folder / f"{clip}{suffix}", output / "audio" / name)
            players.append(f"<div><b>{label}</b> <audio controls preload='none' src='audio/{name}'></audio></div>")
        text = ra[clip]["text"]
        parts.append(f"<section><h3>{html.escape(clip)}</h3><p dir='rtl' lang='ar'><bdi>{html.escape(text)}</bdi></p>"
                     + "".join(players) + "</section>")
        sheet.append({"id": clip, "text": text, "prefer (X/Y/same)": "", "buzzier (X/Y/same)": "", "note": ""})
    page = ("<!doctype html><meta charset='utf-8'><title>X4 blind A/B</title>"
            "<style>body{font-family:sans-serif;max-width:52rem;margin:2rem auto}section{border-top:1px solid #ccc;"
            "padding:.5rem 0}p{font-size:1.3rem}</style>"
            f"<h1>Blind A/B: {len(shared)} sentences</h1><p>For each sentence: which one do you prefer, and which "
            "one buzzes more? Write it in verdicts.csv. X and Y change sides at random.</p>" + "".join(parts))
    (output / "index.html").write_text(page, encoding="utf-8")
    (output / "key.json").write_text(json.dumps({"a": str(a), "b": str(b), "seed": seed, "key": key}, indent=1),
                                     encoding="utf-8")
    with open(output / "verdicts.csv", "w", newline="", encoding="utf-8-sig") as stream:   # BOM: Arabic opens right
        writer = csv.DictWriter(stream, list(sheet[0]))
        writer.writeheader()
        writer.writerows(sheet)
    print(json.dumps({"pack": str(output), "sentences": len(shared)}))


def score(pack):
    key = json.loads((pack / "key.json").read_text(encoding="utf-8"))["key"]
    counts = {"prefer": Counter(), "buzzier": Counter()}
    with open(pack / "verdicts.csv", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            for field, column in (("prefer", "prefer (X/Y/same)"), ("buzzier", "buzzier (X/Y/same)")):
                answer = row[column].strip().upper()
                if answer in ("X", "Y"):
                    counts[field][key[row["id"]][answer]] += 1
                elif answer in ("SAME", "S", "="):
                    counts[field]["same"] += 1
    print(json.dumps({field: dict(value) for field, value in counts.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", type=Path)
    parser.add_argument("--b", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--score", type=Path, help="Unblind a filled pack and count the verdicts")
    args = parser.parse_args()
    if args.score:
        score(args.score)
    elif args.a and args.b and args.output:
        build(args.a, args.b, args.output)
    else:
        parser.error("give --a, --b and --output, or --score <pack>")


if __name__ == "__main__":
    main()
