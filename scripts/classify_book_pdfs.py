"""Classify book PDFs by extraction quality: scan vs native-clean vs native-broken.

Runs pdftotext on sample pages and scores the result. Verdicts:
  scan          — no usable text layer (needs OCR)
  clean         — real text, low artifact rate (usable for the corpus)
  presentation  — Arabic presentation-form code points (needs NFKC; usable if repair passes)
  broken        — stray ASCII inside Arabic words / replacement chars (skip file)

Usage:
  python3 scripts/classify_book_pdfs.py --root <dir> --out work/corpus-v2/scan_band.json [--limit N]
"""

import argparse
import json
import subprocess
import sys
import unicodedata
from pathlib import Path

ARABIC = set(range(0x0600, 0x0700))
PRESENTATION = set(range(0xFB50, 0xFE00)) | set(range(0xFE70, 0xFF00))
MARKS = set(range(0x064B, 0x0653))
REPLACEMENT = {0xFFFD}
# ASCII letters/digits/punct that appear inside Arabic words only when the font
# CMap is broken (lam variants mapped to H, z, ), !, ~, ¦, >, ...).
STRAY = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
SAMPLE_PAGES = (2, 5, 10, 15)


def extract(path, first, last):
    try:
        out = subprocess.run(
            ["pdftotext", "-f", str(first), "-l", str(last), "-q", str(path), "-"],
            capture_output=True, timeout=60,
        ).stdout.decode("utf-8", "replace")
    except (subprocess.TimeoutExpired, OSError):
        return ""
    return out


def score(text):
    chars = [ord(c) for c in text]
    total = len(chars)
    if total == 0:
        return dict(total=0)
    arabic = sum(1 for c in chars if c in ARABIC)
    presentation = sum(1 for c in chars if c in PRESENTATION)
    marks = sum(1 for c in chars if c in MARKS)
    bad = sum(1 for c in chars if c in REPLACEMENT)
    stray = sum(1 for c in chars if c in STRAY)
    return dict(
        total=total, arabic=arabic, presentation=presentation, marks=marks,
        bad=bad, stray=stray,
        arabic_ratio=arabic / total,
        stray_in_arabic=stray / max(arabic, 1),
        bad_ratio=bad / total,
        marks_per_letter=marks / max(arabic, 1),
        latin=unicodedata.normalize("NFKC", text).count("\n"),
    )


def verdict(scores):
    if scores["total"] == 0 or scores["arabic"] + scores["presentation"] < 40:
        return "scan"
    if scores["bad_ratio"] > 0.005 or scores["stray_in_arabic"] > 0.01:
        return "broken"
    if scores["presentation"] / max(scores["arabic"] + scores["presentation"], 1) > 0.15:
        return "presentation"
    return "clean"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="only the first N PDFs")
    args = parser.parse_args()

    pdfs = sorted(args.root.rglob("*.pdf"))
    if args.limit:
        pdfs = pdfs[: args.limit]
    rows = []
    for path in pdfs:
        text = "".join(extract(path, first, first + 2) for first in SAMPLE_PAGES)
        s = score(text)
        v = verdict(s)
        rows.append(dict(path=str(path), verdict=v, **s))
        print(f"{v:12s} stray={s.get('stray_in_arabic', 0):.3f} bad={s.get('bad_ratio', 0):.4f} "
              f"marks={s.get('marks_per_letter', 0):.3f} {path.name}", file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tally = {}
    for row in rows:
        tally[row["verdict"]] = tally.get(row["verdict"], 0) + 1
    print(json.dumps(tally, indent=2))


if __name__ == "__main__":
    main()
