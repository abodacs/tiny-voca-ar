"""Paired batch smoke set (E23, 2026-11-27): the 40 round-2 A/B rows plus one long
passage per round-3 category, so a nano-vllm take is compared with the PyTorch take on
the SAME rows and the long-input pacing risk is measured before any bulk spend.

    PYTHONPATH=src:scripts python3 scripts/pick_nano_smoke_r3.py
      -> data/text/nano_smoke_r3.jsonl (60 rows; each rendered by both voices = 120 clips)

The long row is chosen deterministically: the passage with the fewest ق/ض/ظ letters
(the held-sound rule is unset, so the smoke uses the least-exposed passage in each
category and records its count). No eval leak: every passage already passed
check_written_r3.py. No paid step here — this is local text only.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from tiny_voca.text import phonemize, strip_tashkeel                            # noqa: E402

SHORT = ROOT / "data/text/ab_smoke_r2.jsonl"
LONG_DIR = ROOT / "data/text/written_r3_long"
OUT = ROOT / "data/text/nano_smoke_r3.jsonl"
HELD_SOUNDS = "قضظ"


def long_rows():
    rows = []
    for path in sorted(LONG_DIR.glob("*.txt")):
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
                 if line.strip() and not line.startswith("#")]
        if not lines:
            continue
        text = min(lines, key=lambda line: (sum(line.count(c) for c in HELD_SOUNDS), len(line)))
        phones = phonemize(text)
        rows.append(dict(
            id=f"long3-smoke-{path.stem}", text=text, teacher_text=text,
            input_form="tashkeel", split="train", category=path.stem, subject="", grade="",
            has_latin=False, block="prose", origin="written for this project (E23 long passage)",
            source_id=f"data/text/written_r3_long/{path.name}", source_license="Apache-2.0",
            source_url="", text_bare=strip_tashkeel(text), spoken_text=text,
            phonemes=" ".join(phones.symbols), n_phones=len(phones.ids),
            tags=["long_passage"], held_sound_count=sum(text.count(c) for c in HELD_SOUNDS)))
    return rows


def main():
    short = [json.loads(line) for line in SHORT.open(encoding="utf-8") if line.strip()]
    rows = short + long_rows()
    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "short": len(short), "long": len(rows) - len(short),
                      "out": str(OUT)}, indent=1))


if __name__ == "__main__":
    main()
