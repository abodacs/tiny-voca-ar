"""Build a blind A/B listening pack: the batched teacher against the PyTorch Way 2 takes.

    PYTHONPATH=src python3 scripts/build_nano_listen_pack.py

The 40 round-2 A/B rows were rendered by both engines for both voices, so the pack has 80 pairs.
The 20 long-passage rows have no PyTorch twin and are left out. A and B are shuffled with a fixed
seed; the mapping is in ``key.csv``, not in the page the listener reads. Verdicts go in
``verdicts.csv``: write ``nano``, ``pytorch``, ``tie`` or ``unsure`` per pair.

Inputs (both local, free):
  work/corpus-v2/modal/nano-smoke-r3/nano-smoke-r3/manifest.jsonl  (from the Modal volume)
  work/corpus-v2/modal/scored_manifest.jsonl and work/corpus-v2/modal/vol/  (round 1/2 baseline)
"""

import csv
import html
import json
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODAL = ROOT / "work/corpus-v2/modal"
NANO = MODAL / "nano-smoke-r3" / "nano-smoke-r3"
BASE = MODAL / "vol"
OUT = ROOT / "work/listen-nano-vs-pytorch"
SEED = 20261201


def load(path):
    return [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]


def main():
    nano = load(NANO / "manifest.jsonl")
    torch = {(r["text_id"], r["voice_id"]): r for r in load(MODAL / "scored_manifest.jsonl")}
    pairs = [(r, torch[(r["text_id"], r["voice_id"])]) for r in nano
             if (r["text_id"], r["voice_id"]) in torch]
    pick = random.Random(SEED)
    (OUT / "audio").mkdir(parents=True, exist_ok=True)
    parts, verdicts, key = [], [], []
    for number, (n, p) in enumerate(pairs, 1):
        nano_src, torch_src = MODAL / "nano-smoke-r3" / n["audio"], BASE / p["audio"]
        if not nano_src.exists() or not torch_src.exists():
            continue
        nano_is = "A" if pick.random() < 0.5 else "B"
        names = {"A": f"{number:03d}-a.flac", "B": f"{number:03d}-b.flac"}
        shutil.copy(nano_src if nano_is == "A" else torch_src, OUT / "audio" / names["A"])
        shutil.copy(torch_src if nano_is == "A" else nano_src, OUT / "audio" / names["B"])
        tid = html.escape(n["text_id"])
        text = html.escape(n["text"])
        parts.append(
            f"<div class=c><b>{number:02d}</b> · {html.escape(n['voice_id'])} · {tid}"
            f"<p dir=rtl>{text}</p>"
            f"<div class=ab><div>A<audio controls preload=none src='audio/{names['A']}'></audio></div>"
            f"<div>B<audio controls preload=none src='audio/{names['B']}'></audio></div></div></div>")
        verdicts.append({"pair": number, "id": n["id"], "text_id": n["text_id"],
                         "voice": n["voice_id"], "verdict (nano/pytorch/tie/unsure)": "", "note": ""})
        key.append({"pair": number, "nano_is": nano_is, "nano_engine": n["teacher_engine"],
                    "torch_engine": "VoxCPM2 PyTorch Way 2"})
    (OUT / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Nano batch vs PyTorch: blind ears</title>"
        "<style>body{font:15px system-ui;max-width:60rem;margin:2rem auto;padding:0 1rem}"
        ".c{border-top:1px solid #ddd;padding:.7rem 0}p{font-size:1.2rem;margin:.3rem 0}"
        ".ab{display:grid;grid-template-columns:1fr 1fr;gap:1rem}audio{width:100%}</style>"
        f"<h1>Nano batch vs PyTorch Way 2</h1><p>{len(key)} blind pairs. Which take sounds better? "
        "Fill verdicts.csv. The mapping is in key.csv; do not open it before you decide.</p>"
        + "".join(parts), encoding="utf-8")
    with (OUT / "verdicts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(verdicts[0]))
        writer.writeheader()
        writer.writerows(verdicts)
    with (OUT / "key.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(key[0]))
        writer.writeheader()
        writer.writerows(key)
    print(f"{len(key)} pairs -> {OUT / 'index.html'}")


if __name__ == "__main__":
    main()