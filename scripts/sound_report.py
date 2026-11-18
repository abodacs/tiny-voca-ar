"""E15: pace, pitch movement, level and silence for eval runs and for the human speaker, side by side.

    PYTHONPATH=src python3 scripts/sound_report.py \
        --eval student=work/evals/student-v1 --eval teacher=work/evals/silma-asc48 --asc 40 \
        --output work/release/sound_report.json

``--eval name=folder`` reads a run_evals.py folder (results.jsonl and the <id>.flac clips). ``--asc N`` streams N real
sentences of the Arabic Speech Corpus: the human the M2 voice was cloned from. The measures are in
``tiny_voca.sound``. The eval clips were peak-normalized when written, so their level is relative.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tiny_voca.sound import sound_measures, summarize  # noqa: E402


def eval_rows(folder):
    rows = []
    for line in (folder / "results.jsonl").read_text(encoding="utf-8").split("\n"):
        if line.strip():
            case = json.loads(line)
            wave, rate = sf.read(folder / f"{case['id']}.flac", dtype="float32")
            rows.append({"id": case["id"], "kind": case["kind"], **sound_measures(wave, rate, case["text"])})
    return rows


def asc_rows(count):
    from datasets import load_dataset
    from human_ceiling import from_buckwalter
    from tiny_voca.text import needs_tashkeel, phonemize
    rows = []
    for clip in load_dataset("tunis-ai/arabic_speech_corpus", split="train", streaming=True):
        text = from_buckwalter(clip["text"]).strip()
        if not 4 <= len(text.split()) <= 25 or not all(
                "ا" <= c <= "ي" or c in "،.؟!:؛- " or "ً" <= c <= "ْ" or c == "ٰ" for c in text):
            continue
        try:
            if needs_tashkeel(text) or phonemize(text).unknown:
                continue
        except Exception:
            continue
        wave = np.asarray(clip["audio"]["array"], dtype=np.float32)
        rows.append({"id": f"asc-{len(rows):03d}", **sound_measures(wave, clip["audio"]["sampling_rate"], text)})
        if len(rows) >= count:
            return rows
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval", action="append", default=[], help="name=folder of a run_evals.py run")
    parser.add_argument("--asc", type=int, default=0, help="Also measure this many human ASC sentences")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {}
    for item in args.eval:
        name, folder = item.split("=", 1)
        rows = eval_rows(Path(folder))
        report[name] = {"summary": summarize(rows), "rows": rows}
        print(name, json.dumps(report[name]["summary"]), flush=True)
    if args.asc:
        rows = asc_rows(args.asc)
        report["human_asc"] = {"summary": summarize(rows), "rows": rows}
        print("human_asc", json.dumps(report["human_asc"]["summary"]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
