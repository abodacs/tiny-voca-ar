"""Read the fixed eval set with a teacher or a checkpoint and score every kind of text.

    # the teacher (run with the teacher's Python):
    PYTHONPATH=src python scripts/run_evals.py --teacher --references work/voices --voice F2 --output work/evals/silma
    # a trained model:
    PYTHONPATH=src python scripts/run_evals.py --checkpoint runs/NAME/inference.pt --voice F2 --output work/evals/NAME

For each case of ``tiny_voca.evalset``: the audio (<output>/<id>.flac, for
listening), Whisper's word error rate against the text, the vowels a phoneme
recogniser does not hear as written (``harakat.vowel_margins``), the words the
front end could not read, and the speed. <output>/results.jsonl has one line
per case, <output>/summary.json one row per kind.

What the numbers mean. ``wer`` near zero says the words are intelligible, not
that the marks are right: Whisper writes no tashkeel. ``doubtful_vowels`` is the
harakat signal; it has false alarms (3 in 89 clean clips when measured), so
listen to what it flags before believing it. ``unread`` lists Latin-letter
words missing from the lexicon; they are skipped, which is why a sentence with
one scores a word error.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf

from tiny_voca.align import PhoneRecognizer
from tiny_voca.evalset import KINDS, cases
from tiny_voca.harakat import vowel_margins
from tiny_voca.text import phonemize, scoring_text

RATE = 24000


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--teacher", action="store_true")
    source.add_argument("--checkpoint", type=Path)
    parser.add_argument("--references", type=Path, help="With --teacher: directory with voices.json")
    parser.add_argument("--voice", default="F2")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--asr-model", default="large-v3-turbo")
    parser.add_argument("--min-vowel-margin", type=float, default=-1.0)
    parser.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    if args.teacher and not args.references:
        parser.error("--teacher needs --references")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from check_harakat import model_voice, teacher_voice
    from faster_whisper import WhisperModel
    from jiwer import wer
    from scipy.signal import resample_poly
    say = teacher_voice(args.references, args.voice, args.device, args.steps) if args.teacher else model_voice(args.checkpoint, args.voice, args.device)
    asr = WhisperModel(args.asr_model, device=args.device, compute_type="int8_float16" if args.device == "cuda" else "int8")
    recognizer = PhoneRecognizer(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    with (args.output / "results.jsonl").open("w", encoding="utf-8") as stream:
        for index, case in enumerate(c for c in cases() if c["kind"] in args.kinds):
            started = time.time()
            wave = say(case["text"], args.seed + index)
            seconds = time.time() - started
            peak = float(np.max(np.abs(wave))) or 1.0
            sf.write(args.output / (case["id"] + ".flac"), wave * (0.95 / peak), RATE, subtype="PCM_16")
            segments, _ = asr.transcribe(resample_poly(wave, 2, 3).astype(np.float32), language="ar", beam_size=5,
                                         condition_on_previous_text=False)
            transcript = " ".join(segment.text.strip() for segment in segments)
            error = float(wer(scoring_text(case["text"]), scoring_text(transcript) or "<empty>"))
            try:
                margins = vowel_margins(recognizer.log_probs(wave, RATE), case["text"], recognizer.vocabulary.__getitem__, recognizer.blank)
                doubtful, vowels = [list(m) for m in margins if m[2] < args.min_vowel_margin], len(margins)
            except ValueError as failure:
                doubtful, vowels = [[-1, str(failure), 0.0]], 0
            row = {"id": case["id"], "kind": case["kind"], "text": case["text"], "transcript": transcript, "wer": round(error, 4),
                   "vowels": vowels, "doubtful_vowels": doubtful, "unread": list(phonemize(case["text"]).unknown),
                   "audio_seconds": round(len(wave) / RATE, 2), "synthesis_seconds": round(seconds, 2)}
            rows.append(row)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{row['id']}: wer {row['wer']} doubtful {len(doubtful)}/{vowels} unread {row['unread']} "
                  f"{row['audio_seconds']}s in {row['synthesis_seconds']}s", flush=True)
    summary = {"source": "teacher" if args.teacher else str(args.checkpoint), "voice": args.voice, "kinds": {}}
    for kind in args.kinds:
        group = [row for row in rows if row["kind"] == kind]
        if group:
            audio = sum(row["audio_seconds"] for row in group)
            summary["kinds"][kind] = {
                "cases": len(group), "mean_wer": round(float(np.mean([row["wer"] for row in group])), 4),
                "doubtful_vowels": sum(len(row["doubtful_vowels"]) for row in group), "vowels": sum(row["vowels"] for row in group),
                "unread_words": sum(len(row["unread"]) for row in group),
                "times_real_time": round(audio / max(sum(row["synthesis_seconds"] for row in group), 1e-6), 1)}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
