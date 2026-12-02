"""Read the fixed eval set with a teacher or a checkpoint and score every kind of text.

    # the teacher (run with the teacher's Python):
    PYTHONPATH=src python scripts/run_evals.py --teacher --references work/voices --voice 7001 --output work/evals/silma
    # a trained model:
    PYTHONPATH=src python scripts/run_evals.py --checkpoint runs/NAME/inference.pt --voice 7001 --output work/evals/NAME
    # audio made elsewhere, one <case id>.flac per case at 24 kHz (X3: the VoxCPM2 teacher rendered on Modal):
    PYTHONPATH=src python scripts/run_evals.py --audio work/x3-teacher/7001 --voice 7001 --output work/evals/teacher-voxcpm2-7001

For each case of ``tiny_voca.evalset``: the audio (<output>/<id>.flac, for
listening), Whisper's word error rate against the text, the vowels a phoneme
recogniser does not hear as written (``harakat.vowel_margins``), the words the
front end could not read, and the speed. For phone numbers and order ids also
the share of digits Whisper heard right, because a wrong digit is worse than a
wrong word. <output>/results.jsonl has one line per case, <output>/summary.json
one row per kind.

What the numbers mean. ``wer`` near zero says the words are intelligible, not
that the marks are right: Whisper writes no tashkeel. ``doubtful_vowels`` is the
harakat signal; it has false alarms (3 in 89 clean clips when measured), so
listen to what it flags before believing it. ``unread`` lists Latin-letter
words missing from the lexicon; they are skipped, which is why a sentence with
one scores a word error.
"""

import argparse
import difflib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import soundfile as sf

from tiny_voca.align import PhoneRecognizer
from tiny_voca.evalset import KINDS, cases
from tiny_voca.harakat import DEFAULT_VOWEL_FLOOR, vowel_margins
from tiny_voca.text import phonemize, transcript_errors

RATE = 24000

# How Arabic writers spell the ten digit words when they write what they heard.
_DIGIT_WORDS = {"صفر": "0", "واحد": "1", "واحده": "1", "اثنان": "2", "اثنين": "2", "ثلاثه": "3", "ثلاثة": "3", "ثلاث": "3",
               "اربعه": "4", "أربعة": "4", "اربعة": "4", "خمسه": "5", "خمسة": "5", "خمس": "5", "سته": "6", "ستة": "6",
               "ست": "6", "سبعه": "7", "سبعة": "7", "سبع": "7", "ثمانيه": "8", "ثمانية": "8", "ثمان": "8",
               "تسعه": "9", "تسعة": "9", "تسع": "9"}
_STRIP_MARKS = str.maketrans("", "", "".join(chr(code) for code in range(0x064B, 0x0653)) + "ـٰ")
_HAMZA_FORMS = str.maketrans("أإآ", "ااا")


def _plain(token):
    return token.translate(_STRIP_MARKS).translate(_HAMZA_FORMS)


def _digits_in(text):
    """Digits a text says, in order: numerals as written, digit words as digits."""
    out = ""
    for token in text.split():
        digits = "".join(re.findall(r"[0-9]", token))
        if digits:
            out += digits
            continue
        plain = _plain(token.strip(".,;:!?()«»-—…،؟"))
        out += _DIGIT_WORDS.get(plain, _DIGIT_WORDS.get(plain[1:], "") if plain.startswith("و") and len(plain) > 1 else "")
    return out


def digit_accuracy(text, transcript):
    """The share of digits a recogniser heard right. A wrong digit is worse than
    a wrong word: it is reported separately for phone numbers and order ids.
    A recogniser often writes the numeral itself ("050-1234567") where the
    speech spelled the digits; both spellings are read, in order, on BOTH
    sides: corpus v2 references spell the digits as words, and reading only
    numerals there found no digits and turned the gate off (audit 2026-11-21)."""
    expected = _digits_in(text)
    heard = _digits_in(transcript)
    matches = sum(block.size for block in difflib.SequenceMatcher(None, expected, heard, autojunk=False)\
                  .get_matching_blocks())
    return {"expected": len(expected), "heard": len(heard), "correct": matches,
            "accuracy": round(matches / len(expected), 4) if expected else None,
            "sequence": expected, "transcribed": heard}


def log_trackio(summary, args):
    """Log best-effort, but never silently: the verdict goes into summary.json.

    A tracking failure must not fail the eval, but 'logging skipped' on stdout
    is gone when the shell log is gone. Persisting the status beside the numbers
    is the always-on signal that a run really reached its tracker.
    """
    try:
        import trackio
    except ImportError:
        return {"status": "unavailable", "detail": "trackio is not installed; summary.json is the record"}
    try:
        trackio.init(project="tiny-voca-ar-evals", space_id=args.trackio_space or None,
                     config={"source": summary["source"], "voice": summary["voice"], "kinds": args.kinds,
                             "asr_model": args.asr_model, "min_vowel_margin": args.min_vowel_margin})
        flat = {}
        for kind, row in summary["kinds"].items():
            for key, value in row.items():
                if isinstance(value, (int, float)):
                    flat[f"{kind}_{key}"] = value
        trackio.log(flat)
        trackio.finish()
    except Exception as failure:
        return {"status": "failed", "detail": f"{type(failure).__name__}: {failure}"}
    return {"status": "logged", "target": args.trackio_space or "local"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--teacher", action="store_true")
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--audio", type=Path, help="Score existing clips: <dir>/<case id>.flac at 24 kHz, read as they are")
    parser.add_argument("--references", type=Path, help="With --teacher: directory with voices.json")
    parser.add_argument("--voice", required=True, help="Voice id (7001 or 7003 for corpus v2; M2 for v0.1.0); the release pace gate reads it")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu", help="cpu by default: the laptop GPU froze the system on 2026-11-29; cuda only where safe")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--asr-model", default="large-v3-turbo")
    parser.add_argument("--min-vowel-margin", type=float, default=DEFAULT_VOWEL_FLOOR)
    parser.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--trackio-space", default="abdullah/tiny-voca-ar-tracker",
                        help="Also log this eval as a run to this trackio Space; pass an empty string to log locally only")
    args = parser.parse_args()
    if args.teacher and not args.references:
        parser.error("--teacher needs --references")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from check_harakat import model_voice, teacher_voice
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly
    if args.audio:
        def say(text, seed):            # the clip for this text, as it is (the case id is looked up from the text)
            wave, rate = sf.read(args.audio / f"{by_text[text]}.flac", dtype="float32", always_2d=False)
            if rate != RATE:
                raise ValueError(f"{by_text[text]}: expected {RATE} Hz, got {rate}")
            return wave if wave.ndim == 1 else wave.mean(axis=1)
        by_text = {case["text"]: case["id"] for case in cases()}
        missing = [case["id"] for case in cases() if case["kind"] in args.kinds
                   and not (args.audio / f"{case['id']}.flac").exists()]
        if missing:
            parser.error(f"--audio {args.audio}: no clip for {missing}")
    elif args.teacher:
        say = teacher_voice(args.references, args.voice, args.device, args.steps)
    else:
        say = model_voice(args.checkpoint, args.voice, args.device)
    asr = WhisperModel(args.asr_model, device=args.device, compute_type="int8_float16" if args.device == "cuda" else "int8")
    recognizer = PhoneRecognizer(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    # A run that was killed leaves its rows behind: they are kept, the rest is made now.
    existing = {}
    if (args.output / "results.jsonl").exists():
        for line in (args.output / "results.jsonl").read_text(encoding="utf-8").split("\n"):
            if line.strip():
                try:
                    existing[json.loads(line)["id"]] = True
                except (json.JSONDecodeError, KeyError):
                    pass                                    # a line cut off when the run was killed
    todo = [case for case in cases() if case["kind"] in args.kinds and case["id"] not in existing]
    rows = []
    with (args.output / "results.jsonl").open("a", encoding="utf-8") as stream:
        for index, case in enumerate(todo):
            started = time.time()
            wave = say(case["text"], args.seed + index)
            seconds = time.time() - started
            peak = float(np.max(np.abs(wave))) or 1.0
            sf.write(args.output / (case["id"] + ".flac"), wave * (0.95 / peak), RATE, subtype="PCM_16")
            segments, _ = asr.transcribe(resample_poly(wave, 2, 3).astype(np.float32), language="ar", beam_size=5,
                                         condition_on_previous_text=False)
            transcript = " ".join(segment.text.strip() for segment in segments)
            error = transcript_errors(case["text"], transcript)[0]
            try:
                margins = vowel_margins(recognizer.log_probs(wave, RATE), case["text"], recognizer.vocabulary.__getitem__, recognizer.blank)
                doubtful, vowels = [list(m) for m in margins if m[2] < args.min_vowel_margin], len(margins)
            except ValueError as failure:
                doubtful, vowels = [[-1, str(failure), 0.0]], 0
            row = {"id": case["id"], "kind": case["kind"], "text": case["text"], "transcript": transcript, "wer": round(error, 4),
                   "vowels": vowels, "doubtful_vowels": doubtful, "unread": list(phonemize(case["text"]).unknown),
                   "audio_seconds": round(len(wave) / RATE, 2), "synthesis_seconds": round(seconds, 2)}
            if case["kind"] in ("phone", "order_id"):
                row["digits"] = digit_accuracy(case["text"], transcript)
            rows.append(row)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"{row['id']}: wer {row['wer']} doubtful {len(doubtful)}/{vowels} unread {row['unread']} "
                  f"{row['audio_seconds']}s in {row['synthesis_seconds']}s", flush=True)
    # The summary covers every row on disk, including the ones an earlier run left.
    with (args.output / "results.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    summary = {"source": "teacher" if args.teacher else f"audio:{args.audio}" if args.audio else str(args.checkpoint),
               "voice": args.voice, "kinds": {}}
    for kind in args.kinds:
        group = [row for row in rows if row["kind"] == kind]
        if group:
            audio = sum(row["audio_seconds"] for row in group)
            summary["kinds"][kind] = {
                "cases": len(group), "mean_wer": round(float(np.mean([row["wer"] for row in group])), 4),
                "doubtful_vowels": sum(len(row["doubtful_vowels"]) for row in group), "vowels": sum(row["vowels"] for row in group),
                "unread_words": sum(len(row["unread"]) for row in group),
                "digit_accuracy": (round(float(np.mean([row["digits"]["accuracy"] for row in group])), 4)
                                  if "digits" in group[0] and group[0]["digits"]["accuracy"] is not None else None),
                "times_real_time": round(audio / max(sum(row["synthesis_seconds"] for row in group), 1e-6), 1)}
    summary["trackio_logging"] = log_trackio(summary, args)
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
    if summary["trackio_logging"]["status"] == "logged":
        print(f"logged to trackio: {args.trackio_space or 'local'}", flush=True)
    else:
        print(f"WARNING: trackio logging {summary['trackio_logging']['status']}: "
              f"{summary['trackio_logging']['detail']}", flush=True)


if __name__ == "__main__":
    main()
