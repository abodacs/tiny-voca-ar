"""Harakat gate: say every minimal-pair word and check the audio follows the marks.

    # Gate H2, the teacher (run with the teacher's Python):
    PYTHONPATH=src python scripts/check_harakat.py --teacher --references work/voices --voice 7001 --output work/h2
    # Gate H3, the trained model:
    PYTHONPATH=src python scripts/check_harakat.py --checkpoint runs/NAME/inference.pt --voice 7001 --output work/h3
    # Clips already rendered elsewhere (the round-3 teacher on Modal: modal_corpus_v2.py --stage h2-teacher),
    # <dir>/<case id>.flac at 24 kHz, scored as they are and copied unchanged:
    PYTHONPATH=src python scripts/check_harakat.py --audio work/h2-teacher/7003 --voice 7003 --output work/h2-voxcpm2-7003

Each word of ``tiny_voca.harakat.GROUPS`` is spoken inside a carrier sentence.
The phoneme recogniser used for alignment then scores the audio against the
word's own phonemes and against every word with the same letters and other
marks. Writes <output>/<id>.flac, <output>/results.jsonl and <output>/summary.json.

The share that counts is ``passed / (passed + failed)``. Words that differ
only by a shadda are ``undecidable`` for this recogniser and need a listener.
"""

import argparse
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
import soundfile as sf

from tiny_voca.align import PhoneRecognizer
from tiny_voca.harakat import SOUND_GROUPS, cases, judge
from tiny_voca.text import normalize_text

RATE = 24000


def teacher_voice(references, voice, device, steps):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from generate_audio import load_teacher
    from scipy.signal import resample_poly
    teacher = load_teacher(device)
    reference = json.loads((references / "voices.json").read_text(encoding="utf-8"))[voice]

    def say(text, seed):
        wave, rate, _ = teacher.infer(ref_file=str(references / reference["file"]), ref_text=reference["text"],
                                      gen_text=normalize_text(text), seed=seed, nfe_step=steps, show_info=lambda *a, **k: None,
                                      normalize_numbers=False, force_tashkeel=False)
        wave = np.asarray(wave, dtype=np.float32).reshape(-1)
        if rate != RATE:
            factor = math.gcd(rate, RATE)
            wave = resample_poly(wave, RATE // factor, rate // factor).astype(np.float32)
        return wave
    return say


def model_voice(checkpoint, voice, device):
    from tiny_voca.infer import load_model, speak_text
    model = load_model(checkpoint, device)

    def say(text, seed):
        return speak_text(model, text, voice, seed=seed)[0].detach().cpu().numpy().reshape(-1).astype(np.float32)
    return say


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
    parser.add_argument("--set", choices=("harakat", "sounds"), default="harakat",
                        help="harakat: the same letters with other marks. sounds: one consonant or one length apart (سَيْف, صَيْف)")
    parser.add_argument("--limit", type=int, help="Only the first N cases")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--download", action="store_true", help="Let the recogniser be downloaded if it is not cached")
    args = parser.parse_args()
    if args.teacher and not args.references:
        parser.error("--teacher needs --references")
    chosen = cases() if args.set == "harakat" else cases(groups=SOUND_GROUPS, prefix="s")
    if args.audio:
        missing = [case["id"] for case in chosen[:args.limit] if not (args.audio / f"{case['id']}.flac").is_file()]
        if missing:
            parser.error(f"{args.audio} lacks {len(missing)} clips, first {missing[:5]}")
        by_text = {case["text"]: case["id"] for case in chosen}

        def say(text, seed):
            wave, rate = sf.read(args.audio / f"{by_text[text]}.flac", dtype="float32", always_2d=False)
            if rate != RATE:
                raise ValueError(f"{by_text[text]}: {rate} Hz, expected {RATE}")
            return wave if wave.ndim == 1 else wave.mean(axis=1)
    elif args.teacher:
        say = teacher_voice(args.references, args.voice, args.device, args.steps)
    else:
        say = model_voice(args.checkpoint, args.voice, args.device)
    recognizer = PhoneRecognizer(args.device, local_files_only=not args.download)
    args.output.mkdir(parents=True, exist_ok=True)
    results, counts = [], {"pass": 0, "fail": 0, "undecidable": 0}
    with (args.output / "results.jsonl").open("w", encoding="utf-8") as stream:
        for index, case in enumerate(chosen[:args.limit]):
            wave = say(case["text"], args.seed + index)
            if args.audio:      # copied unchanged: audio from elsewhere is never edited
                shutil.copyfile(args.audio / f"{case['id']}.flac", args.output / f"{case['id']}.flac")
            else:
                peak = float(np.max(np.abs(wave))) or 1.0
                sf.write(args.output / (case["id"] + ".flac"), wave * (0.95 / peak), RATE, subtype="PCM_16")
            verdict = judge(recognizer.log_probs(wave, RATE), case["text"], case["rivals"], recognizer.vocabulary.__getitem__, recognizer.blank)
            row = {"id": case["id"], "word": case["word"], "text": case["text"], **verdict}
            counts[verdict["verdict"]] += 1
            results.append(row)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{case['id']} {case['word']}: {verdict['verdict']} margin {verdict['margin']}"
                  + (f" heard {verdict['heard']}" if verdict["verdict"] == "fail" else ""), flush=True)
    judged = counts["pass"] + counts["fail"]
    source = "teacher" if args.teacher else f"audio:{args.audio}" if args.audio else str(args.checkpoint)
    summary = {"source": source, "voice": args.voice, "cases": len(results), **counts,
               "pass_share": round(counts["pass"] / judged, 4) if judged else None,
               "failed_words": [row["word"] for row in results if row["verdict"] == "fail"]}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
