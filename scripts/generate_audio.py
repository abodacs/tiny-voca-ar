"""Read diacritized sentences aloud with the teacher TTS and screen every clip.

    PYTHONPATH=src python scripts/generate_audio.py --scripts data/text/e0.tsv --root work/e0 --references work/voices

Teacher: SILMA TTS (silma-ai/silma-tts, Apache-2.0 weights). Its own number
normalizer and diacritizer are switched off: the teacher gets exactly the text
our front end reads (numbers already spelled out, tashkeel as written), so the
audio and the phonemes describe the same words.

Screening, per clip: sane duration, speaking rate and silence; then Whisper's
transcript against the text (both through ``scoring_text``); then the harakat:
a phoneme recogniser must hear every written vowel better than the other
vowels (``tiny_voca.harakat.vowel_margins``). Whisper writes no tashkeel, so
only this last check notices a teacher that says شَعْر where the text has شِعْر.
A clip that fails is generated once more with another seed, then left out.

Resumable: every finished clip is a line in <root>/journal.jsonl; rerun the
same command. Output: <root>/audio/<id>.flac, <root>/manifest.jsonl (accepted
clips, in the form tiny_voca.prepare reads) and <root>/review.jsonl (rejected).

``--scripts`` is a TSV of ``category<TAB>text`` or a JSONL with id, text,
split, category, origin, source_id, source_license, source_url.
``--references`` holds voices.json: {"F2": {"file": "F2.wav", "text": "..."}, ...}.
"""

import argparse
import json
import math
from pathlib import Path
import sys
import time
import types

import numpy as np
import soundfile as sf

from tiny_voca.harakat import DEFAULT_VOWEL_FLOOR, DIGIT_VOWEL_FLOOR
from tiny_voca.text import needs_tashkeel, normalize_text, phonemize, scoring_text

MODEL = "silma-ai/silma-tts"
RATE = 24000
DIGIT_KINDS = ("phone", "order_id", "otp", "iban")     # clips whose digits Whisper must hear back exactly


def load_scripts(path, split):
    rows = []
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    else:
        for index, line in enumerate(line for line in path.read_text(encoding="utf-8").split("\n")
                                     if line.strip() and not line.startswith("#")):
            category, text = line.split("\t")
            rows.append({"id": f"{path.stem}-{index:04d}", "text": text, "split": split, "category": category,
                         "origin": "written for this project", "source_id": f"{path.name}:{index + 1}",
                         "source_license": "Apache-2.0", "source_url": ""})
    for row in rows:
        if needs_tashkeel(row["text"]):
            raise ValueError(f"{row['id']}: the text is not diacritized")
        if phonemize(row["text"]).unknown:
            raise ValueError(f"{row['id']}: the text has words the front end cannot read")
        row["spoken_text"] = normalize_text(row["text"])
        row["word_count"] = len(scoring_text(row["text"]).split())
    return rows


def checks(wave, rate, words):
    """Reasons to reject a clip before any recogniser hears it."""
    duration, reasons = len(wave) / rate, []
    peak = float(np.max(np.abs(wave))) if len(wave) else 0.0
    if not np.isfinite(wave).all() or peak < 1e-5:
        return ["invalid_or_silent_audio"]
    if not 0.5 <= duration <= 35:
        reasons.append("duration")
    if not 0.5 <= words / duration <= 6:
        reasons.append("speaking_rate")
    if float(np.mean(np.abs(wave) < 1e-4)) > 0.8:
        reasons.append("excessive_silence")
    return reasons


def word_error_rate(reference, hypothesis):
    from tiny_voca.text import transcript_errors
    return transcript_errors(reference, hypothesis)[0]


def load_teacher(device):
    # The package imports its number normalizer and its diacritizer at the top
    # of a module. Neither is used here and neither installs on every Python,
    # so empty stand-ins take their place.
    for name, attribute in (("nemo_text_processing.text_normalization.normalize", "Normalizer"), ("catt_tashkeel", "CATTEncoderOnly")):
        parts = name.split(".")
        for depth in range(1, len(parts) + 1):
            sys.modules.setdefault(".".join(parts[:depth]), types.ModuleType(".".join(parts[:depth])))
        setattr(sys.modules[name], attribute, None)
    # torchaudio 2.9 reads files through torchcodec, one more package to install. The teacher only reads the
    # reference clip, a WAV, so soundfile does it.
    import torch
    import torchaudio

    def load(path, *_, **__):
        wave, rate = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(wave.T.copy()), rate
    torchaudio.load = load
    from silma_tts.api import SilmaTTS
    return SilmaTTS(device=device, enable_normalizer=False, force_tashkeel=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scripts", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--split", default="train", choices=("train", "validation", "test"), help="For a TSV, which has no split column")
    parser.add_argument("--limit", type=int, help="Only the first N sentences")
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--asr-model", default="large-v3-turbo")
    parser.add_argument("--max-wer", type=float, default=0.15)
    parser.add_argument("--min-vowel-margin", type=float, default=DEFAULT_VOWEL_FLOOR,
                        help="Reject a clip when a written vowel scores this far below another vowel (measured: -1 caught 3 of 3 "
                             "misread harakat and flagged 3 of 89 good clips)")
    parser.add_argument("--digit-vowel-margin", type=float, default=DIGIT_VOWEL_FLOOR,
                        help="The same floor for clips of phone numbers and order ids: their digit words make the vowel judge "
                             "fire to -5.9 on audio whose digits are all correct (pilot, 2026-11-17), so the floor is lower there")
    parser.add_argument("--digit-accuracy-floor", type=float, default=1.0,
                        help="Reject a phone or order-id clip when Whisper hears back fewer correct digits than written")
    parser.add_argument("--no-harakat-check", action="store_true")
    parser.add_argument("--steps", type=int, default=32, help="Sampling steps of the teacher (its default is 16; more is cleaner)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-seconds", type=float, default=math.inf, help="Stop cleanly after this long; rerun to continue")
    args = parser.parse_args()
    import torch
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly
    rows = load_scripts(args.scripts, args.split)[:args.limit]
    voices = json.loads((args.references / "voices.json").read_text(encoding="utf-8"))
    audio = args.root / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    journal = args.root / "journal.jsonl"
    done = {}
    if journal.exists():
        content = journal.read_text(encoding="utf-8")
        for line in content.split("\n"):
            try:
                record = json.loads(line) if line.strip() else None
            except json.JSONDecodeError:
                record = None                               # a line cut off when the run was killed: that clip is made again
            if record:
                done[record["id"]] = record                 # a retry overwrites the first attempt
        if content and not content.endswith("\n"):
            with journal.open("a", encoding="utf-8") as stream:
                stream.write("\n")                          # so the next record starts on its own line
    teacher = load_teacher(args.device)
    asr = WhisperModel(args.asr_model, device=args.device, compute_type="int8_float16" if args.device == "cuda" else "int8")
    recognizer = None
    if not args.no_harakat_check:
        from tiny_voca.align import PhoneRecognizer
        from tiny_voca.harakat import vowel_margins
        recognizer = PhoneRecognizer(args.device, local_files_only=False)   # False: a cold cache (Modal) downloads it
    started = time.time()
    jobs = [(row, voice) for row in rows for voice in voices]
    for attempt in (1, 2):
        for index, (row, voice) in enumerate(jobs):
            identifier = f"{row['id']}_{voice}"
            previous = done.get(identifier)
            if previous and (previous["status"] == "accepted" or previous["attempt"] >= attempt or attempt == 1):
                continue
            if attempt == 2 and not previous:
                continue
            if time.time() - started > args.max_seconds:
                print("out of time; rerun to continue", flush=True)
                break
            seed = args.seed + index + 100000 * (attempt - 1)
            begun = time.time()
            wave, rate, _ = teacher.infer(ref_file=str(args.references / voices[voice]["file"]), ref_text=voices[voice]["text"],
                                          gen_text=row["spoken_text"], seed=seed, nfe_step=args.steps, show_info=lambda *a, **k: None,
                                          normalize_numbers=False, force_tashkeel=False)
            wave = np.asarray(wave, dtype=np.float32).reshape(-1)
            if rate != RATE:
                factor = math.gcd(rate, RATE)
                wave, rate = resample_poly(wave, RATE // factor, rate // factor).astype(np.float32), RATE
            torch.cuda.empty_cache()
            reasons, transcript, error = checks(wave, rate, row["word_count"]), "", 1.0
            if not reasons:
                segments, _ = asr.transcribe(resample_poly(wave, 2, 3).astype(np.float32), language="ar", beam_size=3,
                                             condition_on_previous_text=False)
                transcript = " ".join(segment.text.strip() for segment in segments)
                error = word_error_rate(row["text"], transcript)
                if error > args.max_wer:
                    reasons.append("asr_mismatch")
            doubtful = []
            if not reasons and recognizer:
                try:
                    margins = vowel_margins(recognizer.log_probs(wave, rate), row["text"], recognizer.vocabulary.__getitem__, recognizer.blank)
                    floor = args.digit_vowel_margin if row["category"] in DIGIT_KINDS else args.min_vowel_margin
                    doubtful = [list(item) for item in margins if item[2] < floor]
                except ValueError as failure:               # the audio is too short for the phonemes: words are missing
                    doubtful = [[-1, str(failure), 0.0]]
                if doubtful:
                    reasons.append("haraka_mismatch")
            digits = None
            if not reasons and row["category"] in DIGIT_KINDS:
                # Digits are the contract of these two kinds: a wrong digit is worse than a wrong word.
                sys.path.insert(0, str(Path(__file__).resolve().parent))
                from run_evals import digit_accuracy
                digits = digit_accuracy(row["text"], transcript)
                if digits["accuracy"] is not None and digits["accuracy"] < args.digit_accuracy_floor:
                    reasons.append("digit_mismatch")
            peak = float(np.max(np.abs(wave))) if len(wave) else 0.0
            if peak > 0 and np.isfinite(wave).all():
                sf.write(audio / (identifier + ".flac"), wave * (0.95 / peak), rate, subtype="PCM_16")
            record = {"id": identifier, "status": "review" if reasons else "accepted", "attempt": attempt, "text_id": row["id"],
                      "voice_id": voice, "text": row["text"], "split": row["split"], "category": row["category"],
                      "origin": row["origin"], "source_id": row["source_id"], "source_license": row["source_license"],
                      "source_url": row["source_url"], "teacher_model": MODEL, "reference_audio": voices[voice]["file"],
                      "audio": f"audio/{identifier}.flac", "duration_seconds": round(len(wave) / rate, 3), "generation_seed": seed,
                      "generation_seconds": round(time.time() - begun, 2), "asr_transcript": transcript,
                      "normalized_wer": round(error, 4), "doubtful_vowels": doubtful, "digits": digits,
                      "review_reasons": reasons}
            with journal.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            done[identifier] = record
            print(f"{identifier} attempt {attempt}: {record['status']} wer {record['normalized_wer']} "
                  f"{record['duration_seconds']}s in {record['generation_seconds']}s {reasons}", flush=True)
    accepted = [r for r in done.values() if r["status"] == "accepted"]
    rejected = [r for r in done.values() if r["status"] != "accepted"]
    for name, records in (("manifest.jsonl", accepted), ("review.jsonl", rejected)):
        (args.root / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sorted(records, key=lambda r: r["id"])),
                                      encoding="utf-8")
    hours = sum(r["duration_seconds"] for r in accepted) / 3600
    summary = {"target_clips": len(jobs), "accepted": len(accepted), "rejected": len(rejected), "accepted_hours": round(hours, 3),
               "mean_wer_accepted": round(float(np.mean([r["normalized_wer"] for r in accepted])), 4) if accepted else None,
               "seconds_this_run": round(time.time() - started)}
    (args.root / "progress.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
