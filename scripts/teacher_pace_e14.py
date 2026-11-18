"""E14: choose the teacher's pace for corpus v2. 20 sentences, 5 settings, one seed, 48 steps.

    PYTHONPATH=src .venvs/teacher/bin/python scripts/teacher_pace_e14.py      # -> work/e14/

Why: SILMA sets the clip length from character counts, and tashkeel inflates them (docs/retro-2026-11-18-release-v0.1.0.md,
section 3.1). The first pass (teacher_pace_test.py, 6 sentences) left speed 1.25 as the best fixed setting, and showed that
``fix_duration`` breaks long text, because SILMA applies it to every chunk. A per-sentence ``speed`` scales every chunk
alike, so it aims at a target pace and still works on long text.

Settings:
  A     the corpus setting: 14 s reference (SILMA cuts and re-transcribes it), speed 1.0
  D115  the same, speed 1.15
  D125  the same, speed 1.25
  F     the same reference; speed per sentence = A's length / (phones / 12.5), between 1.0 and 1.6
  G     a 6.45 s ASC clip with its exact diacritized transcript (not cut); speed per sentence from SILMA's own
        formula, aimed at 12.5 phones/s, between 0.8 and 1.6

Measured per clip: phones per second over the trimmed speech, Whisper WER, and whether the first word was heard
(the failure of faster settings is to swallow it). The pass bar is in docs/experiments.md, row E14.
"""

import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from generate_audio import load_teacher  # noqa: E402
from make_listening_pack import NEW  # noqa: E402
from teacher_pace_test import short_reference  # noqa: E402
from tiny_voca.evalset import cases  # noqa: E402
from tiny_voca.text import normalize_text, phonemize, scoring_text  # noqa: E402

TARGET = 12.5           # phones per second over the speech; the human ClArTTS narrator reads at 13.5 (clip length)
EXTRA = ("medium-2", "question-2")


def speech_seconds(wave, rate):
    import librosa
    trimmed, _ = librosa.effects.trim(wave, top_db=35)
    return len(trimmed) / rate


def main():
    out = ROOT / "work/e14"
    out.mkdir(parents=True, exist_ok=True)
    by_id = {case["id"]: case for case in cases()}
    sentences = list(NEW) + [(key, by_id[key]["text"]) for key in EXTRA]
    long_ref = ROOT / "work/voices/release/asc_reference.wav"
    long_text = json.loads((ROOT / "work/voices/release/voices.json").read_text(encoding="utf-8"))["M2"]["text"]
    short_ref, short_text = short_reference(ROOT / "work/voices")
    teacher = load_teacher("cuda")
    from silma_tts.infer.utils_infer import preprocess_ref_audio_text
    path, used_text = preprocess_ref_audio_text(str(short_ref), short_text, show_info=lambda *a, **k: None)
    audio, rate = sf.read(path)
    short_seconds_per_char = len(audio) / rate / len(used_text if used_text[-1] == " " else used_text + " ")
    from faster_whisper import WhisperModel
    from jiwer import wer
    from scipy.signal import resample_poly
    asr = WhisperModel("large-v3-turbo", device="cuda", compute_type="int8_float16")
    baseline = {}
    report = {}

    def speed_for(name, number, text, phones):
        if name == "A":
            return 1.0
        if name.startswith("D"):
            return int(name[1:]) / 100
        if name == "F":
            return float(np.clip(baseline[number] / (phones / TARGET), 1.0, 1.6))
        return float(np.clip(short_seconds_per_char * len(normalize_text(text)) / (phones / TARGET), 0.8, 1.6))

    for name in ("A", "D115", "D125", "F", "G"):
        reference, ref_text = (short_ref, short_text) if name == "G" else (long_ref, long_text)
        rows = []
        for number, (label, text) in enumerate(sentences, 1):
            phones = len(phonemize(text))
            speed = speed_for(name, number, text, phones)
            wave, rate, _ = teacher.infer(ref_file=str(reference), ref_text=ref_text, gen_text=normalize_text(text),
                                          seed=20261118, nfe_step=48, speed=speed, show_info=lambda *a, **k: None,
                                          normalize_numbers=False, force_tashkeel=False)
            wave = np.asarray(wave, dtype=np.float32).reshape(-1)
            sf.write(out / f"{name}-{number:02d}.flac", wave * (0.95 / (float(np.abs(wave).max()) or 1.0)), rate,
                     subtype="PCM_16")
            if name == "A":
                baseline[number] = len(wave) / rate
            segments, _ = asr.transcribe(resample_poly(wave, 2, 3).astype(np.float32), language="ar", beam_size=5,
                                         condition_on_previous_text=False)
            heard = " ".join(s.text.strip() for s in segments)
            expected, got = scoring_text(text).split(), scoring_text(heard).split()
            rows.append({"n": number, "label": label, "speed": round(speed, 3), "seconds": round(len(wave) / rate, 2),
                         "phones_per_second": round(phones / speech_seconds(wave, rate), 1),
                         "wer": round(wer(" ".join(expected), " ".join(got) or "<empty>"), 3),
                         "first_word_heard": bool(got) and expected[0] in got[:2], "heard": heard})
            print(name, json.dumps(rows[-1], ensure_ascii=False), flush=True)
        report[name] = {"median_phones_per_second": float(np.median([r["phones_per_second"] for r in rows])),
                        "mean_wer": round(float(np.mean([r["wer"] for r in rows])), 3),
                        "median_wer": round(float(np.median([r["wer"] for r in rows])), 3),
                        "first_words_lost": sum(not r["first_word_heard"] for r in rows), "rows": rows}
        (out / "e14.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(f"{n}: {r['median_phones_per_second']} phones/s, WER mean {r['mean_wer']} median {r['median_wer']}, "
                    f"first words lost {r['first_words_lost']}/20" for n, r in report.items()))


if __name__ == "__main__":
    main()
