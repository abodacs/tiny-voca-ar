"""Why the teacher (and so the student) speaks slowly: an A/B of SILMA's duration estimate.

    PYTHONPATH=src .venvs/teacher/bin/python scripts/teacher_pace_test.py          # all conditions
    PYTHONPATH=src .venvs/teacher/bin/python scripts/teacher_pace_test.py D,E      # only these, merged into pace.json

SILMA (F5-TTS) sets the length of a clip from character counts (silma_tts/infer/utils_infer.py):

    duration = ref_frames + ref_frames / len(ref_text) * len(gen_text) / speed

Python's len() counts every haraka. The text this project feeds it is fully diacritized (median 1.68 times the
characters of the bare text). The corpus reference clip is 14 s, so SILMA cut it to 8 s and re-transcribed the cut
with its own ASR, which writes no tashkeel. Bare characters per frame in the reference, diacritized characters in
the text: each sentence got about 1.5 to 1.7 times the time it needs.

Conditions, same 6 new sentences, same seed, 48 steps:
  A  the corpus setting: 14 s ASC reference (cut and re-transcribed by SILMA), speed 1.0
  B  the same reference, speed 1.5
  C  a short ASC clip (under 8 s, so not cut) with its own diacritized transcript, speed 1.0
  D  the corpus reference, speed 1.25
  E  the short reference, length set from the phonemes: reference + phones / 12.5 per second (fix_duration)

Output: work/listen-v0.1.0/teacher-pace/<condition>-<n>.flac and pace.json (phones per second, Whisper WER).
For scale: the human ClArTTS narrator reads the corpus sentences at a median 13.5 phones/s (clip length, edge silence
included); the corpus teacher at 9.3.
"""

import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from generate_audio import load_teacher  # noqa: E402
from human_ceiling import from_buckwalter  # noqa: E402
from make_listening_pack import NEW  # noqa: E402
from tiny_voca.text import needs_tashkeel, normalize_text, phonemize, scoring_text  # noqa: E402

PICK = ("greeting", "apology", "wh question", "date", "thanks", "long")


def short_reference(folder):
    """The first real sentence of the ASC train split that lasts 5 to 7.8 s, with its diacritized text."""
    wav, txt = folder / "asc_short.wav", folder / "asc_short.txt"
    if wav.exists() and txt.exists():
        return wav, txt.read_text(encoding="utf-8")
    from datasets import load_dataset
    from scipy.signal import resample_poly
    for clip in load_dataset("tunis-ai/arabic_speech_corpus", split="train", streaming=True):
        text = from_buckwalter(clip["text"]).strip()
        audio, rate = np.asarray(clip["audio"]["array"], dtype=np.float32), clip["audio"]["sampling_rate"]
        if not 5.0 <= len(audio) / rate <= 7.8 or not 6 <= len(text.split()) <= 20:
            continue
        if not all("ا" <= c <= "ي" or c in "،.؟!:؛- " or "ً" <= c <= "ْ" or c == "ٰ" for c in text):
            continue
        if needs_tashkeel(text) or phonemize(text).unknown:
            continue
        if rate != 24000:
            audio = resample_poly(audio, 24000, rate).astype(np.float32)
        sf.write(wav, audio, 24000, subtype="PCM_16")
        txt.write_text(text, encoding="utf-8")
        return wav, text
    raise SystemExit("no short ASC clip found")


def main():
    out = ROOT / "work/listen-v0.1.0/teacher-pace"
    out.mkdir(parents=True, exist_ok=True)
    long_ref = ROOT / "work/voices/release/asc_reference.wav"
    long_text = json.loads((ROOT / "work/voices/release/voices.json").read_text(encoding="utf-8"))["M2"]["text"]
    short_ref, short_text = short_reference(ROOT / "work/voices")
    print(f"short reference: {len(sf.read(short_ref)[0]) / 24000:.2f} s, {short_text}", flush=True)
    conditions = {"A": (long_ref, long_text, 1.0), "B": (long_ref, long_text, 1.5), "C": (short_ref, short_text, 1.0),
                  "D": (long_ref, long_text, 1.25), "E": (short_ref, short_text, 12.5)}
    sentences = [(label, text) for label, text in NEW if label in PICK]
    teacher = load_teacher("cuda")
    from silma_tts.infer.utils_infer import preprocess_ref_audio_text
    processed = sf.read(preprocess_ref_audio_text(str(short_ref), short_text, show_info=lambda *a, **k: None)[0])
    short_seconds = len(processed[0]) / processed[1]          # SILMA trims the edges and appends 1 s of silence
    from faster_whisper import WhisperModel
    from jiwer import wer
    from scipy.signal import resample_poly
    asr = WhisperModel("large-v3-turbo", device="cuda", compute_type="int8_float16")
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else list(conditions)   # e.g. "D,E" to rerun two
    saved = out / "pace.json"
    report = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else {}
    for name, (reference, ref_text, speed) in conditions.items():
        if name not in only:
            continue
        rows = []
        for number, (label, text) in enumerate(sentences, 1):
            fixed = {"fix_duration": short_seconds + len(phonemize(text)) / speed} if name == "E" else {"speed": speed}
            wave, rate, _ = teacher.infer(ref_file=str(reference), ref_text=ref_text, gen_text=normalize_text(text),
                                          seed=20261118, nfe_step=48, show_info=lambda *a, **k: None,
                                          normalize_numbers=False, force_tashkeel=False, **fixed)
            wave = np.asarray(wave, dtype=np.float32).reshape(-1)
            sf.write(out / f"{name}-{number}.flac", wave * (0.95 / (float(np.abs(wave).max()) or 1.0)), rate, subtype="PCM_16")
            segments, _ = asr.transcribe(resample_poly(wave, 2, 3).astype(np.float32), language="ar", beam_size=5,
                                         condition_on_previous_text=False)
            heard = " ".join(s.text.strip() for s in segments)
            rows.append({"label": label, "seconds": round(len(wave) / rate, 2),
                         "phones_per_second": round(len(phonemize(text)) / (len(wave) / rate), 1),
                         "wer": round(wer(scoring_text(text), scoring_text(heard) or "<empty>"), 3), "heard": heard})
            print(name, rows[-1], flush=True)
        report[name] = {"reference": str(reference.relative_to(ROOT)), "speed": speed,
                        "median_phones_per_second": float(np.median([r["phones_per_second"] for r in rows])),
                        "mean_wer": round(float(np.mean([r["wer"] for r in rows])), 3), "rows": rows}
    saved.write_text(json.dumps(dict(sorted(report.items())), ensure_ascii=False, indent=1), encoding="utf-8")
    for name, row in sorted(report.items()):
        print(f"{name}: {row['median_phones_per_second']} phones/s, mean WER {row['mean_wer']}")


if __name__ == "__main__":
    main()
