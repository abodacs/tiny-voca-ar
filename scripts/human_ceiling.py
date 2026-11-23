"""The ceiling a human reaches on the same checks the teacher is judged by.

    PYTHONPATH=src python scripts/human_ceiling.py --output work/human_ceiling

Recordings of a real speaker (Arabic Speech Corpus, Nawar Halabi, CC BY 4.0;
single Damascene-accented MSA talent, studio quality, fully diacritized
transcripts, the voice consented in writing to speech-technology use) go
through exactly the two checks the SILMA eval clips went through: the CTC
phoneme recogniser's ``harakat.vowel_margins`` and Whisper's word error rate.
That is the human ceiling next to which the teacher's numbers are read.

Common Voice ar is CC0 but its transcripts carry no tashkeel, so only the word
error rate can be measured on it, never the harakat. It is streamed for 100
clips when access allows; if it is gated, that is reported, not skipped
silently.

The corpus' transcripts are in Buckwalter transliteration; they are converted
here before they reach the front end.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from tiny_voca.harakat import DEFAULT_VOWEL_FLOOR

# Buckwalter transliteration as used by the Arabic Speech Corpus ("^" is its
# second code for ث, "`" the dagger alif).
BUCKWALTER = {"'": "ء", ">": "أ", "&": "ؤ", "<": "إ", "}": "ئ", "|": "آ", "A": "ا", "b": "ب", "p": "ة", "t": "ت",
              "v": "ث", "^": "ث", "j": "ج", "H": "ح", "x": "خ", "d": "د", "*": "ذ", "r": "ر", "z": "ز", "s": "س",
              "$": "ش", "S": "ص", "D": "ض", "T": "ط", "Z": "ظ", "E": "ع", "g": "غ", "f": "ف", "q": "ق", "k": "ك",
              "l": "ل", "m": "م", "n": "ن", "h": "ه", "w": "و", "y": "ي", "Y": "ى", "{": "ٱ", "P": "پ", "c": "چ",
              "J": "ژ", "G": "گ", "F": "ً", "N": "ٌ", "K": "ٍ", "~": "ّ", "o": "ْ", "a": "َ", "i": "ِ", "u": "ُ",
              "`": "ٰ"}


def from_buckwalter(text):
    return "".join(BUCKWALTER.get(char, char) for char in text.lstrip("﻿ "))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--clips", type=int, default=100)
    parser.add_argument("--asr-model", default="large-v3-turbo")
    parser.add_argument("--min-vowel-margin", type=float, default=DEFAULT_VOWEL_FLOOR)
    parser.add_argument("--skip-common-voice", action="store_true")
    args = parser.parse_args()
    from datasets import load_dataset
    from faster_whisper import WhisperModel
    from jiwer import wer
    from scipy.signal import resample_poly
    from tiny_voca.align import PhoneRecognizer
    from tiny_voca.harakat import vowel_margins
    from tiny_voca.text import needs_tashkeel, phonemize, scoring_text
    asr = WhisperModel(args.asr_model, device=args.device, compute_type="int8_float16" if args.device == "cuda" else "int8")
    recognizer = PhoneRecognizer(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []

    def check(wave, rate, text, name, source):
        """The two checks, on one clip; failures are reported, never averaged away."""
        wave = np.asarray(wave, dtype=np.float32).reshape(-1)
        row = {"id": name, "source": source, "text": text}
        try:
            margins = vowel_margins(recognizer.log_probs(wave, rate), text, recognizer.vocabulary.__getitem__, recognizer.blank)
            doubtful = [list(m) for m in margins if m[2] < args.min_vowel_margin]
            row["vowels"], row["doubtful_vowels"] = len(margins), doubtful
        except ValueError as failure:
            row["vowels"], row["doubtful_vowels"] = 0, [[-1, str(failure), 0.0]]
        segments, _ = asr.transcribe(resample_poly(wave, 16000, rate).astype(np.float32), language="ar", beam_size=5,
                                     condition_on_previous_text=False)
        transcript = " ".join(segment.text.strip() for segment in segments)
        row["transcript"] = transcript
        row["wer"] = round(float(wer(scoring_text(text), scoring_text(transcript) or "<empty>")), 4)
        row["asr_readable"] = phonemize(text).unknown == ()
        rows.append(row)
        print(f"{name}: wer {row['wer']} doubtful {len(row['doubtful_vowels'])}/{row['vowels']}"
              f"{' UNREADABLE TEXT' if not row['asr_readable'] else ''}", flush=True)

    # The test split of the corpus is written in a phonetic orthography (the article as a bare ل,
    # "sil" for pauses, tanwin as ن); the train split carries standard spelling, which is what the
    # front end and Whisper both expect. Far into the train split the corpus becomes computationally
    # generated nonsense for diphone coverage (تَزَّوسَرَ...); real sentences come first. These are the
    # same sentences the pilot corpus uses: for the ceiling that is correct, it measures the speaker.
    corpus = load_dataset("tunis-ai/arabic_speech_corpus", split="train", streaming=True)
    seen_valid = 0
    for clip in corpus:
        text = from_buckwalter(clip["text"]).strip()
        if not (4 <= len(text.split()) <= 25) or not all(
                "ا" <= c <= "ي" or c in "،.؟!:؛- " or "\u064b" <= c <= "\u0652" or c == "ٰ" for c in text):
            continue
        try:
            if needs_tashkeel(text) or phonemize(text).unknown:
                continue
        except Exception as failure:
            print(f"skipped one clip: {failure}", flush=True)
            continue
        seen_valid += 1
        check(clip["audio"]["array"], clip["audio"]["sampling_rate"], text, f"asc-{len(rows):03d}",
              "Arabic Speech Corpus (CC BY 4.0)")
        if len([r for r in rows if r["source"].startswith("Arabic")]) >= args.clips:
            break
    if not args.skip_common_voice:
        try:
            voice = load_dataset("mozilla-foundation/common_voice_17_0", "ar", split="test", streaming=True,
                                 trust_remote_code=True)
            for index, clip in enumerate(voice):
                if index >= args.clips:
                    break
                text = clip["sentence"]                     # no tashkeel: only the word error rate applies
                check(clip["audio"]["array"], clip["audio"]["sampling_rate"], text, f"cv-{index:03d}", "Common Voice 17 ar (CC0)")
        except Exception as failure:
            print(f"Common Voice ar could not be read: {failure}", flush=True)
    with (args.output / "results.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    readable = [row for row in rows if row["asr_readable"] and row["vowels"]]
    for source in sorted({row["source"] for row in rows}):
        group = [row for row in readable if row["source"] == source]
        wergroup = [row for row in rows if row["source"] == source]
        summary = {"source": source, "clips": len(wergroup), "mean_wer": round(float(np.mean([r["wer"] for r in wergroup])), 4),
                   "harakat_clips": len(group), "vowels": sum(r["vowels"] for r in group),
                   "doubtful_vowels": sum(len(r["doubtful_vowels"]) for r in group)}
        if group:
            summary["harakat_score"] = round(1 - summary["doubtful_vowels"] / summary["vowels"], 4)
        print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
