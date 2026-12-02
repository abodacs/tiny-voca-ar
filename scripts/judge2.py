"""A second, independent judge of the harakat, and where it agrees with the first.

    PYTHONPATH=src python scripts/judge2.py --eval-dir work/evals/silma

Judge 1 is the CTC phoneme recogniser behind ``harakat.vowel_margins``
(wav2vec2 fine-tuned on eSpeak labels; frame-wise scores). Judge 2 is a
different architecture entirely: a Whisper-small fine-tune
(NightPrince/stt-arabic-whisper-finetuned-diactires, Apache-2.0) that
transcribes Arabic WITH tashkeel. Because it was trained on Quranic
recitation in Uthmani orthography, its letters on modern MSA sometimes
differ; this script compares per-letter short vowels on words whose
skeletons match and reports every word that does not align instead of
hiding it.

Output: <eval-dir>/judge2.jsonl, one line per clip with both judges'
verdicts, and a printed table of where they agree and where they do not.
"""

import argparse
import difflib
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf

from tiny_voca.harakat import labels_of
from tiny_voca.text import _SCORING, _units, DAMMA, DAMMATAN, FATHA, FATHATAN, KASRA, KASRATAN

JUDGE2_MODEL = "NightPrince/stt-arabic-whisper-finetuned-diactires"
VOWEL_OF = {FATHA: "a", DAMMA: "u", KASRA: "i", FATHATAN: "a", DAMMATAN: "u", KASRATAN: "i"}


def letter_vowels(word):
    """``[(skeleton letter, short vowel or None), ...]`` of one word."""
    out = []
    for letter, marks in _units(word):
        vowel = next((VOWEL_OF[mark] for mark in marks if mark in VOWEL_OF), None)
        out.append((letter.translate(_SCORING), vowel))
    return out


def skeleton(word):
    return "".join(letter for letter, _ in letter_vowels(word) if "ا" <= letter <= "ي")


def compare_vowels(reference, heard):
    """``(agree, compared, mismatches, letters_differ)`` between two spellings of one word."""
    ref, hyp = letter_vowels(reference), letter_vowels(heard)
    if [letter for letter, _ in ref] != [letter for letter, _ in hyp]:
        return 0, 0, [], True                                   # Quranic spelling; not comparable letter by letter
    agree, compared, mismatches = 0, 0, []
    for index, ((letter, expected), (_, got)) in enumerate(zip(ref, hyp)):
        if expected is None and got is None:
            continue
        compared += 1
        if expected == got:
            agree += 1
        else:
            mismatches.append({"letter_index": index, "final": index == len(ref) - 1, "word": skeleton(reference),
                               "expected": expected, "heard": got})
    return agree, compared, mismatches, False


def compare_sentence(reference, heard):
    """Word-align two sentences on their skeletons, then compare the matched words' vowels."""
    ref_words = [word for word in reference.split() if skeleton(word)]
    hyp_words = [word for word in heard.split() if skeleton(word)]
    matcher = difflib.SequenceMatcher(None, [skeleton(w) for w in ref_words], [skeleton(w) for w in hyp_words], autojunk=False)
    agree = compared = differing = 0
    mismatches = []
    for block in matcher.get_matching_blocks():
        for i, j in zip(range(block.a, block.a + block.size), range(block.b, block.b + block.size)):
            a, n, found, differ = compare_vowels(ref_words[i], hyp_words[j])
            agree, compared = agree + a, compared + n
            differing += differ
            mismatches += [dict(m, word_index=i, reference=ref_words[i], heard_word=hyp_words[j]) for m in found]
    return {"agreed_vowels": agree, "compared_vowels": compared, "mismatches": mismatches,
            "words_with_mismatches": len({m["word_index"] for m in mismatches}), "words_letters_differ": differing,
            "reference_words": len(ref_words), "transcript_words": len(hyp_words)}


def word_spans(text):
    """Approximate span of every word in the label sequence that ``vowel_margins`` numbers positions by."""
    spans, start = [], 0
    for word in text.split():
        try:
            count = len(labels_of(word))            # without sentence context: close enough to name the word
        except Exception:
            count = 0
        spans.append((start, start + count, word))
        start += count
    return spans


def name_position(position, spans):
    for start, end, word in spans:
        if start <= position < end:
            return word
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu", help="cpu by default: the laptop GPU froze the system on 2026-11-29; cuda only where safe")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    import torch
    from scipy.signal import resample_poly
    from transformers import pipeline
    judge2 = pipeline("automatic-speech-recognition", model=JUDGE2_MODEL, device=0 if args.device == "cuda" else -1,
                      torch_dtype=torch.float16 if args.device == "cuda" else torch.float32, chunk_length_s=30)
    rows = [json.loads(line) for line in (args.eval_dir / "results.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]
    if args.limit:
        rows = rows[:args.limit]
    out = args.eval_dir / "judge2.jsonl"
    with out.open("w", encoding="utf-8") as stream:
        for row in rows:
            wave, rate = sf.read(args.eval_dir / (row["id"] + ".flac"), dtype="float32")
            if wave.ndim > 1:
                wave = wave.mean(axis=1)
            audio = resample_poly(wave, 16000, rate).astype(np.float32) if rate != 16000 else wave
            transcript = judge2(audio, generate_kwargs={"language": "arabic", "task": "transcribe"})["text"]
            comparison = compare_sentence(row["text"], transcript)
            spans = word_spans(row["text"])
            judge1 = [{"position": item[0], "vowel": item[1], "margin": item[2], "word": name_position(item[0], spans)}
                     for item in row["doubtful_vowels"] if isinstance(item[0], int)]
            result = {"id": row["id"], "kind": row["kind"], "judge2_transcript": transcript, **comparison,
                      "judge2_vowel_agreement": round(comparison["agreed_vowels"] / comparison["compared_vowels"], 4)
                      if comparison["compared_vowels"] else None, "judge1_doubtful": judge1}
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"{row['id']}: judge2 vowels {comparison['agreed_vowels']}/{comparison['compared_vowels']} "
                  f"({result['judge2_vowel_agreement']}) mismatched words {comparison['words_with_mismatches']} "
                  f"letters-differ {comparison['words_letters_differ']} judge1 {len(judge1)}", flush=True)
    # Where the two judges agree and where they do not.
    results = [json.loads(line) for line in out.read_text(encoding="utf-8").split("\n") if line.strip()]
    both = judge1_only = judge2_only = neither = 0
    for result in results:
        flagged1 = len(result["judge1_doubtful"]) > 0
        flagged2 = bool(result["mismatches"] or result["words_letters_differ"])
        both, judge1_only = both + (flagged1 and flagged2), judge1_only + (flagged1 and not flagged2)
        judge2_only, neither = judge2_only + (not flagged1 and flagged2), neither + (not flagged1 and not flagged2)
    print(json.dumps({"clips": len(results), "both_flag": both, "judge1_only": judge1_only,
                      "judge2_only": judge2_only, "neither": neither}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
