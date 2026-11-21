"""First-principles audit of corpus v2 clips (E16 follow-up, free, local GPU).

The frozen scorer asks "did Whisper write the same words?" and "is every
vowel's CTC margin above a floor?". Neither answers the question a training
set has to answer: does the audio say the phones of its LABEL (the rules
front end on the row text)? This script measures that directly and fixes the
measurement faults found in the frozen sheet.

Stages (each writes JSONL under work/corpus-v2/audit/):

  phones   wav2vec2 espeak CTC recogniser (same model + call as the scorer):
           * greedy decode restricted to the Arabic labels -> edit ops vs label
           * gap_pf = (best path log-lik - label log-lik) / frames: how much
             better the audio fits ANY phone string than its label
           * every vowel margin (harakat.vowel_margins) so floors can be re-set
           --source clartts runs the same on human ClArTTS test clips
           (calibration: correct text, professional reader).
  words    the STORED Whisper transcripts through the fixed shared scorers
           (run_evals.digit_accuracy, tiny_voca.text.transcript_errors): the
           frozen sheet's digit gate never fired and its WER read numeral runs
           as cardinals

    PYTHONPATH=src python3 scripts/audit_corpus_v2.py phones
    PYTHONPATH=src python3 scripts/audit_corpus_v2.py phones --source clartts
    PYTHONPATH=src python3 scripts/audit_corpus_v2.py words
    PYTHONPATH=src python3 scripts/audit_corpus_v2.py lint
  whisper  frozen-scorer Whisper call on human ClArTTS clips (word-judge noise floor)

GPU stages run on Modal: scripts/modal_audit_v2.py (runner only; the logic lives here).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
OUT = ROOT / "work/corpus-v2/audit"
MANIFEST = ROOT / "work/corpus-v2/modal/scored_manifest.jsonl"
AUDIO_ROOT = ROOT / "work/corpus-v2/modal/vol"
CLARTTS_TEST = "datasets/MBZUAI/ClArTTS/data/test-00000-of-00001.parquet"
DIGIT_KINDS = ("phone", "order_id", "otp", "iban")


# ------------------------------------------------------------------ phones

def label_phones(text):
    from tiny_voca.harakat import label_words
    return label_words(text)


class PhoneJudge:
    """The scorer's recogniser + the shared label checks (tiny_voca.harakat)."""

    def __init__(self):
        from tiny_voca.align import PhoneRecognizer
        self.rec = PhoneRecognizer("cuda", local_files_only=False)

    def __call__(self, wave, rate, text, rivals=()):
        from tiny_voca.harakat import label_fit, vowel_margins
        lp = self.rec.log_probs(wave, rate)
        fit = label_fit(lp, text, self.rec.vocabulary.__getitem__, self.rec.blank, rivals)
        try:
            margins = [[int(p), v, float(m)] for p, v, m in
                       vowel_margins(lp, text, self.rec.vocabulary.__getitem__, self.rec.blank)]
        except ValueError:
            margins = None
        return {**fit, "margins": margins}


def corpus_items(manifest, audio_root, ids=None, limit=0):
    import soundfile as sf
    rows = [json.loads(line) for line in Path(manifest).open(encoding="utf-8") if line.strip()]
    if ids:
        rows = [r for r in rows if any(i in r["id"] for i in ids)]
    for r in rows[: limit or None]:
        wave, rate = sf.read(Path(audio_root) / r["audio"], dtype="float32")
        yield {"id": r["id"], "text_id": r["text_id"], "voice": r["voice_id"][-4:], "block": r["block"],
               "category": r["category"], "status": r["status"], "reasons": r["review_reasons"]}, wave, rate, r["text"]


def clartts_items(limit=0):
    import io
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    with HfFileSystem().open(CLARTTS_TEST, "rb") as stream:
        table = pq.read_table(io.BytesIO(stream.read()))
    for row in table.to_pylist()[: limit or None]:
        yield {"id": row["file"], "voice": "human", "block": "clartts-human", "category": "classical",
               "status": "human", "reasons": []}, np.asarray(row["audio"], dtype=np.float32), \
            int(row["sampling_rate"]), row["text"]


def run_phones(args):
    judge = PhoneJudge()
    items = clartts_items(args.limit) if args.source == "clartts" else \
        corpus_items(args.manifest, args.audio_root, args.ids, args.limit)
    out = Path(args.out) / ("phones_human.jsonl" if args.source == "clartts" else "phones.jsonl")
    begun, done = time.time(), 0
    with out.open("w", encoding="utf-8") as stream:
        for meta, wave, rate, text in items:
            try:
                result = judge(wave, rate, text)
            except Exception as failure:  # noqa: BLE001 - recorded per clip
                result = {"error": repr(failure)}
            stream.write(json.dumps({**meta, **result}, ensure_ascii=False) + "\n")
            done += 1
            if done % 250 == 0:
                stream.flush()
                print(f"[phones] {done} {time.time() - begun:.0f}s", flush=True)
    print(f"[phones] done {done} -> {out} in {time.time() - begun:.0f}s", flush=True)


# ------------------------------------------------------------------- words

def run_relabel(args):
    """Which label does the audio say? For every clip whose text the contract repairs
    (text_contract.explicit_hamza_vowel), score the original and the repaired label on the
    same audio. A repaired label that fits better and passes the sheet's gap line relabels
    the clip for free; otherwise it needs a re-render."""
    from text_contract import explicit_hamza_vowel
    judge = PhoneJudge()
    out = Path(args.out) / "relabel.jsonl"
    done = 0
    with out.open("w", encoding="utf-8") as stream:
        for meta, wave, rate, text in corpus_items(args.manifest, args.audio_root, args.ids, args.limit):
            fixed = explicit_hamza_vowel(text)
            if fixed == text:
                continue
            fit = judge(wave, rate, text, rivals=[("repaired", fixed)])
            stream.write(json.dumps({**meta, "text": text, "repaired": fixed, "gap_pf": fit["gap_pf"],
                                     "gap_pf_repaired": fit["rival_gaps"]["repaired"]}, ensure_ascii=False) + "\n")
            done += 1
    print(f"[relabel] {done} clips -> {out}", flush=True)


# Fine phonetic contrasts the word judge cannot see and the free decoding is deaf to (the recogniser
# hears ص as س in 74% of HUMAN ص). Absolute values mean little; the teacher-vs-human distributions do.
CONTRASTS = {"sˤ": "s", "tˤ": "t", "dˤ": "d", "q": "k", "ħ": "h", "ʕ": "ʔ"}


def contrasts(lp, text, vocabulary, blank):
    """Per label phone of interest: margin of the written phone over its plain rival, and
    geminate length relative to the same consonant single in the clip. Plus: does the clip's
    first ʔ a (sentence-initial ال / hamza) fit better than a start without it?"""
    from tiny_voca.align import aligner_label, token_spans
    from tiny_voca.harakat import _log_likelihood, label_words
    from tiny_voca.text import PHONE_SET, VOWEL_SET, phonemize
    symbols = [x for x in phonemize(text).symbols if x in PHONE_SET]
    labels = [aligner_label(x) for x in symbols]
    ids = [vocabulary[n] for n in labels]
    spans = token_spans(lp, ids, blank)
    onsets = [a for a, _ in spans] + [lp.shape[0]]
    out = {"emphatic": [], "gem": [], "initial": None}
    for i, (sym, (first, last)) in enumerate(zip(symbols, spans)):
        base = sym[:-1] if sym.endswith("ː") and sym not in VOWEL_SET else sym
        if base in CONTRASTS:
            window = lp[max(first - 1, 0):last + 2]
            rival = aligner_label(CONTRASTS[base])
            out["emphatic"].append([base, round(float(window[:, vocabulary[aligner_label(base)]].max()
                                                       - window[:, vocabulary[rival]].max()), 3)])
        if sym.endswith("ː") and sym not in VOWEL_SET:
            out["gem"].append([base, i, onsets[i + 1] - onsets[i]])
    single = {}
    for sym, i in ((s_, i) for i, s_ in enumerate(symbols)):
        if not sym.endswith("ː") and sym not in VOWEL_SET:
            single.setdefault(sym, []).append(onsets[i + 1] - onsets[i])
    out["gem"] = [[b, length, float(np.median(single[b])) if b in single else None] for b, _, length in out["gem"]]
    if labels[:2] == ["ʔ", "a"] or labels[:2] == ["ʔ", "i"] or labels[:2] == ["ʔ", "u"]:
        names = ["<blank>"] + sorted({aligner_label(x) for x in PHONE_SET})
        cols = [blank] + [vocabulary[n] for n in names[1:]]
        sub = lp[:, cols]
        sub = sub - np.logaddexp.reduce(sub, axis=1, keepdims=True)
        index = {n: k for k, n in enumerate(names)}
        ref = label_words(text)[0]
        frames = sub.shape[0]
        out["initial"] = round((_log_likelihood(sub, [index[x] for x in ref])
                                - _log_likelihood(sub, [index[x] for x in ref[2:]])) / frames, 5)
    return out


# Which sound wins where the label says ض or ق? CONTRASTS asks only "the letter or its plain
# twin"; the card's "ض softened toward د" was never tested against ظ (ð here: the recogniser has
# no ðˤ) or ز, nor ق against glottal ʔ or ɡ (dialect readings). 2026-11-21.
RIVALS = {"dˤ": ("dˤ", "d", "ð", "z"), "q": ("q", "k", "ʔ", "ɡ")}


def rivals(lp, text, vocabulary, blank):
    from tiny_voca.align import aligner_label, token_spans
    from tiny_voca.text import PHONE_SET, VOWEL_SET, phonemize
    symbols = [x for x in phonemize(text).symbols if x in PHONE_SET]
    spans = token_spans(lp, [vocabulary[aligner_label(x)] for x in symbols], blank)
    out = []
    for sym, (first, last) in zip(symbols, spans):
        base = sym[:-1] if sym.endswith("ː") and sym not in VOWEL_SET else sym
        if base in RIVALS:
            window = lp[max(first - 1, 0):last + 2]
            scores = {r: round(float(window[:, vocabulary[r]].max()), 3) for r in RIVALS[base]}
            out.append([base, max(scores, key=scores.get), scores])
    return {"rivals": out}


def run_rivals(args):
    from tiny_voca.align import PhoneRecognizer
    rec = PhoneRecognizer(args.device, local_files_only=False)
    items = clartts_items(args.limit) if args.source == "clartts" else \
        corpus_items(args.manifest, args.audio_root, args.ids, args.limit)
    out = Path(args.out) / ("rivals_human.jsonl" if args.source == "clartts" else "rivals.jsonl")
    with out.open("w", encoding="utf-8") as stream:
        for meta, wave, rate, text in items:
            if args.source != "clartts" and not any(c in text for c in "ضق"):
                continue
            try:
                result = rivals(rec.log_probs(wave, rate), text, rec.vocabulary, rec.blank)
            except Exception as failure:  # noqa: BLE001 - recorded per clip
                result = {"error": repr(failure)}
            stream.write(json.dumps({**meta, **result}, ensure_ascii=False) + "\n")
            stream.flush()
    print(f"[rivals] -> {out}", flush=True)


# Tail completeness (2026-11-21, Abdullah: "sound is cutted ... add rule to forbid that"; VoxCPM
# upstream reports EOS firing before the last syllable ends). A complete clip decays into silence;
# a cut one still carries speech energy in its last frames. Pure signal measure: no recogniser.
TAIL_FRAME = 0.010


def tail(wave, rate):
    import numpy as np
    wave = wave if wave.ndim == 1 else wave.mean(axis=1)
    hop = int(rate * TAIL_FRAME)
    frames = wave[: len(wave) // hop * hop].reshape(-1, hop)
    db = 10 * np.log10((frames ** 2).mean(axis=1) + 1e-10)
    peak = float(np.percentile(db, 99))
    speech = np.nonzero(db > peak - 35)[0]
    last = int(speech[-1]) if len(speech) else 0
    return {"tail_silence_ms": round((len(db) - 1 - last) * TAIL_FRAME * 1000),
            "end_db_below_peak": round(peak - float(db[-3:].mean()), 1)}


def run_tail(args):
    items = clartts_items(args.limit) if args.source == "clartts" else \
        corpus_items(args.manifest, args.audio_root, args.ids, args.limit)
    out = Path(args.out) / ("tail_human.jsonl" if args.source == "clartts" else "tail.jsonl")
    with out.open("w", encoding="utf-8") as stream:
        for meta, wave, rate, text in items:
            stream.write(json.dumps({**meta, "text": text, **tail(wave, rate)}, ensure_ascii=False) + "\n")
    print(f"[tail] -> {out}", flush=True)


def tail_fit(lp, text, vocabulary, blank):
    """Content side of tail completeness: log-likelihood (nats, not per frame: a lost syllable is
    a fixed small region) of the full label minus the label without its last 1 / 2 phones. A clip
    that stopped a syllable early fits the shortened label as well or better (delta <= 0)."""
    from tiny_voca.align import aligner_label
    from tiny_voca.harakat import _log_likelihood, label_words
    from tiny_voca.text import PHONE_SET
    names = ["<blank>"] + sorted({aligner_label(x) for x in PHONE_SET})
    sub = lp[:, [blank] + [vocabulary[n] for n in names[1:]]]
    sub = sub - np.logaddexp.reduce(sub, axis=1, keepdims=True)
    index = {n: k for k, n in enumerate(names)}
    ref = [index[x] for x in label_words(text)[0]]
    full = _log_likelihood(sub, ref)
    return {"tail_drop1": round(full - _log_likelihood(sub, ref[:-1]), 2),
            "tail_drop2": round(full - _log_likelihood(sub, ref[:-2]), 2),
            "last_phones": label_words(text)[0][-3:]}


def run_tailfit(args):
    from tiny_voca.align import PhoneRecognizer
    rec = PhoneRecognizer(args.device, local_files_only=False)
    items = clartts_items(args.limit) if args.source == "clartts" else \
        corpus_items(args.manifest, args.audio_root, args.ids, args.limit)
    out = Path(args.out) / ("tailfit_human.jsonl" if args.source == "clartts" else "tailfit.jsonl")
    with out.open("w", encoding="utf-8") as stream:
        for meta, wave, rate, text in items:
            try:
                result = tail_fit(rec.log_probs(wave, rate), text, rec.vocabulary, rec.blank)
            except Exception as failure:  # noqa: BLE001 - recorded per clip
                result = {"error": repr(failure)}
            stream.write(json.dumps({**meta, "text": text, **result}, ensure_ascii=False) + "\n")
            stream.flush()
    print(f"[tailfit] -> {out}", flush=True)


def run_speaker(args):
    """Speaker similarity per clip (resemblyzer, the E18 scorer) against the clip's narrator sample;
    human: every ClArTTS clip against the first one (a single speaker - natural same-voice spread).
    Before 2026-11-21 it was only reported, so a clip whose voice drifted could ship."""
    import soundfile as sf
    from resemblyzer import VoiceEncoder
    from corpus_v2_report import speaker_similarity
    encoder = VoiceEncoder("cpu")
    voices = ROOT / "data/voices/voxcpm2"
    if args.source == "clartts":
        items = list(clartts_items(args.limit))
        refs = {"human": (items[0][1], items[0][2])}
        items = items[1:]
    else:
        items = corpus_items(args.manifest, args.audio_root, args.ids, args.limit)
        refs = {v: sf.read(voices / f"narrator-seed{v}.wav", dtype="float32") for v in ("7001", "7003")}
        refs = {v: (w if w.ndim == 1 else w.mean(axis=1), r) for v, (w, r) in refs.items()}
    out = Path(args.out) / ("speaker_human.jsonl" if args.source == "clartts" else "speaker.jsonl")
    with out.open("w", encoding="utf-8") as stream:
        for meta, wave, rate, text in items:
            wave = wave if wave.ndim == 1 else wave.mean(axis=1)
            sim = round(speaker_similarity(encoder, refs[meta["voice"]], (wave, rate)), 4)
            stream.write(json.dumps({**meta, "speaker_similarity": sim}, ensure_ascii=False) + "\n")
    print(f"[speaker] -> {out}", flush=True)


# Emphasis without the recogniser (it hears HUMAN ص as س 74% of the time): an emphatic consonant
# lowers F2 of the vowel beside it. CTC emissions are peaky, so the vowel is the stretch from the
# consonant's emission to the emission of the phone after the vowel; F2 is read on its middle half.
FORMANT_PAIRS = {"sˤ": "s", "tˤ": "t", "dˤ": "d", "s": "s", "t": "t", "d": "d"}
FRAME_S = 0.02                                                # wav2vec2 emission stride


def formants(lp, wave, rate, text, vocabulary, blank, ceiling=5000.0):
    import parselmouth
    from tiny_voca.align import aligner_label, token_spans
    from tiny_voca.text import PHONE_SET, VOWEL_SET, phonemize
    symbols = [x for x in phonemize(text).symbols if x in PHONE_SET]
    spans = token_spans(lp, [vocabulary[aligner_label(x)] for x in symbols], blank)
    track = parselmouth.Sound(wave.astype(np.float64), rate).to_formant_burg(maximum_formant=ceiling)
    out = []
    for i in range(len(symbols) - 2):
        cons, vowel = symbols[i], symbols[i + 1]
        base = cons[:-1] if cons.endswith("ː") else cons
        if base not in FORMANT_PAIRS or vowel not in VOWEL_SET:
            continue
        start, end = (spans[i][1] + 1) * FRAME_S, spans[i + 2][0] * FRAME_S
        if end - start < 0.04:
            continue
        times = np.linspace(start + (end - start) * 0.25, start + (end - start) * 0.75, 5)
        f2 = [track.get_value_at_time(2, t) for t in times]
        f2 = [x for x in f2 if x == x]
        if f2:
            out.append([base, vowel.rstrip("ː"), round(float(np.median(f2)))])
    return {"f2": out}


def run_formants(args):
    from tiny_voca.align import PhoneRecognizer
    rec = PhoneRecognizer(args.device, local_files_only=False)
    items = clartts_items(args.limit) if args.source == "clartts" else \
        corpus_items(args.manifest, args.audio_root, args.ids, args.limit)
    out = Path(args.out) / ("formants_human.jsonl" if args.source == "clartts" else "formants.jsonl")
    with out.open("w", encoding="utf-8") as stream:
        for meta, wave, rate, text in items:
            wave = wave if wave.ndim == 1 else wave.mean(axis=1)
            if args.source != "clartts" and not any(c in text for c in "صطض"):
                continue
            try:
                result = formants(rec.log_probs(wave, rate), wave, rate, text, rec.vocabulary, rec.blank)
            except Exception as failure:  # noqa: BLE001 - recorded per clip
                result = {"error": repr(failure)}
            stream.write(json.dumps({**meta, **result}, ensure_ascii=False) + "\n")
            stream.flush()
    print(f"[formants] -> {out}", flush=True)


def run_acoustic(args):
    """rivals + tail_fit + formants from ONE recogniser pass per clip (each alone recomputes the
    log-probs; on CPU that tripled a 1-hour run)."""
    from tiny_voca.align import PhoneRecognizer
    rec = PhoneRecognizer(args.device, local_files_only=False)
    items = clartts_items(args.limit) if args.source == "clartts" else \
        corpus_items(args.manifest, args.audio_root, args.ids, args.limit)
    out = Path(args.out) / ("acoustic_human.jsonl" if args.source == "clartts" else "acoustic.jsonl")
    done = set()
    if out.exists():                                   # resumable: a killed run keeps its lines
        done = {json.loads(line)["id"] for line in out.open(encoding="utf-8") if line.strip()}
    with out.open("a", encoding="utf-8") as stream:
        for meta, wave, rate, text in items:
            if meta["id"] in done:
                continue
            wave = wave if wave.ndim == 1 else wave.mean(axis=1)
            result = {}
            try:
                lp = rec.log_probs(wave, rate)
                for name, fn in (("rivals", lambda: rivals(lp, text, rec.vocabulary, rec.blank)),
                                 ("tail_fit", lambda: tail_fit(lp, text, rec.vocabulary, rec.blank)),
                                 ("formants", lambda: formants(lp, wave, rate, text, rec.vocabulary, rec.blank))):
                    try:
                        result.update(fn())
                    except Exception as failure:  # noqa: BLE001 - recorded per clip and measure
                        result[f"{name}_error"] = repr(failure)
            except Exception as failure:  # noqa: BLE001
                result = {"error": repr(failure)}
            stream.write(json.dumps({**meta, "text": text, **result}, ensure_ascii=False) + "\n")
            stream.flush()
    print(f"[acoustic] -> {out}", flush=True)


def run_contrasts(args):
    from tiny_voca.align import PhoneRecognizer
    rec = PhoneRecognizer("cuda", local_files_only=False)
    items = clartts_items(args.limit) if args.source == "clartts" else \
        corpus_items(args.manifest, args.audio_root, args.ids, args.limit)
    out = Path(args.out) / ("contrasts_human.jsonl" if args.source == "clartts" else "contrasts.jsonl")
    with out.open("w", encoding="utf-8") as stream:
        for meta, wave, rate, text in items:
            try:
                result = contrasts(rec.log_probs(wave, rate), text, rec.vocabulary, rec.blank)
            except Exception as failure:  # noqa: BLE001 - recorded per clip
                result = {"error": repr(failure)}
            stream.write(json.dumps({**meta, **result}, ensure_ascii=False) + "\n")
    print(f"[contrasts] -> {out}", flush=True)


def run_words(args):
    """Re-score the STORED transcripts with the fixed shared scorers (no GPU)."""
    from run_evals import digit_accuracy
    from tiny_voca.text import transcript_errors
    out = Path(args.out) / "words.jsonl"
    with out.open("w", encoding="utf-8") as stream:
        for line in Path(args.manifest).open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            w2, c2, how = transcript_errors(r["text"], r["asr_transcript"])
            digits = digit_accuracy(r["text"], r["asr_transcript"]) if r["category"] in DIGIT_KINDS else None
            if digits:
                digits["exact"] = digits["sequence"] == digits["transcribed"]
            stream.write(json.dumps({"id": r["id"], "wer": r["normalized_wer"], "wer2": round(w2, 4),
                                     "cer2": round(c2, 4), "reading": how, "digits2": digits},
                                    ensure_ascii=False) + "\n")
    print(f"[words] -> {out}")


def run_whisper(args):
    """Word-judge noise floor: the frozen scorer's Whisper call on HUMAN ClArTTS
    clips (correct text, professional reader). WER above 0.15 here is Whisper,
    not the speaker."""
    from math import gcd
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly
    from tiny_voca.text import transcript_errors
    asr = WhisperModel("large-v3-turbo", device="cuda", compute_type="int8_float16")
    out = Path(args.out) / "whisper_human.jsonl"
    with out.open("w", encoding="utf-8") as stream:
        for meta, wave, rate, text in clartts_items(args.limit):
            g = gcd(rate, 16000)
            audio = resample_poly(wave, 16000 // g, rate // g).astype(np.float32)
            segments, _ = asr.transcribe(audio, language="ar", beam_size=5, condition_on_previous_text=False)
            transcript = " ".join(s.text.strip() for s in segments)
            error, chars, _ = transcript_errors(text, transcript)
            stream.write(json.dumps({**meta, "text": text, "asr_transcript": transcript,
                                     "wer": round(error, 4), "cer": round(chars, 4)},
                                    ensure_ascii=False) + "\n")
    print(f"[whisper] -> {out}", flush=True)


# -------------------------------------------------------------------- lint

def lint_row(row, source_text=None):
    from text_contract import lint
    return lint(row["text"], row["category"], source_text)


def run_lint(args):
    sources = {}
    for name, prefix in (("course_moe.jsonl", "moe"), ("course_alam.jsonl", "alam")):
        path = ROOT / "work/corpus-v2" / name
        if path.exists():
            for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
                if line.strip():
                    row = json.loads(line)
                    sources[row.get("id", f"{prefix}-{index:04d}")] = row["text"]
    import build_corpus_v2
    for category, sentences in build_corpus_v2.WRITTEN_PROSE.items():
        for index, text in enumerate(sentences):
            sources[f"prose2-{category}-{index:03d}"] = text
    out = Path(args.out) / "lint.jsonl"
    with out.open("w", encoding="utf-8") as stream:
        for line in (ROOT / "data/text/corpus_v2.jsonl").open(encoding="utf-8"):
            row = json.loads(line)
            source = sources.get(row["id"])
            if source is not None and row.get("latin_terms"):
                source = None                     # alias substitution changes the skeleton on purpose
            stream.write(json.dumps({"id": row["id"], "block": row["block"], "category": row["category"],
                                     "issues": lint_row(row, source)}, ensure_ascii=False) + "\n")
    print(f"[lint] -> {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["phones", "words", "lint", "whisper", "relabel", "contrasts", "rivals", "tail", "tailfit", "speaker", "formants", "acoustic"])
    parser.add_argument("--source", choices=["corpus", "clartts"], default="corpus")
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--manifest", default=str(MANIFEST))
    parser.add_argument("--audio-root", default=str(AUDIO_ROOT))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--device", default="cuda", help="rivals stage: cpu runs it locally (no Modal spend)")
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    {"phones": run_phones, "words": run_words, "lint": run_lint, "whisper": run_whisper, "relabel": run_relabel, "contrasts": run_contrasts, "rivals": run_rivals, "tail": run_tail, "tailfit": run_tailfit, "speaker": run_speaker, "formants": run_formants, "acoustic": run_acoustic}[args.stage](args)


if __name__ == "__main__":
    main()
