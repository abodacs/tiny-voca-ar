"""Measure where the recogniser's CTC emissions sit inside an Arabic phone. Local, CPU only.

The offset ``AlignmentSettings.onset_offset_seconds`` was measured on English-era voices; the
onset is language-dependent (a Portuguese re-calibration measured -12 ms against the -19 ms
English value, with pauses unmoved and phoneme durations shifting 1-3 ms). This script repeats
that measurement for Arabic, whose voiceless set differs: no /p/, and the emphatics map onto the
recogniser's own labels (sˤ -> "s̪", tˤ -> "t̪", x -> "χ").

For phone transitions that must flip the pitch tracker's voicing (vowel -> voiceless consonant,
voiceless consonant -> vowel), compare the time of the flip with the START of the next phone's
first emission frame. Measure only: this script never edits the constant.

    PYTHONPATH=src python3 scripts/calibrate_aligner_timing_ar.py \
        --manifest work/corpus-v2/r2/scored.jsonl --audio-root work/corpus-v2/r2 \
        --count 800 --output work/corpus-v2/audit/aligner_onset_ar.json

    # or against a prepared acoustic feature split (same interface as the English script)
    PYTHONPATH=src python3 scripts/calibrate_aligner_timing_ar.py \
        --features work/corpus-v2/features --split validation

Decision rule (docs/training.md §17, part 1): a suggestion within +/-5 ms of -19 ms keeps the constant;
beyond that Abdullah decides. Adopt BEFORE the v2 annotation run: AlignmentSettings.to_dict() is
embedded in the annotation identity, so adopting later forces a re-annotate.
"""

import argparse
import collections
import json
from pathlib import Path
import numpy as np
import torch

from tiny_voca.align import ALIGNER_RATE, ALIGNER_STRIDE, AlignmentSettings, PhoneRecognizer, token_spans
from tiny_voca.config import Config
from tiny_voca.text import PHONE_SET, VOWEL_SET, phonemize

# Arabic voiceless obstruents: fricatives and stops. Voiced fricatives (ð z ɣ ðˤ) are excluded
# because they do not flip the pitch tracker. No /p/ exists in the inventory.
FRICATIVES = {"f", "θ", "s", "ʃ", "sˤ", "x", "ħ", "h"}
STOPS = {"t", "k", "q", "ʔ", "tˤ"}


def audio_rows(args, config):
    """Rows from a scored-style manifest, plus the waveform and voicing flags of each clip."""
    import soundfile as sf
    from tiny_voca.prepare import extract
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.split:
        rows = [r for r in rows if r.get("split") == args.split]
    if args.speaker_column:
        rows = [r for r in rows if str(r.get(args.speaker_column, "")).endswith(args.speaker_column_suffix)]
    # Balanced round-robin over voices so one narrator cannot dominate the median.
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row.get("voice_id", row.get("speaker"))].append(row)
    order, offset = [], 0
    while len(order) < min(len(rows), args.count):
        for voice in sorted(groups):
            if offset < len(groups[voice]) and len(order) < args.count:
                order.append(groups[voice][offset])
        offset += 1
        if offset > max(len(v) for v in groups.values()):
            break
    for row in order:
        wave, rate = sf.read(args.audio_root / row["audio"], dtype="float32")
        if rate != config.sample_rate:
            raise ValueError(f"{row['id']}: expected {config.sample_rate} Hz, got {rate}")
        sample = extract(wave, config)          # same voicing convention the annotation layer uses
        yield row, sample["wave"].numpy(), sample["prosody"][:, 1].numpy() > 0.5


def feature_rows(args, config):
    """Rows from a prepared acoustic feature split: <split>.jsonl plus one .pt per row."""
    rows = [json.loads(line) for line in (args.features / (args.split + ".jsonl")).read_text(encoding="utf-8").splitlines()
            if line.strip()][:args.count]
    for row in rows:
        stored = torch.load(args.features / row["path"], map_location="cpu", weights_only=True)
        yield row, stored["wave"].numpy(), stored["prosody"][:, 1].numpy() > 0.5


def repaired_voicing(voiced, spans, names, guard):
    """Option (b): a vowel is voiced by definition, so mark vowel interiors voiced.

    The same repair the trainer already applies to its labels (`data.py`). Only the interior of
    each vowel is repaired, `guard` frames in from both edges: the edge frames are exactly where
    the measured flip lives, so repairing them would place the flip on the emission boundary and
    make the measurement measure itself.
    """
    repaired = voiced.copy()
    for (first, last), name in zip(spans, names):
        if name in VOWEL_SET and last - first > 2 * guard:
            repaired[first + guard:last - guard + 1] = True
    return repaired


def transitions(rows, recognizer, config, log=print, vowel_guard=0):
    """``(voice, kind) -> [signed seconds from the next onset to the voicing flip]``."""
    offsets, runs = collections.defaultdict(list), collections.Counter()
    for index, (row, wave, voiced) in enumerate(rows):
        symbols = phonemize(row["text"]).symbols
        position = [i for i, s in enumerate(symbols) if s in PHONE_SET]
        names = [symbols[i] for i in position]
        log_probs = recognizer.log_probs(wave, config.sample_rate)
        spans = token_spans(log_probs, [recognizer.label(s) for s in names], recognizer.blank)
        runs.update(last - first + 1 for first, last in spans)
        if vowel_guard:
            voiced = repaired_voicing(voiced, spans, names, vowel_guard)
        flips = [(f, bool(voiced[f - 1])) for f in range(1, len(voiced)) if voiced[f - 1] != voiced[f]]
        for k in range(len(names) - 1):
            if position[k + 1] != position[k] + 1:
                continue                                # a pause-capable token lies between them
            a, b = names[k], names[k + 1]
            if a in VOWEL_SET and b in FRICATIVES:
                kind, before = "vowel>fricative", True
            elif a in VOWEL_SET and b in STOPS:
                kind, before = "vowel>stop", True
            elif a in FRICATIVES and b in VOWEL_SET:
                kind, before = "fricative>vowel", False
            elif a in STOPS and b in VOWEL_SET:
                kind, before = "stop>vowel", False
            else:
                continue
            emission = spans[k + 1][0] * ALIGNER_STRIDE / ALIGNER_RATE
            times = [(f - 0.5) * config.hop / config.sample_rate - emission for f, was_voiced in flips if was_voiced == before]
            near = [t for t in times if abs(t) < 0.15]
            offsets[(str(row.get("voice_id", row.get("speaker"))), kind)].append(min(near, key=abs) if near else None)
        if (index + 1) % 25 == 0:
            log(json.dumps({"done": index + 1}), flush=True)
    return offsets, runs


def summarize(offsets, config):
    report = {"transitions": {}}
    for (voice, kind), values in sorted(offsets.items()):
        found = np.array([v for v in values if v is not None]) * 1000
        if not len(found):
            continue
        report["transitions"][f"{voice} {kind}"] = {
            "count": len(values), "flip_found": round(len(found) / len(values), 3),
            "median_ms": round(float(np.median(found)), 1), "mean_ms": round(float(found.mean()), 1),
            "std_ms": round(float(found.std()), 1),
            "within_11ms_of_median": round(float((np.abs(found - np.median(found)) <= 11).mean()), 3),
            "within_22ms_of_median": round(float((np.abs(found - np.median(found)) <= 22).mean()), 3)}
    # Per-speaker medians first, then their mean: one narrator cannot drag the suggestion.
    per_voice = collections.defaultdict(list)
    for key, row in report["transitions"].items():
        if key.split(" ", 1)[1] in ("vowel>fricative", "fricative>vowel"):
            per_voice[key.split(" ", 1)[0]].append(row["median_ms"])
    if per_voice:
        report["per_voice_onset_ms"] = {v: round(float(np.mean(x)), 1) for v, x in sorted(per_voice.items())}
        report["suggested_onset_offset_seconds"] = round(float(np.mean(list(report["per_voice_onset_ms"].values()))) / 1000, 4)
    else:
        report["suggested_onset_offset_seconds"] = None
    return report


def compare(rows, recognizer, config, measured, current=-0.019, count=60, log=print):
    """Re-run the aligner at the current and the measured offset; report what actually moves."""
    from tiny_voca.align import align_utterance
    from tiny_voca.text import Phonemized, SYMBOL_TO_ID
    current_settings = AlignmentSettings(onset_offset_seconds=current)
    measured_settings = AlignmentSettings(onset_offset_seconds=measured)
    deltas = collections.defaultdict(list)
    same_durations = same_pauses = compared = 0
    for row, wave, voiced in list(rows)[:count]:
        phonemized = phonemize(row["text"])
        try:
            a, _ = align_utterance(recognizer, phonemized, wave, voiced, config, current_settings)
            b, _ = align_utterance(recognizer, phonemized, wave, voiced, config, measured_settings)
        except ValueError:
            continue
        a, b = np.asarray(a), np.asarray(b)          # durations per token, as a list from the aligner
        if a.shape != b.shape:
            continue
        compared += 1
        pa, pb = a != 0, b != 0
        same_pauses += int(bool((pa == pb).all()))
        phones = [s for s in phonemized.symbols if s in PHONE_SET]
        same_durations += int(bool((a == b).all()))
        for symbol, before, after in zip(phones, a, b):
            deltas[symbol].append(float(after) - float(before))
    report = {"compared": compared, "durations_identical": same_durations, "pause_pattern_identical": same_pauses,
              "per_phone_frame_delta": {k: {"mean": round(float(np.mean(v)), 4), "abs_mean": round(float(np.abs(v).mean()), 4)}
                                        for k, v in sorted(deltas.items()) if np.abs(v).any()}}
    allv = np.array([d for v in deltas.values() for d in v])
    report["mean_abs_frame_delta"] = round(float(np.abs(allv).mean()), 4) if allv.size else None
    report["mean_abs_ms_delta"] = round(report["mean_abs_frame_delta"] * config.hop / config.sample_rate * 1000, 2) if allv.size else None
    log(json.dumps({"compare": report}, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, help="Prepared acoustic feature directory (with <split>.jsonl)")
    parser.add_argument("--manifest", type=Path, help="Scored-style JSONL with text, audio, voice_id, split")
    parser.add_argument("--audio-root", type=Path, default=Path("."), help="Prefix for the manifest's audio paths")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--count", type=int, default=800)
    parser.add_argument("--speaker-column", default="", help="Keep rows whose speaker ends with this (e.g. 7001)")
    parser.add_argument("--speaker-column-suffix", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("work/corpus-v2/audit/aligner_onset_ar.json"))
    parser.add_argument("--compare-offsets", action="store_true", help="Also run both offsets and report the deltas")
    parser.add_argument("--compare-count", type=int, default=60)
    parser.add_argument("--vowel-guard", type=int, default=0,
                        help="Repair vowel interiors as voiced, this many frames in from each edge (0 = off, "
                             "the default English-era probe; 2-3 is the trainer's own repair)")
    args = parser.parse_args()
    if not args.features and not args.manifest:
        parser.error("pass --features (prepared split) or --manifest (audio + text rows)")
    c = Config()
    recognizer = PhoneRecognizer(args.device)
    source = feature_rows(args, c) if args.features else audio_rows(args, c)
    rows = list(source)
    if not rows:
        raise SystemExit("no rows selected")
    offsets, runs = transitions([(r[0], r[1], r[2]) for r in rows], recognizer, c, vowel_guard=args.vowel_guard)
    report = summarize(offsets, c)
    report["utterances"] = len(rows)
    report["emission_run_lengths"] = dict(sorted(runs.items()))
    report["source"] = str(args.features or args.manifest)
    report["split"] = args.split
    report["vowel_guard"] = args.vowel_guard
    report["current_onset_offset_seconds"] = AlignmentSettings.onset_offset_seconds
    report["within_5ms_of_current"] = (report["suggested_onset_offset_seconds"] is not None and
                                       abs(report["suggested_onset_offset_seconds"] - AlignmentSettings.onset_offset_seconds) <= 0.005)
    if args.compare_offsets and report["suggested_onset_offset_seconds"] is not None:
        report["comparison"] = compare(rows, recognizer, c, report["suggested_onset_offset_seconds"], count=args.compare_count)
    print(json.dumps(report, indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
