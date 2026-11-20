"""Scoring harness for the WSP round-1 experiment (docs/wsp-round1.md).

One call scores one (model, seed) pair over the fixed eval set:

    rows = score_model(model, cases, seed=11, device="cuda", tools=tools)

Each row carries the pre-registered metrics: Whisper word error rate (decode
identical to ``run_evals.py``), digit accuracy, doubtful vowels, two speaker
cosines (resemblyzer: against the base render at the same seed and against the
ASC narrator reference), the spectral-flux agreement with the base render and
its transition-frame variant, synthesis timing, and the 256-d speaker embedding
(so the seed floor cosine(base 11, base 12) is computed later, from stored
vectors, without re-rendering). Everything here is a forward pass.

``open_tools`` loads Whisper, the phoneme recogniser and the speaker encoder
once per process; ``mel_flux`` is the shared metric implementation.
"""

import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 24000
SAMPLE_IDS = ("short-1", "medium-1", "numbers-1", "phone-1", "question-1", "arabic-1")


class Tools:
    """Whisper, the phoneme recogniser, the speaker encoder, narrator embedding."""

    def __init__(self, device="cuda", narrator_wav=None):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from faster_whisper import WhisperModel
        from tiny_voca.align import PhoneRecognizer
        self.whisper = WhisperModel("large-v3-turbo", device=device,
                                    compute_type="int8_float16" if device == "cuda" else "int8")
        self.recognizer = PhoneRecognizer(device, local_files_only=False)
        from resemblyzer import VoiceEncoder, preprocess_wav
        self.speaker = VoiceEncoder("cuda" if device == "cuda" else "cpu", verbose=False)
        self.narrator = self.speaker.embed_utterance(preprocess_wav(np.array(narrator_wav[0]), source_sr=narrator_wav[1])) \
            if narrator_wav else None


def mel_flux(wave, rate=RATE):
    """Frame-difference magnitude of the log-mel spectrogram, hop 256."""
    import librosa
    mel = librosa.feature.melspectrogram(y=wave.astype(np.float32), sr=rate, n_fft=1024, hop_length=256, n_mels=80)
    log = np.log(mel + 1e-6)
    return np.linalg.norm(np.diff(log, axis=1), axis=0)


def flux_agreement(base_wave, wave):
    """Pearson r of the flux trajectories, all frames and the top-decile (transition) frames."""
    a, b = mel_flux(base_wave), mel_flux(wave)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    if n < 12 or a.std() < 1e-9 or b.std() < 1e-9:
        return None, None
    whole = float(np.corrcoef(a, b)[0, 1])
    loud = np.argsort(a)[-max(12, n // 10):]          # the loudest decile of the base flux = transitions
    transitions = None
    if len(loud) >= 12 and a[loud].std() > 1e-9 and b[loud].std() > 1e-9:
        transitions = float(np.corrcoef(a[loud], b[loud])[0, 1])
    return round(whole, 4), round(transitions, 4) if transitions is not None else None


def score_model(model, cases, seed, device, tools, base_waves=None, narrator_wave=None, out_dir=None):
    """Score one model at one seed over ``cases``; returns rows (one dict per case)."""
    from jiwer import wer
    from scipy.signal import resample_poly
    from run_evals import digit_accuracy
    from tiny_voca.harakat import vowel_margins
    from tiny_voca.infer import speak_text
    from tiny_voca.text import scoring_text
    from resemblyzer import preprocess_wav
    import torch

    rows = []
    for index, case in enumerate(cases):
        started = time.perf_counter()
        wave = speak_text(model, case["text"], voice="M2", seed=seed)[0].detach().cpu().numpy().reshape(-1).astype(np.float32)
        synth = time.perf_counter() - started
        audio = round(len(wave) / RATE, 2)
        peak = float(np.max(np.abs(wave))) or 1.0
        if out_dir is not None and case["id"] in SAMPLE_IDS:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            sf.write(Path(out_dir) / f"{case['id']}.flac", wave * (0.95 / peak), RATE, subtype="PCM_16")
        segments, _ = tools.whisper.transcribe(resample_poly(wave, 2, 3).astype(np.float32), language="ar", beam_size=5,
                                               condition_on_previous_text=False)
        transcript = " ".join(segment.text.strip() for segment in segments)
        row = {"variant": model._wsp_variant, "seed": seed, "id": case["id"], "kind": case["kind"],
               "wer": round(float(wer(scoring_text(case["text"]), scoring_text(transcript) or "<empty>")), 4),
               "audio_seconds": audio, "synthesis_seconds": round(synth, 3)}
        if case["kind"] in ("phone", "order_id"):
            row["digits"] = digit_accuracy(case["text"], transcript)
        try:
            margins = vowel_margins(tools.recognizer.log_probs(wave, RATE), case["text"],
                                    tools.recognizer.vocabulary.__getitem__, tools.recognizer.blank)
            row["doubtful_vowels"] = sum(1 for m in margins if m[2] < -1.0)
            row["vowels"] = len(margins)
        except ValueError as failure:
            row["doubtful_vowels"], row["vowels"], row["margins_error"] = 0, 0, str(failure)
        embedding = tools.speaker.embed_utterance(preprocess_wav(wave, source_sr=RATE))
        row["embedding"] = [round(float(v), 5) for v in embedding]
        if tools.narrator is not None:
            row["cosine_narrator"] = round(float(embedding @ tools.narrator), 4)
        if base_waves is not None and case["id"] in base_waves:
            base_wave = base_waves[case["id"]]
            base_embedding = tools.speaker.embed_utterance(preprocess_wav(base_wave, source_sr=RATE))
            row["cosine_base"] = round(float(embedding @ base_embedding), 4)
            row["flux"], row["flux_transitions"] = flux_agreement(base_wave, wave)
        rows.append(row)
        print(f"[{model._wsp_variant} s{seed}] {row['id']}: wer {row['wer']} "
              f"doubtful {row['doubtful_vowels']}/{row['vowels']} {audio}s in {synth:.2f}s", flush=True)
        torch.cuda.synchronize() if device == "cuda" else None
    return rows


def _mean(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return round(float(np.mean(values)), 4) if values else None


def summarize(rows, variant, seed):
    """One variant's summary from its rows (mean WER, kinds, digits, judges, cosines, flux)."""
    group = [row for row in rows if row["variant"] == variant and row["seed"] == seed]
    if not group:
        return None
    digits = [row["digits"] for row in group if "digits" in row]
    kinds = {}
    for kind in sorted({row["kind"] for row in group}):
        part = [row for row in group if row["kind"] == kind]
        kinds[kind] = {"cases": len(part), "mean_wer": round(float(np.mean([r["wer"] for r in part])), 4),
                       "doubtful": sum(r["doubtful_vowels"] for r in part), "vowels": sum(r["vowels"] for r in part)}
    audio = sum(r["audio_seconds"] for r in group)
    return {
        "variant": variant, "seed": seed, "cases": len(group),
        "mean_wer": round(float(np.mean([r["wer"] for r in group])), 4),
        "kinds": kinds,
        "digits": {"expected": sum(d["expected"] for d in digits), "correct": sum(d["correct"] for d in digits)},
        "doubtful_share": round(sum(r["doubtful_vowels"] for r in group) / max(1, sum(r["vowels"] for r in group)), 4),
        "cosine_base": _mean(group, "cosine_base"), "cosine_narrator": _mean(group, "cosine_narrator"),
        "flux": _mean(group, "flux"), "flux_transitions": _mean(group, "flux_transitions"),
        "rtf": round(audio / max(sum(r["synthesis_seconds"] for r in group), 1e-6), 2),
    }
