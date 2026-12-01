"""Buzz meter for the E26 A/B (docs/training.md §9; docs/eval.md F7): one row per audio folder.

Two measures, each the median over clips with the 10th and 90th percentiles:

- ``hnr_high_db``: harmonicity of the 3.5-8 kHz band. Praat Hann band filter, then the mean
  cross-correlation HNR of the voiced frames (Praat's mean skips unvoiced frames). This is the
  measure that separated the voices on 2026-11-27: v1 eval set 6.4 dB, SILMA teacher 6.8,
  VoxCPM2 teacher 3.7, human ASC 4.2. Buzz = too much harmonic energy up high, so **lower is
  better**, down to the teacher and human range.
- ``flatness_1_4k``: spectral flatness of the 1-4 kHz band in pYIN-voiced frames (the meter the
  buzz handoff planned). Buzz = too little noise, so **higher is better**. Report-only: whole-band
  flatness did not separate v1 from a human voice.
- ``utmos`` (with ``--utmos``): predicted MOS, the same UTMOS22 strong model as the corpus scorer
  (tarepan/SpeechMOS v1.0.0, MIT), on the CPU. Higher is better. The E26 rule: arm B's must not be lower.

    python3 scripts/buzz_meter.py work/evals/student-v2a-7001 work/evals/student-v2b-7001 --utmos \\
        --output work/evals/buzz-ab.json

CPU only. Needs praat-parselmouth, librosa and soundfile.
"""

import argparse
import json
from pathlib import Path

import numpy as np

AUDIO = (".wav", ".flac")


def hnr_high(path, low=3500.0, high=8000.0):
    import parselmouth
    from parselmouth.praat import call
    sound = parselmouth.Sound(str(path))
    band = call(sound, "Filter (pass Hann band)", low, high, 100.0)
    harmonicity = call(band, "To Harmonicity (cc)", 0.01, 75.0, 0.1, 1.0)
    value = call(harmonicity, "Get mean", 0, 0)
    return None if value is None or not np.isfinite(value) else float(value)


def flatness_band(path, low=1000.0, high=4000.0, n_fft=1024, hop=256):
    import librosa
    import soundfile as sf
    wave, rate = sf.read(str(path), dtype="float32", always_2d=False)
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    _, voiced, _ = librosa.pyin(wave, fmin=60.0, fmax=400.0, sr=rate, frame_length=n_fft, hop_length=hop)
    power = np.abs(librosa.stft(wave, n_fft=n_fft, hop_length=hop)) ** 2
    frequencies = librosa.fft_frequencies(sr=rate, n_fft=n_fft)
    band = power[(frequencies >= low) & (frequencies <= high)] + 1e-12
    frames = min(band.shape[1], len(voiced))
    band, voiced = band[:, :frames], np.asarray(voiced[:frames], dtype=bool)
    if not voiced.any():
        return None
    flat = np.exp(np.mean(np.log(band), axis=0)) / np.mean(band, axis=0)
    return float(np.median(flat[voiced]))


_MOS = []


def utmos(path):
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    if not _MOS:
        _MOS.append(torch.hub.load("tarepan/SpeechMOS:v1.0.0", "utmos22_strong", trust_repo=True).eval())
    wave, rate = sf.read(str(path), dtype="float32", always_2d=False)
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    if rate != 24000:
        raise ValueError(f"{path}: expected 24 kHz, got {rate}")
    with torch.no_grad():
        return float(_MOS[0](torch.from_numpy(resample_poly(wave, 2, 3).astype(np.float32))[None], 16000).item())


def summary(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    p10, p50, p90 = np.percentile(values, [10, 50, 90])
    return {"median": round(float(p50), 4), "p10": round(float(p10), 4), "p90": round(float(p90), 4), "clips": len(values)}


def measure(folder, with_mos=False):
    clips = sorted(p for p in Path(folder).iterdir() if p.suffix in AUDIO)
    if not clips:
        raise SystemExit(f"{folder}: no .wav or .flac files")
    rows = [{"clip": p.name, "hnr_high_db": hnr_high(p), "flatness_1_4k": flatness_band(p),
             **({"utmos": utmos(p)} if with_mos else {})} for p in clips]
    result = {"folder": str(folder), "hnr_high_db": summary([r["hnr_high_db"] for r in rows]),
              "flatness_1_4k": summary([r["flatness_1_4k"] for r in rows]), "clips": rows}
    if with_mos:
        result["utmos"] = summary([r["utmos"] for r in rows])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--utmos", action="store_true", help="Also predict MOS (UTMOS22 strong, CPU)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = [measure(folder, args.utmos) for folder in args.folders]
    for result in results:
        print(json.dumps({key: result[key] for key in ("folder", "hnr_high_db", "flatness_1_4k", "utmos") if key in result}))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
