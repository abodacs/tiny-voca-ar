"""How a clip sounds, in numbers the word and vowel checks do not give: pace, pitch movement, level, silence.

Added after release v0.1.0 passed every gate while speaking 45% slower than a human reader
(docs/retro-2026-11-18-release-v0.1.0.md). Needs librosa (the ``evaluate`` extra).
"""

import numpy as np

from .text import phonemize

TOP_DB = 35             # below the peak by this much counts as silence at the edges


def sound_measures(wave, rate, text):
    """``wave``: mono float array. ``text``: what was read (diacritized, as given to the model).

    phones_per_second is over the speech between the edge silences, so clip padding does not count.
    f0_spread_semitones is the standard deviation of pitch around its median, over voiced frames.
    """
    import librosa
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    _, (start, end) = librosa.effects.trim(wave, top_db=TOP_DB)
    speech = max(end - start, 1) / rate
    f0, voiced, _ = librosa.pyin(wave[start:end], fmin=60, fmax=400, sr=rate, frame_length=2048)
    f0 = f0[voiced & np.isfinite(f0)]
    spread = float(np.std(12 * np.log2(f0 / np.median(f0)))) if len(f0) > 10 else None
    rms = float(np.sqrt(np.mean(wave[start:end] ** 2))) or 1e-9
    return {"phones_per_second": round(len(phonemize(text)) / speech, 2),
            "f0_spread_semitones": None if spread is None else round(spread, 2),
            "f0_median_hz": round(float(np.median(f0)), 1) if len(f0) else None,
            "voiced_share": round(float(np.mean(voiced)), 3) if len(voiced) else None,
            "speech_rms_dbfs": round(20 * float(np.log10(rms)), 1),
            "lead_silence_seconds": round(start / rate, 3), "trail_silence_seconds": round((len(wave) - end) / rate, 3)}


def summarize(rows):
    """Medians of the measures over many clips."""
    keys = ("phones_per_second", "f0_spread_semitones", "f0_median_hz", "voiced_share", "speech_rms_dbfs",
            "lead_silence_seconds", "trail_silence_seconds")
    return {key: round(float(np.median([r[key] for r in rows if r.get(key) is not None])), 2) for key in keys
            if any(r.get(key) is not None for r in rows)} | {"clips": len(rows)}
