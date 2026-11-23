"""Audio-free decisions from a clip's measured features (corpus score sheet).

``modal_corpus_v2._score_one`` used to compute the reasons inline, so no gate
could be tested without a GPU, a teacher and a Modal volume. Keeping the
decision here means a scored clip, a bad fixture and a re-gate all run through
the same code: a fixture that a gate must reject is just a feature dict.

The sheet stays the only source of thresholds. This module applies it; it does
not carry numbers of its own.
"""

from .harakat import DEFAULT_VOWEL_FLOOR, DIGIT_VOWEL_FLOOR

DEFAULT_FLOORS = {"default": DEFAULT_VOWEL_FLOOR, "course": DIGIT_VOWEL_FLOOR, "digits": DIGIT_VOWEL_FLOOR}


def _margin(m):
    return m if isinstance(m, (int, float)) else m[2]


def review_reasons(features, sheet):
    """Return ``(reasons, doubtful, pace_flag)`` for one scored clip.

    ``features`` holds measurements only: block, category, digit_row, has_latin,
    wer, cer, margins (numbers or [position, word, margin] rows), digits_accuracy,
    pace, voice_id, f0_median_hz, latin_hits, gap_pf, word_fails, mid_silence_s,
    clipped_ratio, flatness. No audio, no model, no I/O.
    """
    reasons = []
    floors = sheet.get("haraka_floor") or DEFAULT_FLOORS
    floor = floors["digits"] if features.get("digit_row") else floors.get(features["block"], floors["default"])
    doubtful = [m for m in (features.get("margins") or []) if _margin(m) < floor]
    if doubtful:
        reasons.append("haraka_mismatch")

    wer_max = sheet["wer_max"]
    if not isinstance(wer_max, (int, float)):
        wer_max = wer_max.get(features["block"], wer_max["default"])
    if features["wer"] > wer_max:
        reasons.append("asr_mismatch")
    if features["block"] == "course" and features["cer"] > sheet["cer_course_flag"]:
        reasons.append("cer_flag")

    digits = features.get("digits_accuracy")
    minimum = sheet.get("digits_min_accuracy", 1.0 if sheet.get("digits_exact") else 0.0)
    if digits is not None and digits < minimum:
        reasons.append("digit_mismatch")

    pace = features["pace"]
    low, high = ((sheet.get("pace_bands_by_voice") or {}).get(features.get("voice_id"))
                 or sheet["pace_bands"].get(features["block"], (10, 16)))
    pace_flag = None if features.get("has_latin") else ("slow" if pace < low else "fast" if pace > high else None)
    if pace_flag:
        reasons.append("pace_" + pace_flag)

    hits = features.get("latin_hits")
    if hits and not all(hits) and sheet.get("latin_term_gate", True):
        reasons.append("latin_term_missed")

    cap = sheet.get("gap_pf_max")
    if cap is not None and (features.get("gap_pf") is None or features["gap_pf"] > cap):
        reasons.append("label_misfit")
    cap = sheet.get("word_fails_max")
    if cap is not None and len(features.get("word_fails") or []) > cap:
        reasons.append("word_dropped")

    if features["mid_silence_s"] > sheet["mid_silence_max_s"]:
        reasons.append("mid_silence")
    if features["clipped_ratio"] > sheet["clipped_max_ratio"]:
        reasons.append("clipping")
    flatness = features.get("flatness")
    if flatness is not None and flatness > sheet["buzz_max_flatness"]:
        reasons.append("buzz")

    ref = (sheet.get("f0_ref_hz") or {}).get(features.get("voice_id"))
    median = features.get("f0_median_hz")
    if ref is not None and median is not None and abs(median - ref) > sheet["f0_tolerance_ratio"] * ref:
        reasons.append("f0_off")

    return reasons, doubtful, pace_flag
