"""Harakat check: does a recording say what the marks say? (Gates H2 and H3.)

Words that share their letters and differ only in tashkeel are grouped. A
recording of one of them is scored against the phonemes of every word in its
group with the phoneme recogniser used for alignment; it passes when its own
spelling scores best. A teacher or a model that ignores the marks fails here
even when a speech recogniser, which writes no tashkeel, sees nothing wrong.

Limits. The recogniser has no labels for doubled consonants and merges ظ with
ذ, so two words that differ only by a shadda get the same labels. Such pairs
are reported as ``undecidable``, never as passed: a listener has to judge them.
"""

import numpy as np

from .align import aligner_label
from .text import PHONE_SET, phonemize, strip_tashkeel

# Each group: the same letters, different marks. Checked by tests/test_harakat.py.
GROUPS = (
    ("كَتَبَ", "كُتِبَ", "كُتُبٌ", "كَتَّبَ"),
    ("عَلِمَ", "عُلِمَ", "عَلَّمَ", "عِلْمٌ", "عَلَمٌ"),
    ("دَرَسَ", "دُرِسَ", "دَرَّسَ", "دَرْسٌ"),
    ("مَلِكٌ", "مُلْكٌ", "مَلَكَ"),
    ("قَدِمَ", "قَدَّمَ", "قَدَمٌ", "قِدَمٌ"),
    ("شَعَرَ", "شَعْرٌ", "شِعْرٌ"),
    ("حَمَلَ", "حُمِلَ", "حِمْلٌ", "حَمَّلَ"),
    ("فَهِمَ", "فُهِمَ", "فَهَّمَ", "فَهْمٌ"),
    ("سَلِمَ", "سَلَّمَ", "سُلَّمٌ", "سِلْمٌ"),
    ("خَلَقَ", "خُلِقَ", "خُلُقٌ", "خَلْقٌ"),
    ("عَقَدَ", "عَقْدٌ", "عِقْدٌ"),
    ("نَصَرَ", "نُصِرَ", "نَصْرٌ"),
    ("كَسَرَ", "كُسِرَ", "كَسَّرَ", "كَسْرٌ"),
    ("رَجُلٌ", "رِجْلٌ"),
    ("حُبٌّ", "حَبٌّ"),
    ("جَدٌّ", "جِدٌّ"),
    ("بَرٌّ", "بِرٌّ", "بُرٌّ"),
    ("مُعَلِّمٌ", "مُعَلَّمٌ"),
    ("مُدَرِّسٌ", "مُدَرَّسٌ"),
    ("مُرْسِلٌ", "مُرْسَلٌ"),
    ("يَكْتُبُ", "يُكْتَبُ"),
    ("يَعْلَمُ", "يُعْلَمُ", "يُعَلِّمُ"),
    ("ذَهَبَ", "ذَهَبٌ"),
    ("حَسَنٌ", "حُسْنٌ", "حَسَّنَ"),
    ("قَبْلَ", "قَبِلَ", "قَبَّلَ"),
    ("بَعْدَ", "بُعْدٌ", "بَعُدَ"),
    ("عَدَدٌ", "عَدَّدَ"),
    ("ظَهَرَ", "ظَهْرٌ", "ظُهْرٌ"),
    ("صَدَقَ", "صِدْقٌ", "صَدَّقَ"),
    ("نَظَرَ", "نَظَرٌ", "نَظَّرَ", "نُظِرَ"),
)
# Words that differ in one consonant or one vowel length, the pairs Arabic is known for: plain and emphatic,
# the throat sounds, qaf and kaf, short and long. Same check, other question: are the sounds themselves right?
SOUND_GROUPS = (
    ("سَيْفٌ", "صَيْفٌ"), ("سَارَ", "صَارَ"), ("تِينٌ", "طِينٌ"), ("دَرْبٌ", "ضَرْبٌ"), ("ذَلَّ", "ظَلَّ"),
    ("قَلْبٌ", "كَلْبٌ"), ("عَلِيمٌ", "أَلِيمٌ"), ("حَرَمٌ", "هَرَمٌ"), ("خَيْرٌ", "غَيْرٌ"), ("جَمَلٌ", "جَمَالٌ"),
    ("كَتَبَ", "كَاتَبَ"), ("عَالِمٌ", "عَلِمَ"),
)
# The word is read inside a short sentence, not alone: a teacher reads single
# words badly, and in a sentence the ending is spoken instead of dropped.
CARRIER = "قَالَ {} أَمْسِ."


def labels_of(text):
    """Recogniser label names of the phonemes of ``text``, in order."""
    return tuple(aligner_label(s) for s in phonemize(text).symbols if s in PHONE_SET)


def ctc_log_likelihood(log_probs, labels, blank=0):
    """Log probability that the frames spell ``labels`` (CTC forward pass,
    summed over all alignments). ``log_probs`` is ``[frames, classes]``."""
    count = len(labels)
    if count < 1:
        raise ValueError("no labels to score")
    extended = np.full(2 * count + 1, blank, dtype=np.int64)
    extended[1::2] = labels
    skip = np.zeros(len(extended), dtype=bool)
    skip[3::2] = extended[3::2] != extended[1:-2:2]
    alpha = np.full(len(extended), -np.inf)
    alpha[0], alpha[1] = log_probs[0, blank], log_probs[0, extended[1]]
    for t in range(1, log_probs.shape[0]):
        one = np.concatenate(([-np.inf], alpha[:-1]))
        two = np.concatenate(([-np.inf, -np.inf], alpha[:-2]))
        two[~skip] = -np.inf
        alpha = np.logaddexp(np.logaddexp(alpha, one), two) + log_probs[t, extended]
    return float(np.logaddexp(alpha[-1], alpha[-2]))


def judge(log_probs, text, rivals, label_id, blank=0):
    """Compare a recording of ``text`` with its ``rivals`` (same letters, other marks).

    ``label_id`` maps a label name to the recogniser's class index. Returns
    ``{"verdict": "pass" | "fail" | "undecidable", "margin", "heard"}``:
    ``margin`` is the log-likelihood lead of the written text over the best
    rival that the recogniser can tell apart; ``heard`` is the best-scoring text.
    """
    own = labels_of(text)
    scores = {text: ctc_log_likelihood(log_probs, [label_id(name) for name in own], blank)}
    for rival in rivals:
        names = labels_of(rival)
        if names != own:
            scores[rival] = ctc_log_likelihood(log_probs, [label_id(name) for name in names], blank)
    if len(scores) == 1:
        return {"verdict": "undecidable", "margin": None, "heard": text}
    best_rival = max(score for candidate, score in scores.items() if candidate != text)
    heard = max(scores, key=scores.get)
    return {"verdict": "pass" if heard == text else "fail", "margin": round(scores[text] - best_rival, 3), "heard": heard}


VOWEL_RIVALS = {"a": ("i", "u"), "i": ("a", "u"), "u": ("a", "i"), "aː": ("iː", "uː"), "iː": ("aː", "uː"), "uː": ("aː", "iː")}


def vowel_margins(log_probs, text, label_id, blank=0):
    """For every vowel of ``text``: how much better the recording fits it than
    the other vowels of the same length, in log probability. A negative value
    means the recogniser heard another vowel there, which is what a misread
    haraka looks like when no rival spelling is known. Works on any sentence.

    Returns ``[(position among the phonemes, vowel, margin), ...]``. The score
    of a vowel is its best frame inside the stretch that the forced alignment
    gives it, widened by one frame on each side.
    """
    from .align import token_spans
    names = labels_of(text)
    spans = token_spans(log_probs, [label_id(name) for name in names], blank)
    result = []
    for position, (name, (first, last)) in enumerate(zip(names, spans)):
        if name not in VOWEL_RIVALS:
            continue
        window = log_probs[max(first - 1, 0):last + 2]
        own = float(window[:, label_id(name)].max())
        rival = max(float(window[:, label_id(other)].max()) for other in VOWEL_RIVALS[name])
        result.append((position, name, round(own - rival, 3)))
    return result


def cases(carrier=CARRIER, groups=None, prefix="h"):
    """Every word of every group as ``{"id", "word", "text", "rivals"}`` with
    the texts already inside the carrier sentence. ``groups`` defaults to the
    harakat pairs; pass ``SOUND_GROUPS`` (and another ``prefix``) for the sounds."""
    rows = []
    for group_index, group in enumerate(GROUPS if groups is None else groups):
        for word_index, word in enumerate(group):
            rows.append({"id": f"{prefix}{group_index:02d}-{word_index}", "word": word, "text": carrier.format(word),
                         "rivals": [carrier.format(other) for other in group if other != word]})
    return rows


def decidable_share():
    """Share of the cases the recogniser can judge at all (the rest need a listener)."""
    rows = cases()
    judged = sum(1 for row in rows if any(labels_of(rival) != labels_of(row["text"]) for rival in row["rivals"]))
    return judged, len(rows)


def skeleton(word):
    return strip_tashkeel(word)
