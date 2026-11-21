"""The text contract (docs/corpus-quality-design.md, A): checks a row's text must
pass before any GPU second is spent on it. Shared by the corpus builder (hard
gate) and the audit (report on an existing corpus).

Each rule names a fault found in corpus v2 round 1; a hit means the label the
rules front end makes from this text differs from any natural reading of it.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tiny_voca.text import scoring_text, strip_tashkeel  # noqa: E402

MARK = "ً-ْ"
RULES = {
    # normalize_marks once deleted the alif under a vowel and left the mark (اِشَادَ -> ًِشَادَ)
    "mark_at_word_start": re.compile(rf"(?:^|\s)[{MARK}]"),
    "mark_then_tanween": re.compile(r"[ً-ِ]ً"),
}
# Never written with a bare alif in MSA: a bare one means the hamza was dropped, and the
# front end then reads hamzat wasl (انْ -> label `n`, الَى -> `la`).
HAMZA_WORDS = {"الى", "ان", "انه", "انها", "او", "اذا", "اي", "امام", "اول", "اخر", "احد", "اكثر", "اهم", "ايضا",
               "اين", "الان", "اذ", "ام", "اب", "اخ", "اخت", "انت", "انا", "اما", "الا"}
# Not checkable from text: ال + bare alif (الِافْلَامِ, hamza dropped) is spelled like a real wasl word
# (الِاخْتِلَافِ). The audio judge (harakat.label_fit) sees it as an inserted ʔ + vowel.


_BARE_HAMZA_BELOW = re.compile(r"إ(?![\u064B-\u0652])")
_BARE_HAMZA_ABOVE = re.compile(r"أ(?![\u064B-\u0652])")


def explicit_hamza_vowel(text):
    """Write the kasra that hamza-below always carries (إنْ -> إِنْ, إلَى -> إِلَى).

    Writers and diacritizers leave it out because إ can only be read with i; the
    rules front end reads only written marks, so its label had no vowel there
    (ʔ n for إنْ) while every reader says ʔin: 87 rows of corpus v2 round 1.
    Letters do not change. (Front end v3 should read إ as ʔi itself.)"""
    return _BARE_HAMZA_BELOW.sub("إِ", text)


_MARKS = set(chr(code) for code in range(0x064B, 0x0653))
_SILENT_FINALS = set("اوىي")            # long-vowel letters and alif maqsura carry no mark
_PAUSE = ".,،؟?!:;"
# Spelled digits are read one at a time, each pausal: "خَمْسَة سِتَّة" is right without final marks.
_DIGIT_WORDS = {"صفر", "واحد", "اثنان", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة"}


def unmarked_finals(text):
    """Mid-sentence words whose last letter has no mark at all (يُمْكِنُك, قَلْبَك): the reader must
    pick a vowel (ka or ki) that the label does not have. A word before punctuation is a pause
    (sukun is right there) and the last word is pausal."""
    words = text.split()
    out = []
    for index, word in enumerate(words[:-1]):
        if word[-1] in _PAUSE:
            continue
        last = word[-1]
        if last in _MARKS or last in _SILENT_FINALS or not ("\u0621" <= last <= "\u064A"):
            continue
        bare = strip_tashkeel(word).lstrip("و").replace("ٱ", "ا").replace("اِ", "ا")
        if strip_tashkeel(word) in _DIGIT_WORDS or bare in _DIGIT_WORDS:
            continue
        out.append(word)
    return out


def lint(text, category, source=None, authored=None):
    """Names of the contract rules ``text`` breaks ([] = renderable).

    ``source``: the text before diacritization, when there was one; the
    diacritized text must keep its letters (only marks may be added). ``authored``: the text as
    written, before the front end spelled its numbers out; the final-vowel rule reads it, because
    the front end's own number and letter-name readings are pausal by convention."""
    issues = [name for name, rule in RULES.items() if rule.search(text)]
    if _BARE_HAMZA_BELOW.search(text) or _BARE_HAMZA_ABOVE.search(text):
        issues.append("hamza_vowel_missing")     # أ alone can be a or u: unreadable; إ: run explicit_hamza_vowel
    if unmarked_finals(authored if authored is not None else text):
        issues.append("final_vowel_missing")
    if category != "phonics" and any(len(strip_tashkeel(w).strip(_PAUSE)) == 1 and strip_tashkeel(w).strip(_PAUSE) not in "وب"
                                     for w in text.split()):
        issues.append("isolated_letter")          # exam numbering left in the text (س 20, ج)
    if any(w.strip("،,.؟?!:;") in HAMZA_WORDS for w in strip_tashkeel(text).split()):
        issues.append("hamza_dropped")
    if category == "question" and not re.search(r"[؟?]", text):
        issues.append("question_mark_lost")
    if category == "exclaim" and "!" not in text:
        issues.append("exclamation_lost")
    if source is not None and _skeleton(source) != _skeleton(text):
        issues.append("skeleton_changed")
    return issues


def _skeleton(text):
    # hamza seats fold in scoring_text, so a restored seat (ا -> أ) is not a change
    return scoring_text(text).split()
