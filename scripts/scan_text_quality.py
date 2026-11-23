"""Quality scan beyond the hard gates: similar endings, typos, wrong-haraka candidates.

check_written_r3.py gates structure (mark ratio, contract lint, 8-word dups, leaks).
This scan covers what those gates miss:

- similar endings: last 1/2/3 words repeated across many sentences (per file and
  cross-file), and 4-word suffix groups — the TTS-prosody monotony class;
- typos: adjacent repeated words, spacing, stray control/tatweel chars, Latin
  punctuation, and a small curated misspelling list (bare-form match);
- wrong-haraka candidates: mark order on tanween+alef (اً), marks on a bare alef,
  bad double-mark combos (sukun+X, vowel+vowel, vowel+tanween), a mark after a
  non-letter, and the article + sun letter missing its shadda (الْرِمَلِ class);
- skeleton stamps: الممَدّ/المُتَتَالِي family density (the known polish item).

Report only by default — nothing is fixed here, and the exit status is always 0.
Fixes go through line-index edits, then the hard gates re-run. ``--strict`` turns
the hard classes (typo, haraka) into a gate: exit 1 on any hit. Informational
classes (hamzat wasl, endings, stamps) never fail it.

    python3 scripts/scan_text_quality.py data/text/written_r3/*.txt data/text/written_r3_hold/*.txt
    python3 scripts/scan_text_quality.py --strict data/text/written_r3/*.txt   # CI gate
"""

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from tiny_voca.text import strip_tashkeel  # noqa: E402

FATHA, DAMMA, KASRA = "\u064E", "\u064F", "\u0650"
FATHATAN, DAMMATAN, KASRATAN = "\u064B", "\u064C", "\u064D"
SHADDA, SUKUN = "\u0651", "\u0652"
TANWEEN = {FATHATAN, DAMMATAN, KASRATAN}
VOWELS = {FATHA, DAMMA, KASRA}
MARKS = TANWEEN | VOWELS | {SHADDA, SUKUN}
SUN = set("تثدذرزسشصضطظلن")
PUNCT = "،,.؟!«»\"():؛"

CURATED_TYPOS = {  # bare form -> note
    "هذة": "should be هذه",
    "لاكن": "should be لكنّ",
    "شئ": "should be شيء",
    "شىء": "should be شيء",
    "ايضا": "should be أَيْضًا",
    "لاكنه": "should be لكنّه",
    "لكين": "should be لكنّ",
}

ALEF_MARK = re.compile(f"\u0627[{FATHA}{DAMMA}{SUKUN}]")       # اَ اُ اْ — اِ is hamzat wasl, left alone
WASL_ALEF = re.compile(f"\u0627[{KASRA}]")
MARK_SEQ = re.compile(f"[{FATHATAN}{DAMMATAN}{KASRATAN}{FATHA}{DAMMA}{KASRA}{SHADDA}{SUKUN}]+")
MARK_AFTER_NON_LETTER = re.compile(f"(?:^|[\\s{re.escape(PUNCT)}])[{FATHATAN}{DAMMATAN}{KASRATAN}{FATHA}{DAMMA}{KASRA}{SHADDA}{SUKUN}]")
REPEAT_WORD = re.compile(r"(?<!\S)(\S+) \1(?=\s|$)")
ARTICLE = re.compile(f'(?:^|[\\s{re.escape(PUNCT)}«]|[وفبك])اَ?ل(ْ)?([{ "".join(SUN)}])')
ART_LAM_VOWEL = re.compile(f"(?:^|[\\s{re.escape(PUNCT)}«])اَ?ل[{FATHA}{DAMMA}{KASRA}]ا[{FATHA}{DAMMA}{KASRA}]")
CTRL = re.compile("[\u200b-\u200f\u061c\u0640]")   # zero-width + tatweel
LATIN_PUNCT = re.compile(r"[;]")                   # ":" is the standard Arabic colon


def read_lines(path):
    out = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.rstrip()
        if line.strip() and not line.strip().startswith("#") and any("ء" <= c <= "ي" for c in line):
            out.append((number, line.strip()))
    return out


def bad_combo(marks):
    chars = set(marks)
    if SUKUN in chars and len(chars) > 1:
        return "sukun+mark"
    if len(chars & VOWELS) > 1:
        return "vowel+vowel"
    if chars & VOWELS and chars & TANWEEN:
        return "vowel+tanween"
    if len(chars & TANWEEN) > 1:
        return "tanween+tanween"
    if len(chars) != len(marks):
        return "same-mark-twice"
    return None


def scan_line(text):
    """[(class, detail), ...] for one line."""
    hits = []
    bare = strip_tashkeel(text)
    for match in CURATED_TYPOS:
        if any(t.strip(PUNCT) == match for t in bare.split()):
            hits.append(("typo", f"{match}: {CURATED_TYPOS[match]}"))
    if REPEAT_WORD.search(bare):
        hits.append(("typo", "adjacent repeated word: " + REPEAT_WORD.search(bare).group()))
    for cls, rule in (("typo:control", CTRL), ("typo:latin_punct", LATIN_PUNCT)):
        if rule.search(text):
            hits.append((cls, repr(rule.search(text).group())))
    if "  " in text:
        hits.append(("typo", "double space"))
    if ALEF_MARK.search(text):
        hits.append(("haraka", f"mark on bare alef: {ALEF_MARK.search(text).group()!r}"))
    if WASL_ALEF.search(text):
        hits.append(("info", f"hamzat wasl alef x{text.count(chr(0x627) + chr(0x650))}"))
    for match in MARK_SEQ.finditer(text):
        if (bad := bad_combo(match.group())) :
            hits.append(("haraka", f"{bad}: {match.group()!r}"))
    if MARK_AFTER_NON_LETTER.search(text):
        hits.append(("haraka", "mark after non-letter"))
    for match in ARTICLE.finditer(text):
        tail = MARK_SEQ.match(text, match.end())
        marks = tail.group() if tail else ""
        if marks.count(SHADDA) > 1:
            hits.append(("haraka", "double shadda on sun letter"))
        elif SHADDA not in marks and any(c in marks for c in VOWELS):
            hits.append(("haraka", f"sun letter missing shadda: {match.group().strip()!r}"))
        elif not marks:
            hits.append(("haraka", f"bare sun letter after article: {match.group().strip()!r}"))
    if ART_LAM_VOWEL.search(text):
        hits.append(("haraka", "hybrid wasl form (lam vowel + wasl alef)"))
    return hits


def endings(files):
    """Repetition of sentence-final words across many examples."""
    out = []
    last2_cross = Counter()
    for path, lines in files:
        last1 = Counter(strip_tashkeel(t).split()[-1].strip(PUNCT) for _, t in lines)
        last2 = Counter(" ".join(strip_tashkeel(t).split()[-2:]).strip(PUNCT) for _, t in lines)
        last3 = Counter(" ".join(strip_tashkeel(t).split()[-3:]).strip(PUNCT) for _, t in lines)
        out.append((path.name, lines, last1, last2, last3))
        last2_cross.update(k for k, v in last2.items() if v >= 3)
    for name, lines, last1, last2, last3 in out:
        for k, v in last2.most_common():
            if v >= 5:
                out_names = f" ({v}/{len(lines)})"
                print(f"  ending2 {name}: {v}x «{k}»{out_names}")
        for k, v in last1.most_common(3):
            if v >= max(8, round(0.10 * len(lines))):
                print(f"  ending1 {name}: {v}x «{k}»")
        top3 = [f"{v}x «{k}»" for k, v in last3.most_common(2) if v >= 4]
        if top3:
            print(f"  ending3 {name}: {'; '.join(top3)}")
    for k, v in last2_cross.most_common():
        if v >= 8:
            print(f"  ending2 cross-file: {v}x «{k}»")
    suffix = defaultdict(list)
    for path, lines in files:
        for number, text in lines:
            w = strip_tashkeel(text).split()
            if len(w) >= 4:
                suffix[" ".join(w[-4:])].append(f"{path.name}:{number}")
    groups = {k: v for k, v in suffix.items() if len(v) >= 3}
    print(f"  4-word suffix groups (3+ lines): {len(groups)}")
    for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:12]:
        print(f"    {len(v)}x «{k}» -> {' '.join(v[:8])}{' …' if len(v) > 8 else ''}")


def stamps(files):
    for path, lines in files:
        n = sum(1 for _, t in lines if "الممتد" in strip_tashkeel(t))
        m = sum(1 for _, t in lines if "المتتالي" in strip_tashkeel(t))
        if n or m:
            print(f"  {path.name}: الممتد {n}/{len(lines)} lines, المتتالي {m}/{len(lines)}")


HARD_CLASSES = ("typo", "typo:control", "typo:latin_punct", "haraka")


def main(argv):
    strict = "--strict" in argv
    files = [(Path(p), read_lines(p)) for p in argv if p != "--strict"]
    if not files:
        print(__doc__)
        return 2
    print("REPORT ONLY — exit status is always 0; pass --strict to gate typo/haraka hits."
          if not strict else "STRICT — typo/haraka hits will fail this run.")
    total_hits = Counter()
    print("== typos + haraka ==")
    for path, lines in files:
        per = defaultdict(list)
        for number, text in lines:
            for cls, detail in scan_line(text):
                per[(cls, detail)].append(number)
                total_hits[cls] += 1
        if per:
            print(f"{path.name}:")
            for (cls, detail), numbers in sorted(per.items(), key=lambda kv: -len(kv[1])):
                shown = numbers[:6]
                more = f" (+{len(numbers) - 6} more)" if len(numbers) > 6 else ""
                print(f"  {cls} x{len(numbers)}: {detail} @ {shown}{more}")
    print("\n== similar endings ==")
    endings(files)
    print("\n== skeleton stamps ==")
    stamps(files)
    print("\ntotals:", dict(total_hits))
    hard = {cls: count for cls, count in total_hits.items() if cls in HARD_CLASSES}
    if strict and hard:
        print("FAIL: strict mode found hard hits:", dict(hard))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
