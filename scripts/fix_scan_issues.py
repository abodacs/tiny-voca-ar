"""Mechanical repairs for the defects scan_text_quality.py found (2026-11-22):

- collapse doubled shadda inside a mark run (fallout of the 2026-11-20 sun-lam
  normalizer, which added a shadda to letters that already carried one);
- insert the shadda an article + sun letter is missing (الْتَكْلِفَة -> التَّكْلِفَة);
- hamzat qat' written on a bare alef: اُ -> أُ and اَ -> أَ (اِ = hamzat wasl stays);
- hybrid wasl form: article lam vowel + wasl alef (الِاِحْتِرَاف -> الْاِحْتِرَاف);
- consecutive stamp tokens with the same bare form collapse to the first one
  (المتتالية المتتتالية المتتالية -> المتتالية);
- stamp-family words lose shaddas that do not belong (متتالية carries none;
  متتالٍ/متتاليّ keeps its يّ; ممتد keeps only the final-د shadda);
- one hand-picked sense repair per chemistry line 33 and 127.

Runs only on fully vocalized files: service.txt and question.txt are bare sources
the builder diacritizes itself, so mark-level rules do not apply there. Prints one
line per change; after it, re-run the scanner and the hard gates.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from tiny_voca.text import strip_tashkeel  # noqa: E402

FATHA, DAMMA, KASRA = "\u064E", "\u064F", "\u0650"
FATHATAN, DAMMATAN, KASRATAN = "\u064B", "\u064C", "\u064D"
SHADDA, SUKUN = "\u0651", "\u0652"
VOWELS = {FATHA, DAMMA, KASRA}
MARK_RUN = re.compile(f"[{FATHATAN}{DAMMATAN}{KASRATAN}{FATHA}{DAMMA}{KASRA}{SHADDA}{SUKUN}]+")
SUN = "تثدذرزسشصضطظلن"
PUNCT = "،,.؟!«»\"():؛"
# the article attaches to conjunctions and prepositions too: وَالتَّسْجِيلِ, بِالصَّبَاحِ
ARTICLE = re.compile(f'(?:^|[\\s{re.escape(PUNCT)}«]|[وفبك])اَ?ل(ْ)?([{SUN}])')
HYBRID = re.compile(f"(ا)(ل)[{FATHA}{DAMMA}{KASRA}](ا)([{FATHA}{DAMMA}{KASRA}])")
BARE_FILES = {"service.txt", "question.txt"}

changes = []


def collapse_shadda(text):
    """Remove every shadda after the first inside each mark run."""
    out, changed, pos = [], False, 0
    for match in MARK_RUN.finditer(text):
        run = match.group()
        first = run.find(SHADDA)
        if first != -1 and run.count(SHADDA) > 1:
            fixed = run[:first + 1] + run[first + 1:].replace(SHADDA, "")
            out.append(text[pos:match.start()]); out.append(fixed)
            pos = match.end(); changed = True
    out.append(text[pos:])
    return ("".join(out), changed) if changed else (text, False)


def article_shadda(text):
    """Insert the missing shadda after the vowel of an article sun letter."""
    out, changed, pos = [], False, 0
    for match in ARTICLE.finditer(text):
        run = MARK_RUN.match(text, match.end())
        marks = run.group() if run else ""
        if SHADDA in marks or not any(c in marks for c in VOWELS):
            continue
        insert_at = match.end() + next(i for i, c in enumerate(marks) if c in VOWELS) + 1
        out.append(text[pos:insert_at]); out.append(SHADDA)
        pos = insert_at; changed = True
    out.append(text[pos:])
    return ("".join(out), changed) if changed else (text, False)


def bare_hamza(text):
    fixed = text.replace("ا" + FATHA, "أ" + FATHA).replace("ا" + DAMMA, "أ" + DAMMA)
    return (fixed, True) if fixed != text else (text, False)


def hybrid_wasl(text):
    fixed = HYBRID.sub(lambda m: m.group(1) + m.group(2) + SUKUN + m.group(3) + m.group(4), text)
    return (fixed, True) if fixed != text else (text, False)


def stamp_stack(words):
    """Collapse consecutive متتال-family tokens with the same bare form to the first."""
    out, changed = [], False
    for word in words:
        if out and strip_tashkeel(word) == strip_tashkeel(out[-1]) \
                and strip_tashkeel(word).startswith("المتتال"):
            changed = True
            continue
        out.append(word)
    return out, changed


def stamp_shadda(words):
    """متتال…: no shadda on the تs, none on ي before ة (يّ stays when the word
    ends on bare ي). ممتد…: shadda belongs only on the final د."""
    out, changed = [], False
    for word in words:
        bare = strip_tashkeel(word)
        fixed = word
        if bare.startswith(("المتتال", "متتال")):
            if bare.endswith("ية"):
                fixed = fixed.replace("ت" + SHADDA, "ت").replace("ي" + SHADDA, "ي")
            else:
                fixed = fixed.replace("ت" + SHADDA, "ت")
        elif bare.startswith(("الممتد", "ممتد")):
            head, sep, tail = fixed.rpartition("د")
            if sep:
                fixed = head.replace("م" + SHADDA, "م") + sep + tail
        if fixed != word:
            changed = True
        out.append(fixed)
    return out, changed


def process(path):
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if not line.strip() or line.strip().startswith("#"):
            continue
        new = line
        for fixer in (collapse_shadda, article_shadda, bare_hamza, hybrid_wasl):
            new, changed = fixer(new)
            if changed:
                changes.append((path.name, index + 1))
        words = new.split()
        words, stack_changed = stamp_stack(words)
        if stack_changed:
            changes.append((path.name, index + 1))
        words, shadda_changed = stamp_shadda(words)
        if shadda_changed:
            changes.append((path.name, index + 1))
        new = " ".join(words)
        if new != line:
            lines[index] = new
    path.write_text("\n".join(lines) + ("\n" if text.endswith("\n") else ""), encoding="utf-8")


def hand_fix(path, number, old_fragment, new_fragment):
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    line = lines[number - 1]
    if old_fragment not in line:
        print(f"  HAND MISS {path.name}:{number}: fragment not found")
        return
    lines[number - 1] = line.replace(old_fragment, new_fragment)
    path.write_text("\n".join(lines) + ("\n" if text.endswith("\n") else ""), encoding="utf-8")
    changes.append((path.name, number))


def main():
    files = [p for p in sorted((ROOT / "data/text/written_r3").glob("*.txt"))
             if p.name not in BARE_FILES]
    files.append(ROOT / "data/text/written_r3_hold/dad.txt")
    for path in files:
        process(path)
    # chemistry 127 collapsed by stamp_stack already; rebuild the line so it clears
    # the 40-char gate: the triple stamp left a 38-char frame.
    hand_fix(ROOT / "data/text/written_r3/science_chemistry.txt", 33,
             "لِلْحَرَارَةِ حَرَارَةً", "طَاقَةً حَرَارِيَّةً")
    hand_fix(ROOT / "data/text/written_r3/science_chemistry.txt", 127,
             "الْمُتَتَالِيَةُ فِي الْهَوَاءِ الْمُمْتَدِّ؟",
             "الْمُتَتَالِيَةُ الَّتِي تَمْلَأُ الْهَوَاءَ الْمُمْتَدَّ فَوْقَ الْمَدِينَةِ بِالصَّبَاحِ؟")
    per_file = {}
    for name, number in changes:
        per_file.setdefault(name, []).append(number)
    for name, numbers in per_file.items():
        print(f"{name}: {len(numbers)} lines changed")
    print(f"total: {len(changes)} line changes on {len(per_file)} files")


if __name__ == "__main__":
    main()
