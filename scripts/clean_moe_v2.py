"""E21 steps 3-4: turn the cached MoE OCR pages (work/corpus-v2/moe_v2/pages.jsonl) into course
candidates (work/corpus-v2/course_moe_v2.jsonl) that build_corpus_v2.pick_course reads.

Kept close to the source: a passage sentence is kept verbatim; an exam question is kept as a
question (its ؟ stays); MCQ option lines, answer keys, figure references, formulas, page furniture
and any line with digits or Latin letters are dropped (math and statistics survive only as verbal
sentences). Persian glyph codes the OCR emits (ی ک ہ) are folded to Arabic letters. Passages that
exam models repeat are dropped by an 8-word run check across all MoE rows, the round-1 MoE file
and round 2.

    python3 scripts/clean_moe_v2.py      # -> work/corpus-v2/course_moe_v2.jsonl + stats on stderr
"""

import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from tiny_voca.text import scoring_text, strip_tashkeel  # noqa: E402

PAGES = ROOT / "work/corpus-v2/moe_v2/pages.jsonl"
OUT = ROOT / "work/corpus-v2/course_moe_v2.jsonl"
PRIOR = (ROOT / "work/corpus-v2/course_moe.jsonl", ROOT / "data/text/corpus_v2_r2.jsonl")

FOLD = str.maketrans({"ی": "ي", "ې": "ي", "ے": "ي", "ک": "ك", "ہ": "ه", "ۀ": "ة", "ھ": "ه", "ٸ": "ئ", "ـ": None,
                      "‎": None, "‏": None, "‪": None, "‫": None, "‬": None, "؜": None})
OPTION = re.compile(r"^\s*[(\[]?\s*(?:أ|ا|ب|ج|جـ|د|هـ|ه|و)\s*[)\-–.:]\s*|^\s*[(\[]\s*(?:أ|ب|ج|د)\s*[)\]]")
STEM = re.compile(r"^\s*(?:س\s*\d+|\d+|[٠-٩]+)\s*[-–.):]\s*")
FURNITURE = re.compile(r"حقوق النشر|النموذج|نماذج تدريبية|العام الدراسي|الصف الثالث الثانوي|pg\.|صفحة|"
                       r"درجة واحدة|درجتان|الأسئلة الموضوعية|الأسئلة المقالية|اختيار من متعدد|انتهت الأسئلة|"
                       r"مع تمنياتنا|زمن الإجابة|الإجابة النموذجية|ورقة الإجابة|تعليمات")
FIGURE = re.compile(r"الشكل|الرسم|المقابل|الجدول|المخطط|الصورة|السابقة|السابق|التالية|التالي|المعطاة|المبين|"
                    r"الموضح|الموضحة|أمامك|بالحرف|بالرقم|بالرمز|العبارة|الفقرة|النص|البيت|الأبيات|"
                    r"المنحنى|البياني|بيانيا|الخريطة|العمود|الأعمدة|الصف الأول|المحور")
NOISE = re.compile(r"[0-9٠-٩A-Za-z=+*/\\^_<>|{}\[\]~#%$€£°√∑∫π]|\.{2,}|…|\s[ء-ي]\s[ء-ي]\s")
ARABIC = re.compile(r"[ء-ي]")
# a stem that only makes sense with its options, figure or earlier context
CONTEXT = re.compile(r"(?:^|\s)(?:في |ف)?(?:أ|ا)[يى][ًٌّ]* (?:مما|من|العبارات|الاختيارات|الخيارات|العظام|أفرع|افرع)|"
                     r"(?:^|\s)كل مما|(?:^|\s)(?:ل|ب|و|ف)?(?:هذا|هذه|هذين|هاتين|هؤلاء|ذلك|تلك|الآتية|الاتية|الآتي|"
                     r"العينة|العينتين|العينات|المركب الأول|المركب الثاني)(?:\s|[.؟])|[()\"«»“”'!]")
DANGLING = re.compile(r"(?:\s(?:ب|ل|ك|عن|من|في|إلى|على|أن|هو|هي|يساوي|تساوي|بالعلاقة|بالمعادلة|يكون|تكون|"
                      r"يعطى|تعطى|يعطي|تعطي))[.؟]$")
MIN_CHARS, MAX_CHARS = 40, 160
RUN = 8


def grams(text):
    words = scoring_text(text).split()
    return {" ".join(words[i:i + RUN]) for i in range(len(words) - RUN + 1)}


def vocabulary():
    """Bare words of vetted text (written_r3 + round-2 corpus): the reference for final ه/ة and ى/ي."""
    counts = collections.Counter()
    for path in sorted((ROOT / "data/text/written_r3").glob("*.txt")):
        counts.update(strip_tashkeel(path.read_text(encoding="utf-8")).split())
    for line in (ROOT / "data/text/corpus_v2_r2.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            counts.update(strip_tashkeel(json.loads(line)["text"]).split())
    return {re.sub(r"[^\u0621-\u064A]", "", w) for w, n in counts.items() if n >= 1} - {""}


# Egyptian typing habits the OCR keeps: final ي written ى (فى، الذى، يساوى) and ى written ي (علي).
# Only these listed words are changed; every change is logged.
SPELLING = {"فى": "في", "وفى": "وفي", "الذى": "الذي", "التى": "التي", "هى": "هي", "يلى": "يلي", "علي": "على",
            "الى": "إلى", "إلي": "إلى", "حتي": "حتى", "أعلي": "أعلى", "أقصي": "أقصى", "مستوي": "مستوى",
            "المستوي": "المستوى", "المدي": "المدى", "أولي": "أولى", "أى": "أي", "يساوى": "يساوي",
            "تحتوى": "تحتوي", "يحتوى": "يحتوي", "التالى": "التالي", "الآتى": "الآتي", "الثانوى": "الثانوي",
            "العالمى": "العالمي", "رأسى": "رأسي", "أفقى": "أفقي", "العلوى": "العلوي", "السفلى": "السفلي",
            "العسكرى": "العسكري", "المعيارى": "المعياري", "العشوائى": "العشوائي", "ثلاثى": "ثلاثي",
            "تعطى": "تعطى", "القوه": "القوة", "شده": "شدة"}


def repair(sentence, vocab, log):
    """Fix the listed spellings (SPELLING); log each change to moe_spelling_fixes.tsv for review."""
    out = []
    for word in sentence.split(" "):
        core = re.sub(r"[^\u0621-\u064A]", "", word)
        fixed = word.replace(core, SPELLING[core]) if core in SPELLING and SPELLING[core] != core else word
        if fixed != word:
            log.append((word, fixed))
        out.append(fixed)
    return " ".join(out)


def blocks(page_text):
    """Join wrapped lines into blocks; an option line or a new stem closes the block."""
    out, buffer = [], ""
    for raw in page_text.translate(FOLD).splitlines():
        line = raw.strip()
        if not line or set(line) <= set("*-_=•.o ") or FURNITURE.search(line):
            if buffer:
                out.append(buffer)
                buffer = ""
            continue
        if OPTION.match(line):
            if buffer:
                out.append(buffer)
            buffer = ""
            continue                                  # MCQ option lines never become rows
        if STEM.match(line):
            if buffer:
                out.append(buffer)
            buffer = STEM.sub("", line)
        else:
            buffer = f"{buffer} {line}".strip()
        if re.search(r"[.؟?!:]\s*$", line):
            out.append(buffer)
            buffer = ""
    if buffer:
        out.append(buffer)
    return out


def sentences(block):
    for part in re.split(r"(?<=[.؟?!])\s+", block):
        part = re.sub(r"\s+", " ", part).strip(" -–:،")
        part = part.replace("?", "؟").replace(" ؟", "؟").replace(" .", ".").replace(" ،", "،")
        if part:
            yield part


def keep(sentence, stats):
    size = len(strip_tashkeel(sentence))
    if not MIN_CHARS <= size <= MAX_CHARS:
        stats["drop_length"] += 1
        return False
    if NOISE.search(f" {sentence} "):
        stats["drop_digit_latin_formula"] += 1
        return False
    if FIGURE.search(sentence):
        stats["drop_figure_or_context_ref"] += 1
        return False
    if CONTEXT.search(sentence):
        stats["drop_needs_context"] += 1
        return False
    if DANGLING.search(sentence) or re.match(r"^(?:و|ثم|أو|او|بينما|لأن|لان|حيث)\s", sentence):
        stats["drop_incomplete"] += 1
        return False
    if not re.search(r"[.؟]$", sentence):
        stats["drop_incomplete"] += 1               # completion stems end in ... or nothing
        return False
    words = re.findall(r"[ء-ي]+", sentence)
    if len(words) < 5 or sum(len(w) <= 1 for w in words) > 1:
        stats["drop_fragment"] += 1
        return False
    if len(ARABIC.findall(sentence)) / max(len(sentence.replace(" ", "")), 1) < 0.85:
        stats["drop_symbols"] += 1
        return False
    return True


def main():
    stats = collections.Counter()
    seen = set()
    for path in PRIOR:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                seen |= grams(json.loads(line)["text"])
    rows, exact = [], set()
    vocab, fixes = vocabulary(), []
    for line in PAGES.read_text(encoding="utf-8").splitlines():
        page = json.loads(line)
        for block in blocks(page["text"]):
            for sentence in sentences(block):
                stats["candidates"] += 1
                sentence = repair(sentence, vocab, fixes)
                if not keep(sentence, stats):
                    continue
                key = scoring_text(sentence)
                fingerprint = grams(sentence)
                if key in exact or fingerprint & seen:
                    stats["drop_repeat_8word"] += 1
                    continue
                exact.add(key)
                seen |= fingerprint
                register = "exam_question" if sentence.endswith("؟") else "textbook_passage"
                rows.append(dict(text=sentence, origin="moe-exam", subject=page["subject"], grade=page["grade"],
                                 band="G10-12", register=register,
                                 source_id=f"{Path(page['file']).stem}#p{page['page']}",
                                 source_license="unclear-see-card", source_file=page["file"], page=page["page"],
                                 private_only=True))
    review = ROOT / "work/corpus-v2/e21/moe_review.tsv"
    if review.exists():
        # hand review (E21): only rows marked keep/fix go on; unreviewed rows are held, never kept by default
        decisions = {}
        for line in review.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                source, decision, text = (line.split("\t") + ["", ""])[:3]
                decisions[source] = (decision, text)
        reviewed = []
        for row in rows:
            decision, text = decisions.get(row["text"], ("unreviewed", ""))
            stats[f"review_{decision}"] += 1
            if decision in ("keep", "fix"):
                if text != row["text"]:
                    row["source_text"] = row["text"]
                    row["text"] = text
                    row["register"] = "exam_question" if text.endswith("؟") else row["register"]
                reviewed.append(row)
        rows = reviewed
    for index, row in enumerate(rows):
        row["id"] = f"moe2-{index:04d}"
    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    stats["kept"] = len(rows)
    log = ROOT / "work/corpus-v2/e21/moe_spelling_fixes.tsv"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(f"{a}\t{b}\t{n}\n" for (a, b), n in collections.Counter(fixes).most_common()),
                   encoding="utf-8")
    stats["spelling_fixes"] = len(fixes)
    summary = {"stats": dict(stats), "subjects": dict(collections.Counter(r["subject"] for r in rows)),
               "registers": dict(collections.Counter(r["register"] for r in rows))}
    print(json.dumps(summary, ensure_ascii=False, indent=1), file=sys.stderr)


if __name__ == "__main__":
    main()
