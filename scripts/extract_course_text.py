"""Extract bare-Arabic course sentences from the book PDFs, via OCR (indra).

The fonts in both sources carry broken CMaps (lam-alef ligatures extract
reversed), so the text layer is unusable: every page is force-OCR'd with
``indra-ocr`` (datalab's CPU ONNX model with a dedicated RTL recognizer;
logical order, Apache-2.0 code, OpenRAIL-M weights — personal/research use).
Tesseract (``TESSDATA_PREFIX`` with ``ara.traineddata``) is the fallback.

    python scripts/extract_course_text.py --source moe \
        --quality work/corpus-v2/moe_quality.jsonl \
        --root "/mnt/.../moe_pdfs" --rows 400 \
        --out work/corpus-v2/course_moe.jsonl
    python scripts/extract_course_text.py --source alam \
        --quality work/corpus-v2/alam_almarifa_quality.jsonl \
        --root "/mnt/.../سلسلة عالم المعرفة-.../سلسلة عالم المعرفة" \
        --rows 400 --out work/corpus-v2/course_alam.jsonl

Rows: one bare sentence per line with provenance. These are CANDIDATES — the
diacritizer consensus, dialect filter and coverage-aware selection happen in
``build_corpus_v2.py``.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import indra_ocr
    # Math mode is for the MoE science files (formulas → LaTeX, so Arabic
    # around them survives); the --math flag turns it on.
    _CONVERTER = indra_ocr.load(mode="ocr", dpi=200, math=bool(int(os.environ.get("INDRA_MATH", "0"))),
                                threads=max(1, (os.cpu_count() or 4) // 2))
except Exception as _failure:                                          # pragma: no cover
    _CONVERTER = None
    print(f"indra unavailable, falling back to tesseract: {_failure}", file=sys.stderr)

ARABIC_CHARS = re.compile(r"[\u0600-\u06FF]")
HARAKAT = re.compile(r"[\u064B-\u0652]")
WORD = re.compile(r"[\u0600-\u06FF]{2,}")
MIN_CHARS, MAX_CHARS = 40, 160
MIN_WORDS = 3
# A sentence is dropped when its OCR is visibly unreliable: Latin/ASCII noise,
# parenthesis garble, or too many single-letter words (broken diacritics).
NOISE = re.compile(r"[A-Za-z]{2,}|\(\d+\)|[\uFFFD]")
MAX_NOISE_TOKENS = 1
# Fragments, not narration: exam option lines, headers, page furniture.
FRAGMENT_START = re.compile(r"^(أ|ب|ج|د|ه|و)\s*[-–.)،]\s*|^\d+\s*[-–.)]\s*|^[\(|«»\"]|^:")
TABLE_LINE = re.compile(r"(\.{3,}|[│┌└├─—–]{3,}|^\s*\d+\s*\|)")
QUESTION_TAIL = re.compile(r"[-–]\s*[٠-٩\d]+\s*$")
RTL_MARKS = dict.fromkeys(map(ord, "\u200e\u200f\u202a\u202b\u202c\u2066\u2067\u2068\u2069\u061c"), None)
# Exam instructions and poetry-analysis prompts are questions, not narration.
EXAM_PROMPT = re.compile(
    r"اشرح|اِشرح|بين إعراب|أعرب|اعرب|استنتج|وضح|وضِّح|علل|اذكر|اذكر|هات من|ما الذي|ما هو|كم عدد"
    r"|البيت|الأبيات|البيتين|الأشطر|الشطر|النموذج|الاسترشادي|العام الدراسي|الفقرة|الفراغ|الخريطة"
    r"|الصح|الخطأ|حدِّد|حدد|فسر|فسِّر|صِغ|اكتب|اُكتب|مين|لمن|أين|متى|كيف كان|ماذا|النص المقروء|قِراءة"
)
DOUBLE_PUNCT = re.compile(r"[؛؛،,]{2,}|\s{3,}")


def paragraphs(text):
    """Join wrapped lines into paragraphs, drop furniture lines, split to sentences."""
    chunks = []
    buffer = ""
    for line in text.splitlines():
        line = line.translate(RTL_MARKS).strip()
        if not line or TABLE_LINE.search(line) or QUESTION_TAIL.search(line):
            continue
        if FRAGMENT_START.match(line):
            if buffer:
                chunks.append(buffer)
                buffer = ""
            continue
        buffer = f"{buffer} {line}".strip()
        if re.search(r"[.!؟…]”?\s*$", line):
            chunks.append(buffer)
            buffer = ""
    if buffer:
        chunks.append(buffer)
    return chunks


def sentences_from_page(text):
    """Split OCR text into candidate narration sentences."""
    result = []
    for chunk in paragraphs(text):
        for sentence in re.split(r"(?<=[.!؟…])\s+", chunk):
            sentence = sentence.strip()
            arabic = ARABIC_CHARS.findall(sentence)
            if not MIN_CHARS <= len("".join(arabic)) <= MAX_CHARS:
                continue
            words = WORD.findall(sentence)
            if len(words) < MIN_WORDS:
                continue
            if len(NOISE.findall(sentence)) > MAX_NOISE_TOKENS:
                continue
            if EXAM_PROMPT.search(sentence) or DOUBLE_PUNCT.search(sentence):
                continue
            if sum(1 for w in words if len(w) <= 2) >= 3:      # OCR gibberish like "ب لعا لذ تب"
                continue
            result.append(sentence)
    return result

SUBJECTS = (
    ("فيزياء", "physics"), ("كيمياء", "chemistry"), ("أحياء", "biology"), ("بيولوجيا", "biology"),
    ("رياضيات", "math"), ("إحصاء", "math"), ("حاسوب", "technology"), ("تكنولوجيا", "technology"),
    ("تاريخ", "history"), ("جغرافيا", "geography"), ("جيولوجيا", "geography"),
    ("علم النفس", "psychology"), ("اجتماع", "social"), ("فلسفة", "philosophy"),
    ("لغة عربية", "arabic"), ("أدب", "arabic"), ("اقتصاد", "economics"), ("قانون", "law"),
)
ALAM_KEYWORDS = (
    ("فيزياء", "physics"), ("كيمياء", "chemistry"), ("ميكروبات", "biology"), ("أحياء", "biology"),
    ("حياة", "biology"), ("نانو", "technology"), ("تكنولوجيا", "technology"), ("ذكاء", "psychology"),
    ("نفس", "psychology"), ("القلق", "psychology"), ("عقل", "psychology"), ("دماغ", "psychology"),
    ("تاريخ", "history"), ("الملح", "history"), ("القسطنطينية", "history"), ("جغرافيا", "geography"),
    ("اقتصاد", "economics"), ("سياسة", "politics"), ("رياضيات", "math"), ("فضاء", "astronomy"),
    ("نجم", "astronomy"), ("أرض", "earth"), ("ماء", "earth"), ("طبيعة", "nature"), ("حيوان", "nature"),
    ("نبات", "nature"), ("طب", "medicine"), ("مرض", "medicine"), ("صحة", "medicine"),
)


def guess_subject(text, filename):
    stem = Path(filename).stem
    for key, subject in SUBJECTS:
        if key in stem:
            return subject
    blob = f"{stem} {text[:200]}"
    best = "general"
    for key, subject in ALAM_KEYWORDS:
        if key in blob:
            best = subject
            break
    return best


def ocr_file(pdf, first, last):
    """OCR pages ``first..last`` (0-based) of one file; yields (index, text).

    indra converts the file in one pass; tesseract renders page by page.
    """
    if _CONVERTER is not None:
        try:
            for index, result in _CONVERTER.convert(str(pdf), max_pages=last + 1):
                if index >= first:
                    yield index, result.text
            return
        except Exception as failure:
            print(f"indra failed on {pdf}: {failure}", file=sys.stderr)
            return
    for page in range(first, last + 1):
        with tempfile.TemporaryDirectory(prefix="ocr-") as tmp:
            prefix = str(Path(tmp) / "page")
            render = subprocess.run(
                ["pdftoppm", "-png", "-r", "200", "-f", str(page + 1), "-l", str(page + 1), str(pdf), prefix],
                capture_output=True, timeout=120,
            )
            pngs = sorted(Path(tmp).glob("page-*.png"))
            if render.returncode != 0 or not pngs:
                continue
            out = subprocess.run(
                ["tesseract", str(pngs[0]), "stdout", "-l", "ara"],
                capture_output=True, timeout=180,
                env={**os.environ, "TESSDATA_PREFIX": os.environ.get("TESSDATA_PREFIX", "")},
            )
            if out.returncode == 0:
                yield page, out.stdout.decode("utf-8", "replace")


def page_count(pdf):
    out = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, timeout=60)
    for line in out.stdout.decode("utf-8", "replace").splitlines():
        if line.startswith("Pages:"):
            return int(line.split()[-1])
    return 0


def iter_files(root, quality, max_files, pages_per_file):
    """Yield ``(path, first, last)`` page ranges, spreading over the best books.

    OCR reads images, not the text layer, so a ``presentation`` verdict (broken
    CMap, clean pages) is fine here; only ``broken``/``scan`` files and
    non-Arabic MoE files are skipped.
    """
    moe = "moe" in root.name
    usable = []
    for row in quality:
        if moe:
            if row["verdict"] == "clean" and row.get("arabic_ratio", 0) > 0.4:
                usable.append(row)
        elif row["verdict"] != "broken":
            usable.append(row)
    usable.sort(key=lambda row: -(row.get("arabic_ratio") or 0) - (0.5 if row["verdict"] == "clean" else 0))
    files_used = 0
    for row in usable:
        if files_used >= max_files:
            return
        path = Path(row["path"])
        pages = page_count(path)
        first = 3 if moe else 8
        if pages <= first:
            continue
        files_used += 1
        yield path, first, min(pages, first + pages_per_file) - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=("moe", "alam"), required=True)
    parser.add_argument("--quality", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=120, help="candidate sentences to collect (3× the block need)")
    parser.add_argument("--max-files", type=int, default=25)
    parser.add_argument("--pages-per-file", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    quality = [json.loads(line) for line in args.quality.read_text(encoding="utf-8").splitlines() if line.strip()]
    origin = {"moe": "moe-exam", "alam": "alam-almarifa"}[args.source]
    rows, pages_done, seen = [], 0, set()
    for path, first, last in iter_files(args.root, quality, args.max_files, args.pages_per_file):
        if len(rows) >= args.rows:
            break
        for page, text in ocr_file(path, first, last):
            pages_done += 1
            if not text:
                continue
            for sentence in sentences_from_page(text):
                key = re.sub(r"\s+", "", sentence)
                if key in seen:
                    continue
                seen.add(key)
                rows.append(dict(
                    text=sentence, origin=origin,
                    subject=guess_subject(sentence, path.name),
                    grade="secondary" if args.source == "moe" else "general",
                    source_id=f"{path.stem}#p{page + 1}", source_license="unclear-see-card",
                    source_file=path.name, page=page + 1,
                ))
            if len(rows) >= args.rows:
                break
        print(f"{pages_done} pages, {len(rows)} sentences", file=sys.stderr, flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    subjects = {}
    for row in rows:
        subjects[row["subject"]] = subjects.get(row["subject"], 0) + 1
    print(json.dumps({"pages_ocr": pages_done, "sentences": len(rows), "subjects": subjects}, ensure_ascii=False))


if __name__ == "__main__":
    main()
