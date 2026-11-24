"""E21 step 2: OCR the Arabic-medium MoE exam PDFs not used by course_moe.jsonl.

Raw page text is cached (one JSON line per page) so cleaning (step 3) can be rerun without
OCR. Subject and grade come from the filename, never from the text (course_moe.jsonl tagged
261 rows "general"). indra (CPU ONNX) is the OCR; tesseract `ara` is the per-file fallback
when indra fails or ``--engine tesseract`` is given.

    python3 scripts/ocr_moe_v2.py --list                      # the files that would be read
    python3 scripts/ocr_moe_v2.py --pilot 10                  # time + text for the first 10 pages
    python3 scripts/ocr_moe_v2.py                             # all unused files, resumes from the cache
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOE = Path("/mnt/f32b06de-7703-4583-ba3f-b589b79c0001/home/abdullah/personal/books/moe_pdfs")
USED = ROOT / "work/corpus-v2/course_moe.jsonl"
CACHE = ROOT / "work/corpus-v2/moe_v2/pages.jsonl"

SUBJECT = (("Applid_Math", "applied_math"), ("Pure_Math", "pure_math"), ("Statistics", "statistics"),
           ("Biology", "biology"), ("Chemistry", "chemistry"), ("Physics", "physics"),
           ("Arabic", "arabic"), ("History", "history"), ("Geography", "geography"))
FOREIGN = re.compile(r"_(EN|FR|DE)_|English|French|Deutsch")


def subject_of(name):
    for key, subject in SUBJECT:
        if name.startswith(key):
            return subject
    return None


def grade_of(name):
    # every file is a Thanaweya Amma (grade 12) exam model or the 3rd-secondary sample exam
    return "G12"


def arabic_medium_files():
    files = []
    for path in sorted(MOE.glob("*.pdf")):
        if FOREIGN.search(path.name) or subject_of(path.name) is None:
            continue
        files.append(path)
    return files


def unused_files():
    used = {json.loads(line)["source_file"] for line in USED.read_text(encoding="utf-8").splitlines() if line.strip()}
    return [path for path in arabic_medium_files() if path.name not in used]


def cached_keys():
    if not CACHE.exists():
        return set()
    return {(row["file"], row["page"]) for row in map(json.loads, CACHE.read_text(encoding="utf-8").splitlines())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--pilot", type=int, default=0, help="OCR only this many pages and report time per page")
    parser.add_argument("--engine", choices=("indra", "tesseract"), default="indra")
    parser.add_argument("--files", nargs="*", help="restrict to these file names")
    args = parser.parse_args()

    files = unused_files()
    if args.files:
        files = [path for path in files if path.name in set(args.files)]
    if args.list:
        for path in files:
            print(path.name, subject_of(path.name))
        print(len(files), "files", file=sys.stderr)
        return
    if args.engine == "tesseract":
        import os
        os.environ["INDRA_DISABLE"] = "1"
    sys.path.insert(0, str(ROOT / "scripts"))
    import extract_course_text as ect
    if args.engine == "tesseract":
        ect._CONVERTER = None
    from extract_course_text import ocr_file, page_count

    done = cached_keys()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    pages_left = args.pilot or 10 ** 9
    with CACHE.open("a", encoding="utf-8") as out:
        for path in files:
            if pages_left <= 0:
                break
            total = page_count(path)
            todo = [p for p in range(total) if (path.name, p + 1) not in done]
            if not todo:
                continue
            last = min(todo[0] + pages_left, total) - 1
            start = time.time()
            got = 0
            for index, text in ocr_file(path, todo[0], last):
                if (path.name, index + 1) in done:
                    continue
                out.write(json.dumps(dict(file=path.name, page=index + 1, subject=subject_of(path.name),
                                          grade=grade_of(path.name), engine=args.engine if ect._CONVERTER or
                                          args.engine == "tesseract" else "tesseract", text=text),
                                     ensure_ascii=False) + "\n")
                out.flush()
                got += 1
            pages_left -= got
            spent = time.time() - start
            print(f"{path.name}: {got} pages in {spent:.0f} s ({spent / max(got, 1):.1f} s/page)", flush=True)


if __name__ == "__main__":
    main()
