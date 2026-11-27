"""Book text for long-form reading (E25, docs/plan-book-reading.md): any book PDF -> reading units.

Each book is a small JSON config (``data/books/<id>.json``); nothing in the code names a particular book:

    {"id": "g6", "pdf": "/path/to/book.pdf", "route": "auto",
     "read_pages": "10-11", "drop_lines": [], "note": "free text: source, licence"}

``route``: ``layer`` reads the PDF text layer (only for a publisher layer that carries tashkeel), ``ocr`` reads
page images with the repo's reader (``extract_course_text.ocr_file``: indra-ocr, tesseract fallback), ``auto``
picks: layer when sampled pages carry tashkeel in the layer, else ocr (a plain Arabic layer is never trusted:
lam-alef CMap bug, docs/plan-corpus-v2.md). ``drop_lines``: regexes for lines the header/footer finder misses.
``cross_check`` (default true): for a layer book, also OCR each page; split then flags each sentence with words
that the OCR reading of the page does not have ("ocr_mismatch": glued words, lines in the wrong order).

    PYTHONPATH=src python3 scripts/book_text.py extract --config data/books/g6.json --pages 10-19
    PYTHONPATH=src python3 scripts/book_text.py split   --config data/books/g6.json            # read_pages
    PYTHONPATH=src python3 scripts/book_text.py split   --config data/books/g6.json --pages 10-11

extract caches one JSON line per page in work/book/<id>/pages.jsonl (reruns skip cached pages) and writes
report.json and check.md (for the hand check against the printed page). split writes units.jsonl (one sentence
per line: id, page, text, hash, marks, flags), notes.jsonl (footnotes) and split.md (for reading by eye).
Headers and footers are found across all cached pages, so extract a few more pages than you split (6 or more).
Book text stays in work/ (rights: personal and research use only; never commit it, never upload it).
"""

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from tiny_voca.book import clean_page, counts, layer_line, paragraphs, repair_layer, repeated_lines, units  # noqa: E402

AUTO_SAMPLE = 5          # pages sampled by route "auto"
AUTO_MARKS = 0.3         # marks per letter in the layer that make it a tashkeel layer
AUTO_LETTERS = 100       # median letters per sampled page needed to trust the layer at all


def parse_pages(spec):
    pages = []
    for part in str(spec).split(","):
        first, _, last = part.strip().partition("-")
        pages += range(int(first), int(last or first) + 1)
    return pages


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("id", "pdf"):
        if not config.get(key):
            raise SystemExit(f"{path}: '{key}' is required")
    if not Path(config["pdf"]).exists():
        raise SystemExit(f"{path}: no such PDF: {config['pdf']}")
    config.setdefault("route", "auto")
    config.setdefault("drop_lines", [])
    config.setdefault("cross_check", True)
    return config


def cached(path):
    if not path.exists():
        return {}
    return {row["page"]: row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def append(path, row):
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")


def layer_page(doc, page):
    """One page of the text layer: raw lines in logical order, and the flag of each line that has one."""
    lines, flags = [], {}
    for block in doc[page - 1].get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text, flag = layer_line([span for span in line["spans"] if span["text"].strip()])
            if text.strip():
                if flag:
                    flags[len(lines)] = flag
                lines.append(text)
    return {"page": page, "route": "layer", "raw": "\n".join(lines), "flags": flags}


def choose_route(config):
    if config["route"] in ("layer", "ocr"):
        return config["route"]
    import fitz
    with fitz.open(config["pdf"]) as doc:
        total = doc.page_count
        sample = sorted({max(1, round(total * (i + 1) / (AUTO_SAMPLE + 1))) for i in range(AUTO_SAMPLE)})
        stats = [counts(repair_layer(layer_page(doc, page)["raw"])) for page in sample]
    letters = sorted(s["letters"] for s in stats)[len(stats) // 2]
    marks = sum(s["marks"] for s in stats) / max(sum(s["letters"] for s in stats), 1)
    route = "layer" if letters >= AUTO_LETTERS and marks >= AUTO_MARKS else "ocr"
    print(f"route auto: {route} (sampled pages {sample}: median letters {letters}, marks per letter {marks:.2f})")
    return route


def read_ocr(pdf, page):
    """One page through the repo's reader: {"raw", "seconds", "indra_ocr"}."""
    from extract_course_text import ocr_file
    start = time.time()
    text = "".join(text for _, text in ocr_file(pdf, page - 1, page - 1))
    return {"raw": text, "seconds": round(time.time() - start, 1), "indra_ocr": importlib.metadata.version("indra-ocr")}


def rewrite(path, rows):
    with path.open("w", encoding="utf-8") as out:
        for page in sorted(rows):
            out.write(json.dumps(rows[page], ensure_ascii=False) + "\n")


def page_text(row):
    return repair_layer(row["raw"]) if row["route"] == "layer" else row["raw"]


def extract(config, pages, out):
    route = choose_route(config)
    path = out / "pages.jsonl"
    have = cached(path)
    todo = [page for page in pages if page not in have or have[page]["route"] != route]
    if route == "layer":
        import fitz
        with fitz.open(config["pdf"]) as doc:
            for page in todo:
                append(path, layer_page(doc, page))
    else:
        for page in todo:
            append(path, {"page": page, "route": "ocr", **read_ocr(config["pdf"], page)})
    if route == "layer" and config["cross_check"]:
        have = cached(path)
        missing = [page for page in pages if page in have and "ocr" not in have[page]]
        for page in missing:
            have[page]["ocr"] = read_ocr(config["pdf"], page)["raw"]
        if missing:
            rewrite(path, have)
    have = cached(path)
    rows = [{"page": page, "route": have[page]["route"], **counts(page_text(have[page])),
             **({"seconds": have[page]["seconds"]} if "seconds" in have[page] else {}),
             "flags": sorted(set(have[page].get("flags", {}).values()))} for page in pages if page in have]
    (out / "report.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    with (out / "check.md").open("w", encoding="utf-8") as sheet:
        sheet.write(f"# Hand check: {config['id']}\n\nCompare with the printed page in `{config['pdf']}`. "
                    "Mark each wrong letter or mark; CER = errors / letters.\n")
        for page in pages:
            if page in have:
                sheet.write(f"\n## Page {page}\n\n```\n{page_text(have[page]).strip()}\n```\n")
    for row in rows:
        print(json.dumps(row, ensure_ascii=False))
    print(f"pages: {path}  report: {out / 'report.json'}  hand check: {out / 'check.md'}")


def split(config, pages, out):
    have = cached(out / "pages.jsonl")
    missing = [page for page in pages if page not in have]
    if missing:
        raise SystemExit(f"pages not extracted yet: {missing}; run extract first")
    texts = {page: page_text(row) for page, row in have.items()}
    if len(texts) < 6:
        print(f"warning: headers are found across {len(texts)} cached pages; extract 6 or more for a reliable result")
    drop = repeated_lines(texts)
    body, notes, dropped = {}, [], {}
    for page in pages:
        flags = {int(i): flag for i, flag in have[page].get("flags", {}).items()}
        body[page], page_notes, dropped[page] = clean_page(texts[page], drop[page], config["drop_lines"], flags)
        notes += [{"page": page, "text": note} for note in page_notes]
    reference = {page: row["ocr"] for page, row in have.items() if "ocr" in row} or None
    rows = units(config["id"], paragraphs(body), reference=reference)
    with (out / "units.jsonl").open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out / "notes.jsonl").open("w", encoding="utf-8") as file:
        for note in notes:
            file.write(json.dumps(note, ensure_ascii=False) + "\n")
    with (out / "split.md").open("w", encoding="utf-8") as sheet:
        sheet.write(f"# Split: {config['id']}, pages {pages[0]}-{pages[-1]}\n\n"
                    f"{len(rows)} sentences, {len({(r['page'], r['paragraph']) for r in rows})} paragraphs, "
                    f"{len(notes)} footnotes.\n\nDropped (header, footer, watermark, page number, glyph fragments):\n\n")
        for page in pages:
            sheet.write(f"- p{page}: {' | '.join(dropped[page]) or '(none)'}\n")
        last = None
        for row in rows:
            if (row["page"], row["paragraph"]) != last:
                sheet.write(f"\n### p{row['page']} paragraph {row['paragraph']}\n\n")
                last = (row["page"], row["paragraph"])
            flag = f" **[{', '.join(row['flags'])}]**" if row["flags"] else ""
            if row.get("unmatched"):
                flag += f" (not in OCR: {' '.join(row['unmatched'])})"
            sheet.write(f"- `{row['id']}`{flag} {row['text']}\n")
    flagged = sum(bool(row["flags"]) for row in rows)
    print(f"{len(rows)} sentences ({flagged} flagged), {len(notes)} footnotes -> {out / 'units.jsonl'}, "
          f"{out / 'split.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("extract", "split"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pages", help="1-based, e.g. 10-19 or 3,5-7; split defaults to the config's read_pages")
    parser.add_argument("--out", type=Path, default=ROOT / "work/book")
    args = parser.parse_args()
    config = load_config(args.config)
    spec = args.pages or config.get("read_pages")
    if not spec:
        raise SystemExit("give --pages or set read_pages in the config")
    out = args.out / config["id"]
    out.mkdir(parents=True, exist_ok=True)
    (extract if args.command == "extract" else split)(config, parse_pages(spec), out)


if __name__ == "__main__":
    main()
