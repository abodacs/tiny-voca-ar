"""Build the sentence set of the teacher pilot (docs/plan-teacher-pilot.md, section 5).

    PYTHONPATH=src python3 scripts/build_teacher_pilot.py      # -> data/text/teacher_pilot.jsonl

Three blocks, the same rows for both teachers:

* Course narration, grades 1 to 12, all subjects, many with Latin terms: ``data/text/teacher_pilot_course.tsv``.
  These are drafts written for this project until Abdullah's course texts arrive; they are marked
  ``origin = "draft course text"`` and stay out of the public upload.
* The v1 utility categories (phone, order_id, otp, iban, date, clock, numbers), filled by v1's own templates
  (``build_corpus.templated``) with a new seed, so the values are new.
* The v1 speech categories (talk, question, names, short, long, acronym, support_apology), sampled from
  ``data/text/corpus_v1.jsonl`` with their v1 id, origin and licence.

A few rows are repeated with ``input_form = "bare"``: the teacher then reads the text without tashkeel, so the
report can say what the marks buy for each teacher.

Every row carries the v1 text fields (id, text, category, origin, source_id, source_license, source_url, split)
plus ``text_bare``, ``spoken_text`` (what the teacher reads: numbers spelled out by our front end, tashkeel as
written, Latin terms kept as written), ``teacher_text`` (spoken_text, or its bare form), ``phonemes``,
``n_phones``, ``phonemes_unknown`` (Latin words our front end cannot read yet), ``subject``, ``grade``,
``has_latin``, ``latin_terms``, ``has_digits`` and ``input_form``.
"""

import argparse
import json
from pathlib import Path
import random
import re
import sys

from tiny_voca.text import needs_tashkeel, normalize_text, phonemize, strip_tashkeel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_corpus import DIGIT_KINDS, templated  # noqa: E402
from run_evals import digit_accuracy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261119
UTILITY = {"phone": 3, "order_id": 3, "otp": 2, "iban": 2, "date": 2, "date_hijri": 1, "clock": 2, "numbers": 3}
SPEECH = {"talk": 2, "question": 2, "names": 2, "short": 1, "long": 1, "acronym": 1, "support_apology": 1}
BARE_PAIRS = ("course-002", "course-004", "course-012", "course-026", "phone", "talk", "question")


def protected_normalize(text, terms):
    """``normalize_text`` with the Latin terms left as written: it would spell the 2 of CO2 as a number."""
    holders = {}
    for index, term in enumerate(sorted(terms, key=len, reverse=True)):
        holder = chr(0xE000 + index)
        holders[holder] = term
        text = text.replace(term, f" {holder} ")
    spoken = normalize_text(text)
    for holder, term in holders.items():
        spoken = spoken.replace(holder, term)
    return re.sub(r"\s+", " ", spoken).strip()


def arabic_punctuation(text):
    """Our front end writes ASCII commas and question marks (v1 did too). The teachers learned from real Arabic
    text, so they read the Arabic marks; spaces before a mark (left by the Latin-term holders) go."""
    text = re.sub(r"\s+([.,?;!:])", r"\1", text)
    return text.replace(",", "،").replace("?", "؟").replace(";", "؛")


def row(identifier, text, category, origin, source_id, licence, url, subject="", grade=None, terms=None):
    terms = terms or {}
    spoken = protected_normalize(text, terms) if terms else normalize_text(text)
    phonemized = phonemize(text)
    latin_words = set(re.findall(r"[A-Za-z]+", " ".join(terms)))
    unreadable = [word for word in phonemized.unknown if word not in latin_words]
    if unreadable or needs_tashkeel(text):
        raise ValueError(f"{identifier}: front end cannot read {unreadable or 'the tashkeel'}: {text}")
    if category in DIGIT_KINDS and digit_accuracy(text, spoken)["accuracy"] != 1.0:
        raise ValueError(f"{identifier}: digits not spelled one by one: {spoken}")
    spoken = arabic_punctuation(spoken)
    return {"id": identifier, "text": text, "category": category, "origin": origin, "source_id": source_id,
            "source_license": licence, "source_url": url, "split": "train",
            "text_bare": strip_tashkeel(text), "spoken_text": spoken, "teacher_text": spoken,
            "phonemes": " ".join(phonemized.symbols), "n_phones": len(phonemized.symbols),
            "phonemes_unknown": list(phonemized.unknown), "subject": subject, "grade": grade,
            "has_latin": bool(re.search(r"[A-Za-z]", text)),
            "latin_terms": [{"term": term, "aliases": aliases} for term, aliases in terms.items()],
            "has_digits": bool(re.search(r"[0-9٠-٩]", text)), "input_form": "tashkeel"}


def course_rows(path):
    lines = [line for line in path.read_text(encoding="utf-8").split("\n") if line.strip() and not line.startswith("#")]
    for index, line in enumerate(lines, 1):
        subject, grade, text, *rest = line.split("\t")
        terms = {}
        for item in filter(None, (rest[0] if rest else "").split(";")):
            term, alias = item.split("=")
            terms[term] = [alias]
        yield row(f"course-{index:03d}", text, "course", "draft course text", f"{path.name}:{index}", "Apache-2.0", "",
                  subject, int(grade), terms)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "data/text/teacher_pilot.jsonl")
    args = parser.parse_args()
    rows = list(course_rows(ROOT / "data/text/teacher_pilot_course.tsv"))

    wanted = dict(UTILITY)
    for index, (category, text) in enumerate(templated(400, SEED)):
        key = "date_hijri" if "هـ" in text else category
        if wanted.get(key, 0) > 0:
            try:
                rows.append(row(f"tpl-{key}-{wanted[key]}", text, category, "written for this project (template)",
                                f"build_corpus.py:{SEED}:{index}", "Apache-2.0", ""))
                wanted[key] -= 1
            except ValueError:
                continue                                     # the front end reads this code as a quantity: next one

    v1 = [json.loads(line) for line in (ROOT / "data/text/corpus_v1.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]
    pick = random.Random(SEED)
    for category, count in SPEECH.items():
        for source in pick.sample([r for r in v1 if r["category"] == category], count):
            rows.append(row(f"v1-{source['id']}", source["text"], category, source["origin"], source["source_id"],
                            source["source_license"], source["source_url"]))

    bare = []
    for key in BARE_PAIRS:
        source = next(r for r in rows if r["id"] == key or r["category"] == key)
        bare.append({**source, "id": source["id"] + "-bare", "teacher_text": strip_tashkeel(source["spoken_text"]),
                     "text_bare": strip_tashkeel(source["text"]), "input_form": "bare", "pair_of": source["id"]})
    rows += bare
    missing = {k: v for k, v in wanted.items() if v}
    assert not missing, f"templates ran out: {missing}"
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    latin = sum(r["has_latin"] and r["category"] == "course" and r["input_form"] == "tashkeel" for r in rows)
    print(f"{len(rows)} rows ({len(bare)} bare), {latin} course rows with Latin terms -> {args.output}")


if __name__ == "__main__":
    main()
