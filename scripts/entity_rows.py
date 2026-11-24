"""Round-3 entity rows (data/text/written_r3/*.tsv): checks and the keyword rule.

Each row is one sentence in two forms: ``raw``, as a client would type it (digits,
symbols, Latin letters, abbreviations), and ``spoken``, the fully vocalized MSA a
voice must say. ``spoken`` is what the teacher reads; ``raw`` is the front-end test
(``normalize_text(raw)`` should say what ``spoken`` says).

Columns: id, category, domain, raw, spoken, keywords, note.

``keywords``: the words a listener must hear. Keywords are separated by ``;``, the
written forms one keyword may take in a transcript by ``|`` (the spoken form first,
then the digit or Latin forms an ASR may write instead). Forms are compared after
``scoring_text``, so tashkeel, hamza seats and numerals do not matter.

The rule for eval and probes: a keyword is MISSED when neither transcript (Whisper
and Cohere) contains any of its forms. One recogniser hearing it is enough.

    python3 scripts/entity_rows.py data/text/written_r3/*.tsv          # checks + front-end report
"""

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from tiny_voca.text import PHONE_SET, normalize_text, phonemize, scoring_text  # noqa: E402

COLUMNS = ("id", "category", "domain", "raw", "spoken", "keywords", "note")


def read_rows(path):
    lines = [line for line in Path(path).read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]
    rows = list(csv.DictReader(lines, delimiter="\t", quoting=csv.QUOTE_NONE))
    for row in rows:
        if tuple(row) != COLUMNS:
            raise ValueError(f"{path}: columns {tuple(row)} != {COLUMNS}")
    return rows


def parse_keywords(cell):
    """``[[form, ...], ...]``: one list of written forms per keyword."""
    return [[form.strip() for form in keyword.split("|") if form.strip()] for keyword in cell.split(";") if keyword.strip()]


def _spelled_digits(text):
    """A transcript's numerals read digit by digit: phone and code digits, which
    ``scoring_text`` would otherwise read as one big number."""
    return re.sub(r"\d+", lambda m: " ".join(m[0]), text)


def _readings(transcript):
    return {f" {scoring_text(transcript)} ", f" {scoring_text(_spelled_digits(transcript))} "}


PROCLITICS = "وفبلك"                   # a keyword may be written joined to one of these (وَخَمْسٍ, لِمِئَةٍ)


def _variants(form):
    norm = scoring_text(form)
    if not norm:
        return []
    return [f" {norm} "] + [f" {clitic}{norm} " for clitic in PROCLITICS]


def heard(forms, transcript):
    """True if ``transcript`` contains one of the keyword's ``forms`` as whole words."""
    readings = _readings(transcript or "")
    return any(variant in reading for form in forms for variant in _variants(form) for reading in readings)


def missed_keywords(keywords, transcripts):
    """The keywords (by their first form) that NO transcript in ``transcripts`` contains.

    ``transcripts`` holds one text per recogniser (Whisper, Cohere); a keyword one of
    them heard is not missed."""
    return [forms[0] for forms in parse_keywords(keywords) if not any(heard(forms, t) for t in transcripts)]


def check_row(row):
    """Problems with one row: every keyword must be heard in its own ``spoken``
    text, and ``spoken`` must carry no digits or Latin letters."""
    problems = []
    if re.search(r"[0-9A-Za-z٠-٩]", row["spoken"]):
        problems.append("spoken has digits or Latin")
    if row["category"] not in ("stress", "prosody") and not parse_keywords(row["keywords"]):
        problems.append("no keywords")
    for word in missed_keywords(row["keywords"], [row["spoken"]]):
        problems.append(f"keyword not in spoken: {word}")
    return problems


def frontend_status(row):
    """``ok``: the front end gives the phonemes of ``spoken``; ``sound``: the same
    words, other phonemes (a vowel, a case ending); ``words``: other words (wrong,
    missing or left unread). Phonemes, not marks, decide: an unmarked final letter
    and a sukun sound the same."""
    said = normalize_text(row["raw"])
    if scoring_text(said) != scoring_text(row["spoken"]):
        return "words", said
    return ("ok" if _phones(said) == _phones(row["spoken"]) else "sound"), said


def _phones(text):
    return [s for s in phonemize(text).symbols if s in PHONE_SET]


def main(paths):
    failed, counts = 0, {}
    for path in [p for p in paths if p != "-v"]:
        for row in read_rows(path):
            for problem in check_row(row):
                failed += 1
                print(f"{path}:{row['id']}: {problem}")
            status, said = frontend_status(row)
            counts.setdefault(row["category"], {}).setdefault(status, 0)
            counts[row["category"]][status] += 1
            if status != "ok" and "-v" in sys.argv:
                print(f"  {status:5} {row['id']}: {said}")
    for category, by_status in sorted(counts.items()):
        print(f"{category:10} " + " ".join(f"{k}={v}" for k, v in sorted(by_status.items())))
    print(f"{failed} row problems")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
