"""Parse the LLM-written teacher utterances in data/text/raw/*.md (E21, 2026-11-24).

Each Arabic utterance sits in «...» under a ``## Batch`` (grade) and ``### N. Subject`` header.
English utterances (no Arabic letters) are dropped: the model is Arabic only. The chat residue in
01_grade1.md (the setting questions and the JSONL sample block) holds no «» text, so it never parses.

    python3 scripts/raw_classroom.py > work/corpus-v2/e21/raw_utterances.jsonl
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/text/raw"
QUOTE = re.compile(r"«([^»]+)»")
ARABIC = re.compile(r"[ء-ي]")
LATIN = re.compile(r"[A-Za-z]")
GRADE = re.compile(r"Grade (\d+)|KG\s?(\d)|Pre-KG")
SUBJECTS = (
    ("English", "english"), ("Foreign Language", "foreign_language"), ("الإنجليزية", "english"),
    ("Arabic", "arabic"), ("اللغة العربية", "arabic"), ("Pre-Reading", "arabic"),
    ("Physical", "pe"), ("Gross Motor", "pe"),
    ("Statistics", "statistics"), ("Math", "math"), ("Numeracy", "math"),
    ("Integrated Sciences", "science"), ("Physics", "physics"), ("Chemistry", "chemistry"),
    ("Biology", "biology"), ("Science", "science"), ("Social Studies", "social_studies"),
    ("History", "history"), ("Geography", "geography"), ("Philosophy", "philosophy"),
    ("Psychology", "psychology"), ("Religious", "religion"), ("Programming", "ict"),
    ("Computer", "ict"), ("Information", "ict"), ("Art Education", "art"), ("Music", "music"),
    ("Tokkatsu", "activities"), ("Activities", "activities"),
    ("Pass/Fail", "pass_fail"), ("Discover", "discover"), ("Social-Emotional", "social_emotional"),
)


def band_of(grade):
    if grade is None or grade <= 0:
        return "KG"
    if grade <= 3:
        return "G1-3"
    if grade <= 6:
        return "G4-6"
    if grade <= 9:
        return "G7-9"
    return "G10-12"


def subject_of(header):
    for key, subject in SUBJECTS:
        if key in header:
            return subject
    return "other"


def utterances():
    for path in sorted(RAW.glob("*.md")):
        grade = 1 if path.name.startswith("01_") else None
        subject, unit = "other", ""
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("## ") or stripped.startswith("### Batch"):
                found = GRADE.search(stripped)
                if found:
                    grade = int(found.group(1)) if found.group(1) else 0
            elif re.match(r"#{3,4} \d+\.", stripped):
                subject = subject_of(stripped)
            elif re.match(r"\d+\.\s+\*\*", stripped) or stripped.startswith("**"):
                unit = re.sub(r"[*_]", "", stripped).strip(" :0123456789.")
            if stripped.startswith("```"):
                continue
            for text in QUOTE.findall(line):
                text = text.strip()
                if not ARABIC.search(text) or len(LATIN.findall(text)) > len(ARABIC.findall(text)):
                    continue
                yield dict(id=f"raw-{path.stem}-{number:04d}", file=path.name, line=number,
                           grade=grade, band=band_of(grade), subject=subject, unit=unit, text=text)


if __name__ == "__main__":
    for row in utterances():
        sys.stdout.write(json.dumps(row, ensure_ascii=False) + "\n")
