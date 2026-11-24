"""E21 education-diversity report (docs/plan-dataset-v2-education-diversity.md, "Education diversity axes").

Education rows only. Each input is ``NAME=PATH``; a set may be named several times and is
then pooled:

- ``.txt``: one sentence per line (``data/text/written_r3`` format). Tag headers
  ``# @register=dialogue subject=math band=G4-6 addressee=f`` apply to the lines that follow,
  until the next header;
- ``.jsonl`` with a ``text`` field: course rows, raw utterances or a built corpus. A built corpus is
  filtered to education rows (block ``course`` and the education prose files) unless
  ``--all-rows`` is given. Row fields ``register``, ``subject``, ``band``/``grade`` and
  ``addressee`` are used when present.

Axes: register, speech act, subject x grade band, length bins, opener entropy (top first word
and top 2-word opener share), gap phones vs natural MSA (vocalized rows only, ``hardness.py``),
punctuation (؟ share, ! share, ، per row).

    python3 scripts/diversity_report.py r2=data/text/corpus_v2_r2.jsonl \\
        written=data/text/written_r3/arabic_primary_grammar.txt raw=work/corpus-v2/e21/raw_utterances.jsonl
    python3 scripts/diversity_report.py --json out.json ...
"""

import argparse
import collections
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from tiny_voca.text import scoring_text, strip_tashkeel  # noqa: E402

EDUCATION_PREFIXES = ("arabic_", "science_", "classroom", "dialogue", "feedback", "questions_subject", "course")
REGISTERS = ("lesson_explanation", "classroom_instruction", "textbook_passage", "exam_question", "dialogue_turn",
             "student_answer", "feedback", "story")
ACTS = ("statement", "question", "imperative", "hortative", "vocative", "conditional")
BANDS = ("KG", "G1-3", "G4-6", "G7-9", "G10-12", "?")
LENGTH_BINS = ((40, 70), (70, 110), (110, 161))
TAG = re.compile(r"#\s*@(.*)")

QUESTION_START = re.compile(r"^(?:و|ف)?(?:ما|ماذا|لماذا|لم|كيف|هل|أي|أين|متى|كم|من|أ)\b")
FEEDBACK_START = re.compile(r"^(?:أحسنت|أحسنتم|أحسنتن|ممتاز|ممتازة|رائع|رائعة|أجدت|أجدتم|بارك|إجابة|جميل|عمل|شكرا|"
                            r"لا بأس|اقتربت|اقتربتم|محاولة|صحيح|خطوة)")
ANSWER_START = re.compile(r"^(?:الإجابة|الجواب|نعم|كلا|أظن|أعتقد|أرى|في رأيي|لأن|أجيب|بحسب|أنا)")
VOCATIVE = re.compile(r"(?:^|\s)يا\s")
CONDITIONAL = re.compile(r"(?:^|\s)(?:و|ف)?(?:إذا|عندما|لو|إن|قبل أن|بعد أن|حين|كلما|متى ما|لما)\s")
HORTATIVE = re.compile(r"^(?:هيا|هيا بنا|دعونا|لنبدأ|لن\S+|فلن\S+|تعالوا)")
# second-person imperatives (plural -وا, feminine -ي / -ن, singular common forms)
IMPERATIVE = re.compile(r"^(?:و|ف)?(?:[اأإ]\S{2,}(?:وا|ن|ي)|ان\S+وا|ت\S+وا|قف\S*|قل\S*|قم\S*|خذ\S*|ضع\S*|"
                        r"اكتب|اقرأ|انظر|استمع|ارسم|احسب|حاول|تذكر|تأمل|أعد|أكمل|أجب|لاحظ|راجع|رتب|صل|ركز|"
                        r"ركزوا|حاولوا|تذكروا|لاحظوا|راجعوا|رتبوا|صلوا|كن|كوني|كونوا|هات|هاتوا)$")
FEMININE = re.compile(r"يا (?:طالبات|تلميذات|بنات|فتيات|بنيتي|ابنتي|صغيرتي|مريم|سارة|فاطمة|هند|نور|ليلى|سلمى|"
                      r"زينب|ريم|منى|هدى|ياسمين|آمنة|خديجة|دعاء|رحمة|جنى|ملك|حلا|لينا|عائشة|أسماء|رنا|"
                      r"شهد|سمية|نادية|أمل|سعاد|إيمان)|(?:^|\s)(?:أحسنت|أنت)ِ|(?:اكتبن|اقرأن|افتحن|انظرن|استمعن)")
SINGULAR = re.compile(r"(?:^|\s)(?:أحسنتَ|أحسنت|حاولْ|حاول|أنتَ|تستطيع|اقتربتَ|أجبتَ|يا (?:بني|ولدي|أحمد|محمد|علي|"
                      r"يوسف|عمر|خالد|سامي|كريم|زياد|آدم|مازن|حسن|طارق|بلال|إياد|يحيى|سليم|عادل))")


def subject_of_file(stem):
    """written_r3 file stems: arabic_* -> arabic, science_biology -> biology."""
    if stem.startswith("arabic_"):
        return "arabic"
    if stem.startswith("science_"):
        return stem.split("_", 1)[1]
    return "?"


def tags_of(text):
    return dict(pair.split("=", 1) for pair in text.split() if "=" in pair)


def band_of_grade(grade):
    if grade in (None, ""):
        return "?"
    if isinstance(grade, str):
        if grade in BANDS:
            return grade
        found = re.search(r"\d+", grade)
        if not found:
            return {"secondary": "G10-12", "KG": "KG"}.get(grade, "?")
        grade = int(found.group())
    return "KG" if grade <= 0 else "G1-3" if grade <= 3 else "G4-6" if grade <= 6 else "G7-9" if grade <= 9 else "G10-12"


def load(path, all_rows=False):
    """``[(text, meta), ...]``."""
    path = Path(path)
    rows = []
    if path.suffix == ".txt":
        meta = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                found = TAG.match(line)
                if found:
                    meta = tags_of(found.group(1))
                continue
            rows.append((line, dict({"subject": subject_of_file(path.stem)}, **meta, file=path.stem)))
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "block" in row and not all_rows:
            source = row.get("source_id", "")
            education_prose = row["block"] == "prose" and any(f"/{prefix}" in source or f":{prefix}" in source
                                                               or row.get("category", "").startswith(prefix)
                                                               for prefix in EDUCATION_PREFIXES)
            if row["block"] != "course" and not education_prose:
                continue
        meta = {key: row[key] for key in ("register", "subject", "addressee", "file") if row.get(key)}
        meta["band"] = row.get("band") or band_of_grade(row.get("grade"))
        if row.get("block") == "course" and "register" not in meta:
            meta["register"] = "textbook_passage"
        if row.get("category") and "file" not in meta:
            meta["file"] = row["category"]
        rows.append((row["text"], meta))
    return rows


def acts_of(bare):
    words = bare.split()
    first = words[0] if words else ""
    after_vocative = words[2] if len(words) > 2 and first == "يا" else first
    acts = set()
    if "؟" in bare or "?" in bare:
        acts.add("question")
    if IMPERATIVE.match(first) or IMPERATIVE.match(after_vocative):
        acts.add("imperative")
    if HORTATIVE.match(bare):
        acts.add("hortative")
    if VOCATIVE.search(" " + bare):
        acts.add("vocative")
    if CONDITIONAL.search(" " + bare):
        acts.add("conditional")
    if not acts - {"vocative"}:
        acts.add("statement")
    return acts


def register_of(bare, meta, acts):
    if meta.get("register"):
        return meta["register"]
    if FEEDBACK_START.match(bare):
        return "feedback"
    if ANSWER_START.match(bare):
        return "student_answer"
    if "question" in acts and QUESTION_START.match(bare):
        return "exam_question"
    if acts & {"imperative", "hortative"}:
        return "classroom_instruction"
    return "lesson_explanation"


def entropy(counter):
    total = sum(counter.values()) or 1
    return -sum(n / total * math.log2(n / total) for n in counter.values() if n)


def report(rows):
    from diacritize import mark_ratio
    from hardness import NATURAL_SHARE, features
    n = len(rows)
    registers, acts, subjects, cells, lengths = (collections.Counter() for _ in range(5))
    firsts, openers, address = collections.Counter(), collections.Counter(), collections.Counter()
    phones, vocalized = collections.Counter(), 0
    q = bang = commas = 0
    for text, meta in rows:
        bare = strip_tashkeel(text).strip()
        key = scoring_text(text).split()
        row_acts = acts_of(bare)
        acts.update(row_acts)
        registers[register_of(bare, meta, row_acts)] += 1
        subject = meta.get("subject", "?")
        band = meta.get("band", "?")
        subjects[subject] += 1
        cells[(subject, band)] += 1
        size = len(bare)
        for low, high in LENGTH_BINS:
            if low <= size < high:
                lengths[f"{low}-{high - 1}"] += 1
                break
        else:
            lengths["<40" if size < 40 else ">160"] += 1
        if key:
            firsts[key[0]] += 1
            openers[" ".join(key[:2])] += 1
        if meta.get("addressee") == "f" or FEMININE.search(text) or FEMININE.search(bare):
            address["feminine"] += 1
        elif meta.get("addressee") == "s" or SINGULAR.search(text):
            address["singular"] += 1
        q += "؟" in text or "?" in text
        bang += "!" in text
        commas += text.count("،")
        if mark_ratio(text) >= 0.5:
            vocalized += 1
            row_phones, _ = features(text)
            phones.update(row_phones)
    total_phones = sum(phones.values()) or 1
    share = lambda c: {k: round(v / max(n, 1), 4) for k, v in c.most_common()}   # noqa: E731
    return {
        "rows": n,
        "register": share(registers),
        "speech_act": share(acts),
        "addressee": share(address),
        "subject": dict(subjects.most_common()),
        "subject_x_band": {f"{s}|{b}": c for (s, b), c in sorted(cells.items())},
        "bands": dict(collections.Counter(b for (_, b), c in cells.items() for _ in range(c))),
        "length": share(lengths),
        "top_first_word": firsts.most_common(1)[0] if firsts else None,
        "top_first_word_share": round(firsts.most_common(1)[0][1] / max(n, 1), 4) if firsts else 0,
        "top_opener": openers.most_common(1)[0] if openers else None,
        "top_opener_share": round(openers.most_common(1)[0][1] / max(n, 1), 4) if openers else 0,
        "openers_over_1pct": sum(1 for _, c in openers.items() if c / max(n, 1) > 0.01),
        "opener_entropy_bits": round(entropy(openers), 2),
        "vocalized_rows": vocalized,
        "gap_phone_ratio": {p: round(phones[p] / total_phones / NATURAL_SHARE[p], 2) for p in NATURAL_SHARE}
        if vocalized else {},
        "question_share": round(q / max(n, 1), 4),
        "bang_share": round(bang / max(n, 1), 4),
        "comma_per_row": round(commas / max(n, 1), 3),
    }


def verdict(after, before):
    """The plan's pass rule, per axis: toward target and not worse than ``before`` (round 2)."""
    out = {}
    out["question_share>=0.06"] = after["question_share"] >= 0.06 or after["question_share"] >= before["question_share"]
    out["bang<=0.01"] = after["bang_share"] <= 0.01
    out["comma<=1"] = after["comma_per_row"] <= 1.0
    out["top_first_word<=4%"] = after["top_first_word_share"] <= 0.04 or \
        after["top_first_word_share"] <= before["top_first_word_share"]
    out["top_opener<=1%"] = after["top_opener_share"] <= 0.01 or after["top_opener_share"] <= before["top_opener_share"]
    out["registers>=before"] = len(after["register"]) >= len(before["register"])
    out["acts>=before"] = len(after["speech_act"]) >= len(before["speech_act"])
    out["subjects>=before"] = len(after["subject"]) >= len(before["subject"])
    gaps = after.get("gap_phone_ratio") or {}
    base = before.get("gap_phone_ratio") or {}
    out["gap_phones_not_worse"] = all(gaps.get(p, 0) >= min(base.get(p, 0), 1.0) - 0.02 for p in gaps)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="NAME=PATH (repeat NAME to pool)")
    parser.add_argument("--all-rows", action="store_true")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--compare", nargs=2, metavar=("AFTER", "BEFORE"), help="apply the pass rule")
    args = parser.parse_args()
    sets = collections.OrderedDict()
    for item in args.inputs:
        name, _, path = item.partition("=")
        sets.setdefault(name, []).extend(load(path, args.all_rows))
    result = {name: report(rows) for name, rows in sets.items()}
    if args.compare:
        after, before = args.compare
        result["pass_rule"] = verdict(result[after], result[before])
    text = json.dumps(result, ensure_ascii=False, indent=1)
    if args.json:
        args.json.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
