"""Corpus v2 round 3 text: new rows toward the 15 h target (Abdullah, 2026-11-21: "we need at
least 15 high quality hours"). Sources he picked: v1 utility/templates with NEW values, more
course rows, new written prose. ClArTTS classical is not used this round.

Everything goes through the same pipeline as round 2 (build_corpus_v2): CATT/flan-t5/rawi
consensus for unvocalized text, transfer_marks (voters only add marks), the text contract,
the kasra of إ, labels from the rules front end, eval-set drop, digit contract, near-duplicate
drop - also against every round-2 row, so nothing is read twice.

    PYTHONPATH=src python3 scripts/build_corpus_v2_r3.py [--templates 2400] [--v1-templates 600]
      -> data/text/corpus_v2_r3.jsonl  (+ work/corpus-v2/corpus_v2_r3.* side files)

New prose lives in data/text/written_r3/<category>.txt: one bare MSA sentence per line, written
WITH its hamzas and its punctuation (؟ ! ، .), 40-160 characters, no digits, no Latin letters.

E23 long passages (2026-11-27) live in data/text/written_r3_long/<category>.txt, one 20-30 s
passage per line with a ``# @length=MIN-MAX`` header. They use their own length band and the
500-phone cap that fits one model call, but the same consensus and front-end pipeline.
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import build_corpus_v2 as v2                                                    # noqa: E402
from build_corpus import templated                                             # noqa: E402
from templates_r3 import PLAN, templated_r3                                     # noqa: E402
from tiny_voca.config import Config                                             # noqa: E402
from tiny_voca.text import strip_tashkeel                                       # noqa: E402

R2 = ROOT / "data/text/corpus_v2_r2.jsonl"
PROSE_DIR = ROOT / "data/text/written_r3"
LONG_PROSE_DIR = ROOT / "data/text/written_r3_long"
MAX_PHONES = Config().max_tokens - 12       # infer.py reserves 12 phonemes for one call (500 today)
SEED = 20261124
NUMBER_SHARE = 0.25          # number-carrier rows stay about a quarter of the corpus (2026-11-20 rule)
NUMBER_CATEGORIES = set(v2.NUM_CAPS) | {category for category, *_ in PLAN}
V1_KINDS = ("phone", "order_id", "otp", "iban")   # v1 kinds round 3 has no own carriers for


# Loanwords and foreign names a teacher may mispronounce (E21): rows holding one are tagged
# `loanword` so the score sheet can report their reject rate.
LOANWORDS = ("إلكترون", "إِلِكْتْرُون", "أكسجين", "أُكْسُجِين", "كربون", "كَرْبُون", "هيدروجين", "هِيدْرُوجِين",
             "نيوتن", "إقليدس", "إِقْلِيدِس", "أينشتاين", "أَيْنِشْتَايْن", "جين", "جِين", "ليزر", "لِّيزَر",
             "فوتون", "فُوتُون", "ميكروب", "مِيكْرُوب", "بروتين", "بُرُوتِين", "بروتون", "بُرُوتُون",
             "نيوترون", "نُيُوتْرُون", "ريبوسوم", "رِّيبُوسُوم", "هيماتيت", "هِيمَاتِيت", "جلفان", "جَلْفَان",
             "سنتيمتر", "سَنْتِيمِتْر", "كيلومتر", "كِيلُومِتْر", "كيلوجرام", "كِيلُوجْرَام", "لتر", "لِّتْر",
             "ديكور", "دِيكُور", "موسيقى", "مُوسِيقِ", "كرتون", "كَرْتُون", "نيكوتين", "نِّيكُوتِين",
             "أنوفيليس", "الأنوفيليس", "بلازم", "بِلَازْم", "هيدروليك", "هِيدْرُولِيك", "لوغاريتم", "لُّوغَارِيتْم",
             "ميتوكندري", "مِيتُوكُنْدْرِ", "كالسيوم", "كَالْسِيُوم", "سافانا", "سَّافَانَا", "جيولوج", "جِيُولُوج")
TAG = re.compile(r"#\s*@(.*)")
META = {}          # stripped text -> tag-header fields of its file section (E21)


def written_prose():
    pools = {}
    for path in sorted(PROSE_DIR.glob("*.txt")):
        meta, kept = {}, []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                found = TAG.match(line)
                if found:
                    meta = dict(pair.split("=", 1) for pair in found.group(1).split() if "=" in pair)
                continue
            kept.append(line)
            META[strip_tashkeel(line)] = meta
        pools[path.stem] = kept
    return pools


def long_prose_candidates():
    """E23 passages: one clip each, own length band from the ``@length`` header, capped
    at ``MAX_PHONES`` so the teacher can read a passage in one call. Files without the
    header are skipped — the 40-160 default would silently drop every passage."""
    rows = []
    if not LONG_PROSE_DIR.exists():
        return rows
    for path in sorted(LONG_PROSE_DIR.glob("*.txt")):
        band, lines = None, []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                found = re.match(r"#\s*@length=(\d+)-(\d+)\s*$", line)
                if found:
                    band = (int(found.group(1)), int(found.group(2)))
                continue
            lines.append(line)
        if band is None:
            print(f"[long] {path.name}: no @length header; skipped", file=sys.stderr)
            continue
        for index, text in enumerate(lines):
            rows.append(dict(
                id=f"long3-{path.stem}-{index:03d}", text=text,
                source_file=f"written_r3_long/{path.name}",
                source_id=f"data/text/written_r3_long/{path.name}:{index}",
                origin="written for this project", source_license="Apache-2.0", source_url="",
                block="prose", category=path.stem, subject="", grade="",
                length_band=band, max_phones=MAX_PHONES, long_passage=True))
    return rows


def annotate(row):
    """register / subject / band from the file's tag headers; `loanword` tag from LOANWORDS."""
    meta = META.get(strip_tashkeel(row["text"]), {})
    for key in ("register", "subject", "band"):
        if meta.get(key) and not row.get(key):
            row[key] = meta[key]
    if meta.get("addressee"):
        row.setdefault("tags", []).append(f"addressee_{meta['addressee']}")
    if row.get("long_passage"):          # E23: one 20-30 s clip, scored with its own pace band
        row.setdefault("tags", []).append("long_passage")
    if row.get("private_only"):          # MoE OCR rows: licence unclear, private until Abdullah decides (E21)
        row.setdefault("tags", []).append("private_only")
    if any(word in row["text"] for word in LOANWORDS):
        row.setdefault("tags", []).append("loanword")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--templates", type=int, default=2400, help="round-3 template rows drawn before caps")
    parser.add_argument("--v1-templates", type=int, default=600, help="v1 template draws (only phone/order/otp/iban kept)")
    parser.add_argument("--course", type=int, default=2000, help="course rows wanted (all unused, if fewer)")
    parser.add_argument("--cap-per-file", type=int, default=30)
    parser.add_argument("--output", type=Path, default=ROOT / "data/text/corpus_v2_r3.jsonl")
    args = parser.parse_args()
    v2.args = argparse.Namespace(output=args.output, skip_diacritize=False)

    stats = v2.Stats()
    r2 = [json.loads(line) for line in R2.open(encoding="utf-8") if line.strip()]
    r2_ids = {row["id"] for row in r2}
    prior = [v2.gram_set(strip_tashkeel(row["text"])) for row in r2]

    utility = []
    drawn = [(c, t) for c, t in templated(args.v1_templates, seed=SEED) if c in V1_KINDS]
    drawn += templated_r3(args.templates, seed=SEED)   # decimals, currencies, 24h, Gregorian/Hijri, datetimes, ranges
    for index, (category, text) in enumerate(drawn):
        utility.append(dict(id=f"tpl3-{index:05d}", text=text.strip(), category=category,
                            origin="written for this project (template)",
                            source_id=f"build_corpus_v2_r3.py:{SEED}:{index}",
                            source_license="Apache-2.0", source_url="", block="utility"))
    stats.note("utility_templates", len(utility))

    v2.COURSE_FILES = v2.COURSE_FILES + ("course_moe_v2.jsonl",)   # E21: unused MoE files, hand-reviewed
    v2.WRITTEN_PROSE = written_prose()          # round-3 prose rides the course pipeline (consensus + yardstick)
    stats.note("written_prose_r3", sum(len(v) for v in v2.WRITTEN_PROSE.values()))
    long_rows = long_prose_candidates()          # E23 passages: same pipeline, own band and phone cap
    stats.note("long_passages", len(long_rows))
    picked = v2.pick_course(stats, n=args.course, cap_per_file=args.cap_per_file,
                            extra_candidates=long_rows)
    for row in picked:
        if row["block"] == "prose":
            row["id"] = row["id"].replace("prose2-", "prose3-")
            row["source_id"] = row["source_id"].replace("build_corpus_v2.py:prose", "data/text/written_r3")
    course = [annotate(row) for row in picked if row["block"] == "course" and row["id"] not in r2_ids]
    prose = [annotate(row) for row in picked if row["block"] == "prose"]
    stats.note("course_unused", len(course))

    final = v2.assemble((("utility", utility), ("course", course), ("prose", prose)), stats, prior=prior, seed=SEED)
    # keep number carriers near a quarter of the new rows (seeded)
    numbers = [row for row in final if row["category"] in NUMBER_CATEGORIES]
    others = [row for row in final if row["category"] not in NUMBER_CATEGORIES]
    cap = round(NUMBER_SHARE / (1 - NUMBER_SHARE) * len(others))
    if len(numbers) > cap:
        keep = set(id(row) for row in random.Random(SEED).sample(numbers, cap))
        stats.note("number_share_cap", len(numbers) - cap)
        final = [row for row in final if row["category"] not in NUMBER_CATEGORIES or id(row) in keep]
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in final), encoding="utf-8")
    summary = {"rows": len(final), "blocks": dict(__import__("collections").Counter(r["block"] for r in final)),
               "categories": dict(__import__("collections").Counter(r["category"] for r in final).most_common()),
               "drops": dict(stats.counts)}
    v2.side_file("build_stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
