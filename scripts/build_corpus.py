"""Build the sentence list of the first release corpus (v1).

    PYTHONPATH=src python3 scripts/build_corpus.py --clartts work/clartts/text.jsonl --output data/text/corpus_v1.jsonl

Sources, each with its licence on every row:

* ClArTTS (MBZUAI, CC BY 4.0): the human-diacritized transcripts of the train
  split, Classical Arabic book text. Fetch the text column only (no audio):
  see ``fetch_clartts_text`` below. The ClArTTS test split is not used, so it
  stays available as a held-out human recording.
* Arabic Speech Corpus sentences already in ``data/text/pilot.tsv`` (CC BY 4.0).
* Sentences written for this project (Apache-2.0): ``data/text/{e0,pilot,
  adopted_cases,written_v1}.tsv`` and the templates below, which fill
  diacritized carrier sentences with seeded phone numbers, dates, order ids,
  one-time codes, IBANs, clock times and amounts. The front end spells every
  number, so the template text carries digits exactly as a client would type them.

Rows that the front end cannot read, or that are in the eval set
(``tiny_voca.evalset``), are dropped. About 2% of the sentences of every
category go to the validation split. The output is the JSONL that
``scripts/generate_audio.py --scripts`` reads.
"""

import argparse
import collections
import json
from pathlib import Path
import random
import sys

from tiny_voca.evalset import LeakFinder
from tiny_voca.text import needs_tashkeel, normalize_text, phonemize, scoring_text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_evals import digit_accuracy  # noqa: E402

DIGIT_KINDS = ("phone", "order_id", "otp", "iban")   # generate_audio.py gates these on digit accuracy

ROOT = Path(__file__).resolve().parents[1]
CLARTTS_URL = "https://huggingface.co/datasets/MBZUAI/ClArTTS"

PHONE = [
    "اِتَّصِلْ بِنَا عَلَى الرَّقْمِ {P} مِنَ التَّاسِعَةِ صَبَاحًا.",
    "رَقْمُ الْهَاتِفِ الْمُبَاشِرِ لِلْقِسْمِ هُوَ {P}.",
    "يُمْكِنُكَ الِاتِّصَالُ بِالْفَرْعِ عَلَى {P} طَوَالَ الدَّوَامِ.",
    "أَرْسِلِ الْمَلَفَّ إِلَى الرَّقْمِ {P} بَعْدَ التَّوْقِيعِ.",
    "اِتَّصِلْ بِخِدْمَةِ الْعُمَلَاءِ عَلَى {P} إِذَا وَاجَهْتَ أَيَّ مُشْكِلَةٍ.",
    "رَقْمُ الْجَوَّالِ الْمُسَجَّلِ لَدَيْنَا هُوَ {P}.",
    "سَنَتَوَاصَلُ مَعَكَ عَلَى الرَّقْمِ {P} خِلَالَ سَاعَةٍ.",
    "لِلْحَجْزِ اِتَّصِلْ عَلَى {P} مِنَ السَّبْتِ إِلَى الْخَمِيسِ.",
]
ORDER = [
    "رَقْمُ الطَّلَبِ هُوَ {O}.",
    "اُكْتُبْ رَقْمَ الْمُعَامَلَةِ {O} فَوْقَ الْإِيصَالِ.",
    "رَقْمُ الْحَجْزِ {O} يُقَدَّمُ عِنْدَ الِاسْتِقْبَالِ.",
    "تَمَّ شَحْنُ الطَّلَبِ رَقْمِ {O} صَبَاحَ الْيَوْمِ.",
    "رَقْمُ الشَّكْوَى {O}، وَسَنُتَابِعُهَا حَتَّى تُحَلَّ.",
    "حُفِظَ الْمَلَفُّ تَحْتَ الرَّقْمِ {O} لِلْمُرَاجَعَةِ.",
    "رَقْمُ الشُّحْنَةِ {O} يَظْهَرُ فِي الرِّسَالَةِ.",
]
OTP = [
    "رَقْمُ التَّحَقُّقِ هُوَ {T}، وَيَنْتَهِي بَعْدَ خَمْسِ دَقَائِقَ.",
    "أَرْسَلْنَا رَمْزًا إِلَى جَوَّالِكَ، رَقْمُهُ {T}.",
    "رَقْمُ الدُّخُولِ {T}، فَلَا تُشَارِكْهُ مَعَ أَحَدٍ.",
    "أَدْخِلْ رَقْمَ التَّأْكِيدِ {T} لِإِتْمَامِ الْعَمَلِيَّةِ.",
]
DATE = [
    "يَبْدَأُ التَّسْجِيلُ يَوْمَ {D} وَيُغْلَقُ بَعْدَ أُسْبُوعَيْنِ.",
    "تَأَجَّلَ مَوْعِدُ التَّسْلِيمِ إِلَى {D} بِقَرَارٍ مِنَ الْإِدَارَةِ.",
    "مَوْعِدُكَ الْقَادِمُ يَوْمَ {D}.",
    "صَدَرَتِ الْفَاتُورَةُ بِتَارِيخِ {D}.",
    "تَنْتَهِي صَلَاحِيَةُ الْبِطَاقَةِ فِي {D}.",
    "وَصَلَتِ الشُّحْنَةُ يَوْمَ {D} إِلَى الْمُسْتَوْدَعِ.",
]
HIJRI = [
    "يُقَامُ الْحَفْلُ يَوْمَ {H}.",
    "صَدَرَ الْقَرَارُ بِتَارِيخِ {H}.",
    "يَبْدَأُ الْفَصْلُ الدِّرَاسِيُّ فِي {H}.",
]
CLOCK = [
    "يَبْدَأُ الِاجْتِمَاعُ السَّاعَةَ {C}.",
    "تُغْلِقُ الصَّيْدَلِيَّةُ أَبْوَابَهَا عِنْدَ {C}.",
    "مَوْعِدُ الرِّحْلَةِ فِي {C} مِنْ مَطَارِ الرِّيَاضِ.",
    "سَأَتَّصِلُ بِكَ قَبْلَ {C}.",
]
AMOUNT = [
    "بَلَغَ الْمَجْمُوعُ {N}.",
    "الْمَبْلَغُ الْمُسْتَحَقُّ هُوَ {N}.",
    "سَجَّلَ الْمَوْقِعُ {N} زِيَارَةً هَذَا الشَّهْرَ.",
    "عَدَدُ الْمُشَارِكِينَ فِي الِاسْتِبْيَانِ {N}.",
]
IBAN = [
    "حَوِّلِ الْمَبْلَغَ إِلَى الْحِسَابِ {I}.",
    "رَقْمُ الْآيْبَانِ الْخَاصُّ بِكَ هُوَ {I}.",
]
GREGORIAN = ["يَنَايِر", "فِبْرَايِر", "مَارِس", "أَبْرِيل", "مَايُو", "يُونْيُو", "يُولْيُو", "أُغُسْطُس", "سِبْتَمْبِر",
             "أُكْتُوبَر", "نُوفَمْبِر", "دِيسَمْبِر"]
HIJRI_MONTHS = ["مُحَرَّمٍ", "صَفَرٍ", "رَبِيعٍ الْأَوَّلِ", "رَجَبٍ", "شَعْبَانَ", "رَمَضَانَ", "شَوَّالٍ", "ذِي الْقَعْدَةِ",
                "ذِي الْحِجَّةِ"]
CLOCKS = ["7:00 صَبَاحًا", "8:15 صَبَاحًا", "9:30 صَبَاحًا", "10:45 صَبَاحًا", "11:30 صَبَاحًا", "12:00 ظُهْرًا",
          "1:30 ظُهْرًا", "3:00 عَصْرًا", "4:15 عَصْرًا", "6:30 مَسَاءً", "8:00 مَسَاءً", "9:45 مَسَاءً"]


def _phone(r):
    kind = r.randrange(5)
    if kind == 0:
        return "05" + "".join(r.choice("0123456789") for _ in range(8))
    if kind == 1:
        return f"+966 5{r.randrange(10)} {r.randrange(100, 1000)} {r.randrange(1000, 10000)}"
    if kind == 2:
        return f"01{r.randrange(1, 8)}" + "".join(r.choice("0123456789") for _ in range(7))
    if kind == 3:
        return f"05{r.randrange(10)}-{r.randrange(100, 1000)}-{r.randrange(1000, 10000)}"
    return "009665" + "".join(r.choice("0123456789") for _ in range(8))


def _order(r):
    kind = r.randrange(3)
    if kind == 0:
        return str(r.randrange(10000, 1000000))
    letters = "".join(r.choice("ABCDEFGHKLMPRSTX") for _ in range(r.choice((2, 3))))
    return f"{letters}-{r.randrange(1000, 10000)}" if kind == 1 else f"#{r.randrange(10000, 100000)}"


def _date(r):
    day, month, year = r.randrange(1, 29), r.randrange(1, 13), r.randrange(2024, 2029)
    kind = r.randrange(3)
    if kind == 0:
        return f"{day}/{month}/{year}"
    if kind == 1:
        return f"{year}-{month:02d}-{day:02d}"
    return f"{day} {GREGORIAN[month - 1]} {year}"


def _iban(r):
    digits = "".join(r.choice("0123456789") for _ in range(22))
    return "SA" + digits[:2] + " " + " ".join(digits[i:i + 4] for i in range(2, 22, 4))


def templated(count, seed=20261118):
    """``count`` structured sentences in fixed shares, reproducible from the seed."""
    r = random.Random(seed)
    fill = {"P": _phone, "O": _order, "T": lambda r: str(r.randrange(100000, 1000000)), "D": _date,
            "H": lambda r: f"{r.randrange(1, 30)} {r.choice(HIJRI_MONTHS)} {r.randrange(1445, 1451)}هـ",
            "C": lambda r: r.choice(CLOCKS), "N": lambda r: str(r.choice((r.randrange(11, 100), r.randrange(100, 10000)))),
            "I": _iban}
    plan = [("phone", PHONE, "P", 0.25), ("order_id", ORDER, "O", 0.2), ("otp", OTP, "T", 0.1), ("date", DATE, "D", 0.17),
            ("date", HIJRI, "H", 0.08), ("clock", CLOCK, "C", 0.08), ("numbers", AMOUNT, "N", 0.07), ("iban", IBAN, "I", 0.05)]
    rows = []
    for category, carriers, slot, share in plan:
        for _ in range(round(count * share)):
            rows.append((category, r.choice(carriers).replace("{" + slot + "}", fill[slot](r))))
    return rows


def tsv_rows(path):
    for index, line in enumerate(line for line in path.read_text(encoding="utf-8").split("\n") if line.strip() and not line.startswith("#")):
        category, text = line.split("\t")
        yield category, text, f"{path.name}:{index + 1}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clartts", type=Path, required=True, help="JSONL with text, file, duration, split (text column only)")
    parser.add_argument("--clartts-limit", type=int, help="Use only this many ClArTTS sentences (seeded sample)")
    parser.add_argument("--templated", type=int, default=1400)
    parser.add_argument("--validation-share", type=float, default=0.02)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261118)
    args = parser.parse_args()
    leaks = LeakFinder()                             # exact, contained or shared 8-word run (lesson L4)
    rows, seen, dropped = [], set(), collections.Counter()

    def add(identifier, category, text, origin, source_id, licence, url):
        key = scoring_text(text)
        if key in seen:
            dropped["duplicate"] += 1
            return
        if leaks(text):
            dropped["in_eval_set"] += 1
            return
        if needs_tashkeel(text) or phonemize(text).unknown:
            dropped["front_end"] += 1
            return
        if category in DIGIT_KINDS and digit_accuracy(text, normalize_text(text))["accuracy"] != 1.0:
            dropped["digits_not_spelled"] += 1               # the front end reads this code as a quantity: no digit contract
            return
        seen.add(key)
        rows.append({"id": identifier, "text": text, "category": category, "origin": origin, "source_id": source_id,
                     "source_license": licence, "source_url": url})

    for name in ("written_v1.tsv", "adopted_cases.tsv", "pilot.tsv", "e0.tsv"):
        for index, (category, text, source_id) in enumerate(tsv_rows(ROOT / "data" / "text" / name)):
            asc = name == "pilot.tsv" and category == "prose"     # the 65 real Arabic Speech Corpus sentences
            add(f"{Path(name).stem}-{index:04d}", category, text,
                "Arabic Speech Corpus (Halabi 2016)" if asc else "written for this project", source_id,
                "CC-BY-4.0" if asc else "Apache-2.0", "http://en.arabicspeechcorpus.com/" if asc else "")
    for index, (category, text) in enumerate(templated(args.templated, args.seed)):
        add(f"tpl-{index:05d}", category, text, "written for this project (template)", f"build_corpus.py:{args.seed}:{index}",
            "Apache-2.0", "")
    clartts = [json.loads(line) for line in args.clartts.read_text(encoding="utf-8").split("\n") if line.strip()]
    clartts = [row for row in clartts if row["split"] == "train"]
    if args.clartts_limit:
        clartts = random.Random(args.seed).sample(clartts, min(args.clartts_limit, len(clartts)))
    for row in clartts:
        add("clartts-" + row["file"].removesuffix(".wav"), "classical", row["text"].strip(), "ClArTTS (MBZUAI, Kulkarni et al. 2023)",
            row["file"], "CC-BY-4.0", CLARTTS_URL)
    r = random.Random(args.seed)
    by_category = collections.defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)
    for members in by_category.values():
        for row in members:
            row["split"] = "train"
        if len(members) >= 20:
            for row in r.sample(members, max(1, round(len(members) * args.validation_share))):
                row["split"] = "validation"
    r.shuffle(rows)                                          # every shard of a parallel run gets the same mix
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    counts = collections.Counter(row["category"] for row in rows)
    print(json.dumps({"rows": len(rows), "validation": sum(row["split"] == "validation" for row in rows),
                      "categories": dict(counts.most_common()), "dropped": dict(dropped)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
