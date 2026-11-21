"""Round-3 sentence hardness and gap report (Abdullah, 2026-11-21: "add ONLY hard samples (but must
be correct) ... balanced ... rare cases about 15% ... based on gaps and blindspots").

Weights come from measurements, not taste:
  * HARD_PHONES: teacher reject rate when the phone is present in round 2 (work/corpus-v2/v2_final.jsonl,
    1,810 clips; overall 28%). Weight = reject rate / 0.28 - 1, only phones above the baseline.
  * GAP_PHONES: phones round 2 under-covers vs natural MSA (ClArTTS + textbook text), ratio < 0.8.
  * BLINDSPOTS: readings the audits found wrong or unjudgeable (ears 2026-11-20/21 + contrasts).

    python3 scripts/hardness.py data/text/written_r3/*.txt      # per-file hardness + gap report
"""

import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from tiny_voca.text import PHONE_SET, VOWEL_SET, phonemize  # noqa: E402

BASELINE_REJECT = 0.28
REJECT_RATE = {"ʃ": 0.36, "uː": 0.35, "dˤ": 0.33, "z": 0.32, "ɣ": 0.32, "iː": 0.31, "ðˤ": 0.31, "ð": 0.31,
               "dʒ": 0.30, "tˤ": 0.30}
HARD_PHONES = {p: round(r / BASELINE_REJECT - 1, 3) for p, r in REJECT_RATE.items()}
# round 2 / natural MSA per-phone share (round 2 too low)
GAP_PHONES = {"h": 0.52, "ð": 0.65, "dˤ": 0.67, "uː": 0.72, "k": 0.73, "z": 0.78, "w": 0.79}
# share targets per phone (natural MSA, per phone), used by the report
NATURAL_SHARE = {"h": 0.0301, "ð": 0.0067, "dˤ": 0.0058, "uː": 0.0114, "k": 0.0166, "z": 0.0043, "w": 0.0324}

M = "[ً-ْٰ]*"
BLINDSPOTS = {
    # ears: sentence-initial ال read without its hamza+vowel
    "initial_al": re.compile(r"^\W*ٱ?ا" + M + "ل"),
    # ears: و followed by ا (كَتَبُوا) - the alif is silent
    "waw_alif": re.compile("و" + M + r"ا(?=\W|$)"),
    # ears: إِلَّا mispronounced
    "illa": re.compile("إ" + M + "ل" + M + "ا"),
    # audit: wasl after a long vowel (فِي الْبَيْتِ, ذُو الْقَعْدَةِ) - the long vowel shortens
    "wasl_after_long": re.compile(r"(?:ِي|ُو|َا|َى)" + r"\s+ا" + M + "ل"),
    # hamza on every seat
    "hamza_seat": re.compile("[ؤئءآ]"),
    # ة inside an idafa / before a vowel-initial reading: pronounced t
    "ta_marbuta_t": re.compile("ة[ًَُِ-ٍ]" + r"\s+\S"),
    "vocative": re.compile(r"(?:^|\s)يَا\s"),
    "question": re.compile("؟"),
    # contrasts: ض soft in both voices, ق toward ك for 7003, ظ rare
    "dad": re.compile("ض"),
    "qaf": re.compile("ق"),
    "dha": re.compile("ظ"),
    # recogniser-blind: ص (F2 check before /a/ only) and shadda length
    "sad_a": re.compile("ص" + "[ّ]?" + "َ"),
    "shadda": re.compile("ّ"),
}
BLINDSPOT_WEIGHT = {"initial_al": 1.0, "waw_alif": 1.0, "illa": 1.5, "wasl_after_long": 1.0, "hamza_seat": 0.5,
                    "ta_marbuta_t": 0.5, "vocative": 0.5, "question": 0.5, "dad": 0.75, "qaf": 0.25, "dha": 0.75,
                    "sad_a": 0.5, "shadda": 0.2}


def features(text):
    """Phone counts and blindspot hits for one fully vocalized sentence."""
    symbols = phonemize(text).symbols
    phones = collections.Counter()
    for symbol in symbols:
        if symbol not in PHONE_SET:
            continue
        base = symbol[:-1] if symbol.endswith("ː") and symbol not in VOWEL_SET else symbol
        phones[base] += 1
    hits = {name: len(pattern.findall(text)) for name, pattern in BLINDSPOTS.items()}
    return phones, {k: v for k, v in hits.items() if v}


def hardness(text):
    """Hard units per word: measured-hard phones, gap phones and blindspot hits, weighted."""
    phones, hits = features(text)
    words = max(len(text.split()), 1)
    score = sum(HARD_PHONES.get(p, 0) * n for p, n in phones.items())
    score += sum((1 - GAP_PHONES[p]) * n for p, n in phones.items() if p in GAP_PHONES)
    score += sum(BLINDSPOT_WEIGHT[k] * min(n, 3) for k, n in hits.items())
    return round(score / words, 3)


def report(texts):
    total, hits_total, scores = collections.Counter(), collections.Counter(), []
    for text in texts:
        phones, hits = features(text)
        total.update(phones)
        hits_total.update({k: 1 for k in hits})
        scores.append(hardness(text))
    count = sum(total.values()) or 1
    return {"sentences": len(texts),
            "hardness_median": sorted(scores)[len(scores) // 2] if scores else None,
            "gap_phones_share_vs_natural": {p: f"{total[p] / count:.4f} / {NATURAL_SHARE[p]:.4f}" for p in NATURAL_SHARE},
            "sentences_with_blindspot": {k: hits_total[k] for k in BLINDSPOTS}}


def main():
    for path in sys.argv[1:]:
        lines = [x.strip() for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
        print(path, json.dumps(report(lines), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
