"""Narrator A/B smoke report (docs/corpus-quality-design.md B): which voice x cloning mode
renders round 2. Inputs fetched from the corpus volume:

    modal volume get tiny-voca-corpus-v2 /ab work/corpus-v2/ab --force
    modal volume get tiny-voca-corpus-v2 /audit-ab work/corpus-v2/ab/audit --force
    PYTHONPATH=src python3 scripts/ab_report_v2.py      # -> work/corpus-v2/ab/report.md + listen/index.html

Per condition: sheet v3.1 accept share, WER, pace, label-fit gap, and the fine contrasts
the word gates cannot see (ض over د, ق over ك, ط over ت, sentence-initial ʔ + vowel), next to
the human ClArTTS numbers from the round-1 audit. Ears decide ties.
"""

import collections
import html
import json
import random
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AB = ROOT / "work/corpus-v2/ab"
HUMAN = ROOT / "work/corpus-v2/audit-modal/contrasts_human.jsonl"
CONTRAST_KEYS = ("dˤ", "q", "tˤ", "sˤ")


def load(path):
    return [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]


def contrast_stats(rows):
    out = {}
    for ph in CONTRAST_KEYS:
        m = np.array([x[1] for r in rows for x in r.get("emphatic", []) if x[0] == ph])
        out[ph] = (round(float(np.median(m)), 2), round(float(np.mean(m < 0)), 2), len(m)) if len(m) else None
    initial = np.array([r["initial"] for r in rows if r.get("initial") is not None])
    out["initial_missing"] = round(float(np.mean(initial <= 0)), 2) if len(initial) else None
    return out


def condition(record):
    return f"{record['voice_id'][-4:]}/{record['condition']}"


def main():
    scored = load(AB / "scored.jsonl")
    contrasts = {r["id"]: r for r in load(AB / "audit/contrasts.jsonl")}
    groups = collections.defaultdict(list)
    for r in scored:
        groups[condition(r)].append(r)
    lines = ["# Narrator A/B smoke (40 rows x 4 conditions)", "",
             "| condition | accepted | WER med | pace med | gap med | ض>د med / <0 | ق>ك med / <0 | ط>ت med / <0 | initial ʔV missing |",
             "|---|---|---|---|---|---|---|---|---|"]

    def cells(stats):
        return [f"{stats[k][0]:+.2f} / {stats[k][1]:.0%}" if stats[k] else "-" for k in ("dˤ", "q", "tˤ")] + \
               [f"{stats['initial_missing']:.0%}" if stats["initial_missing"] is not None else "-"]

    human = contrast_stats([r for r in load(HUMAN) if "error" not in r])
    lines.append("| human ClArTTS | - | - | 13.5 | 0.08 | " + " | ".join(cells(human)) + " |")
    for name in sorted(groups):
        rows = groups[name]
        stats = contrast_stats([contrasts[r["id"]] for r in rows if r["id"] in contrasts])
        gap = [r["label_fit"]["gap_pf"] for r in rows if r.get("label_fit", {}).get("gap_pf") is not None]
        lines.append(f"| {name} | {sum(r['status'] == 'accepted' for r in rows)}/{len(rows)} | "
                     f"{np.median([r['normalized_wer'] for r in rows]):.3f} | "
                     f"{np.median([r['phones_per_second'] for r in rows]):.1f} | {np.median(gap):.3f} | "
                     + " | ".join(cells(stats)) + " |")
    reasons = {name: dict(collections.Counter(x for r in rows for x in r["review_reasons"]).most_common(5))
               for name, rows in sorted(groups.items())}
    lines += ["", "Reject reasons per condition:", ""] + [f"- {k}: {v}" for k, v in reasons.items()]
    (AB / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # ears: the same rows in all four conditions, side by side (blind order per row)
    by_row = collections.defaultdict(dict)
    for r in scored:
        by_row[r["text_id"]][condition(r)] = r
    pick = random.Random(20261122)
    focus = [t for t, c in by_row.items() if len(c) == 4 and c[next(iter(c))].get("ab_reason") in
             ("emphatic", "qaf", "initial_al", "final_waw_alif", "illa")]
    listen = AB / "listen"
    (listen / "audio").mkdir(parents=True, exist_ok=True)
    parts, key = [], []
    for text_id in pick.sample(sorted(focus), min(5, len(focus))):
        conds = list(by_row[text_id].items())
        pick.shuffle(conds)
        first = conds[0][1]
        parts.append(f"<h2 dir=rtl>{html.escape(first['text'])}</h2><p>{html.escape(first.get('ab_reason') or '')}</p>")
        for letter, (name, r) in zip("ABCD", conds):
            file = Path(r["audio"]).name
            shutil.copy(AB.parent / r["audio"] if (AB.parent / r["audio"]).exists() else AB / "audio" / file,
                        listen / "audio" / file)
            parts.append(f"<p>{letter} <audio controls preload=none src='audio/{html.escape(file)}'></audio></p>")
            key.append({"row": text_id, "letter": letter, "condition": name})
    (listen / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>A/B smoke: ears</title><style>body{font:15px system-ui;"
        "max-width:50rem;margin:2rem auto}h2{font-size:1.3rem}</style><h1>Which take sounds right? (blind)</h1>"
        "<p>For each sentence rank A–D; the key is in key.json.</p>" + "".join(parts), encoding="utf-8")
    (listen / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
