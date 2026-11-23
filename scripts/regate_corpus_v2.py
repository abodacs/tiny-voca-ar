"""Join the corpus v2 audit (scripts/audit_corpus_v2.py outputs) with the frozen
score, calibrate every judge on HUMAN speech, and re-gate (CPU, free).

Inputs (work/corpus-v2/audit/ by default): phones.jsonl, phones_human.jsonl,
whisper_human.jsonl, words.jsonl, lint.jsonl + the frozen scored manifest.

    PYTHONPATH=src python3 scripts/regate_corpus_v2.py calibrate
    PYTHONPATH=src python3 scripts/regate_corpus_v2.py regate      # writes regated.jsonl + regate_summary.json

Principle: a judge may only reject what it rejects rarely on correct human
speech. Every threshold below is a human percentile, set BEFORE looking at
which corpus clips it keeps.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

from tiny_voca.harakat import DEFAULT_VOWEL_FLOOR, DIGIT_VOWEL_FLOOR

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "work/corpus-v2/audit"
MANIFEST = ROOT / "work/corpus-v2/modal/scored_manifest.jsonl"
AUDIO_ROOT = ROOT / "work/corpus-v2/modal/vol"
HUMAN_PCT = 99          # a judge's reject line = this percentile of human clips
WORD_FAIL_SHARE = 0.6   # a word "fails" when at least this share of its phones are errors (and >= 3)


def load(path, key="id"):
    rows = [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]
    return {r[key]: r for r in rows} if key else rows


def word_sizes(text):
    """Label phones per word index (same word split as audit_corpus_v2.label_phones)."""
    import sys
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    from audit_corpus_v2 import label_phones
    _, word_of = label_phones(text)
    return {str(k): v for k, v in collections.Counter(word_of).items()}


def word_fails(p, sizes):
    """Words whose phones are mostly wrong: a dropped/garbled word, not recogniser noise."""
    return sum(1 for w, errors in (p.get("bad_words") or {}).items()
               if errors >= 3 and errors >= WORD_FAIL_SHARE * sizes.get(w, 99))


def floor_flags(margins, floor):
    return bool(margins) and any(m[2] < floor for m in margins)


def calibrate(audit):
    human = [h for h in load(audit / "phones_human.jsonl", None) if "error" not in h]
    words = load(audit / "whisper_human.jsonl", None) if (audit / "whisper_human.jsonl").exists() else []
    cal = {"human_clips": len(human)}
    for key in ("gap_pf", "per", "head_err", "tail_err", "glottal_ins"):
        v = np.array([h[key] for h in human], dtype=float)
        cal[key] = {str(p): round(float(np.percentile(v, p)), 4) for p in (50, 90, 95, 99)}
    texts = {x["id"]: x["text"] for x in words}
    if texts:
        fails = [word_fails(h, word_sizes(texts[h["id"]])) for h in human if h["id"] in texts]
        cal["word_fails"] = {str(p): float(np.percentile(fails, p)) for p in (50, 90, 95, 99)}
        cal["word_fails_share_ge1"] = round(float(np.mean(np.array(fails) >= 1)), 3)
    cal["haraka_flag_share"] = {str(f): round(float(np.mean([floor_flags(h["margins"], f) for h in human
                                                              if h["margins"]])), 3)
                                for f in (-1.0, -2.0, -3.0, -4.0, -5.0, -6.5, -8.0)}
    if words:
        w = np.array([x["wer"] for x in words])
        cal["whisper_wer"] = {str(p): round(float(np.percentile(w, p)), 4) for p in (50, 90, 95, 99)}
        cal["whisper_wer_over_0.15"] = round(float(np.mean(w > 0.15)), 3)
    return cal


def sheet_v3(cal):
    """Score sheet v3: every judge's line from the human calibration (written before gating)."""
    v1 = json.loads((ROOT / "scripts/score_sheet_v2.json").read_text(encoding="utf-8"))
    floors = cal["haraka_flag_share"]
    floor = max(float(f) for f, share in floors.items() if share <= 0.05)      # human clips flagged <= 5%
    return {
        "version": 3.2, "frozen": True,
        "source": "human ClArTTS test clips (scripts/regate_corpus_v2.py calibrate), set before re-gating",
        # Ears 2026-11-21 (Abdullah, work/listen-corpus-v2-audit): most clips that ONLY the -1.0 floor
        # rejected are bad. The recogniser fits teacher audio far better than human audio (gap median
        # 0.03 vs 0.08), so a human-calibrated floor is too lenient on the teacher. Floors stay v1.
        "haraka_floor": {"default": DEFAULT_VOWEL_FLOOR, "course": DIGIT_VOWEL_FLOOR, "digits": DIGIT_VOWEL_FLOOR},
        "haraka_floor_human_5pct": floor,
        "gap_pf_max": cal["gap_pf"]["99"],
        "word_fails_max": cal["word_fails"]["99"],
        # Whisper fails 26% of HUMAN classical clips at 0.15, so a WER fail does not prove a bad take.
        # It is still not relaxed: at 0.4 the spot check let in real slips (ه->ح, ق->ك, ض->د, a garbled
        # first word) that label fit cannot see on short words. A false reject costs one re-render
        # (best-of-N); a false accept teaches a wrong sound. WER fails go to `regenerate`, not to the set.
        "wer_max": {"default": 0.15},
        "wer_human_fail_share_classical": cal["whisper_wer_over_0.15"],
        "cer_course_flag": 0.05, "digits_exact": True,
        "latin_term_gate": False,     # Whisper writes Latin as Arabic variants: hit share is a floor, report only
        **{key: v1[key] for key in ("pace_bands", "mid_silence_max_s", "clipped_max_ratio", "buzz_max_flatness",
                                    "f0_tolerance_ratio", "f0_ref_hz", "canary")},
        "kept_from_v1": "pace bands, artifact lines, f0 band, canary (style and signal gates; no human set for them)",
        # Ears 2026-11-21 (Abdullah): 7003's ~17 phones/s sounds MORE human to him than 7001. Pace is style,
        # not error: 7003 gets its own band (A/B continuation p10 14.9 / p50 17.2 / p90 18.7). Every other
        # judge is unchanged. With it, 7003 + continuation passes 28/40 in the A/B (8/40 on the block bands).
        "pace_bands_by_voice": {"designed-narrator-7003": [13.0, 20.5]},
    }


V1_KEEP = {"pace_slow", "pace_fast", "mid_silence", "clipping", "buzz", "f0_off"}


def regate(audit, sheet):
    import sys
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    scored = load(MANIFEST)
    phones = {k: v for k, v in load(audit / "phones.jsonl").items() if "error" not in v}
    words = load(AUDIT / "words.jsonl")
    lint = load(AUDIT / "lint.jsonl")
    relabel = load(audit / "relabel.jsonl") if (audit / "relabel.jsonl").exists() else {}
    out = []
    for cid, r in scored.items():
        p, w = phones.get(cid), words[cid]
        reasons = [x for x in r["review_reasons"] if x in V1_KEEP]
        wer_max = sheet["wer_max"].get(r["block"], sheet["wer_max"]["default"])
        if w["wer2"] > wer_max:
            reasons.append("asr_mismatch")
        if r["block"] == "course" and w["cer2"] > sheet["cer_course_flag"]:
            reasons.append("cer_flag")
        if w["digits2"] and not w["digits2"]["exact"]:
            reasons.append("digit_mismatch")
        if p is None:
            reasons.append("not_judged")
        else:
            floors = sheet["haraka_floor"]
            floor = floors["digits"] if r["category"] in ("phone", "order_id", "otp", "iban") else \
                floors.get(r["block"], floors["default"])
            if any(m[2] < floor for m in (p["margins"] or [])):
                reasons.append("haraka_mismatch")
            if p["gap_pf"] > sheet["gap_pf_max"]:
                reasons.append("label_misfit")
            fails = p.get("word_fails")
            if fails is None:      # pre-label_fit audit file: rebuild from bad_words
                sizes = word_sizes(r["text"])
                fails = [w_ for w_, e in (p.get("bad_words") or {}).items()
                         if e >= 3 and e >= WORD_FAIL_SHARE * sizes.get(w_, 99)]
            if len(fails) > sheet["word_fails_max"]:
                reasons.append("word_dropped")
        issues = lint[r["text_id"]]["issues"]
        fixed = relabel.get(cid)
        relabeled = bool(issues == ["hamza_vowel_missing"] and fixed and fixed["gap_pf_repaired"] < fixed["gap_pf"]
                         and fixed["gap_pf_repaired"] <= sheet["gap_pf_max"])
        if issues and not relabeled:
            reasons.append("text_contract")
        out.append({"id": cid, "text_id": r["text_id"], "voice": r["voice_id"][-4:], "block": r["block"],
                    "category": r["category"], "v1_status": r["status"], "v1_reasons": r["review_reasons"],
                    "reasons": reasons, "status": "review" if reasons else "accepted",
                    "gap_pf": (fixed["gap_pf_repaired"] if relabeled else p["gap_pf"]) if p else None,
                    "wer2": w["wer2"], "relabeled_text": fixed["repaired"] if relabeled else None})
    return out


def write_manifest(rows, audit):
    """The frozen scored manifest with v3 decisions: status, review_reasons, and the relabeled
    text (contract repair verified on the audio). This is what publish_corpus_v2 reads."""
    scored = load(MANIFEST)
    phones = load(audit / "phones.jsonl")
    out = AUDIT / "scored_manifest_v3.jsonl"
    with out.open("w", encoding="utf-8") as stream:
        for r in rows:
            record = dict(scored[r["id"]])
            record["v1_status"], record["v1_review_reasons"] = record["status"], record["review_reasons"]
            record["status"], record["review_reasons"] = r["status"], r["reasons"]
            record["score_sheet"] = "scripts/score_sheet_v3.json"
            record["label_fit"] = {k: phones[r["id"]].get(k) for k in ("gap_pf", "per", "head_err", "tail_err")}
            record["label_fit"]["gap_pf"] = r["gap_pf"]
            if r["relabeled_text"]:
                record["text_v1"], record["text"] = record["text"], r["relabeled_text"]
                record["relabeled"] = "explicit kasra on hamza-below (text_contract.explicit_hamza_vowel)"
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def summarize(rows):
    c = collections.Counter
    flips = c((r["v1_status"], r["status"]) for r in rows)
    by = collections.defaultdict(lambda: [0, 0, 0])
    for r in rows:
        for key in (("voice", r["voice"]), ("block", r["block"]), ("category", r["category"])):
            by[key][0] += 1
            by[key][1] += r["v1_status"] == "accepted"
            by[key][2] += r["status"] == "accepted"
    return {"clips": len(rows), "accepted_v1": sum(r["v1_status"] == "accepted" for r in rows),
            "accepted_v3": sum(r["status"] == "accepted" for r in rows),
            "flips": {f"{a}->{b}": n for (a, b), n in flips.items()},
            "reasons_v3": dict(c(x for r in rows for x in r["reasons"]).most_common()),
            "single_cause_v3": dict(c(r["reasons"][0] for r in rows if len(r["reasons"]) == 1).most_common()),
            "yield": {f"{k[0]}:{k[1]}": {"clips": v[0], "v1": v[1], "v3": v[2]} for k, v in sorted(by.items())}}


def listen_pack(out_dir, per_section=10, seed=20261121):
    """Ears where the judges disagree (docs/corpus-quality-design.md F): each section is a
    decision the machines made that a listener can overturn. Verdicts go in verdicts.csv."""
    import csv
    import html
    import random
    import shutil
    rows = load(AUDIT / "regated.jsonl")
    scored = load(MANIFEST)
    pick = random.Random(seed)
    sections = [
        ("Recovered: only the old vowel floor rejected these (-1.0 flags 57% of human clips)",
         [r for r in rows.values() if r["status"] == "accepted" and r["v1_reasons"] == ["haraka_mismatch"]]),
        ("Relabeled: label gained the kasra of إ; audio unchanged. Does the speaker say ʔi?",
         [r for r in rows.values() if r["relabeled_text"] and r["status"] == "accepted"]),
        ("Caught: accepted before, rejected now (wrong digit, dropped word, label misfit)",
         [r for r in rows.values() if r["v1_status"] == "accepted" and set(r["reasons"]) &
          {"digit_mismatch", "word_dropped", "label_misfit"}]),
        ("Disagreement: audio fits its label well, but Whisper heard other words. Whose error?",
         [r for r in rows.values() if r["status"] != "accepted" and r["reasons"] == ["asr_mismatch"]
          and (r["gap_pf"] or 1) < 0.05]),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audio").mkdir(exist_ok=True)
    parts, sheet = [], []
    for title, pool in sections:
        chosen = pick.sample(sorted(pool, key=lambda r: r["id"]), min(per_section, len(pool)))
        parts.append(f"<h2>{html.escape(title)} <small>({len(pool)} in corpus)</small></h2>")
        for r in chosen:
            rec = scored[r["id"]]
            name = Path(rec["audio"]).name
            shutil.copy(AUDIO_ROOT / rec["audio"], out_dir / "audio" / name)
            parts.append(f"<div class=c><b>{html.escape(r['id'])}</b> · {r['voice']} · {html.escape(r['category'])}"
                         f" · gap {r['gap_pf']} · wer2 {r['wer2']} · v3 {html.escape(', '.join(r['reasons']) or 'ok')}"
                         f"<p dir=rtl>{html.escape(r['relabeled_text'] or rec['text'])}</p>"
                         f"<p dir=rtl class=h>Whisper: {html.escape(rec['asr_transcript'])}</p>"
                         f"<audio controls preload=none src='audio/{html.escape(name)}'></audio></div>")
            sheet.append({"section": title.split(":")[0], "id": r["id"], "verdict (ok/bad/unsure)": "", "note": ""})
    (out_dir / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>corpus v2 audit: ears</title><style>body{font:15px system-ui;"
        "max-width:60rem;margin:2rem auto;padding:0 1rem}.c{border-top:1px solid #ddd;padding:.6rem 0}"
        "p{font-size:1.2rem;margin:.3rem 0}.h{color:#666;font-size:1rem}</style>"
        "<h1>Corpus v2 round 1: clips where the judges disagree</h1><p>Mark each in verdicts.csv.</p>"
        + "".join(parts), encoding="utf-8")
    with (out_dir / "verdicts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(sheet[0]))
        writer.writeheader()
        writer.writerows(sheet)
    return len(sheet)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["calibrate", "regate", "listen"])
    parser.add_argument("--audit", default=str(AUDIT), help="directory with the Modal audit outputs")
    args = parser.parse_args()
    audit = Path(args.audit)
    if args.stage == "listen":
        print(listen_pack(ROOT / "work/listen-corpus-v2-audit"), "clips -> work/listen-corpus-v2-audit/index.html")
        return
    cal = calibrate(audit)
    (AUDIT / "calibration.json").write_text(json.dumps(cal, ensure_ascii=False, indent=1), encoding="utf-8")
    sheet = sheet_v3(cal)
    (ROOT / "scripts/score_sheet_v3.json").write_text(json.dumps(sheet, ensure_ascii=False, indent=1) + "\n",
                                                      encoding="utf-8")
    if args.stage == "calibrate":
        print(json.dumps(sheet, ensure_ascii=False, indent=1))
        return
    rows = regate(audit, sheet)
    with (AUDIT / "regated.jsonl").open("w", encoding="utf-8") as stream:
        stream.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    write_manifest(rows, audit)
    summary = summarize(rows)
    (AUDIT / "regate_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "yield"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
