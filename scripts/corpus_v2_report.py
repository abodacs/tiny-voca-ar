"""Report + listening pack for corpus v2 round 1 (plan §P3).

    python scripts/corpus_v2_report.py --scored work/corpus-v2/modal/scored_manifest.jsonl \
        --voices work/corpus-v2/modal/voices --stats work/corpus-v2/build_stats.json \
        --calibration work/corpus-v2/modal/calibration/run.json

Produces work/corpus-v2/report.md + report.json and the listening pack
work/listen-corpus-v2/ (index.html, score_sheet.csv, audio/, highlights/).

Speaker similarity per clip vs its narrator reference runs here, locally
(resemblyzer, the E18 pilot scorer — baseline narrator cos 0.9017). UTMOS is reported, never gated; the
consensus/espeak/dialect numbers come from build_stats.json.
"""

import argparse
import collections
import csv
import html
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
F0_BAND = {"designed-narrator-7001": (118.6 * 0.8, 118.6 * 1.2),
           "designed-narrator-7003": (106.9 * 0.8, 106.9 * 1.2)}


def speaker_similarity(encoder, reference_wave, clip_wave):
    """Cosine similarity on resemblyzer embeddings — same scorer as the E18 pilot (0.9017 baseline)."""
    import numpy as np
    from resemblyzer import preprocess_wav

    def embed(wave, rate):
        return encoder.embed_utterance(preprocess_wav(np.asarray(wave, dtype=np.float32), source_sr=rate))

    a, b = embed(*reference_wave), embed(*clip_wave)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def median(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 3) if values else None


def load_scored(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(records):
    by_category = collections.defaultdict(list)
    by_voice = collections.defaultdict(list)
    for record in records:
        by_category[record["category"]].append(record)
        by_voice[record["voice_id"]].append(record)
    return by_category, by_voice


def category_table(by_category):
    lines = ["| category | clips | accepted | WER med | CER med | pace med | MOS med | doubtful |",
             "|---|---|---|---|---|---|---|---|"]
    for category in sorted(by_category):
        group = by_category[category]
        accepted = [r for r in group if r["status"] == "accepted"]
        lines.append(f"| {category} | {len(group)} | {len(accepted)} | {median([r.get('normalized_wer') for r in group])} "
                     f"| {median([r.get('normalized_cer') for r in group])} | {median([r.get('phones_per_second') for r in group])} "
                     f"| {median([r.get('pred_mos') for r in group])} | {sum(bool(r.get('doubtful_vowels')) for r in group)} |")
    return lines


def voice_table(by_voice, similarity):
    lines = ["| voice | clips | accepted | pace med | f0 med | f0-band outliers | sim med |", "|---|---|---|---|---|---|---|"]
    for voice in sorted(by_voice):
        group = by_voice[voice]
        low, high = F0_BAND.get(voice, (0, 1e9))
        outliers = [r["id"] for r in group if r.get("f0_median_hz") and not low <= r["f0_median_hz"] <= high]
        sims = [similarity.get(r["id"]) for r in group if similarity.get(r["id"]) is not None]
        lines.append(f"| {voice} | {len(group)} | {sum(r['status'] == 'accepted' for r in group)} "
                     f"| {median([r.get('phones_per_second') for r in group])} | {median([r.get('f0_median_hz') for r in group])} "
                     f"| {len(outliers)} | {median(sims)} |")
    return lines


def pace_vs_clartts(by_block, baseline=13.5):
    """Pre-registered proof: pace per block against the ClArTTS 13.5 phones/s baseline."""
    lines = [f"| block | clips | pace med | Δ vs ClArTTS {baseline} |", "|---|---|---|---|"]
    for block in sorted(by_block):
        group = by_block[block]
        pace = median([r.get("phones_per_second") for r in group])
        delta = round(pace - baseline, 2) if pace is not None else None
        lines.append(f"| {block} | {len(group)} | {pace} | {delta:+} |" if delta is not None
                     else f"| {block} | {len(group)} | {pace} | — |")
    return lines


def latin_term_table(records):
    """Per-term hit rates — the 30-term ear-check sheet for the highlights listen."""
    totals = collections.defaultdict(lambda: [0, 0])
    for record in records:
        for item in record.get("latin_terms_heard") or []:
            totals[item["term"]][0] += 1
            totals[item["term"]][1] += 1 if item["hit"] else 0
    if not totals:
        return ["- no Latin-term rows in this manifest"]
    lines = ["| term | clips | hit share |", "|---|---|---|"]
    for term in sorted(totals):
        seen, hit = totals[term]
        lines.append(f"| {term} | {seen} | {hit / seen:.2f} |")
    return lines


def ledger_cost(accepted):
    """E16 spend so far (closed + reserved caps) over accepted clips — cost per ACCEPTED clip."""
    try:
        sys.path.insert(0, str(ROOT / "scripts"))
        import budget
        spent, reserved = budget.committed(budget.read(budget.LEDGER))
        e16 = sum(row.get("cost", 0.0) for row in budget.read(budget.LEDGER)
                  if row["id"].startswith("E16") and row["event"] == "done")
        open_e16 = set()
        for row in budget.read(budget.LEDGER):
            if row["id"].startswith("E16"):
                open_e16.add(row["id"]) if row["event"] == "reserve" else open_e16.discard(row["id"])
        reserved_e16 = sum(row["cap"] for row in budget.read(budget.LEDGER)
                           if row["event"] == "reserve" and row["id"] in open_e16)
        per_clip = round((e16 + reserved_e16) / accepted, 4) if accepted else None
        return {"e16_spent": round(e16, 4), "e16_reserved": round(reserved_e16, 4),
                "ledger_spent": spent, "ledger_reserved": reserved, "cost_per_accepted_clip": per_clip}
    except Exception as failure:
        return {"error": str(failure)}


def highlight_set(records, voices):
    """Stratified 40: course+Latin, digits, both voices, both blocks."""
    picks = []
    course_latin = [r for r in records if r["block"] == "course" and r["has_latin"]]
    digits = [r for r in records if r["category"] in ("phone", "otp", "iban", "order_id", "date")]
    course_plain = [r for r in records if r["block"] == "course" and not r["has_latin"]]
    classical = [r for r in records if r["block"] == "classical"]
    for pool, want in ((course_latin, 8), (digits, 12), (course_plain, 10), (classical, 10)):
        for voice in voices:
            subset = [r for r in pool if r["voice_id"] == voice]
            picks += subset[:want // 2]
    seen, unique = set(), []
    for record in picks:
        key = (record["text_id"], record["voice_id"])
        if key not in seen:
            seen.add(key)
            unique.append(record)
    return unique[:40]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scored", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True, help="fetched modal/ dir holding audio/ + voices/")
    parser.add_argument("--stats", type=Path, default=ROOT / "work" / "corpus-v2" / "build_stats.json")
    parser.add_argument("--calibration", type=Path, default=ROOT / "work" / "corpus-v2" / "modal" / "calibration" / "run.json")
    parser.add_argument("--skip-similarity", action="store_true", help="skip the local ECAPA pass (slow on CPU)")
    args = parser.parse_args()

    records = load_scored(args.scored)
    stats = json.loads(args.stats.read_text(encoding="utf-8")) if args.stats.exists() else {}
    calibration = json.loads(args.calibration.read_text(encoding="utf-8")) if args.calibration.exists() else {}
    by_category, by_voice = summarize(records)
    by_block = collections.defaultdict(list)
    for record in records:
        by_block[record["block"]].append(record)
    reasons = collections.Counter(reason for r in records for reason in r.get("review_reasons", []))
    accepted_count = sum(r["status"] == "accepted" for r in records)
    cost = ledger_cost(accepted_count)

    similarity = {}
    if not args.skip_similarity:
        try:
            import soundfile as sf
            from resemblyzer import VoiceEncoder
            encoder = VoiceEncoder("cpu")
            refs = {}
            for voice_id in by_voice:
                path = args.audio_root / "voices" / f"{voice_id}.wav"
                if path.exists():
                    refs[voice_id] = sf.read(path, dtype="float32")
            for number, record in enumerate(records, 1):
                ref = refs.get(record["voice_id"])
                if ref is None:
                    continue
                try:
                    wave, rate = sf.read(args.audio_root / record["audio"], dtype="float32")
                    similarity[record["id"]] = round(speaker_similarity(encoder, ref, (wave, rate)), 3)
                except Exception:
                    pass
                if number % 200 == 0:
                    print(f"similarity {number}/{len(records)}", flush=True)
        except Exception as failure:
            print(f"speaker similarity unavailable: {failure}", file=sys.stderr)

    # ---- report.md + report.json
    report_lines = [
        "# Corpus v2 round 1 — report", "",
        f"- clips scored: **{len(records)}**; accepted: **{accepted_count}**",
        f"- rejection reasons: {dict(reasons.most_common())}",
        f"- cost per accepted clip (E16, closed + reserved): **{cost.get('cost_per_accepted_clip')}** "
        f"of the $8 projection (E16 spent {cost.get('e16_spent')} + reserved {cost.get('e16_reserved')})",
        f"- 7003 calibration (pace median): {calibration.get('pace_median')} on {calibration.get('rows')} rows",
        "- pace target 11–15 phones/s; number-heavy rows are the known slow spot (pilot 8.6–9.7)",
        "- F0 spread: pilot measured 1.60 st against the proposed 1.7 gate — resolved by listening, not by gate",
        "", "## By category", *category_table(by_category), "",
        "## By voice", *voice_table(by_voice, similarity), "",
        "## Pace vs ClArTTS 13.5 phones/s", *pace_vs_clartts(by_block), "",
        "## Latin terms — 30-term ear-check sheet", *latin_term_table(records), "",
        "## Quality dashboard (build)", "",
        f"- dialect hits: {stats.get('dialect_v1_hits', {})}; drops: {stats.get('drops', {})}",
        f"- course subjects: {stats.get('course_subjects', {})}",
    ]
    (ROOT / "work" / "corpus-v2" / "report.md").write_text("\n".join(report_lines), encoding="utf-8")
    term_totals = collections.defaultdict(lambda: [0, 0])
    for record in records:
        for item in record.get("latin_terms_heard") or []:
            term_totals[item["term"]][0] += 1
            term_totals[item["term"]][1] += 1 if item["hit"] else 0
    (ROOT / "work" / "corpus-v2" / "report.json").write_text(json.dumps({
        "clips": len(records), "accepted": accepted_count,
        "reasons": dict(reasons.most_common()), "calibration": calibration, "cost": cost,
        "pace_by_block": {k: median([r.get("phones_per_second") for r in v]) for k, v in by_block.items()},
        "latin_terms": {term: {"clips": seen, "hit_share": round(hit / seen, 3)}
                        for term, (seen, hit) in sorted(term_totals.items())},
        "by_category": {k: {"clips": len(v), "accepted": sum(r["status"] == "accepted" for r in v),
                            "wer_median": median([r.get("normalized_wer") for r in v]),
                            "pace_median": median([r.get("phones_per_second") for r in v]),
                            "mos_median": median([r.get("pred_mos") for r in v])}
                         for k, v in by_category.items()},
        "by_voice": {k: {"clips": len(v), "accepted": sum(r["status"] == "accepted" for r in v),
                         "pace_median": median([r.get("phones_per_second") for r in v]),
                         "f0_median": median([r.get("f0_median_hz") for r in v])}
                     for k, v in by_voice.items()},
        "similarity_median": median(list(similarity.values())), "stats": stats,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- listening pack
    pack = ROOT / "work" / "listen-corpus-v2"
    (pack / "audio").mkdir(parents=True, exist_ok=True)
    (pack / "highlights").mkdir(parents=True, exist_ok=True)
    import shutil
    copied = 0
    for record in records:
        source = args.audio_root / record["audio"]
        if source.exists():
            shutil.copy(source, pack / record["audio"])
            copied += 1
    highlights = highlight_set(records, sorted(by_voice))
    for record in highlights:
        source = args.audio_root / record["audio"]
        if source.exists():
            shutil.copy(source, pack / "highlights" / Path(record["audio"]).name)
    with (pack / "score_sheet.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    rows_html = []
    for record in highlights:
        rows_html.append(f"<tr><td>{record['block']}</td><td>{record['category']}</td><td>{record['voice_id']}</td>"
                         f"<td>{html.escape(record['text'][:80])}</td>"
                         f"<td><audio controls src='highlights/{Path(record['audio']).name}'></audio></td>"
                         f"<td>wer {record.get('normalized_wer')} / pace {record.get('phones_per_second')}</td></tr>")
    (pack / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>corpus v2 round 1 — highlights</title>"
        "<style>body{font-family:system-ui;background:#141210;color:#e8e2d6;max-width:1200px;margin:2rem auto}"
        "table{border-collapse:collapse;width:100%}td{border-top:1px solid #333;padding:6px;font-size:14px}</style>"
        f"<h1>Corpus v2 round 1 — {len(highlights)} highlights (listen me)</h1>"
        f"<p>Accepted {sum(r['status'] == 'accepted' for r in records)} of {len(records)} clips. "
        "Full sheet: score_sheet.csv. 30-term ear-check: see report.md.</p>"
        "<table>" + "".join(rows_html) + "</table>", encoding="utf-8")
    print(json.dumps({"clips": len(records), "audio_copied": copied, "highlights": len(highlights),
                      "similarity_computed": len(similarity)}))


if __name__ == "__main__":
    main()
