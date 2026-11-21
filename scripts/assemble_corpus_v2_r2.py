"""Assemble the corpus v2 publish set from round 2 only (both narrators, continuation cloning).

Sources (fetched from the corpus volume into work/corpus-v2/):
  r2/scored.jsonl            round-2 render, scored by modal_corpus_v2 score (--manifests r2)
  ab/scored.jsonl            A/B smoke; ONLY its "continuation" takes (Way 2) are used
  regen-<k>/scored.jsonl     optional re-try rounds (seed + k) on failed clips

Round 1 (reference-only cloning, broken texts) and the A/B "reference" takes are excluded:
Abdullah, 2026-11-21, "remove any old voices". Every clip is (re)judged on the same sheet
(scripts/score_sheet_v3.json, v3.2): pace is re-applied with the per-voice band because the
A/B was scored before 7003 got its own band. Per (row, voice) the best candidate is kept:
accepted first, then the lowest label-fit gap.

    PYTHONPATH=src python3 scripts/assemble_corpus_v2_r2.py   # -> work/corpus-v2/v2_final.jsonl
"""

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from text_contract import lint  # noqa: E402
WORK = ROOT / "work/corpus-v2"
SHEET = ROOT / "scripts/score_sheet_v3.json"
OUT = WORK / "v2_final.jsonl"


def load(path):
    return [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]


def mark_conflict_ids(rows):
    """Round-2 rows built before transfer_marks refused a voter that contradicts the source's own
    marks (2026-11-21: CATT replaced the textbook's قاهرَ with قَاهِرُ). Their text is the voter's
    reading, not the source's, so their clips do not ship."""
    from diacritize import keep_source
    from tiny_voca.text import strip_tashkeel
    cache = json.loads((WORK / "consensus_cache.json").read_text(encoding="utf-8"))
    bad = {strip_tashkeel(k) for k, v in cache.items() if v.get("primary")
           and "contradicts" in keep_source(k, v).get("note", "")}
    return {row_id for row_id, row in rows.items() if strip_tashkeel(row["text"]) in bad}


def regate_pace(record, sheet):
    reasons = [r for r in record["review_reasons"] if not r.startswith("pace_")]
    band = (sheet.get("pace_bands_by_voice") or {}).get(record["voice_id"]) or \
        sheet["pace_bands"].get(record["block"], (10, 16))
    pace = record["phones_per_second"]
    if not record["has_latin"] and pace is not None:
        if pace < band[0]:
            reasons.append("pace_slow")
        elif pace > band[1]:
            reasons.append("pace_fast")
    return reasons


RETRY_PRIORITY = ("digit_mismatch", "word_dropped", "label_misfit", "asr_mismatch", "cer_flag", "f0_off",
                  "haraka_mismatch", "mid_silence")
NO_RETRY_CATEGORIES = {"phonics"}      # 0/16: isolated-letter drills are a text problem, a new seed will not fix it


def retry_list(final, max_clips):
    """Failed (row, voice) pairs worth one more seed, hard-rule fails first. Pace-only rejects are
    style (each voice keeps its own pace), so they are never re-sampled."""
    def rank(r):
        hits = [RETRY_PRIORITY.index(x) for x in r["review_reasons"] if x in RETRY_PRIORITY]
        return min(hits) if hits else None
    pool = [r for r in final if r["status"] != "accepted" and r["category"] not in NO_RETRY_CATEGORIES
            and rank(r) is not None]
    pool.sort(key=lambda r: (rank(r), r["text_id"], r["voice_id"]))
    return [[r["text_id"], r["voice_id"]] for r in pool[:max_clips]]


def main():
    sheet = json.loads(SHEET.read_text(encoding="utf-8"))
    candidates = load(WORK / "r2/scored.jsonl")
    candidates += [r for r in load(WORK / "ab/scored.jsonl") if r.get("condition") == "continuation"]
    for path in sorted(WORK.glob("regen-*/scored.jsonl")):
        candidates += load(path)
    if any(r.get("condition") != "continuation" for r in candidates):
        raise SystemExit("a non-continuation take reached the publish set")
    rows = {r["id"]: r for r in load(ROOT / "data/text/corpus_v2_r2.jsonl")}
    for r in candidates:            # row-level facts the clip records do not carry
        for key in ("agreement", "espeak_rate", "attribution"):
            r[key] = rows[r["text_id"]].get(key)
    conflicted = mark_conflict_ids(rows)
    best = {}
    for r in candidates:
        r["review_reasons"] = regate_pace(r, sheet)
        # Text contract on every clip (rules added after round 2 rendered: final vowel, isolated letter).
        # Template rows: their authored text had digits, so the final-vowel rule has nothing to read.
        authored = "" if r["text_id"].startswith(("tpl2-", "tpl3-")) else r["text"]
        if lint(r["text"], r["category"], authored=authored):
            r["review_reasons"].append("text_contract")
        if r["text_id"] in conflicted:
            r["review_reasons"].append("mark_conflict")
        pace = [x for x in r["review_reasons"] if x.startswith("pace_")]
        r["pace_flag"] = pace[0][5:] if pace else None      # the scorer's flag predates 7003's own band
        r["status"] = "review" if r["review_reasons"] else "accepted"
        r["score_sheet"] = f"scripts/score_sheet_v3.json (v{sheet['version']})"
        r.setdefault("spoken_text", r["teacher_text"])     # the spelled-out text the teacher read
        key = (r["text_id"], r["voice_id"])
        gap = (r.get("label_fit") or {}).get("gap_pf")
        rank = (r["status"] != "accepted", gap if gap is not None else 9)
        if key not in best or rank < best[key][0]:
            best[key] = (rank, r)
    final = [r for _, r in best.values()]
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final), encoding="utf-8")
    accepted = [r for r in final if r["status"] == "accepted"]
    by = collections.defaultdict(lambda: [0, 0])
    for r in final:
        for key in (r["voice_id"][-4:], r["category"]):
            by[key][0] += 1
            by[key][1] += r["status"] == "accepted"
    summary = {"candidates": len(candidates), "clips": len(final), "accepted": len(accepted),
               "accepted_hours": round(sum(r["duration_seconds"] for r in accepted) / 3600, 2),
               "reasons": dict(collections.Counter(x for r in final for x in r["review_reasons"]).most_common()),
               "yield": {k: f"{a}/{n}" for k, (n, a) in sorted(by.items())}}
    (WORK / "v2_final_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if "--retry" in sys.argv:
        pairs = retry_list(final, int(sys.argv[sys.argv.index("--retry") + 1]))
        (ROOT / "data/text/r2_retry.json").write_text(json.dumps(pairs, ensure_ascii=False), encoding="utf-8")
        print(f"retry list: {len(pairs)} clips -> data/text/r2_retry.json")


if __name__ == "__main__":
    main()
