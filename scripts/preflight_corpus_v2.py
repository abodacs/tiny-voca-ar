"""Pre-flight asserts for the corpus-v2 P2/P3 run (pre-registered, docs/plan-corpus-v2.md).

Run before any spend; refuses (exit 1) on any failed assert.

    python3 scripts/preflight_corpus_v2.py launch   # before calibrate + smoke
    python3 scripts/preflight_corpus_v2.py launch --text data/text/corpus_v2.jsonl   # another build
    python3 scripts/preflight_corpus_v2.py bulk     # before generate: also calibration,
                                                    #   smoke manifest green, score sheet frozen

Launch asserts: budget plan fits, no stale E16 reservation, teacher commit pinned on the
Modal image, voices.json matches data/voices/voxcpm2/, eval-set drop verified on the final
text build, required row fields present. Bulk adds: calibration verdict (median > 16 ph/s
is recorded as the pre-registered proceed+flag default, never a silent pass), smoke
manifests green (A10G + L4, clips complete, no NaN pace), score sheet frozen and committed.
Image id, pip specs, package versions and input hashes land in work/corpus-v2/modal/.
"""

import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import budget  # noqa: E402
from leak_check import leaks  # noqa: E402
from tiny_voca.evalset import cases  # noqa: E402
from tiny_voca.text import scoring_text  # noqa: E402

RUN = ROOT / "scripts" / "modal_corpus_v2.py"
OUT = ROOT / "work" / "corpus-v2" / "modal"
TEXT = ROOT / "data" / "text" / "corpus_v2_r3.jsonl"   # the next build (round 3); --text picks another
TEACHER_COMMIT = "300e4260b509066151d623dc9c0aa922cf82232b"
PLAN = {  # stage -> cap, docs/plan-corpus-v2.md P2/P3 + seed-rerun proof
    "launch": {"E16-cal": 0.3, "E16-smoke-a": 0.5, "E16-smoke-l4": 0.5},
    "bulk": {"E16-gen": 5.0, "E16-score": 1.5, "E16-smoke-a-rerun": 0.5},
}


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""))
    return {"name": name, "ok": bool(ok), "detail": str(detail)}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def main(mode, text=TEXT):
    assert mode in PLAN, f"unknown mode {mode}"
    text = Path(text)
    if not text.is_file():
        print(f"FAIL text.exists — {text} not built yet")
        return 1
    checks = []

    # Budget: the whole pre-registered plan must fit, with no stale reservation holding caps.
    spent, reserved = budget.committed(budget.read(budget.LEDGER))
    planned = sum(PLAN["launch"].values()) + sum(PLAN[mode].values())
    caps = dict(PLAN["launch"], **PLAN[mode])
    open_ids = set()
    for row in budget.read(budget.LEDGER):
        if row["event"] == "reserve":
            open_ids.add(row["id"])
        elif row["event"] == "done":
            open_ids.discard(row["id"])
    stale = sorted(open_ids & set(caps))
    status = budget.read(budget.LEDGER) and json.loads(budget.LEDGER.read_text().strip().splitlines()[-1])
    checks.append(check("budget.plan_fits", spent + reserved + planned <= budget.BUDGET,
                        f"spent {spent} + reserved {reserved} + planned {planned} <= {budget.BUDGET}"))
    checks.append(check("budget.no_stale_E16_reserve", not stale, f"open: {stale}" if stale else "none"))

    # Teacher commit pinned on the Modal image (the pip spec is the pin).
    source = RUN.read_text(encoding="utf-8")
    pin_ok = f"git+https://github.com/OpenBMB/VoxCPM@{TEACHER_COMMIT}" in source
    checks.append(check("teacher.commit_pinned", pin_ok, TEACHER_COMMIT[:7] if pin_ok else "pin missing"))

    # voices.json matches data/voices/voxcpm2/: teacher, package commit, narrator wavs present.
    voices = json.loads((ROOT / "data/voices/voxcpm2/voices.json").read_text(encoding="utf-8"))
    wav_checks = [ROOT / "data/voices/voxcpm2" / f"narrator-seed{seed}.wav" for seed in (7001, 7003)]
    voices_ok = (voices["teacher"] == "openbmb/VoxCPM2" and TEACHER_COMMIT[:7] in voices["package"]
                 and all(w.exists() and w.stat().st_size > 1000 for w in wav_checks))
    checks.append(check("voices.match_voxcpm2", voices_ok,
                        f"package '{voices['package']}' + 2 narrator wavs"))
    voice_hashes = {w.name: sha256(w) for w in wav_checks}

    # Eval-set drop verified on the final text build, and fields the stages need exist.
    held_out = {scoring_text(case["text"]) for case in cases()}
    rows, hits, missing = [], [], set()
    for line in text.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows.append(row)
        if scoring_text(row["text"]) in held_out:
            hits.append(row["id"])
        missing |= {"has_latin", "has_digits", "block", "teacher_text", "category"} - set(row)
    checks.append(check("evalset.drop_verified", not hits, f"{len(rows)} rows, hits: {hits[:5]}" if hits else f"{len(rows)} rows clean"))
    # Lesson L4 (docs/plan-round3.md): an eval sentence inside a longer row, or a shared 8-word run.
    near = [h for h in leaks(rows) if h["check"] != "exact"]
    checks.append(check("evalset.no_near_leak", not near,
                        f"{len(near)} hits: {[(h['id'], h['check'], h['eval_id']) for h in near[:5]]}"
                        if near else f"{len(rows)} rows clean"))
    checks.append(check("rows.fields_present", not missing, f"missing {sorted(missing)}" if missing else "all rows"))
    checks.append(check("rows.count", len(rows) >= 1270, f"{len(rows)} rows"))
    text_hash = sha256(text)

    if mode == "bulk":
        # Calibration verdict: recorded, never silent (proceed+flag is the pre-registered default).
        cal_path = OUT / "calibration" / "run.json"
        cal_ok, cal_flag = cal_path.exists(), None
        if cal_ok:
            cal = json.loads(cal_path.read_text(encoding="utf-8"))
            cal_flag = cal["pace_median"] is not None and cal["pace_median"] > 16
            checks.append(check("calibration.verdict_recorded", True,
                                f"median {cal['pace_median']} ph/s" + (" — ABOVE 16: proceed+flag default" if cal_flag else "")))
        else:
            checks.append(check("calibration.run_json", False, f"{cal_path} missing"))
        # Smoke manifests green: the bulk GPU's smoke must be complete (80 clips, no NaN pace);
        # the losing probe GPU only needs a measured RTF (it decided the switch rule).
        for gpu in ("A10G", "L4"):
            run_path = OUT / f"smoke-{gpu}" / "run.json"
            ok = False
            detail = f"{run_path.name} missing"
            if run_path.exists():
                smoke = json.loads(run_path.read_text(encoding="utf-8"))
                paces = [p for block in smoke["pace_by_block"].values() for p in block]
                if gpu == "A10G":
                    ok = smoke["clips"] == 80 and smoke["rtf"] > 0 and None not in paces
                else:
                    ok = smoke["clips"] > 0 and smoke["rtf"] > 0
                detail = f"clips {smoke['clips']} rtf {smoke['rtf']} blocks {sorted(smoke['pace_by_block'])}"
            checks.append(check(f"smoke.{gpu}_manifest_green", ok, detail))
        # Score sheet frozen and committed before bulk (no post-hoc tuning).
        sheet = ROOT / "scripts" / "score_sheet_v2.json"
        frozen = sheet.exists()
        dirty = frozen and bool(subprocess.run(["git", "status", "--porcelain", "scripts/score_sheet_v2.json"],
                                               cwd=ROOT, capture_output=True, text=True).stdout.strip())
        checks.append(check("score_sheet.frozen_committed", frozen and not dirty,
                            "committed" if frozen and not dirty else ("missing" if not frozen else "uncommitted changes")))

    # Log image id + package versions + input hashes (the pre-registered record).
    OUT.mkdir(parents=True, exist_ok=True)
    git_head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    git_dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip().splitlines()
    pip_specs = sorted(set(re.findall(r'"([^"]*(?:voxcpm|whisper|jiwer|torch)[^"]*)"', source)))
    record = {"mode": mode, "time": round(time.time()), "git_head": git_head, "git_dirty": git_dirty,
              "teacher_commit": TEACHER_COMMIT[:7], "pip_specs": pip_specs,
              "modal_client": subprocess.run(["modal", "--version"], capture_output=True, text=True).stdout.strip(),
              "text_sha256_16": text_hash, "voice_sha256_16": voice_hashes,
              "ledger_last": status if isinstance(status, dict) else None,
              "checks": checks}
    path = OUT / f"preflight-{mode}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"logged {path}")

    failed = [c for c in checks if not c["ok"]]
    if failed:
        print(f"REFUSED: {len(failed)} failed assert(s): {', '.join(c['name'] for c in failed)}")
        return 1
    print(f"ALL GREEN ({len(checks)} asserts) — {mode} may launch")
    return 0


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="corpus-v2 pre-flight asserts")
    parser.add_argument("mode", nargs="?", default="launch", choices=sorted(PLAN))
    parser.add_argument("--text", type=Path, default=TEXT, help=f"corpus text build (default {TEXT.relative_to(ROOT)})")
    options = parser.parse_args()
    sys.exit(main(options.mode, options.text))
