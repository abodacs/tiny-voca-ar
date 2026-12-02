"""Build site/src/data/cases.json from the real eval manifests and copy the audio.

The Python sources stay the source of truth; the site consumes a typed JSON
manifest. No invented cases and no generated audio are added here. Every voice
of the released checkpoint gets its own cases (student, its VoxCPM2 teacher in
the same voice, and the H3 minimal pairs with their real verdicts).

    /home/abdullah/miniconda3/bin/python3 scripts/export_site_cases.py
"""

import ast
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
# The released checkpoint (v0.2.0, step 35,000) and its evidence, per voice. Primary voice first.
VOICES = ("7003", "7001")
CHECKPOINT = "v0.2.0, step 35,000"
STUDENT = "work/evals/student-v2a-35k-{voice}"
TEACHER = "work/evals/teacher-voxcpm2-{voice}"
H3 = "work/h3-v2a-35k-{voice}"


def literal(path, name):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    eval_cases = literal(ROOT / "src/tiny_voca/evalset.py", "CASES")
    groups = literal(ROOT / "src/tiny_voca/harakat.py", "GROUPS")
    carrier = literal(ROOT / "src/tiny_voca/harakat.py", "CARRIER")

    audio_root = SITE / "public/audio"
    if audio_root.exists():
        shutil.rmtree(audio_root)                       # the previous release's clips must not linger
    cases, sources = [], []
    for voice in VOICES:
        sources += [STUDENT.format(voice=voice), TEACHER.format(voice=voice), H3.format(voice=voice)]
        cases += voice_cases(voice, eval_cases, groups, carrier, audio_root)

    out = SITE / "src/data/cases.json"
    out.write_text(json.dumps({"source": ", ".join(sources), "checkpoint": CHECKPOINT, "voices": list(VOICES), "cases": cases},
                              ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}: {len(cases)} cases ({sum(c['kind'] == 'h3' for c in cases)} H3) over voices {', '.join(VOICES)}")


def voice_cases(voice, eval_cases, groups, carrier, audio_root):
    student_dir, teacher_dir, h3_dir = (ROOT / path.format(voice=voice) for path in (STUDENT, TEACHER, H3))
    student = {row["id"]: row for row in read_jsonl(student_dir / "results.jsonl")}
    teacher = {row["id"]: row for row in read_jsonl(teacher_dir / "results.jsonl")}
    verdicts = {row["id"]: row for row in read_jsonl(h3_dir / "results.jsonl")}
    (audio_root / voice / "eval").mkdir(parents=True, exist_ok=True)
    (audio_root / voice / "h3").mkdir(parents=True, exist_ok=True)
    counts, cases = {}, []
    for kind, text in eval_cases:
        counts[kind] = counts.get(kind, 0) + 1
        case_id = f"{kind}-{counts[kind]}"
        row = student.get(case_id)
        if row is None:
            continue                                    # no student audio: not a verified case
        source = student_dir / f"{case_id}.flac"
        teacher_source = teacher_dir / f"{case_id}.flac"
        student_target = f"/audio/{voice}/eval/{case_id}-student.flac"
        teacher_target = f"/audio/{voice}/eval/{case_id}-teacher.flac"
        shutil.copy2(source, audio_root / voice / "eval" / f"{case_id}-student.flac")
        if teacher_source.exists():
            shutil.copy2(teacher_source, audio_root / voice / "eval" / f"{case_id}-teacher.flac")
        digits = row.get("digits") or {}
        doubtful = row.get("doubtful_vowels") or []
        clean = row["wer"] <= 0.05 and not doubtful
        cases.append({
            "id": f"{voice}-{case_id}",
            "voice": voice,
            "kind": kind,
            "group": None,
            "word": None,
            "rivals": [],
            "arabic": text,
            "status": "verified" if clean else "review",
            "evidence": {
                "wer": row["wer"],
                "teacherWer": teacher.get(case_id, {}).get("wer"),
                "vowels": row["vowels"],
                "doubtfulVowels": len(doubtful),
                "digitsExpected": digits.get("expected"),
                "digitsCorrect": digits.get("correct"),
                "audioSeconds": row["audio_seconds"],
                "synthesisSeconds": row["synthesis_seconds"],
            },
            "audio": {"student": student_target, "teacher": teacher_target if teacher_source.exists() else None},
        })

    for group_index, group in enumerate(groups):
        for word_index, word in enumerate(group):
            case_id = f"h{group_index:02d}-{word_index}"
            source = h3_dir / f"{case_id}.flac"
            if not source.exists():
                continue
            target = f"/audio/{voice}/h3/{case_id}.flac"
            shutil.copy2(source, audio_root / voice / "h3" / f"{case_id}.flac")
            verdict = verdicts.get(case_id, {}).get("verdict")
            cases.append({
                "id": f"{voice}-{case_id}",
                "voice": voice,
                "kind": "h3",
                "group": f"h{group_index:02d}",
                "word": word,
                "rivals": [carrier.format(other) for other in group if other != word],
                "arabic": carrier.format(word),
                "status": "verified" if verdict == "pass" else "review",
                "evidence": {
                    "wer": None, "teacherWer": None, "vowels": None, "doubtfulVowels": 0,
                    "digitsExpected": None, "digitsCorrect": None, "audioSeconds": None, "synthesisSeconds": None,
                },
                "audio": {"student": target, "teacher": None},
            })
    return cases


if __name__ == "__main__":
    main()
