"""Build site/src/data/cases.json from the real eval manifests and copy the audio.

The Python sources stay the source of truth; the site consumes a typed JSON
manifest. No invented cases and no generated audio are added here.

    /home/abdullah/miniconda3/bin/python3 scripts/export_site_cases.py
"""

import ast
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"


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

    student = {row["id"]: row for row in read_jsonl(ROOT / "work/evals/student-v1-30k/results.jsonl")}
    teacher = {row["id"]: row for row in read_jsonl(ROOT / "work/evals/silma/results.jsonl")}
    audio_root = SITE / "public/audio"
    (audio_root / "eval").mkdir(parents=True, exist_ok=True)
    (audio_root / "h3").mkdir(parents=True, exist_ok=True)

    counts, cases = {}, []
    for kind, text in eval_cases:
        counts[kind] = counts.get(kind, 0) + 1
        case_id = f"{kind}-{counts[kind]}"
        row = student.get(case_id)
        if row is None:
            continue                                    # no student audio: not a verified case
        source = ROOT / "work/evals/student-v1-30k" / f"{case_id}.flac"
        teacher_source = ROOT / "work/evals/silma" / f"{case_id}.flac"
        student_target = f"/audio/eval/{case_id}-student.flac"
        teacher_target = f"/audio/eval/{case_id}-teacher.flac"
        shutil.copy2(source, audio_root / "eval" / f"{case_id}-student.flac")
        if teacher_source.exists():
            shutil.copy2(teacher_source, audio_root / "eval" / f"{case_id}-teacher.flac")
        digits = row.get("digits") or {}
        doubtful = row.get("doubtful_vowels") or []
        clean = row["wer"] <= 0.05 and not doubtful
        cases.append({
            "id": case_id,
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
            source = ROOT / "work/h3-v1-30k" / f"{case_id}.flac"
            if not source.exists():
                continue
            target = f"/audio/h3/{case_id}.flac"
            shutil.copy2(source, audio_root / "h3" / f"{case_id}.flac")
            cases.append({
                "id": case_id,
                "kind": "h3",
                "group": f"h{group_index:02d}",
                "word": word,
                "rivals": [carrier.format(other) for other in group if other != word],
                "arabic": carrier.format(word),
                "status": "verified",
                "evidence": {
                    "wer": None, "teacherWer": None, "vowels": None, "doubtfulVowels": 0,
                    "digitsExpected": None, "digitsCorrect": None, "audioSeconds": None, "synthesisSeconds": None,
                },
                "audio": {"student": target, "teacher": None},
            })

    out = SITE / "src/data/cases.json"
    out.write_text(json.dumps({
        "source": "work/evals/student-v1-30k, work/evals/silma, work/h3-v1-30k",
        "checkpoint": "step 30k",
        "cases": cases,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}: {len(cases)} cases ({sum(c['kind'] == 'h3' for c in cases)} H3)")


if __name__ == "__main__":
    main()
