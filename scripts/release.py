"""Gate, stage and upload the model release (E7). Private only; public is Abdullah's call.

    PYTHONPATH=src python3 scripts/release.py stage --run work/release/runs/v1 --evals work/evals/student-v1 \
        --teacher-evals work/evals/silma-asc48 --h3 work/h3-v1 --h2 work/h2-asc48 --corpus work/release/corpus_stats.json \
        --sound work/release/sound_report.json
    PYTHONPATH=src python3 scripts/release.py upload --repo abdullah/tiny-voca-ar --tag v0.1.0

``stage`` reads the evidence, checks the gates and writes build/hf-model/.
It exits 1 (and writes nothing) when a gate fails:

* digits: every digit of the eval set's phone and order-id cases heard back right (100%);
* H3: the minimal pairs read by the student pass at 98% or more;
* word error rate of the student within 2 points of the teacher on the same eval set;
* sound (lesson 11, G5; measures from ``scripts/sound_report.py`` with ``--eval student=... --eval teacher=...``):
  median pace inside the voice's band (``scripts/release_gates.json``), pitch movement at least 80% of the teacher's,
  speech level within 3 dB of the teacher's, a lead silence of at least 0.05 s (v1 started at sample 0);
* Latin terms: no eval word is skipped except the one the eval set leaves out of the lexicon on purpose.

The judge numbers (both judges, Whisper, digits) go into the model card as
measured, beside the teacher's on the same sentences. ``upload`` creates the
model repository PRIVATE (it never changes the visibility of an existing one),
uploads build/hf-model and tags the commit.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "hf-model"
DATASET = "abdullah/tiny-voca-ar"
SMOKE = (
    ("short", "مَرْحَبًا، أَنَا جَاهِزٌ مَتَى شِئْتَ."),
    ("medium", "يَبْدُو الطَّقْسُ فِي عَمَّانَ صَافِيًا الْيَوْمَ، فَهُوَ وَقْتٌ مُنَاسِبٌ لِنُزْهَةٍ طَوِيلَةٍ فِي الْحَدِيقَةِ."),
    ("phone", "اِتَّصِلْ بِي عَلَى هَاتِفِي 0501234567 فِي أَيِّ وَقْتٍ."),
)
DIGIT_KINDS = ("phone", "order_id")


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def eval_numbers(folder):
    """Per kind and overall: WER, judge-1 doubtful vowels, digits, judge-2 vowel agreement."""
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    results = load_jsonl(folder / "results.jsonl")
    vowels = sum(kind["vowels"] for kind in summary["kinds"].values())
    doubtful = sum(kind["doubtful_vowels"] for kind in summary["kinds"].values())
    digits = [row["digits"] for row in results if row.get("digits") and row["digits"].get("expected")]
    out = {"cases": len(results), "mean_wer": round(sum(row["wer"] for row in results) / len(results), 4),
           "judge1_vowels": vowels, "judge1_doubtful": doubtful,
           "judge1_agreement": round(1 - doubtful / vowels, 4) if vowels else None,
           "digits_expected": sum(d["expected"] for d in digits), "digits_correct": sum(d["correct"] for d in digits),
           "kinds": summary["kinds"]}
    out["digit_accuracy"] = round(out["digits_correct"] / out["digits_expected"], 4) if out["digits_expected"] else None
    judge2 = folder / "judge2.jsonl"
    if judge2.exists():
        rows = load_jsonl(judge2)
        compared = sum(row["compared_vowels"] for row in rows)
        out["judge2_vowels"], out["judge2_agreed"] = compared, sum(row["agreed_vowels"] for row in rows)
        out["judge2_agreement"] = round(out["judge2_agreed"] / compared, 4) if compared else None
    return out


def harakat_numbers(folder):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    passed, failed = summary["pass"], summary["fail"]
    return {**summary, "passed": passed, "failed": failed, "share": round(passed / (passed + failed), 4) if passed + failed else None}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


GATES_FILE = ROOT / "scripts" / "release_gates.json"
REQUIRED_GATES = ("digits_exact", "h3_min_share", "wer_margin", "pace_bands", "f0_spread_share",
                  "level_db", "lead_seconds", "deliberately_unknown")


def release_config(path=None):
    """The one frozen source for release thresholds. A missing line fails loud.

    These used to be Python literals in this file while the corpus gates read a
    sheet. Two sources for 'what counts as good' drift apart silently, so a
    release now refuses to run if its gate file is absent or incomplete.
    """
    source = Path(path) if path else GATES_FILE
    cfg = json.loads(source.read_text(encoding="utf-8"))
    missing = [key for key in REQUIRED_GATES if key not in cfg]
    if missing:
        raise ValueError(f"{source}: release gate file is missing {missing}")
    if "default" not in cfg["pace_bands"]:
        raise ValueError(f"{source}: pace_bands needs a 'default' entry")
    return cfg


def unread_words(folder):
    return {(row["id"], word) for row in load_jsonl(folder / "results.jsonl") for word in row.get("unread", [])}


def sound_checks(sound, voice, unread, cfg):
    student, teacher = sound["student"]["summary"], sound["teacher"]["summary"]
    low, high = cfg["pace_bands"].get(voice, cfg["pace_bands"]["default"])
    pace, spread, level = student["phones_per_second"], student["f0_spread_semitones"], student["speech_rms_dbfs"]
    share = cfg["f0_spread_share"]
    extra = sorted(unread - {tuple(pair) for pair in cfg["deliberately_unknown"]})
    return [(f"pace {low}-{high} phones/s (voice {voice})", low <= pace <= high, f"student {pace}, teacher {teacher['phones_per_second']}"),
            (f"pitch movement >= {share:.0%} of the teacher's", spread >= share * teacher["f0_spread_semitones"],
             f"student {spread} vs teacher {teacher['f0_spread_semitones']} semitones"),
            (f"speech level within {cfg['level_db']} dB of the teacher", abs(level - teacher["speech_rms_dbfs"]) <= cfg["level_db"],
             f"student {level} vs teacher {teacher['speech_rms_dbfs']} dBFS"),
            (f"lead silence >= {cfg['lead_seconds']} s", student["lead_silence_seconds"] >= cfg["lead_seconds"],
             f"median {student['lead_silence_seconds']} s"),
            ("no Latin term skipped", not extra, f"skipped: {extra}" if extra else "only the deliberate unknown")]


def gates(student, teacher, h3, sound=(), voice="", unread=frozenset(), cfg=None):
    cfg = cfg if cfg is not None else release_config()
    if not cfg["digits_exact"]:
        raise ValueError("release gates require digits_exact=true; weakening it needs a new registered experiment")
    checks = [("digits 100% on phone and order-id cases", student["digit_accuracy"] == 1.0,
               f"{student['digits_correct']}/{student['digits_expected']}"),
              (f"H3 minimal pairs >= {cfg['h3_min_share']:.0%}", (h3["share"] or 0) >= cfg["h3_min_share"],
               f"{h3['passed']}/{h3['passed'] + h3['failed']}"),
              (f"WER within {cfg['wer_margin']} of the teacher", student["mean_wer"] <= teacher["mean_wer"] + cfg["wer_margin"],
               f"student {student['mean_wer']} vs teacher {teacher['mean_wer']}")]
    if sound:
        checks += sound_checks(sound, voice, unread, cfg)
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)
    return all(ok for _, ok, _ in checks), checks


def card(context):
    template = (ROOT / "docs" / "model-card" / "release-v1.md").read_text(encoding="utf-8")
    for key, value in context.items():
        template = template.replace("{{" + key + "}}", str(value))
    if "{{" in template:
        raise ValueError("model card has unfilled fields: " + template[template.index("{{"):template.index("{{") + 40])
    return template


def stage(args):
    student, teacher = eval_numbers(args.evals), eval_numbers(args.teacher_evals)
    h3, h2 = harakat_numbers(args.h3), harakat_numbers(args.h2)
    corpus = json.loads(args.corpus.read_text(encoding="utf-8"))
    sound = json.loads(args.sound.read_text(encoding="utf-8"))
    missing = {"student", "teacher"} - set(sound)
    if missing:
        print(f"REFUSED: {args.sound} has no {sorted(missing)} run (sound_report.py --eval student=... --eval teacher=...)")
        return 1
    voice = json.loads((args.evals / "summary.json").read_text(encoding="utf-8"))["voice"]
    ok, checks = gates(student, teacher, h3, sound, voice, unread_words(args.evals), cfg=release_config())
    if not ok and not args.allow_failed_gates:
        print("REFUSED: a gate failed; nothing staged, nothing uploaded.")
        return 1
    if BUILD.exists():
        shutil.rmtree(BUILD)
    (BUILD / "onnx").mkdir(parents=True)
    (BUILD / "samples").mkdir()
    (BUILD / "code").mkdir()
    import torch
    state = torch.load(args.run / "inference.pt", map_location="cpu", weights_only=True)
    shutil.copy(args.run / "inference.pt", BUILD / "tiny-voca-ar.pt")
    shutil.copy(args.run / "config.json", BUILD / "config.json")
    checkpoint, exact = str(args.run / "inference.pt"), str(ROOT / "build" / "test.onnx")
    export = [sys.executable, "-m", "tiny_voca.export", "--checkpoint", checkpoint]
    subprocess.run(export + ["--output", exact, "--external-noise"], check=True, cwd=ROOT)   # for the sample-exact check
    subprocess.run(export + ["--output", str(BUILD / "onnx" / "model.onnx")], check=True, cwd=ROOT)
    subprocess.run([sys.executable, "scripts/check_onnx.py", "--checkpoint", checkpoint, "--onnx", exact,
                    "--release", str(BUILD / "onnx" / "model.onnx"), "--output", str(ROOT / "build" / "onnx-check")],
                   check=True, cwd=ROOT)
    subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "-w", str(BUILD / "code"), str(ROOT)],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    wheel = next((BUILD / "code").glob("*.whl")).name
    from tiny_voca.infer import load_model
    model = load_model(BUILD / "tiny-voca-ar.pt")
    parameters = sum(p.numel() for p in model.parameters())
    import soundfile as sf
    from tiny_voca.infer import default_voice, speak_text
    rows = []
    voices = [default_voice(model)] + [v for v in model.config.speakers if v != default_voice(model) and v != "F2"]
    for voice_name in voices:                            # v0.1.0's F2 slot was never trained on Arabic: no samples
        for name, text in SMOKE:
            wave, _ = speak_text(model, text, voice=voice_name)
            sf.write(BUILD / "samples" / f"{voice_name}-{name}.wav", wave.numpy(), 24000, subtype="PCM_16")
            rows.append(f"| {voice_name} | {text} | <audio controls src=\"https://huggingface.co/{args.repo}/resolve/main/samples/{voice_name}-{name}.wav\"></audio> |")
    shutil.copy(ROOT / "LICENSE", BUILD / "LICENSE")
    shutil.copy(ROOT / "docs" / "model-card" / "NOTICE.md", BUILD / "NOTICE.md")
    gate_rows = "\n".join(f"| {name} | {'pass' if passed else '**fail**'} | {detail} |" for name, passed, detail in checks)
    context = {
        "REPO": args.repo, "DATASET": DATASET, "TAG": args.tag, "PARAMETERS": f"{parameters:,}", "STEP": f"{state['step']:,}",
        "WHEEL": wheel, "SHA_PT": sha256(BUILD / "tiny-voca-ar.pt"), "SHA_ONNX": sha256(BUILD / "onnx" / "model.onnx"),
        "SAMPLE_ROWS": "\n".join(rows), "GATE_ROWS": gate_rows,
        "CORPUS_HOURS": corpus["accepted_hours"], "TRAIN_CLIPS": f"{json.loads((args.run / 'recipe.json').read_text())['train_utterances']:,}", "CORPUS_CLIPS": f"{corpus['accepted']:,}", "CORPUS_REJECTED": f"{corpus['rejected']:,}",
        "CORPUS_CLASSICAL": corpus["classical_share"], "CORPUS_STRUCTURED": corpus["structured_share"],
        "S_WER": student["mean_wer"], "T_WER": teacher["mean_wer"],
        "S_J1": f"{student['judge1_agreement']:.2%} ({student['judge1_vowels'] - student['judge1_doubtful']}/{student['judge1_vowels']})",
        "T_J1": f"{teacher['judge1_agreement']:.2%} ({teacher['judge1_vowels'] - teacher['judge1_doubtful']}/{teacher['judge1_vowels']})",
        "S_J2": f"{student.get('judge2_agreement', 0):.2%} ({student.get('judge2_agreed')}/{student.get('judge2_vowels')})",
        "T_J2": f"{teacher.get('judge2_agreement', 0):.2%} ({teacher.get('judge2_agreed')}/{teacher.get('judge2_vowels')})",
        "S_DIGITS": f"{student['digits_correct']}/{student['digits_expected']}", "T_DIGITS": f"{teacher['digits_correct']}/{teacher['digits_expected']}",
        "S_H": f"{h3['share']:.2%} ({h3['passed']}/{h3['passed'] + h3['failed']}, {h3.get('undecidable', 0)} undecidable)",
        "T_H": f"{h2['share']:.2%} ({h2['passed']}/{h2['passed'] + h2['failed']}, {h2.get('undecidable', 0)} undecidable)",
        "CASES": student["cases"],
    }
    (BUILD / "README.md").write_text(card(context), encoding="utf-8")
    evidence = {"student": student, "teacher": teacher, "h3": h3, "h2": h2, "corpus": corpus,
                "gates": [{"gate": n, "passed": p, "detail": d} for n, p, d in checks]}
    if args.allow_failed_gates:
        evidence["gate_override"] = True
    (BUILD / "evaluation.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"staged {BUILD}: {parameters:,} parameters, step {state['step']}, wheel {wheel}")
    if args.allow_failed_gates:
        print("STAGED FOR INSPECTION ONLY: upload() refuses a build staged with --allow-failed-gates.")
    return 0


def preflight_upload(build=None):
    """Stop a bad build at upload, not at stage.

    The verdict has to travel with the build in evaluation.json: upload() is a
    separate command, run later or by someone who never saw the stage output.
    Missing verdicts, a stage override and missing artifacts all stop the Hub
    call. This is the cheapest always-on signal for "did a gate really pass?".
    """
    build = BUILD if build is None else Path(build)
    if not build.is_dir():
        return [f"no staged build at {build} (run stage first)"]
    problems = []
    for name in ("README.md", "evaluation.json", "onnx/model.onnx", "tiny-voca-ar.pt", "config.json"):
        if not (build / name).is_file():
            problems.append(f"missing staged artifact: {name}")
    evidence_path = build / "evaluation.json"
    if evidence_path.is_file():
        try:
            evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as failure:
            problems.append(f"cannot read gate verdict: {failure}")
        else:
            if evidence.get("gate_override"):
                problems.append("staged with --allow-failed-gates (inspection only, not uploadable)")
            gates = evidence.get("gates")
            if not gates:
                problems.append("evaluation.json has no gate verdicts")
            for gate in gates or []:
                if not gate.get("passed"):
                    problems.append(f"gate failed: {gate.get('gate', '?')} ({gate.get('detail', '')})")
    return problems


def upload(args):
    problems = preflight_upload()
    if problems:
        for problem in problems:
            print("REFUSED: " + problem, flush=True)
        raise SystemExit("nothing uploaded: the staged build failed its upload preflight")
    from huggingface_hub import HfApi
    api = HfApi()
    if not (BUILD / "README.md").exists():
        sys.exit("nothing staged: run the stage command first")
    if api.repo_exists(args.repo):
        if not api.repo_info(args.repo).private:
            sys.exit(f"REFUSED: {args.repo} exists and is public; this script only publishes privately")
    else:
        api.create_repo(args.repo, private=True)
    commit = api.upload_folder(repo_id=args.repo, folder_path=str(BUILD), commit_message=f"Release {args.tag}")
    api.create_tag(args.repo, tag=args.tag, revision=commit.oid, tag_message=f"tiny-voca-ar {args.tag}")
    print(json.dumps({"repo": args.repo, "private": api.repo_info(args.repo).private, "commit": commit.oid, "tag": args.tag}))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    s = commands.add_parser("stage")
    for name in ("run", "evals", "teacher_evals", "h3", "h2", "corpus", "sound"):
        s.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    s.add_argument("--repo", default="abdullah/tiny-voca-ar")
    s.add_argument("--tag", default="v0.1.0")
    s.add_argument("--allow-failed-gates", action="store_true", help="Stage anyway, for a look; never for an upload")
    u = commands.add_parser("upload")
    u.add_argument("--repo", default="abdullah/tiny-voca-ar")
    u.add_argument("--tag", default="v0.1.0")
    args = parser.parse_args()
    return stage(args) if args.command == "stage" else upload(args)


if __name__ == "__main__":
    sys.exit(main())
