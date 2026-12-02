"""Gate, stage and upload the model release (E7). Private only; public is Abdullah's call.

    PYTHONPATH=src python3 scripts/release.py stage --run work/release/runs/v1 --evals work/evals/student-v1 \
        --teacher-evals work/evals/silma-asc48 --h3 work/h3-v1 --h2 work/h2-asc48 --corpus work/release/corpus_stats.json \
        --sound work/release/sound_report.json
    PYTHONPATH=src python3 scripts/release.py upload --repo abdullah/tiny-voca-ar --tag v0.1.0

A model with several trained voices (v2: 7001 and 7003) gives the five evidence flags once per voice, in the same
order; the voice comes from each eval folder. Every voice is gated, and the card shows every voice.
A failed gate that Abdullah accepts on record is named with ``--accept-miss VOICE:GATE`` (GATE = the start of the
gate's name) and ``--accept-note`` (who, when, why). It must match a failed gate exactly once; it is written into
evaluation.json and the card, and only that miss is let through to upload:

    PYTHONPATH=src python3 scripts/release.py stage --run work/release/runs/v2-a-35k --tag v0.2.0 \
        --card docs/model-card/release-v2.md --notice docs/model-card/NOTICE-v2.md --dataset abdullah/tiny-voca-ar-v2-r3 \
        --corpus work/release/corpus_stats_v2.json \
        --evals work/evals/student-v2a-35k-7003 --teacher-evals work/evals/teacher-voxcpm2-7003 \
        --h3 work/h3-v2a-35k-7003 --h2 work/h2-voxcpm2-7003 --sound work/release/sound_report-v2a-35k-7003.json \
        --evals work/evals/student-v2a-35k-7001 --teacher-evals work/evals/teacher-voxcpm2-7001 \
        --h3 work/h3-v2a-35k-7001 --h2 work/h2-voxcpm2-7001 --sound work/release/sound_report-v2a-35k-7001.json \
        --accept-miss 7001:H3 --accept-note "Abdullah, 2026-12-02: ..."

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


def card(context, template_path=None):
    template = Path(template_path or ROOT / "docs" / "model-card" / "release-v1.md").read_text(encoding="utf-8")
    for key, value in context.items():
        template = template.replace("{{" + key + "}}", str(value))
    if "{{" in template:
        raise ValueError("model card has unfilled fields: " + template[template.index("{{"):template.index("{{") + 40])
    return template


def voice_evidence(evals, teacher_evals, h3_dir, h2_dir, sound_path):
    """One voice's numbers and gate verdicts, or a refusal string."""
    sound = json.loads(sound_path.read_text(encoding="utf-8"))
    missing = {"student", "teacher"} - set(sound)
    if missing:
        return f"{sound_path} has no {sorted(missing)} run (sound_report.py --eval student=... --eval teacher=...)"
    voice = json.loads((evals / "summary.json").read_text(encoding="utf-8"))["voice"]
    student, teacher = eval_numbers(evals), eval_numbers(teacher_evals)
    h3, h2 = harakat_numbers(h3_dir), harakat_numbers(h2_dir)
    print(f"-- voice {voice}", flush=True)
    ok, checks = gates(student, teacher, h3, sound, voice, unread_words(evals), cfg=release_config())
    return {"voice": voice, "student": student, "teacher": teacher, "h3": h3, "h2": h2, "ok": ok, "checks": checks}


def _share(numbers):
    return f"{numbers['share']:.2%} ({numbers['passed']}/{numbers['passed'] + numbers['failed']}, {numbers.get('undecidable', 0)} undecidable)"


def _eval_rows(voices):
    """Card rows: one column per voice for the student and for the teacher."""
    def judge(numbers, key, agreed, total):
        return "not run" if numbers.get(key) is None else f"{numbers[key]:.2%} ({agreed}/{total})"
    rows = [("Whisper large-v3-turbo word error rate, diacritics stripped", lambda n, h: n["mean_wer"]),
            ("Judge 1: written vowels the phoneme recogniser hears as written",
             lambda n, h: judge(n, "judge1_agreement", n["judge1_vowels"] - n["judge1_doubtful"], n["judge1_vowels"])),
            ("Judge 2: vowels that agree with a diacritizing Arabic ASR",
             lambda n, h: judge(n, "judge2_agreement", n.get("judge2_agreed"), n.get("judge2_vowels"))),
            ("Digits heard back right (phone numbers and order ids)", lambda n, h: f"{n['digits_correct']}/{n['digits_expected']}"),
            ("Harakat minimal pairs (set H3 for the student, set H2 for the teacher)", lambda n, h: _share(h))]
    lines = []
    for name, cell in rows:
        cells = []
        for v in voices:
            cells += [str(cell(v["student"], v["h3"])), str(cell(v["teacher"], v["h2"]))]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def accepted_misses(voices, specs, note):
    """{(voice, gate name)} for each ``VOICE:GATE`` spec, or a refusal string. A spec must name exactly one
    failed gate, and a note (who accepted it, when, why) is required."""
    if specs and not (note or "").strip():
        return "--accept-miss needs --accept-note: who accepted the miss, when and why"
    accepted = set()
    for spec in specs:
        voice, _, prefix = spec.partition(":")
        failed = [(v["voice"], name) for v in voices if v["voice"] == voice
                  for name, passed, _ in v["checks"] if not passed and name.startswith(prefix)]
        if len(failed) != 1:
            return f"--accept-miss {spec} must match exactly one failed gate; it matches {len(failed)}"
        accepted.add(failed[0])
    return accepted


def stage(args):
    flags = (args.evals, args.teacher_evals, args.h3, args.h2, args.sound)
    if len({len(flag) for flag in flags}) != 1:
        print("REFUSED: give --evals, --teacher-evals, --h3, --h2 and --sound once per voice, in the same order")
        return 1
    voices = []
    for paths in zip(*flags):
        evidence_or_refusal = voice_evidence(*paths)
        if isinstance(evidence_or_refusal, str):
            print("REFUSED: " + evidence_or_refusal)
            return 1
        voices.append(evidence_or_refusal)
    if len({v["voice"] for v in voices}) != len(voices):
        print("REFUSED: the same voice is given twice")
        return 1
    first = voices[0]
    student, teacher, h3, h2 = first["student"], first["teacher"], first["h3"], first["h2"]
    checks = [check for v in voices for check in v["checks"]]
    accepted = accepted_misses(voices, args.accept_miss or [], args.accept_note)
    if isinstance(accepted, str):
        print("REFUSED: " + accepted)
        return 1
    ok = all(passed or (v["voice"], name) in accepted for v in voices for name, passed, _ in v["checks"])
    corpus = json.loads(args.corpus.read_text(encoding="utf-8"))
    if accepted:
        print("ACCEPTED ON RECORD: " + "; ".join(f"{voice} {name}" for voice, name in accepted) + f" ({args.accept_note})")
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
    sample_voices = [default_voice(model)] + [v for v in model.config.speakers if v != default_voice(model) and v != "F2"]
    for voice_name in sample_voices:                            # v0.1.0's F2 slot was never trained on Arabic: no samples
        for name, text in SMOKE:
            wave, _ = speak_text(model, text, voice=voice_name)
            sf.write(BUILD / "samples" / f"{voice_name}-{name}.wav", wave.numpy(), 24000, subtype="PCM_16")
            rows.append(f"| {voice_name} | {text} | <audio controls src=\"https://huggingface.co/{args.repo}/resolve/main/samples/{voice_name}-{name}.wav\"></audio> |")
    shutil.copy(ROOT / "LICENSE", BUILD / "LICENSE")
    shutil.copy(args.notice or ROOT / "docs" / "model-card" / "NOTICE.md", BUILD / "NOTICE.md")
    gate_rows = "\n".join(f"| {name} | {'pass' if passed else '**fail**'} | {detail} |" for name, passed, detail in checks)
    def result(voice, name, passed):
        return "pass" if passed else "**fail, accepted on record**" if (voice, name) in accepted else "**fail**"
    voice_gate_rows = "\n".join(f"| `{v['voice']}` | {name} | {result(v['voice'], name, passed)} | {detail} |"
                                 for v in voices for name, passed, detail in v["checks"])
    accepted_text = ("**Accepted on record:** " + "; ".join(f"`{voice}` {name}" for voice, name in sorted(accepted))
                     + f". {args.accept_note}") if accepted else "Every gate passed for every voice."
    context = {
        "REPO": args.repo, "DATASET": args.dataset, "TAG": args.tag, "TAG_ID": args.tag.replace(".", "_").replace("-", "_"), "PARAMETERS": f"{parameters:,}", "STEP": f"{state['step']:,}",
        "WHEEL": wheel, "SHA_PT": sha256(BUILD / "tiny-voca-ar.pt"), "SHA_ONNX": sha256(BUILD / "onnx" / "model.onnx"),
        "SAMPLE_ROWS": "\n".join(rows), "GATE_ROWS": gate_rows, "VOICE_GATE_ROWS": voice_gate_rows,
        "ACCEPTED_MISSES": accepted_text,
        "EVAL_HEADER": "| Check | " + " | ".join(f"`{v['voice']}` student | `{v['voice']}` teacher" for v in voices) + " |",
        "EVAL_RULE": "|---|" + "---|---|" * len(voices), "EVAL_ROWS": _eval_rows(voices),
        "VOICES": ", ".join(f"`{v['voice']}`" for v in voices),
        "TRAIN_CLIPS": f"{json.loads((args.run / 'recipe.json').read_text())['train_utterances']:,}",
        **{"CORPUS_" + key.upper(): f"{value:,}" if isinstance(value, int) else value for key, value in corpus.items()},
        "CORPUS_HOURS": corpus["accepted_hours"], "CORPUS_CLIPS": f"{corpus['accepted']:,}", "CORPUS_REJECTED": f"{corpus['rejected']:,}",
        "S_WER": student["mean_wer"], "T_WER": teacher["mean_wer"],
        "S_J1": f"{student['judge1_agreement']:.2%} ({student['judge1_vowels'] - student['judge1_doubtful']}/{student['judge1_vowels']})",
        "T_J1": f"{teacher['judge1_agreement']:.2%} ({teacher['judge1_vowels'] - teacher['judge1_doubtful']}/{teacher['judge1_vowels']})",
        "S_J2": f"{student.get('judge2_agreement', 0):.2%} ({student.get('judge2_agreed')}/{student.get('judge2_vowels')})",
        "T_J2": f"{teacher.get('judge2_agreement', 0):.2%} ({teacher.get('judge2_agreed')}/{teacher.get('judge2_vowels')})",
        "S_DIGITS": f"{student['digits_correct']}/{student['digits_expected']}", "T_DIGITS": f"{teacher['digits_correct']}/{teacher['digits_expected']}",
        "S_H": _share(h3), "T_H": _share(h2),
        "CASES": student["cases"],
    }
    if "classical_share" in corpus:                      # the v1 card's names
        context.update(CORPUS_CLASSICAL=corpus["classical_share"], CORPUS_STRUCTURED=corpus["structured_share"])
    (BUILD / "README.md").write_text(card(context, args.card), encoding="utf-8")
    evidence = {"student": student, "teacher": teacher, "h3": h3, "h2": h2, "corpus": corpus,
                "voices": {v["voice"]: {key: v[key] for key in ("student", "teacher", "h3", "h2", "ok")} for v in voices},
                "gates": [{"voice": v["voice"], "gate": n, "passed": p, "detail": d,
                           **({"accepted": args.accept_note} if (v["voice"], n) in accepted else {})}
                          for v in voices for n, p, d in v["checks"]]}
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
                if not gate.get("passed") and not (gate.get("accepted") or "").strip():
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
    for name in ("run", "corpus"):
        s.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    for name in ("evals", "teacher_evals", "h3", "h2", "sound"):      # once per voice, same order
        s.add_argument("--" + name.replace("_", "-"), type=Path, required=True, action="append")
    s.add_argument("--card", type=Path, help="Model card template (default docs/model-card/release-v1.md)")
    s.add_argument("--notice", type=Path, help="NOTICE file (default docs/model-card/NOTICE.md)")
    s.add_argument("--dataset", default=DATASET, help="The training dataset's HF repo, for the card")
    s.add_argument("--repo", default="abdullah/tiny-voca-ar")
    s.add_argument("--tag", default="v0.1.0")
    s.add_argument("--allow-failed-gates", action="store_true", help="Stage anyway, for a look; never for an upload")
    s.add_argument("--accept-miss", action="append", metavar="VOICE:GATE",
                   help="A failed gate Abdullah accepts on record (GATE = start of the gate's name); repeatable")
    s.add_argument("--accept-note", help="With --accept-miss: who accepted it, when and why; goes into the card")
    u = commands.add_parser("upload")
    u.add_argument("--repo", default="abdullah/tiny-voca-ar")
    u.add_argument("--tag", default="v0.1.0")
    args = parser.parse_args()
    return stage(args) if args.command == "stage" else upload(args)


if __name__ == "__main__":
    sys.exit(main())
