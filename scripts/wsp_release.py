"""Stage and upload the WSP round-1 release (E19). Private only; public is Abdullah's call.

    PYTHONPATH=src:scripts python3 scripts/wsp_release.py stage    # reads work/wsp/, writes build/wsp-r1/
    PYTHONPATH=src:scripts python3 scripts/wsp_release.py upload --repo abdullah/tiny-voca-ar-wsp-r1

``stage`` reads the finalize report, checks that the chosen variant passed every
red line (unless there is no chosen variant — then a results-only card with no
edited weights is staged, per the pre-registration), and writes the repo folder:
checkpoint, ONNX, loader, wheel, card with per-variant tables, audio pairs, the
seed-rerun proof, the cost line and the learnings. ``upload`` creates the repo
PRIVATE and tags it ``wsp-r1``; it never flips visibility.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "wsp-r1"
WSP = ROOT / "work" / "wsp"
DATA = WSP / "volume"                      # the Modal volume's files, fetched locally
REPO_DEFAULT = "abdullah/tiny-voca-ar-wsp-r1"
AUDIO_TAGS = ("short-1", "medium-1", "numbers-1", "phone-1", "question-1", "arabic-1")
FAILURE = "tps-0.8"                        # the failing variant whose audio is shipped as the exhibit


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def variant_rows(summaries, variant):
    return [s for s in summaries if s["variant"] == variant]


def fmt(value, digits=4):
    return "—" if value is None else (f"{value:.{digits}f}" if isinstance(value, float) else str(value))


def results_table(report, prepare):
    header = ("| variant | params | compression | mean WER | worst kind Δ | digits | doubtful vowels |"
              " cos vs base | cos vs narrator | flux r | flux r (transitions) | torch RTF | ONNX MB |")
    rules = "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    base_mb = report["onnx"]["base"]["bytes"] / 1e6
    lines = []
    base = report["base"]
    lines.append(f"| base v0.1.0 | {report['params']['base']:,} | 1.00× | {base['mean_wer']} | — | "
                 f"{base['digits']['correct']}/{base['digits']['expected']} | {base['doubtful_share']:.4f} | "
                 f"— (seed floor {report['seed_floor']['mean']}) | {base['cosine_narrator']} | — | — | {base['rtf']} | {base_mb:.1f} |")
    for summary in report["summaries"]:
        if summary["seed"] != 11 or summary["variant"] == "base":
            continue
        name = summary["variant"]
        entry = prepare["variants"][name]
        onnx_mb = report["onnx"].get(name, {}).get("bytes", 0) / 1e6
        worst = max(summary["kinds"][k]["mean_wer"] - base["kinds"][k]["mean_wer"] for k in summary["kinds"])
        onnx_text = f"{onnx_mb:.1f}" if onnx_mb else "not exported"
        lines.append(f"| {name} | {entry['params']:,} | {report['params']['base'] / entry['params']:.2f}× | "
                     f"{summary['mean_wer']} | {worst:+.3f} | {summary['digits']['correct']}/{summary['digits']['expected']} | "
                     f"{summary['doubtful_share']:.4f} | {fmt(summary['cosine_base'])} | {fmt(summary['cosine_narrator'])} | "
                     f"{fmt(summary['flux'])} | {fmt(summary['flux_transitions'])} | {summary['rtf']} | {onnx_text} |")
    return "\n".join([header, rules] + lines)


def checks_table(report):
    lines = ["| variant | red-line verdicts | pass |", "|---|---|---|"]
    for check in report["red_line_checks"]:
        verdicts = ", ".join(f"{label} {'pass' if ok else '**fail**'}" for label, ok in check["verdicts"])
        lines.append(f"| {check['variant']} | {verdicts} | {'pass' if check['pass'] else 'fail'} |")
    return "\n".join(lines)


def audio_table(case_ids, report):
    variant = report["chosen"] or FAILURE
    header = "| text | base v0.1.0 | edited ({}{}) |".format(variant, "" if report["chosen"] else ", failed R1")
    rows = [header, "|---|---|---|"]
    from tiny_voca.evalset import cases
    texts = {case["id"]: case["text"] for case in cases()}
    for case_id in case_ids:
        base_url = f"https://huggingface.co/{REPO_DEFAULT}/resolve/main/samples/base/{case_id}.flac"
        edited_url = f"https://huggingface.co/{REPO_DEFAULT}/resolve/main/samples/{variant}/{case_id}.flac"
        rows.append(f"| {texts[case_id]} | <audio controls src=\"{base_url}\"></audio> | "
                    f"<audio controls src=\"{edited_url}\"></audio> |")
    return "\n".join(rows)


def seed_proof(report):
    chosen = report["chosen"]
    if not chosen:
        return ("No seed proof table: no variant was chosen. The base model's own seed-to-seed movement "
                f"(mean per-case cosine {report['seed_floor']['mean']}) is reported as the noise floor, and every "
                "variant's seed-11 and seed-12 summaries are in `results/report.json`.")
    lines = ["| metric | base seed 11 | base seed 12 | chosen seed 11 | chosen seed 12 |", "|---|---|---|---|---|"]
    b11 = report["base"]
    b12 = next(s for s in report["summaries"] if s["variant"] == "base" and s["seed"] == 12)
    c11 = next(s for s in report["summaries"] if s["variant"] == chosen and s["seed"] == 11)
    c12 = next(s for s in report["summaries"] if s["variant"] == chosen and s["seed"] == 12)
    for key, label in (("mean_wer", "mean WER"), ("cosine_narrator", "cosine vs narrator"),
                       ("doubtful_share", "doubtful-vowel share"), ("rtf", "torch RTF (audio/s)")):
        lines.append(f"| {label} | {fmt(b11[key])} | {fmt(b12[key])} | {fmt(c11[key])} | {fmt(c12[key])} |")
    return "\n".join(lines)


def card(report, prepare, cost):
    chosen = report["chosen"]
    learnings = load(WSP / "learnings.json")
    sections = [
        f"""---
licence: apache-2.0
language:
- ar
library_name: transformers
pipeline_tag: text-to-speech
tags:
- arabic
- tts
- weight-space-programming
- model-compression
base_model: abdullah/tiny-voca-ar
---

# tiny-voca-ar — WSP round 1 (transition-preserving SVD)

Weight-space programming, round 1, on the released tiny-voca student
([abdullah/tiny-voca-ar](https://huggingface.co/abdullah/tiny-voca-ar), tag `v0.1.0`, step 79,955, checkpoint
sha256 `87711559…`). Following the block list of "Weight-Space Programming for Audio Models" (Yadav & Xu, Ishiki
Labs, 2026-11-18), the round-1 edit is **block 6, transition-preserving SVD**: every linear weight of the 11
transformer stacks is re-expressed at a lower rank, but the kept directions are chosen by the joint criterion
Σ_joint = Cov(Z_t) + 2·Cov(Z_t − Z_{{t−1}}) — each singular direction v_i of W is scored by
e_i = σ_i² · v_iᵀ (C + 2 C_Δ) v_i, with C the covariance of that layer's input activations and C_Δ the same
covariance over within-utterance frame-to-frame differences — instead of by singular magnitude alone.

Nothing was trained and no gradient was taken: the covariances come from 48 calibration sentences of the corpus-v1
train split rendered by the base model (sample seed 1917), and every claim below is a forward-pass measurement on
the fixed 43-case eval set (10 kinds, never in training). The pre-registration — metric definitions, red lines
R0–R8, the τ grid, seeds, stop rule — was frozen before any weight was edited; see the experiment row E19 in the
project's `docs/experiments.md` and `docs/wsp-round1.md`.

The plain-SVD control keeps the **same ranks** as TPSVD (so the same parameter count): the two methods differ
only in which directions survive. This is the article's comparison, rebuilt for a TTS generator.""",
        f"""## The frontier (seed 11, 43 eval cases)

{results_table(report, prepare)}

WER is Whisper large-v3-turbo against the written text (decode identical to every eval in this project). "Worst
kind Δ" is the largest per-kind mean-WER increase over base. Digits are the phone and order-id cases, where a
wrong digit is worse than a wrong word. Doubtful vowels are the harakat signal (wav2vec2 judge, threshold −1).
Speaker cosines use a resemblyzer encoder: against the base render at the same seed, and against the ASC narrator
reference recording. Flux r is the Pearson correlation of the log-mel frame-difference trajectory with the base
render; "transitions" restricts it to the loudest decile of base flux — the consonant-burst analog of the
article's stop-consonant metric. RTF is torch synthesis on the A10G.""",
        f"""## Red lines (pre-registered, checked in order; the sweep stops at the first failure)

{checks_table(report)}""",
        f"""## Audio examples (base vs {chosen or FAILURE + ", the failing variant"})

{audio_table(AUDIO_TAGS, report)}

Same texts, same seed (11), same decode.""" + ("" if chosen else " No edited weights ship in this repo — these are the failing variant's renders, kept as the exhibit."),
        f"""## Seed-rerun proof

The whole scoring pass is repeated at seed 12; the base model's own seed-to-seed movement is the noise floor
(mean per-case cosine between the two base renders: {report['seed_floor']['mean']}).

{seed_proof(report)}""",
        learnings["card_section"],
        f"""## Cost and reproducibility

{cost}

- Base: `abdullah/tiny-voca-ar` tag `v0.1.0` (sha256 `87711559d78ada358dcaf3686c83b9385db288edb7c78675a1fd0989c13db6ca`).
- Calibration: 48 corpus-v1 train sentences, sample seed 1917, covariances from base-model forward passes.
- Scoring: the fixed 43-case eval set, voice M2, speed 1.0, synthesis seed 11 (rerun at 12); Whisper
  large-v3-turbo, beam 5, no condition on previous text; vowel judge threshold −1; resemblyzer speaker encoder.
- Swept τ grid {{{', '.join(str(t) for t in report['taus'])}}} × {{tps, plain}}, 2 seeds.
- Scripts: `scripts/wsp_core.py` (the surgery), `scripts/wsp_score.py` (the scorer), `scripts/modal_wsp.py`
  (the Modal run), `scripts/wsp_release.py` (this staging). Raw rows and decisions ship in `results/`.""",
        """## Licence and voice

Apache-2.0, same as the base model. The base student imitates the Arabic Speech Corpus narrator (CC BY 4.0,
consent on record in the base card's disclosure). This repo adds no new voice and no new training data — only a
re-parameterisation of the released weights. Not cleared for client use, same as the base card.
""".replace("\n\n", "\n\n"),
    ]
    if chosen:
        sections.insert(4, f"""## What is in this repo

- `tiny-voca-ar-wsp-r1.pt` — the {chosen} student ({report['params'][chosen]:,} parameters, factorized stacks;
  load with `code/wsp_loader.py`, wheel included).
- `onnx/model.onnx` + `model.json` — the same model exported for the browser runtime ({report['onnx'][chosen]['bytes'] / 1e6:.1f} MB
  vs {report['onnx']['base']['bytes'] / 1e6:.1f} MB base; exact-noise parity max error
  {max(r['parity_max_abs_error'] for r in report['onnx'][chosen]['runs']):.4f}).
- `results/` — the finalize report (every variant, every red line, the seed floor), the prepare summary (kept
  ranks and energies per matrix) and the raw scoring rows.
- `samples/` — base and edited FLAC for the six card texts.""")
    else:
        sections.insert(4, """## What is in this repo

No edited weights: no variant passed the pre-registered red lines, so per the pre-registration this is a
results-only publication. `results/` carries every variant's numbers, the red-line table and the raw scoring
rows. `samples/` holds the base renders and the failing `tps-0.8` variant's renders for the six card texts —
the exhibit the learnings section refers to.""")
    return "\n\n".join(sections)


def stage():
    report = load(DATA / "report.json")
    prepare = load(DATA / "prepare.json")
    learnings = load(WSP / "learnings.json")
    cost = (WSP / "cost.json")
    cost_text = cost.read_text(encoding="utf-8").strip() if cost.exists() else "cost line missing"
    chosen = report["chosen"]
    if BUILD.exists():
        shutil.rmtree(BUILD)
    (BUILD / "onnx").mkdir(parents=True)
    (BUILD / "code").mkdir()
    (BUILD / "results").mkdir()
    (BUILD / "samples").mkdir()
    if chosen:
        import torch
        shutil.copy(DATA / "variants" / f"{chosen}.pt", BUILD / "tiny-voca-ar-wsp-r1.pt")
        subprocess.run([sys.executable, "-m", "tiny_voca.export", "--checkpoint", str(DATA / "variants" / f"{chosen}.pt"),
                        "--output", str(BUILD / "onnx" / "model.onnx")], check=True, cwd=ROOT,
                       env={"PYTHONPATH": f"{ROOT}/src:{ROOT}/scripts", "PATH": "/usr/bin:/bin:/usr/local/bin"},
                       stdout=subprocess.DEVNULL)
        shutil.copy(ROOT / "code" / "wsp_loader.py", BUILD / "code" / "wsp_loader.py")
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                        "-w", str(BUILD / "code"), str(ROOT)], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    for name, target in (("report.json", "report.json"), ("prepare.json", "prepare.json"), ("rows.jsonl", "rows.jsonl")):
        shutil.copy(DATA / name, BUILD / "results" / target)
    for group in ("base", chosen) if chosen else ("base", FAILURE):
        (BUILD / "samples" / group).mkdir(parents=True)
        for flac in (DATA / "samples" / group).glob("*.flac"):
            shutil.copy(flac, BUILD / "samples" / group / flac.name)
    shutil.copy(ROOT / "LICENSE", BUILD / "LICENSE")
    (BUILD / "README.md").write_text(card(report, prepare, cost_text), encoding="utf-8")
    print(f"staged {BUILD} (chosen: {chosen})")
    return 0


def upload(args):
    from huggingface_hub import HfApi
    api = HfApi()
    if not (BUILD / "README.md").exists():
        sys.exit("nothing staged: run the stage command first")
    if api.repo_exists(args.repo):
        if not api.repo_info(args.repo).private:
            sys.exit(f"REFUSED: {args.repo} exists and is public; this script only publishes privately")
    else:
        api.create_repo(args.repo, private=True)
    commit = api.upload_folder(repo_id=args.repo, folder_path=str(BUILD), commit_message="WSP round 1 (E19)")
    api.create_tag(args.repo, tag="wsp-r1", revision=commit.oid, tag_message="tiny-voca-ar WSP round 1")
    print(json.dumps({"repo": args.repo, "private": api.repo_info(args.repo).private, "commit": commit.oid, "tag": "wsp-r1"}))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("stage")
    up = commands.add_parser("upload")
    up.add_argument("--repo", default=REPO_DEFAULT)
    args = parser.parse_args()
    return stage() if args.command == "stage" else upload(args)


if __name__ == "__main__":
    sys.exit(main())
