"""WSP round 1 (docs/wsp-round1.md) on Modal: forward passes only, nothing trains.

    M=/home/abdullah/miniconda3/bin; export PATH=$M:$PATH
    python3 scripts/budget.py check E19-wsp --cap 2.0             # already reserved
    modal run --detach scripts/modal_wsp.py --stage prepare       # A10G: covariances + 8 variants
    modal run --detach scripts/modal_wsp.py --stage score         # A10G: base and variants, seeds 11 + 12
    modal run scripts/modal_wsp.py --stage finalize               # CPU: red lines, ONNX, report, samples
    modal volume get tiny-voca-wsp / work/wsp/ --force

Base checkpoint = the released v0.1.0 artifact, verified byte-identical to the Hub tag before mounting.
Calibration texts are 48 corpus-v1 train sentences (sample seed 1917), never eval-set texts.
Rows are journaled to the volume, so a killed stage resumes without re-scoring finished cases.
Red lines R0-R8 are the frozen pre-registration; the sweep stops at the first failing variant.
"""

import json
import random
from pathlib import Path

import modal

app = modal.App("tiny-voca-ar-wsp")
vol = modal.Volume.from_name("tiny-voca-wsp", create_if_missing=True)
hf_cache = modal.Volume.from_name("tiny-voca-hf-cache", create_if_missing=True)
BASE = "build/hf-model/tiny-voca-ar.pt"
CORPUS = "data/text/corpus_v1.jsonl"
NARRATOR = "work/voices/asc_reference.wav"
VOLUMES = {"/root/wsp": vol, "/root/.cache/huggingface": hf_cache}
TAUS = (0.8, 0.6, 0.45, 0.35)
SEEDS = (11, 12)
CALIBRATION_N, CALIBRATION_SEED = 48, 1917
VARIANTS = tuple(f"{method}-{tau}" for method in ("tps", "plain") for tau in TAUS)

image = (modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg", "git", "build-essential")
         .pip_install("torch~=2.9.0", "torchaudio~=2.9.0", "faster-whisper", "jiwer", "transformers", "librosa", "soundfile",
                      "scipy", "numpy", "resemblyzer", "huggingface-hub>=0.34", "onnxruntime", "onnx")
         .add_local_dir("src", "/root/src", ignore=["__pycache__"])
         .add_local_dir("scripts", "/root/scripts", ignore=["__pycache__"])
         .add_local_file(BASE, "/root/" + BASE)
         .add_local_file(CORPUS, "/root/" + CORPUS)
         .add_local_file(NARRATOR, "/root/" + NARRATOR))


def _setup():
    import sys
    sys.path[:0] = ["/root/src", "/root/scripts"]


def _calibration_texts(model):
    """48 readable train-split sentences, sampled once with the frozen seed."""
    from tiny_voca.text import NothingToPronounce, phonemize
    rows = [json.loads(line) for line in Path("/root", CORPUS).read_text(encoding="utf-8").split("\n") if line.strip()]
    train = [row["text"] for row in rows if row.get("split") == "train"]
    order = random.Random(CALIBRATION_SEED).sample(range(len(train)), min(len(train), 400))
    texts = []
    for index in order:
        try:
            phones = phonemize(train[index])
        except (NothingToPronounce, ValueError):
            continue
        if len(phones) > model.config.max_tokens - 12:
            continue
        texts.append(train[index])
        if len(texts) >= CALIBRATION_N:
            break
    assert len(texts) == CALIBRATION_N, f"only {len(texts)} calibration texts"
    return texts


@app.function(image=image, gpu="A10G", timeout=3600, volumes=VOLUMES)
def prepare():
    _setup()
    import torch
    from tiny_voca.infer import load_model, match_frontend
    from wsp_core import capture_covariances, factorize, parameter_count, save_edited
    match_frontend("/root/" + BASE)
    model = load_model("/root/" + BASE, "cuda")
    texts = _calibration_texts(model)
    covariances = capture_covariances(model, texts, voice="M2", seed=CALIBRATION_SEED,
                                      progress=lambda done, total: print(f"calibration {done}/{total}", flush=True))
    torch.save(covariances, "/root/wsp/covariances.pt")
    variants = Path("/root/wsp/variants")
    variants.mkdir(parents=True, exist_ok=True)
    report = {"base_params": parameter_count(model), "calibration_texts": len(texts),
              "calibration_utterances": int(next(iter(covariances.values())).utterances), "variants": {}}
    for tau in TAUS:                                    # plain runs at TPSVD's exact ranks: same size, other directions
        edited_tps, spec_tps = factorize(model, covariances, "tps", tau)
        ranks = {name: entry["rank"] for name, entry in spec_tps["layers"].items()}
        edited_plain, spec_plain = factorize(model, covariances, "plain", tau, ranks=ranks)
        spec_plain["rank_matched_to"] = f"tps-{tau}"
        for name, edited, spec in ((f"tps-{tau}", edited_tps, spec_tps), (f"plain-{tau}", edited_plain, spec_plain)):
            save_edited(edited, spec, "/root/" + BASE, variants / f"{name}.pt")
            (variants / f"{name}.spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
            entries = list(spec["layers"].values())
            report["variants"][name] = {"params": parameter_count(edited),
                                        "mean_kept_rank": round(sum(e["rank"] / e["full_rank"] for e in entries) / len(entries), 4),
                                        "kept_weight_energy": round(sum(e["kept_weight_energy"] for e in entries) / len(entries), 4),
                                        "kept_score_energy": round(sum(e["kept_score_energy"] for e in entries) / len(entries), 4)}
            print(name, json.dumps(report["variants"][name]), flush=True)
        del edited_tps, edited_plain
    Path("/root/wsp/prepare.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    vol.commit()
    print("prepare done", flush=True)


@app.function(image=image, gpu="A10G", timeout=7200, volumes=VOLUMES, retries=1)
def score():
    _setup()
    import soundfile as sf
    import torch
    from tiny_voca.evalset import cases
    from tiny_voca.infer import load_model, match_frontend, speak_text
    from wsp_core import load_edited
    from wsp_score import SAMPLE_IDS, Tools, score_model
    match_frontend("/root/" + BASE)
    narrator_wave, narrator_rate = sf.read("/root/" + NARRATOR, dtype="float32")
    tools = Tools("cuda", narrator_wav=(narrator_wave, narrator_rate))
    todo = cases()
    journal = Path("/root/wsp/rows.jsonl")
    done = set()
    if journal.exists():
        for line in journal.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                row = json.loads(line)
                done.add((row["variant"], row["seed"], row["id"]))
    jobs = [(name, f"/root/wsp/variants/{name}.pt") for name in VARIANTS]

    def write(rows):
        with journal.open("a", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
        vol.commit()

    for seed in SEEDS:
        base = load_model("/root/" + BASE, "cuda")
        base._wsp_variant = "base"
        if not all(("base", seed, case["id"]) in done for case in todo):
            write(score_model(base, todo, seed, "cuda", tools))
        # The six sample texts re-rendered once per seed: the cosine and flux baselines.
        waves = {case["id"]: speak_text(base, case["text"], voice="M2", seed=seed)[0].detach().cpu().numpy().reshape(-1)
                 for case in todo if case["id"] in SAMPLE_IDS}
        for name, path in jobs:
            if all((name, seed, case["id"]) in done for case in todo):
                continue
            edited = load_edited(path, "cuda")
            edited._wsp_variant = name
            write(score_model(edited, todo, seed, "cuda", tools, base_waves=waves,
                              out_dir=f"/root/wsp/samples/{name}" if seed == SEEDS[0] else None))
        del base, waves
        torch.cuda.empty_cache()
    print("score done", flush=True)


def _onnx_report(model, tag, texts, out_dir):
    """Export with an external noise input; ONNX bytes, CPU RTF on ``texts``, exact parity."""
    import time
    import numpy as np
    import onnxruntime as ort
    import torch
    from tiny_voca.export import export
    from tiny_voca.text import phonemize
    path = Path(out_dir) / f"{tag}.onnx"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    export(model, path, external_noise=True)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    voice = torch.tensor([model.config.speakers.index("M2")])
    one = lambda value: torch.tensor([value], dtype=torch.float32)
    rows = []
    for text in texts:
        phones = phonemize(text)
        tokens = torch.tensor([phones.ids], dtype=torch.long)
        stress = torch.tensor([phones.stress], dtype=torch.long)
        wave, lengths_out, details = model.synthesize(tokens, stress, torch.tensor([len(phones)]), voice, seed=7)
        wave_t = wave[0, :int(lengths_out[0])]
        total = int(details["durations"].sum())
        noise = torch.randn(total * model.config.hop, generator=torch.Generator().manual_seed(7))[None]
        started = time.perf_counter()
        onnx_wave = session.run(None, {"tokens": tokens.numpy(), "stress": stress.numpy(), "voice": voice.numpy(),
                                       "speed": one(1.0).numpy(), "pitch_shift": one(0.0).numpy(),
                                       "pitch_range": one(1.0).numpy(), "noise": noise.numpy()})[0][0]
        seconds = time.perf_counter() - started
        error = float(np.abs(onnx_wave[:len(wave_t)] - wave_t.numpy()).max())
        rows.append({"text": text[:24], "audio_seconds": round(len(wave_t) / model.config.sample_rate, 2),
                     "onnx_seconds": round(seconds, 3), "rtf": round(seconds / max(len(wave_t) / model.config.sample_rate, 1e-6), 3),
                     "parity_max_abs_error": round(error, 6), "peak": round(float(np.abs(onnx_wave).max()), 4)})
    return {"bytes": path.stat().st_size, "runs": rows}


@app.function(image=image, cpu=4, memory=16384, timeout=3600, volumes=VOLUMES)
def finalize():
    _setup()
    import numpy as np
    import soundfile as sf
    from tiny_voca.evalset import cases
    from tiny_voca.infer import load_model, match_frontend, speak_text
    from wsp_core import load_edited as load_variant, parameter_count
    from wsp_score import SAMPLE_IDS, summarize

    match_frontend("/root/" + BASE)
    rows = [json.loads(line) for line in Path("/root/wsp/rows.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]
    summaries = [s for seed in SEEDS for s in (summarize(rows, "base", seed),) if s] \
        + [s for name in VARIANTS for s in (summarize(rows, name, seed) for seed in SEEDS) if s]
    base11 = {r["id"]: r for r in rows if r["variant"] == "base" and r["seed"] == SEEDS[0]}
    base12 = {r["id"]: r for r in rows if r["variant"] == "base" and r["seed"] == SEEDS[1]}
    floor = {case_id: round(float(np.dot(a["embedding"], b["embedding"])), 4)
             for case_id, a in base11.items() if case_id in base12 for b in (base12[case_id],)}
    floor_mean = round(float(np.mean(list(floor.values()))), 4)
    base = next(s for s in summaries if s["variant"] == "base" and s["seed"] == SEEDS[0])
    todo = cases()

    cpu_base = load_model("/root/" + BASE, "cpu")
    onnx = {"base": _onnx_report(cpu_base, "base", [c["text"] for c in todo if c["id"] in SAMPLE_IDS], "/root/wsp/onnx")}
    del cpu_base

    checks, chosen, chosen_summary = [], None, None
    for tau in sorted(TAUS, reverse=True):                      # increasing compression; stop at the first failure
        name = f"tps-{tau}"
        summary = next(s for s in summaries if s["variant"] == name and s["seed"] == SEEDS[0])
        plain = next(s for s in summaries if s["variant"] == f"plain-{tau}" and s["seed"] == SEEDS[0])
        verdict = [("R0 base sanity", base["mean_wer"] <= 0.10 and base["digits"]["correct"] == base["digits"]["expected"]),
                   ("R1 mean WER", summary["mean_wer"] <= base["mean_wer"] + 0.02),
                   ("R2 kinds", all(summary["kinds"][k]["mean_wer"] <= base["kinds"][k]["mean_wer"] + 0.05 for k in summary["kinds"])),
                   ("R3 digits", summary["digits"]["correct"] == summary["digits"]["expected"]),
                   ("R4 vowel judge", summary["doubtful_share"] <= base["doubtful_share"] + 0.01),
                   ("R5 seed floor", summary["cosine_base"] >= floor_mean - 0.02),
                   ("R6 narrator", summary["cosine_narrator"] >= base["cosine_narrator"] - 0.02),
                   ("R7 transitions vs plain", (summary["flux_transitions"] or 0) >= (plain["flux_transitions"] or 0))]
        if all(ok for _, ok in verdict):
            candidate = load_variant(f"/root/wsp/variants/{name}.pt", "cpu")
            onnx[name] = _onnx_report(candidate, name, [c["text"] for c in todo if c["id"] in SAMPLE_IDS], "/root/wsp/onnx")
            verdict += [("R8 onnx bytes", onnx[name]["bytes"] <= 0.70 * onnx["base"]["bytes"]),
                        ("R8 torch rtf", summary["rtf"] <= base["rtf"] * 1.10)]
            del candidate
        checks.append({"variant": name, "verdicts": [[label, bool(ok)] for label, ok in verdict],
                       "pass": all(ok for _, ok in verdict)})
        if checks[-1]["pass"]:
            chosen, chosen_summary = name, summary
            break
    # Base sample audio for the card, rendered on CPU with the released settings.
    samples = Path("/root/wsp/samples/base")
    samples.mkdir(parents=True, exist_ok=True)
    for case in todo:
        if case["id"] in SAMPLE_IDS:
            wave = speak_text(cpu_base, case["text"], voice="M2", seed=SEEDS[0])[0].numpy()
            sf.write(samples / f"{case['id']}.flac", wave, 24000, subtype="PCM_16")
    report = {"base": base, "summaries": summaries, "seed_floor": {"per_case": floor, "mean": floor_mean},
              "red_line_checks": checks, "chosen": chosen, "taus": list(TAUS), "seeds": list(SEEDS),
              "onnx": onnx, "params": {"base": sum(p.numel() for p in cpu_base.parameters())}}
    if chosen:
        variant_model = load_variant(f"/root/wsp/variants/{chosen}.pt", "cpu")
        report["params"][chosen] = sum(p.numel() for p in variant_model.parameters())
        del variant_model
    Path("/root/wsp/report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"chosen": chosen, "floor_mean": floor_mean, "params": report["params"],
                      "onnx_bytes": {k: v["bytes"] for k, v in onnx.items()},
                      "checks": [[label, ok] for c in checks for label, ok in c["verdicts"]]}, flush=True))
    vol.commit()


@app.local_entrypoint()
def main(stage: str = "all"):
    if stage in ("prepare", "all"):
        prepare.remote()
    if stage in ("score", "all"):
        score.remote()
    if stage in ("finalize", "all"):
        finalize.remote()
