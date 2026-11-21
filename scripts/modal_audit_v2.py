"""Modal runner for the corpus v2 audit. Runner only: every measurement lives in
scripts/audit_corpus_v2.py and runs here unchanged, as a subprocess, against
the clips already on the corpus volume (nothing is uploaded or re-rendered).

    M=/home/abdullah/miniconda3/bin; export PATH=$M:$PATH
    python3 scripts/budget.py check E16-audit --cap 0.3
    modal run --detach scripts/modal_audit_v2.py --stages phones-human,whisper-human,phones
    modal volume get tiny-voca-corpus-v2 /audit work/corpus-v2/audit-modal --force
    python3 scripts/budget.py done E16-audit --gpu T4 --seconds <run.json total>

Why Modal: two local runs of the phones stage on the laptop GPU ended with the
laptop powering off (thermal), the second after ~1,100 clips.
"""

import modal

app = modal.App("tiny-voca-ar-audit-v2")
store = modal.Volume.from_name("tiny-voca-corpus-v2")
hf_cache = modal.Volume.from_name("tiny-voca-hf-cache")
VOLUMES = {"/root/corpus": store, "/root/.cache/huggingface": hf_cache}

image = (modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg")
         .pip_install("torch~=2.9.0", "torchaudio~=2.9.0", "faster-whisper", "jiwer", "transformers", "librosa",
                      "soundfile", "scipy", "numpy", "rapidfuzz", "pyarrow", "huggingface_hub")
         .add_local_dir("src", "/root/src", ignore=["__pycache__"])
         .add_local_dir("scripts", "/root/scripts", ignore=["__pycache__"]))

STAGES = {
    "phones-human": ["phones", "--source", "clartts"],
    "whisper-human": ["whisper"],
    "phones": ["phones"],
    "words": ["words"],
    "relabel": ["relabel"],
    "contrasts-human": ["contrasts", "--source", "clartts"],
    "contrasts": ["contrasts"],
}


@app.function(image=image, gpu="T4", timeout=3600, volumes=VOLUMES, memory=8192)
def audit(stages: list[str], limit: int = 0, manifest: str = "scored_manifest.jsonl", out_name: str = "audit"):
    import json, os, subprocess, time
    out = f"/root/corpus/{out_name}" + ("-smoke" if limit else "")
    os.makedirs(out, exist_ok=True)
    store.reload()
    timings = {}
    for stage in stages:
        begun = time.time()
        command = ["python", "/root/scripts/audit_corpus_v2.py", *STAGES[stage], "--out", out,
                   "--manifest", f"/root/corpus/{manifest}", "--audio-root", "/root/corpus"] + (["--limit", str(limit)] if limit else [])
        result = subprocess.run(command, env={**os.environ, "PYTHONPATH": "/root/src:/root/scripts"},
                                capture_output=True, text=True)
        timings[stage] = {"seconds": round(time.time() - begun), "returncode": result.returncode,
                          "tail": (result.stdout + result.stderr)[-1500:]}
        print(stage, timings[stage]["seconds"], "s rc", result.returncode, flush=True)
        print(timings[stage]["tail"][-600:], flush=True)
        with open(f"{out}/run.json", "w") as stream:
            json.dump({"stages": timings, "total_seconds": sum(t["seconds"] for t in timings.values())}, stream)
        store.commit()
    return {k: (v["seconds"], v["returncode"]) for k, v in timings.items()}


@app.local_entrypoint()
def main(stages: str = "phones-human,whisper-human,phones", limit: int = 0, manifest: str = "scored_manifest.jsonl",
         out_name: str = "audit"):
    names = [s for s in stages.split(",") if s]
    unknown = [s for s in names if s not in STAGES]
    if unknown:
        raise SystemExit(f"unknown stages {unknown}")
    print(audit.remote(names, limit, manifest, out_name))
