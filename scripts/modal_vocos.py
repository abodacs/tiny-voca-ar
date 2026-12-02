"""Vocos Phase 1 on Modal: pairs, probe, train, export.

    modal run --detach scripts/modal_vocos.py --stage pairs  --cap 0.40 --budget-id E32-p1-pairs
    modal run --detach scripts/modal_vocos.py --stage probe  --cap 0.10 --budget-id E32-p1-probe
    modal run --detach scripts/modal_vocos.py --stage train  --steps 60000 --cap 1.50 --budget-id E32-p1-train
    modal run scripts/modal_vocos.py --stage export --cap 0.10 --budget-id E32-p1-export
    modal run scripts/modal_vocos.py --fetch work/vocos-phase1    # copy results down

Data lives beside the round-3 corpus on Volume ``tiny-voca-corpus``; the run
output (checkpoints, the exported ONNX) on ``tiny-voca-runs`` under ``vocos/``.
Follows ``scripts/modal_train.py``: reserve, cap the wall clock from the cap,
spawn (never remote), and close the ledger with the printed command.
"""

import json
import subprocess
import sys
import time

import modal

app = modal.App("tiny-voca-ar-vocos")

image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("libsndfile1")
         .run_commands("pip install 'torch~=2.9.0' 'torchaudio~=2.9.0' 'numpy<3' scipy soundfile onnx onnxruntime 'einops>=0.7'")
         .add_local_dir("src", "/root/src").add_local_file("scripts/_smoke_pairs.py", "/root/src/_smoke_pairs.py"))

runs = modal.Volume.from_name("tiny-voca-runs", create_if_missing=True)
corpus = modal.Volume.from_name("tiny-voca-corpus", create_if_missing=True)


def _cost_limit(cap):
    """Wall seconds that stay inside ``cap`` at the A10G price with overhead."""
    return int(cap / (1.10 * 1.30) * 3600) - 300


@app.function(image=image, gpu="A10G", cpu=2.0, memory=24576, timeout=6 * 3600,
              volumes={"/root/runs": runs, "/root/corpus": corpus})
def pairs(annotations="r3/annotations", checkpoint="v2-a/inference.pt", limit=0, max_seconds=1800):
    import os
    import subprocess
    import sys
    import time
    begun = time.time()
    output = "/root/corpus/vocos-pairs"
    for split in ("train", "validation"):
        command = [sys.executable, "-m", "tiny_voca.vocos_pairs",
                   "--annotations", f"/root/corpus/{annotations}",
                   "--checkpoint", f"/root/runs/{checkpoint}",
                   "--output", output, "--split", split,
                   "--limit", str(limit), "--device", "cuda"]
        if not os.path.exists(f"/root/corpus/{annotations}/{split}.jsonl"):
            continue
        if time.time() - begun > max_seconds:
            return {"stopped": "max-seconds", "split": split}
        print(" ".join(command), flush=True)
        code = subprocess.call(command, env={**os.environ, "PYTHONPATH": "/root/src"})
        if code:
            return {"code": code, "split": split, "seconds": round(time.time() - begun)}
    corpus.commit()
    return {"pairs": output, "seconds": round(time.time() - begun)}


@app.function(image=image, gpu="A10G", cpu=2.0, memory=24576, timeout=6 * 3600,
              volumes={"/root/runs": runs, "/root/corpus": corpus})
def train(steps=60000, max_seconds=5400, resume=False, extra=()):
    import os
    import subprocess
    import sys
    import time
    begun = time.time()
    output = "/root/runs/vocos"
    command = [sys.executable, "-m", "tiny_voca.vocos_train",
               "--pairs", "/root/corpus/vocos-pairs", "--output", output,
               "--steps", str(steps), "--max-seconds", str(max_seconds), *extra]
    print(" ".join(command), flush=True)
    code = subprocess.call(command, env={**os.environ, "PYTHONPATH": "/root/src"})
    runs.commit()
    return {"code": code, "seconds": round(time.time() - begun), "output": output}


@app.function(image=image, gpu="A10G", cpu=1.0, memory=8192, timeout=1800,
              volumes={"/root/runs": runs})
def export(int8=True):
    import os
    import subprocess
    import sys
    import time
    begun = time.time()
    command = [sys.executable, "-m", "tiny_voca.vocos_export",
               "--checkpoint", "/root/runs/vocos/last.pt",
               "--output", "/root/runs/vocos/vocos.onnx", *(["--int8"] if int8 else [])]
    print(" ".join(command), flush=True)
    code = subprocess.call(command, env={**os.environ, "PYTHONPATH": "/root/src"})
    runs.commit()
    return {"code": code, "seconds": round(time.time() - begun)}


def _reserve(budget_id, cap):
    reservation = subprocess.run([sys.executable, "scripts/budget.py", "check", budget_id, "--cap", str(cap)],
                                 capture_output=True, text=True)
    if reservation.returncode != 0:
        sys.exit(reservation.stderr or reservation.stdout)
    print(reservation.stdout.strip(), flush=True)


@app.function(image=image, gpu="A10G", cpu=2.0, memory=16384, timeout=900,
              volumes={"/root/runs": runs, "/root/corpus": corpus})
def smoke():
    import os
    import subprocess
    import sys
    code = subprocess.call([sys.executable, "/root/src/_smoke_pairs.py"],
                           env={**os.environ, "PYTHONPATH": "/root/src"})
    corpus.commit()
    return {"code": code}


@app.local_entrypoint()
def main(stage: str = "pairs", steps: int = 60000, max_seconds: int = 0, cap: float = 0.40,
         budget_id: str = "", resume: bool = False, fetch: str = "", extra: str = "",
         annotations: str = "r3/annotations", checkpoint: str = "v2-a/inference.pt"):
    if stage == "fetch" or fetch:
        target = fetch or "work/vocos-phase1"
        with runs.open("/vocos") as volume:
            volume.get("vocos.onnx", target)
            volume.get("vocos.int8.onnx", target)
            try:
                volume.get("last.pt", target)
            except Exception:   # a partial run may not have written it
                pass
        print(f"fetched into {target}")
        return
    budget_id = budget_id or f"E32-p1-{stage}"
    _reserve(budget_id, cap)
    limit = _cost_limit(cap)
    if max_seconds <= 0 or max_seconds > limit:
        print(f"max-seconds set to {limit} to stay inside the cap", flush=True)
        max_seconds = limit
    arguments = [x for x in extra.split(" ") if x]
    launched = time.time()
    if stage == "smoke":
        call = smoke.spawn()
    elif stage == "pairs":
        call = pairs.spawn(annotations=annotations, checkpoint=checkpoint, max_seconds=max_seconds)
    elif stage == "train":
        call = train.spawn(steps=steps, max_seconds=max_seconds, resume=resume, extra=tuple(arguments))
    elif stage == "export":
        call = export.spawn()
    else:
        raise SystemExit(f"unknown stage {stage!r}: pairs, train, export")
    print(f"function call {call.object_id}: the run continues if this terminal dies", flush=True)
    result = call.get()
    result["wall_seconds"] = round(time.time() - launched)
    print(json.dumps(result), flush=True)
    print(f"close the ledger with: python3 scripts/budget.py done {budget_id} --gpu A10G "
          f"--seconds {round(result['wall_seconds'] * 29 / 23)}")
