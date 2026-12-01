"""Train the model on a Modal GPU (E5), from scratch, on the release corpus.

    M=/home/abdullah/miniconda3/bin; export PATH=$M:$PATH
    modal run --detach scripts/modal_train.py --name speedtest --max-seconds 300 --cap 0.3 --budget-id E5-speed
    modal run --detach scripts/modal_train.py --name v1 --steps 60000 --max-seconds 26000 --cap 9.5
    modal run --detach scripts/modal_train.py --name v1 --resume --max-seconds 7200 --cap 2.5 --budget-id E5b
    modal run scripts/modal_train.py --name v1 --fetch work/release/runs/v1        # copy the results down
    # fine-tune (E17): a NEW name, the corpus-v2 annotations, the v1 checkpoint on the runs volume
    modal run --detach scripts/modal_train.py --name v2 --annotations annotations-v2 \
        --init-from v1/last.pt --new-data --steps 100000 --cap 3 --budget-id E17

Data: the features and alignments that ``scripts/modal_corpus.py`` wrote to
Volume ``tiny-voca-corpus`` (``/corpus/annotations/{train,validation}.jsonl``,
whose acoustic root is ``/corpus``); nothing is uploaded from the laptop.
Checkpoints go to Volume ``tiny-voca-runs`` under ``<name>/``: ``last.pt``
every 1,000 steps, ``inference.pt`` beside it, a numbered copy every 10,000.
``--resume`` continues from ``<name>/last.pt``; without it the launcher refuses a name whose
``last.pt`` already exists (lesson 11, G2), so a new run never continues an old one by accident.
Inside the container a ``last.pt`` still means resume: that is a preemption restart of this launch.
``--annotations`` picks the folder on the corpus volume (default ``annotations``, the v1 corpus;
G3). ``--init-from`` is a path on the runs volume, relative to it (``v1/last.pt``; G4), and
branches a new run from it; ``--new-data`` with it allows other annotations and renamed voice
slots. ``--learning-rate``, ``--weights`` (JSON), ``--gan-start`` and ``--validation-size`` are
passed to the trainer when given (G1). ``--max-seconds`` stops
cleanly at a step boundary inside the reservation. Always ``--detach``: without
it, a network drop on the laptop stops the remote app (it did on 2026-11-18).

Budget first: the entrypoint reserves ``--budget-id`` (default E5) with
``--cap`` in experiments/ledger.jsonl and refuses to launch past 25 USD.
Close it afterwards with the measured time:

    python3 scripts/budget.py done E5 --gpu A10G --seconds <measured> --note "..."

Tracking: the free Hugging Face plan cannot host a live trackio Space (402),
so the run writes ``metrics.jsonl``; ``--fetch`` copies it down and
``scripts/trackio_feed.py`` replays it into the static Space
abdullah/tiny-voca-ar-tracker.
"""

import modal

app = modal.App("tiny-voca-ar-train")

image = (modal.Image.debian_slim(python_version="3.11").run_commands(
    "pip install 'torch~=2.9.0' 'torchaudio~=2.9.0' numpy scipy soundfile",
).add_local_dir("src", "/root/src"))

runs = modal.Volume.from_name("tiny-voca-runs", create_if_missing=True)
corpus = modal.Volume.from_name("tiny-voca-corpus", create_if_missing=True)


@app.function(image=image, gpu="A10G", cpu=2.0, memory=24576, timeout=12 * 3600,   # feature cache: v1 ~6 GB, round 3 ~10 GB (8.4 GiB of tensors)
              volumes={"/root/runs": runs, "/root/corpus": corpus})
def train(name, steps=60000, batch_frames=9000, max_seconds=20000, resume=False, deadline=None,
          annotations="annotations", init_from="", new_data=False, extra=()):
    import json
    import os
    import subprocess
    import sys
    import time
    begun = time.time()
    output = f"/root/runs/{name}"
    command = [sys.executable, "-m", "tiny_voca.train", "--train", f"/root/corpus/{annotations}/train.jsonl",
               "--validation", f"/root/corpus/{annotations}/validation.jsonl", "--output", output,
               "--steps", str(steps), "--batch-frames", str(batch_frames), "--max-seconds", str(max_seconds), *extra]
    if resume or os.path.exists(f"{output}/last.pt"):    # also after a preemption restart, which reruns this input
        command += ["--resume", f"{output}/last.pt"]     # a branch that already saved continues itself, not v1
    elif init_from:
        source = f"/root/runs/{init_from}"
        if not os.path.exists(source):
            raise FileNotFoundError(f"--init-from {init_from}: not on the runs volume ({source})")
        command += ["--init-from", source] + (["--new-data"] if new_data else [])
    if deadline:                                         # absolute: a restarted container keeps the same end time
        with open(f"{output}.deadline.json", "w") as stream:     # beside the run: the trainer wants an empty output
            json.dump({"deadline": deadline}, stream)
        command += ["--deadline-file", f"{output}.deadline.json"]
    code = subprocess.run(command, env={**os.environ, "PYTHONPATH": "/root/src"}).returncode
    runs.commit()
    return {"code": code, "seconds": round(time.time() - begun)}


@app.function(image=image, timeout=300, volumes={"/root/runs": runs})
def started(name):
    """True when the run ``name`` already saved a checkpoint."""
    import os
    return os.path.exists(f"/root/runs/{name}/last.pt")


@app.function(image=image, timeout=900, volumes={"/root/runs": runs})
def files(name):
    """The small files of a run: metrics, configuration, the inference checkpoint."""
    from pathlib import Path
    folder = Path(f"/root/runs/{name}")
    keep = ("metrics.jsonl", "config.json", "recipe.json", "inference.pt")
    return {path.name: path.read_bytes() for path in folder.iterdir() if path.name in keep}


@app.local_entrypoint()
def main(name: str = "v1", steps: int = 60000, batch_frames: int = 9000, max_seconds: int = 20000, cap: float = 10.00,
         resume: bool = False, budget_id: str = "E5", fetch: str = "", annotations: str = "annotations",
         init_from: str = "", new_data: bool = False, learning_rate: float = 0.0, weights: str = "",
         gan_start: int = -1, validation_size: int = 0, critics: str = ""):
    import json
    import subprocess
    import sys
    from pathlib import Path
    if fetch:
        target = Path(fetch)
        target.mkdir(parents=True, exist_ok=True)
        for file_name, content in files.remote(name).items():
            (target / file_name).write_bytes(content)
            print("fetched", target / file_name, len(content), "bytes")
        return
    if resume and init_from:
        sys.exit("--init-from starts a new run; --resume continues one")
    if new_data and not init_from:
        sys.exit("--new-data only applies with --init-from")
    if not resume and started.remote(name):
        sys.exit(f"run '{name}' already has last.pt on the runs volume: pass --resume to continue it, "
                 f"or pick a new --name (lesson 11, G2)")
    extra = []
    if learning_rate:
        extra += ["--learning-rate", str(learning_rate)]
    if weights:
        json.loads(weights)                                # fail here, not after the GPU starts
        extra += ["--weights", weights]
    if gan_start >= 0:
        extra += ["--gan-start", str(gan_start)]
    if validation_size:
        extra += ["--validation-size", str(validation_size)]
    if critics:                                            # E26 buzz A/B: e.g. mpd,mrd,mrd-complex,msd
        extra += ["--critics", critics]
    reservation = subprocess.run([sys.executable, "scripts/budget.py", "check", budget_id, "--cap", str(cap)],
                                 capture_output=True, text=True)
    if reservation.returncode != 0:
        sys.exit(reservation.stderr or reservation.stdout)
    print(reservation.stdout.strip(), flush=True)
    limit = int(cap / (1.10 * 1.30) * 3600) - 600           # A10G price; 1.3 covers 2 CPUs + 24 GiB (1.26); minus start-up
    if max_seconds > limit:
        print(f"max-seconds {max_seconds} lowered to {limit} to stay inside the cap", flush=True)
        max_seconds = limit
    import time
    deadline = time.time() + max_seconds + 300            # the trainer stops deadline-margin (300 s) before this
    launched = time.time()
    # spawn, not remote: a .remote() call is cancelled when the laptop's client dies, even with --detach
    # (a DNS drop cancelled an E30 smoke on 2026-12-01). A spawned call in a detached app runs on.
    call = train.spawn(name, steps=steps, batch_frames=batch_frames, max_seconds=max_seconds, resume=resume,
                       deadline=deadline, annotations=annotations, init_from=init_from, new_data=new_data,
                       extra=extra)
    print(f"function call {call.object_id}: if this terminal dies, the run continues; billed time is on the "
          f"Modal dashboard", flush=True)
    result = call.get()
    result["wall_seconds"] = round(time.time() - launched)   # covers every container; "seconds" is only the last one
    print(json.dumps(result), flush=True)
    print(f"close the ledger with: python3 scripts/budget.py done {budget_id} --gpu A10G "
          f"--seconds {round(result['wall_seconds'] * 29 / 23)}   # wall time, scaled 29/23 for 2 CPUs + 24 GiB")
