"""Train the model on a Modal GPU (E5). Training never runs on the laptop.

    PATH=/home/abdullah/miniconda3/bin:$PATH modal run --detach scripts/modal_train.py \
        --train work/pilot/annotations/train.jsonl --validation work/pilot/annotations/validation.jsonl
    PATH=/home/abdullah/miniconda3/bin:$PATH modal run --detach scripts/modal_train.py --resume   # continue

Budget first: the entrypoint reserves E5 in experiments/ledger.jsonl (default
cap 10.00 USD) and refuses to launch if the 20 USD budget would be passed.
Close the run with the real cost afterwards:

    python3 scripts/budget.py done E5 --gpu A10G --seconds <measured> --note "..."

The model trains from scratch: no pre-trained weights are loaded. The
annotations produced on the laptop (features and alignment are free there) are
passed into the function and written to disk inside the container. Checkpoints
go to Modal Volume ``tiny-voca-runs`` every 1,000 steps, so a stopped run
continues from the last checkpoint with ``--resume``. ``--max-seconds`` stops
the run cleanly at a step boundary inside the reservation.
"""

import modal

app = modal.App("tiny-voca-ar-train")

image = (modal.Image.debian_slim(python_version="3.11").run_commands(
    "pip install torch torchaudio numpy scipy soundfile trackio",
).add_local_dir("src", "/root/src").add_local_dir("scripts", "/root/scripts"))

runs = modal.Volume.from_name("tiny-voca-runs", create_if_missing=True)
RUN_ID = "pilot"


@app.function(image=image, gpu="A10G", timeout=6 * 3600, volumes={"/root/runs": runs})
def train(train_rows, validation_rows, name=RUN_ID, steps=60000, batch_frames=9000, max_seconds=20000,
          resume=False, hf_token="", trackio_space=""):
    import os
    import subprocess
    import sys
    annotations = "/root/annotations"
    for split, rows in (("train", train_rows), ("validation", validation_rows)):
        os.makedirs(annotations, exist_ok=True)
        with open(f"{annotations}/{split}.jsonl", "w", encoding="utf-8") as stream:
            stream.write("".join(row + "\n" for row in rows))
    output = f"/root/runs/{name}"
    environment = {**os.environ, "PYTHONPATH": "/root/src"}
    if hf_token:
        environment["HF_TOKEN"] = hf_token            # the trackio Space needs it
    command = [sys.executable, "-m", "tiny_voca.train", "--train", f"{annotations}/train.jsonl",
               "--validation", f"{annotations}/validation.jsonl", "--output", output,
               "--steps", str(steps), "--batch-frames", str(batch_frames), "--max-seconds", str(max_seconds)]
    if trackio_space:
        command += ["--trackio-space", trackio_space]
    if resume:
        command.append("--resume")
    completed = subprocess.run(command, env=environment)
    runs.commit()
    return completed.returncode


@app.local_entrypoint()
def main(train: str = None, validation: str = None, name: str = RUN_ID, steps: int = 60000,
         batch_frames: int = 9000, max_seconds: int = 20000, cap: float = 10.00, resume: bool = False,
         trackio_space: str = "abdullah/tiny-voca-ar-tracker"):
    import json
    import subprocess
    import sys
    from pathlib import Path
    reservation = subprocess.run([sys.executable, "scripts/budget.py", "check", "E5", "--cap", str(cap)],
                                capture_output=True, text=True)
    if reservation.returncode != 0:
        print(reservation.stderr or reservation.stdout)
        sys.exit("REFUSED: no budget for E5. Close an open run or lower the cap.")
    print(reservation.stdout.strip())
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    hf_token = token_file.read_text(encoding="utf-8").strip() if token_file.exists() else ""
    if not resume:
        train_rows = Path(train).read_text(encoding="utf-8").split("\n")
        validation_rows = Path(validation).read_text(encoding="utf-8").split("\n")
        code = train.remote([row for row in train_rows if row.strip()], [row for row in validation_rows if row.strip()],
                            name=name, steps=steps, batch_frames=batch_frames, max_seconds=max_seconds,
                            hf_token=hf_token, trackio_space=trackio_space)
    else:
        code = train.remote([], [], name=name, steps=steps, batch_frames=batch_frames, max_seconds=max_seconds,
                            resume=True, hf_token=hf_token, trackio_space=trackio_space)
    print("exit code:", code)
    print("close the ledger with: python3 scripts/budget.py done E5 --gpu A10G --seconds <measured>")


if __name__ == "__main__":
    print("run me with: modal run scripts/modal_train.py --train ... --validation ...")
