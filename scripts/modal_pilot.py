"""The corpus pilot on Modal: ~300 clips with the licence-clean teacher.

    PATH=/home/abdullah/miniconda3/bin:$PATH modal run scripts/modal_pilot.py
    PATH=/home/abdullah/miniconda3/bin:$PATH modal run scripts/modal_pilot.py --limit 4   # smoke test first

Teacher: SILMA TTS (silma-ai/silma-tts, weights Apache-2.0, no restriction on
its outputs — the only candidate that passed the licensing check). The text
is ``data/text/pilot.tsv``: 120 Arabic Speech Corpus sentences (CC BY 4.0,
Buckwalter converted) and 30 written for this project with phone numbers,
dates and order ids in the forms the front end supports. The two voices come
from ``work/voices`` (still the rehearsal placeholder for both; the pilot
measures cost and rejections, not voice quality).

Everything runs inside ``scripts/generate_audio.py`` unchanged: Whisper
screening, the harakat check with ``--min-vowel-margin`` (its first end-to-end
test), one retry per rejected clip, a resumable journal on a Modal Volume.
Budget: the reservation E7-pilot in ``experiments/ledger.jsonl`` caps this
run at 1 USD; at the L4 price (0.80 USD/h, 1.1 overhead) that is 68 minutes
of GPU, and ``--max-seconds`` stops the run inside it.
"""

import modal

app = modal.App("tiny-voca-ar-pilot")

image = (modal.Image.debian_slim(python_version="3.11").run_commands(
    "pip install --no-deps silma-tts",
    "pip install 'torch~=2.9.0' 'torchaudio~=2.9.0' vocos x_transformers torchdiffeq ema_pytorch hydra-core cached_path pydub"
    " soundfile faster-whisper jiwer scipy numpy transformers matplotlib librosa unidecode",
).add_local_dir("src", "/root/src").add_local_dir("scripts", "/root/scripts")
 .add_local_file("data/text/pilot.tsv", "/root/data/text/pilot.tsv")
 .add_local_file("work/voices/voices.json", "/root/voices/voices.json")
 .add_local_file("work/voices/rehearsal.wav", "/root/voices/rehearsal.wav"))

pilot = modal.Volume.from_name("tiny-voca-pilot", create_if_missing=True)
hf_cache = modal.Volume.from_name("tiny-voca-hf-cache", create_if_missing=True)


@app.function(image=image, gpu="T4", timeout=4000, volumes={"/root/pilot": pilot, "/root/.cache/huggingface": hf_cache})
def run(limit=None, max_seconds=3540, hf_token=""):
    import os
    import subprocess
    import sys
    command = [sys.executable, "/root/scripts/generate_audio.py", "--scripts", "/root/data/text/pilot.tsv",
               "--root", "/root/pilot", "--references", "/root/voices", "--max-seconds", str(max_seconds),
               "--seed", "20261117"]
    if limit:
        command += ["--limit", str(limit)]
    environment = {**os.environ, "PYTHONPATH": "/root/src"}
    if hf_token:
        environment["HF_TOKEN"] = hf_token            # without it the Hub rate-limits the model downloads
    completed = subprocess.run(command, env=environment)
    pilot.commit()
    return completed.returncode


@app.local_entrypoint()
def main(limit: int = None, max_seconds: int = 3540):
    import sys
    from pathlib import Path
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    hf_token = token_file.read_text(encoding="utf-8").strip() if token_file.exists() else ""
    print("HF token:", "found" if hf_token else "NOT found, downloads may be rate limited")
    print("exit code:", run.remote(limit=limit, max_seconds=max_seconds, hf_token=hf_token))


if __name__ == "__main__":
    print("run me with: modal run scripts/modal_pilot.py")
