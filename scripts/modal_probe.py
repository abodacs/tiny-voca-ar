"""A one-minute probe of the pilot image: does the container start, does the
GPU appear, do the volumes mount, how fast is a model download to local disk?

    PATH=/home/abdullah/miniconda3/bin:$PATH modal run scripts/modal_probe.py
"""

import modal

app = modal.App("tiny-voca-ar-probe")

image = (modal.Image.debian_slim(python_version="3.11").run_commands(
    "pip install --no-deps silma-tts",
    "pip install torch torchaudio vocos x_transformers torchdiffeq ema_pytorch hydra-core cached_path pydub"
    " soundfile faster-whisper jiwer scipy numpy transformers matplotlib",
).add_local_dir("src", "/root/src").add_local_dir("scripts", "/root/scripts")
 .add_local_file("data/text/pilot.tsv", "/root/data/text/pilot.tsv"))

pilot = modal.Volume.from_name("tiny-voca-pilot", create_if_missing=True)
hf_cache = modal.Volume.from_name("tiny-voca-hf-cache", create_if_missing=True)


@app.function(image=image, gpu="T4", timeout=900, volumes={"/root/pilot": pilot, "/root/.cache/huggingface": hf_cache})
def probe():
    import subprocess
    import sys
    import time
    marks = []

    def mark(name):
        marks.append((name, round(time.time() - started, 1)))
        print(f"[probe] {name} at {marks[-1][1]}s", flush=True)

    started = time.time()
    mark("container up")
    import os
    mark(f"secret present: {'HF_TOKEN' in os.environ}")
    import torch
    mark(f"torch {torch.__version__}, cuda {torch.cuda.is_available()}, {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no gpu'}")
    result = subprocess.run([sys.executable, "-c", "import huggingface_hub, os; print('hub cache dir:', os.environ.get('HF_HOME', 'default'))"],
                            capture_output=True, text=True)
    mark(f"hub check: {result.stdout.strip()}")
    # A real download, small: the vocos config only.
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("charactr/vocos-mel-24khz", "config.yaml")
    mark(f"downloaded vocos config to {path}")
    result = subprocess.run(["ls", "-la", "/root/pilot"], capture_output=True, text=True)
    mark(f"pilot volume: {result.stdout.strip()[:200]}")
    hf_cache.commit()
    pilot.commit()
    return marks


@app.local_entrypoint()
def main():
    for name, at in probe.remote():
        print(f"{at:7.1f}s  {name}")
