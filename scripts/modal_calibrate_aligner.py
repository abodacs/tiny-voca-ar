"""Run the Arabic aligner-onset calibration on the shipped v2 corpus, on Modal CPU.

The laptop cannot do this: 4.8 GB free disk, 3.8 GB available RAM, and the aligner is a
wav2vec2 forward pass per clip. This runner fetches the published round-3 validation split,
writes the clips locally in the container, then runs the same script the plan specifies.

CPU only, so it costs cents, not GPU dollars.

    modal run scripts/modal_calibrate_aligner.py --count 200 --token "$(cat ~/.cache/huggingface/token)"
"""

import json
from pathlib import Path

import modal

app = modal.App("tiny-voca-calibrate-aligner")

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch~=2.9.0", "torchaudio~=2.9.0", "transformers>=4.40,<5", "huggingface-hub>=0.34,<2",
                      "numpy", "scipy", "soundfile", "librosa", "pyarrow",
                      # datasets < 3 decodes audio with soundfile; newer versions demand torchcodec.
                      "datasets>=2.19,<3")
         .add_local_dir("src", "/root/src")
         .add_local_file("scripts/calibrate_aligner_timing_ar.py", "/root/calibrate_aligner_timing_ar.py"))

hf_cache = modal.Volume.from_name("tiny-voca-hf-cache", create_if_missing=True)

REPO = "abdullah/tiny-voca-ar-v2-r3"
# The control: human Arabic, same probe. If the probe is sound it must return the English-era
# value (~-19 ms) here; if it returns the same sign-flipped number, the probe is measuring noise.
# ClArTTS is the human corpus this repo already audits against, and its text is diacritized
# Arabic in `text` (tunis-ai/arabic_speech_corpus was rejected: its `orthographic` is
# Buckwalter transliteration, which the front end cannot phonemize).
CONTROL_REPO = "MBZUAI/ClArTTS"
CONTROL_TEXT = "text"


@app.function(image=image, cpu=4.0, memory=8192, timeout=3600,
              volumes={"/root/.cache/huggingface": hf_cache})
def calibrate(count: int = 200, split: str = "validation", compare: bool = True, token: str = "", repo: str = REPO,
              vowel_guard: int = 0):
    import os
    import subprocess
    import sys
    os.environ["HF_TOKEN"] = token                     # a plain arg: a conditional Secret in the decorator breaks
    os.environ["PYTHONPATH"] = "/root/src"
    from datasets import load_dataset
    import soundfile as sf
    import numpy as np

    print(json.dumps({"stage": "download", "repo": repo, "split": split}), flush=True)
    dataset = load_dataset(repo, split=split)
    if count:
        dataset = dataset.select(range(min(count, len(dataset))))
    audio_dir = Path("/tmp/clips")
    audio_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, clip in enumerate(dataset):
        audio = clip["audio"]
        if isinstance(audio, dict):                     # v2 corpus: decoded Audio struct
            wave = np.asarray(audio["array"], dtype="float32")
            rate = audio["sampling_rate"]
        else:                                           # ClArTTS: a raw float list + sampling_rate
            wave = np.asarray(audio, dtype="float32")
            rate = int(clip["sampling_rate"])
        name = f"{index:05d}.flac"
        if rate != 24000:                               # ClArTTS is 40.1 kHz; the annotator's rate is 24 kHz
            from scipy.signal import resample_poly
            from math import gcd
            step = gcd(int(rate), 24000)
            wave = resample_poly(wave, 24000 // step, int(rate) // step).astype("float32")
            rate = 24000
        sf.write(audio_dir / name, wave, rate, format="FLAC", subtype="PCM_16")
        # ClArTTS stores diacritized Arabic in `text`; the v2 corpus does too.
        text = clip.get(CONTROL_TEXT) if repo == CONTROL_REPO else clip["text"]
        rows.append({"id": clip.get("id", name), "text": text, "audio": name,
                     "voice_id": clip.get("voice_id") or "human", "split": split})
    manifest = Path("/tmp/manifest.jsonl")
    manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(json.dumps({"stage": "clips", "clips": len(rows), "rate": rate}), flush=True)

    command = [sys.executable, "/root/calibrate_aligner_timing_ar.py", "--manifest", str(manifest),
               "--audio-root", str(audio_dir), "--split", split, "--count", str(len(rows)),
               "--device", "cpu", "--output", "/root/onset_ar.json", "--vowel-guard", str(vowel_guard)]
    if compare:
        command += ["--compare-offsets"]
    result = subprocess.run(command, env={**os.environ}, capture_output=True, text=True)
    print(result.stdout[-20000:], flush=True)
    if result.returncode != 0:
        print(result.stderr[-8000:], flush=True)
    report = json.loads(Path("/root/onset_ar.json").read_text())
    return {"code": result.returncode, "suggested_onset_offset_seconds": report.get("suggested_onset_offset_seconds"),
            "per_voice_onset_ms": report.get("per_voice_onset_ms"), "within_5ms_of_current": report.get("within_5ms_of_current"),
            "utterances": report.get("utterances"), "comparison": report.get("comparison"), "report": report}


@app.local_entrypoint()
def main(count: int = 200, split: str = "validation", compare: bool = True, token: str = "", out: str = "",
         human: bool = False, vowel_guard: int = 0):
    repo = CONTROL_REPO if human else REPO
    result = calibrate.remote(count=count, split=split, compare=compare, token=token, repo=repo,
                              vowel_guard=vowel_guard)
    print(json.dumps({k: v for k, v in result.items() if k != "report"}, ensure_ascii=False, indent=2), flush=True)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(result["report"], indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out}", flush=True)
