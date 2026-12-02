"""Corpus v2 round 1 on Modal (docs/plan-corpus-v2.md): VoxCPM2 reads every
sentence twice — once per kept narrator (design seeds 7001 and 7003) — then one
scorer hears every clip. One seed per (row, voice); a screening failure gets
one retry (build stage), never blind best-of-2.

    M=/home/abdullah/miniconda3/bin; export PATH=$M:$PATH
    python3 scripts/budget.py check E16-cal --cap 0.3
    modal run --detach scripts/modal_corpus_v2.py --stage calibrate       # A10G, 10 rows x 7003
    python3 scripts/budget.py check E16-smoke-a --cap 0.5
    modal run --detach scripts/modal_corpus_v2.py --stage smoke           # A10G, 40 rows x 2 voices
    python3 scripts/budget.py check E16-smoke-l4 --cap 0.5
    modal run --detach scripts/modal_corpus_v2.py --stage smoke-l4        # L4 probe, same 40 rows
    python3 scripts/budget.py check E16-gen --cap 5.0
    modal run --detach scripts/modal_corpus_v2.py --stage generate --shards 8
    python3 scripts/budget.py check E16-score --cap 1.5
    modal run --detach scripts/modal_corpus_v2.py --stage score
    modal volume get tiny-voca-corpus-v2 / work/corpus-v2/modal/ --force
    # adaptive best-of-N (docs/dataset.md §4 C2): failed clips only, seed + k
    modal run --detach scripts/modal_corpus_v2.py --stage regenerate --round-k 1 --shards 4
    modal run --detach scripts/modal_corpus_v2.py --stage score --manifests regen-1
    # X3 / E24 B2: the teacher reads the 43 eval cases, both voices, the round-3 engine and settings
    modal run --detach scripts/modal_corpus_v2.py --stage x3-teacher       # -> tiny-voca-corpus-v2:x3-teacher
    # Gate H2 for the round-3 teacher: the 92 harakat minimal-pair sentences, both voices
    modal run --detach scripts/modal_corpus_v2.py --stage h2-teacher       # -> tiny-voca-corpus-v2:h2-teacher

Teacher facts (read from the pilot, E18): VoxCPM2 ``openbmb/VoxCPM2``
(Apache-2.0), package from GitHub at 300e426 (PyPI lacks ``seed``). Length is
not set from text: the model generates patches until it predicts a stop, capped
at 6 per text token (+10); ``retry_badcase`` redoes a capped clip with seed + 1.
``normalize=False`` keeps our front end in charge of numbers. The narrator
references are the committed synthetic voice designs
(``data/voices/voxcpm2/narrator-seed7001.wav`` and ``-7003.wav``); no real
person's voice is used. Native rate 48 kHz bf16; clips are written 24 kHz mono
FLAC PCM_16 at -23 LUFS with edges trimmed to 0.1 s (the original edge silence
is recorded) and a 0.1 s lead pad (lesson 13).
"""

import modal

app = modal.App("tiny-voca-ar-corpus-v2")
store = modal.Volume.from_name("tiny-voca-corpus-v2", create_if_missing=True)
hf_cache = modal.Volume.from_name("tiny-voca-hf-cache", create_if_missing=True)
VOLUMES = {"/root/corpus": store, "/root/.cache/huggingface": hf_cache}
TEXT = "data/text/corpus_v2.jsonl"
RATE = 24000
LUFS = -23.0
SEED = 20261121
VOICES = {
    "designed-narrator-7001": "data/voices/voxcpm2/narrator-seed7001.wav",
    "designed-narrator-7003": "data/voices/voxcpm2/narrator-seed7003.wav",
}
CALIBRATION_ROWS = 10
SMOKE_ROWS = 40
# Generation-time sanity: no reading of any block is this slow or fast (human ClArTTS 13.5 ph/s; the
# 2026-11-21 audit found a 28.6 s babble take at 3.4 ph/s that VoxCPM2's retry_badcase let through).
PACE_SANITY = (6.0, 24.0)
# Rule (Abdullah, 2026-11-21): speech audio is never edited, spliced or padded inside - not the narrator
# samples, not corpus clips. A 7003 sample with silence spliced in at its commas sounded cut; pause and
# pace come from the voice alone. The committed samples are pinned: a changed file stops every stage.
VOICE_SHA256 = {
    "designed-narrator-7001": "7ecf4538445c4aed753ba9d2d3f765eb54758f8010c45316a8d115572c364030",
    "designed-narrator-7003": "1919833818c1d635fd96579ea0ea296324ef81a45292634fe331364025bffc68",
}


def _check_voices(paths):
    """``paths``: {voice_id: file}. Raise unless every narrator sample is the pinned original."""
    import hashlib
    for voice_id, path in paths.items():
        digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if digest != VOICE_SHA256[voice_id]:
            raise SystemExit(f"{voice_id}: {path} is not the pinned original sample (sha256 {digest[:12]}...)")


VOICES_JSON = "data/voices/voxcpm2/voices.json"   # design calibration line = both narrators' reference transcript
SCORE_SHEET = "scripts/score_sheet_v2.json"  # frozen gates + pace bands; see freeze_score_sheet_v2.py


def _with_project(image):
    return (image.add_local_dir("src", "/root/src", ignore=["__pycache__"])
            .add_local_dir("scripts", "/root/scripts", ignore=["__pycache__"])
            .add_local_file(SCORE_SHEET, "/root/" + SCORE_SHEET)
            .add_local_dir("data/text", "/root/data/text")
            .add_local_file(VOICES_JSON, "/root/" + VOICES_JSON)
            .add_local_file(VOICES["designed-narrator-7001"], "/root/voice-7001.wav")
            .add_local_file(VOICES["designed-narrator-7003"], "/root/voice-7003.wav"))


voxcpm_image = _with_project(modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg", "git").pip_install(
    "voxcpm @ git+https://github.com/OpenBMB/VoxCPM@300e4260b509066151d623dc9c0aa922cf82232b", "soundfile", "librosa",
    "pyloudnorm", "scipy", "numpy"))
score_image = _with_project(modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg", "git").pip_install(
    "torch~=2.9.0", "torchaudio~=2.9.0", "faster-whisper", "jiwer", "rapidfuzz", "transformers", "librosa", "soundfile", "scipy",
    "numpy", "pyloudnorm"))


# Batched teacher (nanovllm-voxcpm, MIT; logic in scripts/teacher_nano.py). Pinned commit; torch 2.7 +
# the matching prebuilt flash-attn wheel; the build fails on import, before any GPU second is billed.
NANO_COMMIT = "b839543"
nano_image = _with_project(modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.11")
    .apt_install("ffmpeg", "git", "libsndfile1")
    .pip_install("torch==2.7.1", "torchaudio==2.7.1", "numpy", "soundfile", "librosa", "pyloudnorm", "scipy")
    .pip_install("https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/"
                 "flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl")
    .pip_install(f"nano-vllm-voxcpm @ git+https://github.com/a710128/nanovllm-voxcpm@{NANO_COMMIT}")
    .run_commands("python -c 'import flash_attn, nanovllm_voxcpm'"))
# Abdullah, 2026-11-21: Modal runs only when the ledger has the credit. Each stage's cap is checked
# (budget.py check) before launch AND bounds its function timeout, so a runaway cannot pass the cap.
NANO_CAPS = {"nano-smoke": 0.25, "nano-smoke-r3": 0.60, "nano-bulk": 10.0, "nano-sweep": 2.0,
             "nano-scale": 2.0, "nano-full": 8.0}
# 2026-12-01: 0.9 OOMed on an A10G at concurrency 64 (prefill diffusion graph needs ~2.5 GB more
# than the engine's KV-cache budget accounts for). Upstream's own high-concurrency note uses 0.7.
NANO_GPU_MEMORY_UTILIZATION = 0.7
SCORE_CAP = 7.0         # 15,344 clips on 8 T4 shards; one T4 would need more than an hour
A10G_PER_HOUR = 1.10 * 1.10                     # budget.RATES["A10G"] * OVERHEAD


def _timeout_for(cap):
    return int(cap / A10G_PER_HOUR * 3600)


def _setup():
    import sys
    sys.path[:0] = ["/root/src", "/root/scripts"]


def _rows(text=TEXT):
    import json
    return [json.loads(line) for line in open("/root/" + text, encoding="utf-8") if line.strip()]


def _edges(wave, rate):
    """Speech bounds via the v1 trim: (start_sample, end_sample) of sound."""
    import librosa
    import numpy as np
    from tiny_voca.sound import TOP_DB
    _, (start, end) = librosa.effects.trim(np.asarray(wave, dtype=np.float32), top_db=TOP_DB)
    return int(start), int(end)


def _finish(wave, rate):
    """24 kHz mono, -23 LUFS, edges trimmed to 0.1 s, 0.1 s lead pad.

    Returns (wave, native_lufs, edges_dict). The pad guards the first phones
    (v1 lead silence was 0.00 s and clipped phones were a real risk).
    """
    import math
    import numpy as np
    import pyloudnorm
    from scipy.signal import resample_poly
    wave = np.asarray(wave, dtype=np.float64).reshape(-1)
    if rate != RATE:
        factor = math.gcd(rate, RATE)
        wave = resample_poly(wave, RATE // factor, rate // factor)
    meter = pyloudnorm.Meter(RATE)
    native = float(meter.integrated_loudness(wave)) if len(wave) > RATE * 0.4 else float("nan")
    start, end = _edges(wave, RATE)
    edges = {"lead_silence_seconds": round(start / RATE, 3), "trail_silence_seconds": round((len(wave) - end) / RATE, 3)}
    pad = np.zeros(int(RATE * 0.1), dtype=np.float64)
    wave = np.concatenate([pad, wave[start:end], pad])
    if np.isfinite(native):
        speech_meter = pyloudnorm.Meter(RATE)
        speech = float(speech_meter.integrated_loudness(wave))
        if np.isfinite(speech):
            wave = pyloudnorm.normalize.loudness(wave, speech, LUFS)
    peak = float(np.max(np.abs(wave))) if len(wave) else 0.0
    if peak > 0.99:
        wave = wave * (0.99 / peak)
    return wave.astype(np.float32), (round(native, 2) if np.isfinite(native) else None), edges


def _pace(wave, rate, text):
    import librosa
    import numpy as np
    from tiny_voca.sound import TOP_DB
    from tiny_voca.text import phonemize
    _, (start, end) = librosa.effects.trim(np.asarray(wave, dtype=np.float32), top_db=TOP_DB)
    pace = len(phonemize(text).symbols) / (max(end - start, 1) / rate)
    f0, voiced, _ = librosa.pyin(wave[start:end], fmin=60, fmax=400, sr=rate, frame_length=2048)
    f0 = f0[voiced & np.isfinite(f0)]
    return round(float(pace), 2), round(float(np.median(f0)), 1) if len(f0) else None


def _clip_record(row, voice_id, seed, wave, native, seconds, edges, extra, prefix="audio"):
    clip_id = f"{row['id']}_{voice_id}"
    return {"id": clip_id, "status": "generated", "attempt": 1, "text_id": row["id"], "voice_id": voice_id,
            "text": row["text"], "teacher_text": row["teacher_text"], "input_form": row["input_form"],
            "split": row["split"], "category": row["category"], "subject": row.get("subject", ""),
            "grade": row.get("grade", ""), "has_latin": row["has_latin"], "block": row["block"],
            "origin": row["origin"], "source_id": row["source_id"], "source_license": row["source_license"],
            "source_url": row["source_url"], "teacher": "voxcpm2", "teacher_model": "openbmb/VoxCPM2",
            "reference_audio": f"voices/{voice_id}.wav (synthetic, voice-designed)",
            "audio": f"{prefix}/{clip_id}.flac", "duration_seconds": round(len(wave) / RATE, 3),
            "generation_seed": seed, "generation_seconds": round(seconds, 2), "lufs_native": native,
            "edge_silence_s": edges, **extra}


def _container_voices():
    return {"designed-narrator-7001": "/root/voice-7001.wav", "designed-narrator-7003": "/root/voice-7003.wav"}


def _model():
    _check_voices(_container_voices())
    from voxcpm import VoxCPM
    settings = {"cfg_value": 2.0, "inference_timesteps": 10, "retry_badcase": True, "retry_badcase_max_times": 3,
                "retry_badcase_ratio_threshold": 6.0, "normalize": False, "denoise": False}
    return VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False), settings


def _speak(model, settings, text, reference, seed, condition="reference"):
    """``condition``: "reference" = clone from the clip alone (round 1); "continuation" = VoxCPM2
    ultimate cloning, the same clip as prompt with its exact transcript (A/B winner, both voices,
    Abdullah's pick 2026-11-21)."""
    import json, time
    extra = {}
    if condition == "continuation":
        extra = {"prompt_wav_path": reference,
                 "prompt_text": json.load(open("/root/" + VOICES_JSON, encoding="utf-8"))["calibration_text"]}
    start = time.time()
    wave = model.generate(text=text, reference_wav_path=reference, seed=seed, **extra, **settings)
    used = int(getattr(model.tts_model, "last_successful_seed", seed))
    return wave, used, time.time() - start


def _load_done(shard, out=""):
    import json, os
    path = f"/root/corpus/{out + '/' if out else ''}shard-{shard}.jsonl"
    if not os.path.exists(path):
        return [], set()
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    return rows, {f"{r['text_id']}|{r['voice_id']}" for r in rows}


@app.function(image=voxcpm_image, gpu="A10G", timeout=1800, volumes=VOLUMES)
def calibrate(limit: int = CALIBRATION_ROWS):
    """Pace check for the second narrator (7003, measured 17.6 ph/s at design time)."""
    import json, os, time
    import soundfile as sf
    _setup()
    begun = time.time()
    os.makedirs("/root/corpus/calibration/audio", exist_ok=True)
    model, settings = _model()
    rows = _rows()[:limit]
    records = []
    for number, row in enumerate(rows, 1):
        wave, used, seconds = _speak(model, settings, row["teacher_text"], "/root/voice-7003.wav", SEED)
        finished, native, edges = _finish(wave, model.tts_model.sample_rate)
        pace, f0 = _pace(finished, RATE, row["text"])
        record = _clip_record(row, "designed-narrator-7003", SEED, finished, native, seconds, edges, {
            "seed_used_after_retries": used, "speed": None, "phones_per_second_quick": pace, "f0_median_hz": f0,
            "stage": "calibrate"}, prefix="calibration/audio")
        sf.write(f"/root/corpus/{record['audio']}", finished, RATE, subtype="PCM_16")
        records.append(record)
        print(f"[cal] {number}/{len(rows)} pace {pace} f0 {f0} {seconds:.1f}s", flush=True)
    paces = sorted(r["phones_per_second_quick"] for r in records)
    median = paces[len(paces) // 2] if paces else None
    result = {"stage": "calibrate", "voice": "designed-narrator-7003", "rows": len(records),
              "pace_median": median, "pace_flags": {"slow": sum(p < 10 for p in paces), "fast": sum(p > 16 for p in paces)},
              "seconds": round(time.time() - begun), "records": records}
    with open("/root/corpus/calibration/run.json", "w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=1)
    store.commit()
    return result


def _smoke_body(limit: int, gpu_label: str):
    """40 riskiest rows x 2 voices through the full path; measures RTF per GPU."""
    import json, os, time
    import soundfile as sf
    _setup()
    begun = time.time()
    folder = f"/root/corpus/smoke-{gpu_label}"
    os.makedirs(f"{folder}/audio", exist_ok=True)
    model, settings = _model()
    rows = _rows()
    from build_corpus import DIGIT_KINDS
    # has_digits is False on every kept row (digit contract spells numbers out) — digit risk
    # is the DIGIT_KINDS categories, not the dead flag.
    riskiest = [r for r in rows if r["has_latin"]][:15] + [r for r in rows if r["category"] in DIGIT_KINDS][:15] \
        + [r for r in rows if r["block"] == "course" and not r["has_latin"]][:10]
    riskiest = riskiest[:limit]
    records, gen_seconds = [], 0.0
    for number, row in enumerate(riskiest, 1):
        for voice_id in VOICES:
            wave, used, seconds = _speak(model, settings, row["teacher_text"], f"/root/voice-{voice_id[-4:]}.wav", SEED)
            gen_seconds += seconds
            finished, native, edges = _finish(wave, model.tts_model.sample_rate)
            pace, f0 = _pace(finished, RATE, row["text"])
            record = _clip_record(row, voice_id, SEED, finished, native, seconds, edges, {
                "seed_used_after_retries": used, "speed": None, "phones_per_second_quick": pace, "f0_median_hz": f0,
                "stage": f"smoke-{gpu_label}"}, prefix=f"smoke-{gpu_label}/audio")
            sf.write(f"/root/corpus/{record['audio']}", finished, RATE, subtype="PCM_16")
            records.append(record)
            print(f"[smoke-{gpu_label}] {number}/{len(riskiest)} {row['id']} {voice_id} pace {pace} {seconds:.1f}s",
                  flush=True)
        if number % 10 == 0:
            with open(f"{folder}/manifest.jsonl", "w", encoding="utf-8") as stream:
                stream.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
            store.commit()
    with open(f"{folder}/manifest.jsonl", "w", encoding="utf-8") as stream:
        stream.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    store.commit()
    audio_seconds = sum(r["duration_seconds"] for r in records)
    result = {"stage": f"smoke-{gpu_label}", "clips": len(records), "gpu": gpu_label,
              "rtf": round(gen_seconds / max(audio_seconds, 1), 3),
              "pace_median_all": sorted(r["phones_per_second_quick"] for r in records)[len(records) // 2],
              "pace_by_block": {b: [r["phones_per_second_quick"] for r in records if r["block"] == b]
                                for b in {r["block"] for r in records}},
              "seconds": round(time.time() - begun)}
    with open(f"{folder}/run.json", "w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=1)
    store.commit()
    return result


@app.function(image=voxcpm_image, gpu="A10G", timeout=3600, volumes=VOLUMES)
def generate_shard(shard: int = 0, shards: int = 8, text: str = TEXT, condition: str = "reference", out: str = ""):
    """Rows dealt ``i % shards``; journal on the volume for resume. ``out`` = a sub-folder for a
    later round (its own journals + audio; round 1 owns the volume root)."""
    import json, os, time
    import soundfile as sf
    _setup()
    begun = time.time()
    base = out + "/" if out else ""
    os.makedirs(f"/root/corpus/{base}audio", exist_ok=True)
    model, settings = _model()
    rows = _rows(text)
    mine = rows[shard::shards]
    done, done_keys = _load_done(shard, out)
    journal = open(f"/root/corpus/{base}shard-{shard}.jsonl", "a", encoding="utf-8")
    for number, row in enumerate(mine, 1):
        for voice_id, reference in VOICES.items():
            key = f"{row['id']}|{voice_id}"
            if key in done_keys:
                continue
            path = "/root/" + ("voice-7001.wav" if "7001" in voice_id else "voice-7003.wav")
            wave, used, seconds = _speak(model, settings, row["teacher_text"], path, SEED, condition)
            finished, native, edges = _finish(wave, model.tts_model.sample_rate)
            pace, f0 = _pace(finished, RATE, row["text"])
            sane_pace = pace is not None and PACE_SANITY[0] <= pace <= PACE_SANITY[1]
            if not sane_pace:          # babble or a cut take: one retry on the next seed, never more
                wave, used, more = _speak(model, settings, row["teacher_text"], path, SEED + 1, condition)
                seconds += more
                finished, native, edges = _finish(wave, model.tts_model.sample_rate)
                pace, f0 = _pace(finished, RATE, row["text"])
            record = _clip_record(row, voice_id, SEED, finished, native, seconds, edges, {
                "seed_used_after_retries": used, "speed": None, "phones_per_second_quick": pace, "f0_median_hz": f0,
                "pace_sanity_retry": not sane_pace, "condition": condition}, prefix=f"{base}audio")
            sf.write(f"/root/corpus/{record['audio']}", finished, RATE, subtype="PCM_16")
            journal.write(json.dumps(record, ensure_ascii=False) + "\n")
            done_keys.add(key)
        if number % 10 == 0:
            journal.flush()
            store.commit()
            print(f"[gen {shard}] {number}/{len(mine)} clips {len(done) + 2 * number} in {time.time() - begun:.0f}s",
                  flush=True)
    journal.close()
    store.commit()
    return {"shard": shard, "rows": len(mine), "clips_before": len(done), "seconds": round(time.time() - begun)}


@app.function(image=voxcpm_image, gpu="A10G", timeout=3600, volumes=VOLUMES)
def ab_smoke(text: str = "data/text/ab_smoke_r2.jsonl"):
    """Narrator A/B (docs/dataset.md §4 B): every row x {7001, 7003} x
    {reference-only, continuation}. Continuation = VoxCPM2 "ultimate cloning": the same clip as
    reference and as prompt, with its exact transcript (the design calibration line). Score with
    ``--stage score --manifests ab --text <text> --sheet scripts/score_sheet_v3.json``."""
    import json, os, time
    import soundfile as sf
    _setup()
    begun = time.time()
    os.makedirs("/root/corpus/ab/audio", exist_ok=True)
    model, settings = _model()
    path = "/root/corpus/ab/manifest.jsonl"
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    with open(path, "a", encoding="utf-8") as journal:
        for row in _rows(text):
            for voice_id in VOICES:
                reference = "/root/" + ("voice-7001.wav" if "7001" in voice_id else "voice-7003.wav")
                for condition in ("reference", "continuation"):
                    clip_id = f"{row['id']}_{voice_id}_{condition}"
                    if clip_id in done:
                        continue
                    wave, used, seconds = _speak(model, settings, row["teacher_text"], reference, SEED, condition)
                    finished, native, edges = _finish(wave, model.tts_model.sample_rate)
                    pace, f0 = _pace(finished, RATE, row["text"])
                    record = _clip_record(row, voice_id, SEED, finished, native, seconds, edges, {
                        "seed_used_after_retries": used,
                        "speed": None, "phones_per_second_quick": pace, "f0_median_hz": f0, "condition": condition,
                        "ab_reason": row.get("ab_reason")}, prefix="ab/audio")
                    record["id"], record["audio"] = clip_id, f"ab/audio/{clip_id}.flac"
                    sf.write(f"/root/corpus/{record['audio']}", finished, RATE, subtype="PCM_16")
                    journal.write(json.dumps(record, ensure_ascii=False) + "\n")
                    journal.flush()
            store.commit()
    store.commit()
    return {"seconds": round(time.time() - begun)}


@app.function(image=voxcpm_image, gpu="A10G", timeout=3600, volumes=VOLUMES)
def regenerate_shard(round_k: int, shard: int = 0, shards: int = 4, scored: str = "scored_manifest.jsonl",
                     text: str = TEXT, condition: str = "reference", pairs_file: str = ""):
    """Adaptive best-of-N (docs/dataset.md §4 C2): re-render ONLY the clips a
    scored manifest did not accept, on seed SEED + round_k, into regen-<k>/ with its own
    journal. Score it with ``--stage score --manifests regen-<k>``; the selection keeps the
    best candidate per (row, voice) that passes the sheet. Never re-renders accepted clips."""
    import json, os, time
    import soundfile as sf
    _setup()
    begun = time.time()
    out = f"/root/corpus/regen-{round_k}"
    os.makedirs(f"{out}/audio", exist_ok=True)
    rows = {r["id"]: r for r in _rows(text)}
    if pairs_file:                  # an explicit, prioritized list chosen locally (assemble_corpus_v2_r2 --retry)
        failed = [tuple(p) for p in json.load(open("/root/" + pairs_file, encoding="utf-8"))]
    else:
        records = [json.loads(line) for line in open(f"/root/corpus/{scored}", encoding="utf-8") if line.strip()]
        failed = sorted({(r["text_id"], r["voice_id"]) for r in records if r["status"] != "accepted"})
    mine = failed[shard::shards]
    path = f"{out}/shard-{shard}.jsonl"
    done = {f"{json.loads(l)['text_id']}|{json.loads(l)['voice_id']}" for l in open(path)} if os.path.exists(path) else set()
    model, settings = _model()
    seed = SEED + round_k
    with open(path, "a", encoding="utf-8") as journal:
        for number, (text_id, voice_id) in enumerate(mine, 1):
            if f"{text_id}|{voice_id}" in done:
                continue
            row = rows[text_id]
            reference = "/root/" + ("voice-7001.wav" if "7001" in voice_id else "voice-7003.wav")
            wave, used, seconds = _speak(model, settings, row["teacher_text"], reference, seed, condition)
            finished, native, edges = _finish(wave, model.tts_model.sample_rate)
            pace, f0 = _pace(finished, RATE, row["text"])
            record = _clip_record(row, voice_id, seed, finished, native, seconds, edges, {
                "seed_used_after_retries": used, "speed": None, "phones_per_second_quick": pace, "f0_median_hz": f0,
                "regen_round": round_k, "condition": condition}, prefix=f"regen-{round_k}/audio")
            sf.write(f"/root/corpus/{record['audio']}", finished, RATE, subtype="PCM_16")
            journal.write(json.dumps(record, ensure_ascii=False) + "\n")
            if number % 10 == 0:
                journal.flush()
                store.commit()
    store.commit()
    return {"round": round_k, "shard": shard, "clips": len(mine), "seconds": round(time.time() - begun)}


def _sheet(path=SCORE_SHEET):
    import json
    return json.load(open("/root/" + path, encoding="utf-8"))


def _score_one(record, row, asr, recognizer, mos_model, sheet):
    """One clip through the frozen score sheet: ASR round-trip, digits, vowels, pace band, artifacts."""
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from build_corpus import DIGIT_KINDS
    from run_evals import digit_accuracy
    from tiny_voca.gate_decisions import review_reasons
    from tiny_voca.harakat import label_fit, vowel_margins
    from tiny_voca.sound import sound_measures
    from tiny_voca.text import scoring_text, transcript_errors
    wave, rate = sf.read(f"/root/corpus/{record['audio']}", dtype="float32")
    segments, _ = asr.transcribe(resample_poly(wave, 2, 3).astype(np.float32), language="ar", beam_size=5,
                                 condition_on_previous_text=False)
    transcript = " ".join(s.text.strip() for s in segments)
    error, chars, _ = transcript_errors(row["text"], transcript)
    log_probs = recognizer.log_probs(wave, rate)
    try:
        margins = [list(m) for m in vowel_margins(log_probs, row["text"], recognizer.vocabulary.__getitem__, recognizer.blank)]
    except ValueError as failure:
        margins = [[-1, str(failure), 0.0]]
    try:
        fit = label_fit(log_probs, row["text"], recognizer.vocabulary.__getitem__, recognizer.blank)
    except ValueError as failure:
        fit = {"gap_pf": None, "word_fails": [], "error": str(failure)}
    digits = digit_accuracy(row["text"], transcript) if row["category"] in DIGIT_KINDS else None
    heard_text = scoring_text(transcript)
    hits = []
    for item in row.get("latin_terms") or []:
        forms = [scoring_text(item["term"])] + [scoring_text(a) for a in item["aliases"]]
        heard = sum(heard_text.count(form) for form in forms if form)
        hits.append({"term": item["term"], "hit": heard > 0, "heard": heard})
    sound = sound_measures(wave, rate, row["text"])
    mid_silence = longest_mid_silence(wave, rate)
    clipped = round(float(np.mean(np.abs(wave) > 0.985)), 5)
    buzz = median_flatness(wave, rate)
    pace = sound["phones_per_second"]
    features = {
        "block": row["block"], "category": row["category"], "digit_row": row["category"] in DIGIT_KINDS,
        "has_latin": row["has_latin"], "wer": error, "cer": chars, "margins": margins,
        "digits_accuracy": digits["accuracy"] if digits else None,
        "pace": pace, "voice_id": record["voice_id"], "f0_median_hz": sound["f0_median_hz"],
        "latin_hits": [h["hit"] for h in hits], "gap_pf": fit["gap_pf"], "word_fails": fit["word_fails"],
        "mid_silence_s": mid_silence, "clipped_ratio": clipped, "flatness": buzz,
    }
    reasons, doubtful, pace_flag = review_reasons(features, sheet)
    record.update({"asr_transcript": transcript, "normalized_wer": round(error, 4), "normalized_cer": round(chars, 4),
                   "doubtful_vowels": doubtful, "vowels_checked": len(margins), "digits": digits,
                   "label_fit": {k: fit.get(k) for k in ("gap_pf", "per", "word_fails", "head_err", "tail_err",
                                                         "glottal_ins", "hyp")},
                   "digits_correct": digits["correct"] if digits else None,
                   "digits_total": digits["expected"] if digits else None, "phones_per_second": pace,
                   "pace_flag": pace_flag, "f0_spread_semitones": sound["f0_spread_semitones"],
                   "f0_median_hz": sound["f0_median_hz"], "lufs": LUFS,
                   "edge_silence_s": {"lead": sound["lead_silence_seconds"], "trail": sound["trail_silence_seconds"]},
                   "mid_silence_s": mid_silence, "clipped_ratio": clipped, "flatness": buzz,
                   "latin_terms_heard": hits, "latin_term_hits": sum(h["hit"] for h in hits) if hits else None,
                   "latin_term_total": len(hits) if hits else None,
                   "pred_mos": round(float(mos_model(torch.from_numpy(resample_poly(wave, 2, 3).astype(np.float32))[None].cuda(), 16000).item()), 3),
                   "pred_mos_model": "UTMOS22 strong (tarepan/SpeechMOS v1.0.0, MIT)",
                   "review_reasons": reasons, "status": "review" if reasons else "accepted"})
    return record


def _score_records(records, text, sheet_path, target):
    """Load the judges once, score ``records``, and write ``target`` on the volume."""
    import json
    import time
    import torch
    _setup()
    from faster_whisper import WhisperModel
    from tiny_voca.align import PhoneRecognizer
    begun = time.time()
    store.reload()
    rows = {r["id"]: r for r in _rows(text)}
    asr = WhisperModel("large-v3-turbo", device="cuda", compute_type="int8_float16")
    recognizer = PhoneRecognizer("cuda", local_files_only=False)
    mos_model = torch.hub.load("tarepan/SpeechMOS:v1.0.0", "utmos22_strong", trust_repo=True).cuda().eval()
    hf_cache.commit()
    sheet = _sheet(sheet_path)
    for number, record in enumerate(records, 1):
        record = _score_one(record, rows[record["text_id"]], asr, recognizer, mos_model, sheet)
        print(f"[score] {number}/{len(records)} {record['id']} wer {record['normalized_wer']:.3f} "
              f"cer {record['normalized_cer']:.3f} pace {record['phones_per_second']} {record['review_reasons']}",
              flush=True)
    with open(target, "w", encoding="utf-8") as stream:
        stream.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    store.commit()
    return {"scored": len(records), "accepted": sum(r["status"] == "accepted" for r in records),
            "seconds": round(time.time() - begun)}


def _manifest_records(manifests):
    """Read one manifest set. ``manifests`` is a name, a comma list of shard names, or 'shards'."""
    import json
    import os
    if manifests == "shards":
        paths = [f"/root/corpus/shard-{k}.jsonl" for k in range(8)]
    elif "," in manifests:
        paths = [f"/root/corpus/{name}/manifest.jsonl" for name in manifests.split(",") if name]
    elif os.path.exists(f"/root/corpus/{manifests}/manifest.jsonl"):
        paths = [f"/root/corpus/{manifests}/manifest.jsonl"]
    else:
        import glob
        paths = sorted(glob.glob(f"/root/corpus/{manifests}/shard-*.jsonl")) or [f"/root/corpus/{manifests}"]
    missing = [path for path in paths if not os.path.exists(path)]
    if missing:
        raise SystemExit(f"missing manifests: {missing}")
    records, seen = [], set()
    for path in paths:
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            record = json.loads(line)
            key = f"{record['text_id']}|{record['voice_id']}|{record.get('condition', '')}"
            if key in seen:
                continue
            seen.add(key)
            records.append(record)
    return records


@app.function(image=score_image, gpu="T4", timeout=3600, volumes=VOLUMES, memory=8192)
def score(manifests: str = "shards", text: str = TEXT, sheet_path: str = SCORE_SHEET):
    """Whisper round-trip, digits, vowel judge, pace, sound, MOS on every clip."""
    records = _manifest_records(manifests)
    if manifests == "shards":
        target = "/root/corpus/scored_manifest.jsonl"
    elif "," in manifests:
        target = f"/root/corpus/{manifests.split(',')[0]}/scored.jsonl"
    else:
        target = f"/root/corpus/{manifests}/scored.jsonl"
    return _score_records(records, text, sheet_path, target)


@app.function(image=score_image, gpu="T4", timeout=7200, volumes=VOLUMES, memory=8192)
def score_shard(manifests: str, text: str, sheet_path: str, shard: int, shards: int, out: str):
    """Score one slice of a large render. The local ``score-scale`` stage combines the outputs."""
    import os
    os.makedirs(f"/root/corpus/{out}", exist_ok=True)
    records = _manifest_records(manifests)[shard::shards]
    return _score_records(records, text, sheet_path, f"/root/corpus/{out}/score-shard-{shard}.jsonl")


def longest_mid_silence(wave, rate):
    import numpy as np
    frame = int(rate * 0.02)
    energy = np.abs(wave[: len(wave) // frame * frame].reshape(-1, frame)).mean(axis=1)
    quiet = energy < 0.002 * max(energy.max(), 1e-9)
    longest = run = 0
    for flag in quiet[1:-1]:
        run = run + 1 if flag else 0
        longest = max(longest, run)
    return round(longest * frame / rate, 2)


def median_flatness(wave, rate):
    import librosa
    import numpy as np
    try:
        flat = librosa.feature.spectral_flatness(y=np.asarray(wave, dtype=np.float32))
        return round(float(np.median(flat)), 3)
    except Exception:
        return None


@app.function(image=score_image, gpu="T4", timeout=1800, volumes=VOLUMES, memory=8192)
def canary(every: int = 50, batch: int = 40):
    """Rolling bulk canary: every Nth clip across the shard journals, scored on the frozen sheet.

    scripts/poll_bulk_v2.py runs this between generate passes and stops the generate app
    when it returns ``pause: true`` (pre-registered spike rule: review share or hard artifacts).
    """
    import json, os, time
    import torch
    _setup()
    from faster_whisper import WhisperModel
    from tiny_voca.align import PhoneRecognizer
    begun = time.time()
    store.reload()
    rows = {r["id"]: r for r in _rows()}
    journal = []
    for shard in range(8):
        path = f"/root/corpus/shard-{shard}.jsonl"
        if os.path.exists(path):
            journal += [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    picked = journal[::every][-batch:]
    if not picked:
        return {"stage": "canary", "journal_clips": 0, "picked": 0, "pause": False,
                "note": "no journal rows yet"}
    asr = WhisperModel("large-v3-turbo", device="cuda", compute_type="int8_float16")
    recognizer = PhoneRecognizer("cuda", local_files_only=False)
    mos_model = torch.hub.load("tarepan/SpeechMOS:v1.0.0", "utmos22_strong", trust_repo=True).cuda().eval()
    hf_cache.commit()
    sheet = _sheet()
    scored = [_score_one(record, rows[record["text_id"]], asr, recognizer, mos_model, sheet)
              for record in picked if record["text_id"] in rows]
    with open("/root/corpus/scored_canary.jsonl", "w", encoding="utf-8") as stream:
        stream.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in scored)
    store.commit()
    hard = {"mid_silence", "clipping", "buzz"}
    hard_hits = sum(any(reason in hard for reason in r["review_reasons"]) for r in scored)
    review_share = round(sum(bool(r["review_reasons"]) for r in scored) / max(len(scored), 1), 3)
    pause = (review_share > sheet["canary"]["pause_review_share"]
             or hard_hits >= sheet["canary"]["pause_hard_artifacts"])
    return {"stage": "canary", "journal_clips": len(journal), "picked": len(scored), "every": every,
            "review_share": review_share,
            "reasons": {key: sum(key in r["review_reasons"] for r in scored)
                        for key in sorted({x for r in scored for x in r["review_reasons"]})},
            "hard_artifact_clips": hard_hits, "pause": pause,
            "thresholds": sheet["canary"], "seconds": round(time.time() - begun)}


@app.function(image=voxcpm_image, gpu="A10G", timeout=3600, volumes=VOLUMES)
def smoke(limit: int = SMOKE_ROWS):
    return _smoke_body(limit, "A10G")


@app.function(image=voxcpm_image, gpu="L4", timeout=3600, volumes=VOLUMES)
def smoke_l4(limit: int = SMOKE_ROWS):
    """Same 40 rows on an L4 — the RTF probe that decides the bulk GPU."""
    return _smoke_body(limit, "L4")


def _nano_batch(text, out, concurrency):
    """One batched render with per-clip journaling (a killed container resumes from it).
    Unusable takes are dropped here, never journaled — see teacher_nano.speak."""
    import asyncio, json, os, time
    import soundfile as sf
    _setup()
    from teacher_nano import NanoTeacher
    from tiny_voca.text import phonemize
    begun = time.time()
    _check_voices({v: "/root/" + ("voice-7001.wav" if "7001" in v else "voice-7003.wav") for v in VOICES})
    os.makedirs(f"/root/corpus/{out}/audio", exist_ok=True)
    journal_path = f"/root/corpus/{out}/manifest.jsonl"
    done = {json.loads(l)["id"] for l in open(journal_path)} if os.path.exists(journal_path) else set()
    rows = {r["id"]: r for r in _rows(text)}
    prompt_text = json.load(open("/root/" + VOICES_JSON, encoding="utf-8"))["calibration_text"]
    requests = [dict(key=f"{r['id']}_{v}", row_id=r["id"], text=r["teacher_text"], voice_id=v, seed=SEED,
                     n_phones=len(phonemize(r["text"]).ids)) for r in rows.values() for v in VOICES
                if f"{r['id']}_{v}" not in done]
    journal = open(journal_path, "a", encoding="utf-8")
    rejected = []                      # capped or out-of-band takes are never journaled (teacher_nano.speak)

    def keep(result):
        if not result.get("usable", True):
            rejected.append({"key": result["key"], "reason": result["reject_reason"],
                             "attempts": result["attempts"]})
            return
        row = rows[result["row_id"]]
        finished, native, edges = _finish(result["wave"], result["sample_rate"])
        pace, f0 = _pace(finished, RATE, row["text"])
        record = _clip_record(row, result["voice_id"], SEED, finished, native, result["generation_seconds"], edges, {
            "seed_used_after_retries": result["seed_used"], "speed": None, "phones_per_second_quick": pace,
            "f0_median_hz": f0, "condition": "continuation", "attempts": result["attempts"],
            "min_pace": result["min_pace"], "max_steps": result["steps"],
            "teacher_engine": f"nanovllm-voxcpm@{NANO_COMMIT}"}, prefix=f"{out}/audio")
        sf.write(f"/root/corpus/{record['audio']}", finished, RATE, subtype="PCM_16")
        journal.write(json.dumps(record, ensure_ascii=False) + "\n")
        journal.flush()

    async def run():
        teacher = NanoTeacher(max_num_seqs=concurrency, gpu_memory_utilization=NANO_GPU_MEMORY_UTILIZATION)
        await teacher.start()
        for v in VOICES:
            await teacher.add_voice(v, "/root/" + ("voice-7001.wav" if "7001" in v else "voice-7003.wav"), prompt_text)
        loaded = time.time() - begun
        await teacher.speak_all(requests, concurrency=concurrency, on_done=keep)
        await teacher.stop()
        return loaded

    loaded = asyncio.run(run())
    journal.close()
    store.commit()
    records = [json.loads(l) for l in open(journal_path)]
    audio = sum(r["duration_seconds"] for r in records)
    wall = time.time() - begun - loaded
    return {"clips": len(records), "load_seconds": round(loaded), "generate_seconds": round(wall),
            "audio_seconds": round(audio), "throughput_rtf": round(wall / max(audio, 1), 3),
            "rejected": len(rejected), "reject_examples": rejected[:5]}


@app.function(image=nano_image, gpu="A10G", timeout=_timeout_for(NANO_CAPS["nano-smoke"]), volumes=VOLUMES)
def nano_smoke(text: str = "data/text/ab_smoke_r2.jsonl", out: str = "nano-smoke", concurrency: int = 32):
    """Round-2 A/B rows x both voices, Way 2. Score: --stage score --manifests nano-smoke."""
    return _nano_batch(text, out, concurrency)


@app.function(image=nano_image, gpu="A10G", timeout=_timeout_for(NANO_CAPS["nano-smoke-r3"]), volumes=VOLUMES)
def nano_smoke_r3(text: str = "data/text/nano_smoke_r3.jsonl", out: str = "nano-smoke-r3", concurrency: int = 64):
    """Paired smoke (E23): 40 round-2 A/B rows + 20 long passages, both voices, 64-way batching."""
    return _nano_batch(text, out, concurrency)


@app.function(image=nano_image, gpu="A10G", timeout=_timeout_for(NANO_CAPS["nano-bulk"]), volumes=VOLUMES)
def nano_bulk(text: str = TEXT, out: str = "nano-r3", concurrency: int = 64):
    """The full round-3 render in batch mode; resumes from the journal in ``out``."""
    return _nano_batch(text, out, concurrency)


@app.function(image=nano_image, gpu="A10G", timeout=_timeout_for(NANO_CAPS["nano-sweep"]), volumes=VOLUMES)
def nano_sweep(text: str = "data/text/nano_smoke_r3.jsonl", levels: str = "1,8,32,64", out: str = "nano-sweep"):
    """Same rows, several concurrency levels, one GPU. Empirical speed curve.

    ``throughput_rtf`` is wall seconds divided by audio seconds (lower is faster). The PyTorch
    Way 2 A10G baseline for this comparison is RTF 0.732 (E16 smoke). Each level gets a fresh
    journal so a resumed run cannot fake a speed number by skipping clips.
    """
    import time
    tag = f"{out}-{int(time.time())}"
    results = []
    for level in [int(x) for x in levels.split(",") if x.strip()]:
        result = _nano_batch(text, f"{tag}-{level}", level)
        result["concurrency"] = level
        result["speedup_vs_pytorch"] = round(0.732 / max(result["throughput_rtf"], 1e-6), 1)
        results.append(result)
    return {"tag": tag, "baseline_rtf_pytorch": 0.732, "levels": results}


@app.function(image=nano_image, gpu="A10G", timeout=_timeout_for(NANO_CAPS["nano-scale"]), volumes=VOLUMES)
def nano_shard(text: str, shard: int, shards: int, tag: str, concurrency: int = 64, limit: int = 0):
    """Render one disjoint slice of the text on its own GPU. ``tag`` is set once by the local stage."""
    import json
    import os
    os.makedirs(f"/root/corpus/{tag}", exist_ok=True)
    _setup()
    from tiny_voca.text import phonemize
    rows = _rows(text)
    if limit:
        rows = rows[:limit]
    rows.sort(key=lambda row: len(phonemize(row["text"]).ids), reverse=True)  # balance long passages across shards
    subset = f"corpus/{tag}/text.jsonl"
    with open("/root/" + subset, "w", encoding="utf-8") as stream:
        for row in rows[shard::shards]:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    result = _nano_batch(subset, f"{tag}-shard-{shard}", concurrency)
    result.update({"shard": shard, "shards": shards})
    return result


def _scale_run(run_id, text, shards, limit, out):
    """Spawn ``shards`` disjoint renders at once and report aggregate speed. Free on the laptop."""
    import time
    begun = time.time()
    tag = f"{out}-{int(time.time())}"
    calls = [nano_shard.spawn(text, k, shards, tag, 64, limit) for k in range(shards)]
    results = [call.get() for call in calls]
    wall = time.time() - begun
    audio = sum(r["audio_seconds"] for r in results)
    clips = sum(r["clips"] for r in results)
    generation = max(r["generate_seconds"] for r in results)
    load = max(r["load_seconds"] for r in results)
    return {"run_id": run_id, "tag": tag, "shards": shards, "limit_rows": limit, "clips": clips,
            "audio_seconds": audio, "wall_all_seconds": round(wall, 1), "max_load_seconds": load,
            "max_generate_seconds": generation, "generation_rtf": round(generation / max(audio, 1), 4),
            "generation_speedup_vs_pytorch": round(0.732 * audio / max(generation, 1e-6), 1),
            "end_to_end_rtf": round(wall / max(audio, 1), 4),
            "end_to_end_speedup_vs_pytorch": round(0.732 * audio / max(wall, 1e-6), 1),
            "manifests": ",".join(f"{tag}-shard-{k}" for k in range(shards)), "per_shard": results}


def _x3_rows():
    """The eval cases as render rows. Written to the volume, never to data/text: no eval sentence may sit
    where a training-text builder could read it (tiny_voca.evalset)."""
    import re, sys
    sys.path.insert(0, "src")
    from tiny_voca.evalset import cases
    from tiny_voca.text import normalize_text
    return [{"id": case["id"], "text": case["text"], "teacher_text": normalize_text(case["text"]),
             "input_form": "tashkeel", "split": "eval", "category": case["kind"], "subject": "", "grade": "",
             "has_latin": re.search("[A-Za-z]", case["text"]) is not None, "block": "eval",
             "origin": "tiny_voca.evalset (X3, E24 B2): eval only, never training text", "source_id": case["id"],
             "source_license": "project", "source_url": ""} for case in cases()]


def _h2_rows():
    """The harakat minimal-pair cases (gate H2 for the teacher, H3 for the student) as render rows. Eval only:
    written to the volume, never to data/text."""
    import sys
    sys.path.insert(0, "src")
    from tiny_voca.harakat import cases
    from tiny_voca.text import normalize_text
    return [{"id": case["id"], "text": case["text"], "teacher_text": normalize_text(case["text"]),
             "input_form": "tashkeel", "split": "eval", "category": "harakat", "subject": "", "grade": "",
             "has_latin": False, "block": "eval",
             "origin": "tiny_voca.harakat (gate H2): eval only, never training text", "source_id": case["id"],
             "source_license": "project", "source_url": ""} for case in cases()]


def _teacher_eval(rows, folder, run_id):
    """Render eval rows with the round-3 engine and settings, both voices, into tiny-voca-corpus-v2:<folder>."""
    import json, os, tempfile, time
    with tempfile.TemporaryDirectory() as tmp:
        local = os.path.join(tmp, "eval_rows.jsonl")
        with open(local, "w", encoding="utf-8") as stream:
            stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        with store.batch_upload(force=True) as batch:
            batch.put_file(local, f"/{folder}/eval_rows.jsonl")
    _reserve(run_id, NANO_CAPS["nano-smoke-r3"])
    begun = time.time()
    # spawn, not remote: a .remote() call dies with the laptop client (DNS drop, 2026-12-01)
    result = nano_smoke_r3.spawn(f"corpus/{folder}/eval_rows.jsonl", folder, 64).get()
    print({"rows": len(rows), "out": folder, "wall_seconds": round(time.time() - begun), **result})
    print(f"close: python3 scripts/budget.py done {run_id} --gpu A10G --seconds {round(time.time() - begun)}")


def _reserve(run_id, cap):
    """The ledger must hold ``cap`` free, or nothing is launched (exit 1 from budget.py)."""
    import subprocess, sys
    if subprocess.run([sys.executable, "scripts/budget.py", "check", run_id, "--cap", str(cap)]).returncode:
        raise SystemExit(f"{run_id}: not enough credit for its cap {cap} USD - not launched")


@app.local_entrypoint()
def main(stage: str, shard: int = 0, shards: int = 8, limit: int = 0, manifests: str = "shards", batch: int = 40,
         every: int = 50, round_k: int = 1, text: str = TEXT, sheet: str = SCORE_SHEET, condition: str = "reference",
         out: str = "", pairs: str = "", levels: str = "1,8,32,64"):
    _check_voices(VOICES)            # before any GPU second: the samples must be the pinned originals
    if stage == "calibrate":
        print(calibrate.remote())
    elif stage == "smoke":
        print(smoke.remote(limit or SMOKE_ROWS))
    elif stage == "smoke-l4":
        print(smoke_l4.remote(limit or SMOKE_ROWS))
    elif stage == "generate":
        for k in range(shards):
            generate_shard.spawn(k, shards, text, condition, out)
        print({"spawned": shards, "text": text, "condition": condition, "out": out})
    elif stage == "ab":
        print(ab_smoke.remote(text))
    elif stage == "regenerate":
        for k in range(shards):
            regenerate_shard.spawn(round_k, k, shards, "scored_manifest.jsonl", text, condition, pairs)
        print({"spawned": shards, "round": round_k})
    elif stage == "nano-smoke":
        _reserve("E20-nano-smoke", NANO_CAPS["nano-smoke"])
        print(nano_smoke.remote(text if text != TEXT else "data/text/ab_smoke_r2.jsonl", out or "nano-smoke"))
        print("close the reservation: python3 scripts/budget.py done E20-nano-smoke --gpu A10G --seconds <billed>")
    elif stage == "nano-smoke-r3":
        _reserve("E23-nano-smoke-r3", NANO_CAPS["nano-smoke-r3"])
        print(nano_smoke_r3.remote(text if text != TEXT else "data/text/nano_smoke_r3.jsonl",
                                   out or "nano-smoke-r3"))
        print("close: python3 scripts/budget.py done E23-nano-smoke-r3 --gpu A10G --seconds <billed>")
    elif stage == "x3-teacher":
        _teacher_eval(_x3_rows(), out or "x3-teacher", "E24-B2-teacher")
    elif stage == "h2-teacher":
        _teacher_eval(_h2_rows(), out or "h2-teacher", "E24-H2-teacher")
    elif stage == "nano-bulk":
        _reserve("E23-nano-bulk", NANO_CAPS["nano-bulk"])
        print(nano_bulk.remote(text, out or "nano-r3", 64))
        print("close: python3 scripts/budget.py done E23-nano-bulk --gpu A10G --seconds <billed>")
    elif stage == "nano-sweep":
        _reserve("E27-nano-sweep", NANO_CAPS["nano-sweep"])
        print(nano_sweep.remote(text if text != TEXT else "data/text/nano_smoke_r3.jsonl", levels, out or "nano-sweep"))
        print("close: python3 scripts/budget.py done E27-nano-sweep --gpu A10G --seconds <billed>")
    elif stage == "nano-scale":
        _reserve("E27-nano-scale", NANO_CAPS["nano-scale"])
        print(_scale_run("E27-nano-scale", text, shards, limit, out or "nano-scale"))
        print("close: python3 scripts/budget.py done E27-nano-scale --gpu A10G --seconds <billed>")
    elif stage == "nano-full":
        _reserve("E28-r3-bulk", NANO_CAPS["nano-full"])
        print(_scale_run("E28-r3-bulk", text, 8, 0, out or "nano-r3"))
        print("close: python3 scripts/budget.py done E28-r3-bulk --gpu A10G --seconds <billed>")
    elif stage == "score":
        print(score.remote(manifests, text, sheet))
    elif stage == "score-scale":
        _reserve("E28-r3-score", SCORE_CAP)
        import time
        begun = time.time()
        tag = f"score-{int(time.time())}"
        calls = [score_shard.spawn(manifests, text, sheet, k, 8, tag) for k in range(8)]
        results = [call.get() for call in calls]
        print({"run_id": "E28-r3-score", "tag": tag, "shards": 8,
               "scored": sum(r["scored"] for r in results),
               "accepted": sum(r["accepted"] for r in results),
               "wall_seconds": round(time.time() - begun, 1), "per_shard": results})
        print("close: python3 scripts/budget.py done E28-r3-score --gpu T4 --seconds <billed>")
    elif stage == "canary":
        print(canary.remote(every, batch))
    else:
        raise SystemExit(f"unknown stage {stage}")
