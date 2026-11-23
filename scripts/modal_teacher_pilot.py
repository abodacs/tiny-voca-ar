"""Teacher pilot (docs/plan-teacher-pilot.md): VoxCPM2 and Supertonic 3 read the same 66 rows, then one scorer
hears every clip. Generation only: nothing here trains or builds a corpus.

    M=/home/abdullah/miniconda3/bin; export PATH=$M:$PATH
    python3 scripts/budget.py check E18-voxcpm --cap 0.8
    modal run --detach scripts/modal_teacher_pilot.py --stage voxcpm        # A10G
    python3 scripts/budget.py check E18-supertonic --cap 0.1
    modal run --detach scripts/modal_teacher_pilot.py --stage supertonic    # CPU
    python3 scripts/budget.py check E18-score --cap 0.4
    modal run --detach scripts/modal_teacher_pilot.py --stage score         # T4
    modal volume get tiny-voca-teacher-pilot / work/teacher-pilot/ --force

Text: ``data/text/teacher_pilot.jsonl`` (``scripts/build_teacher_pilot.py``). The teacher reads ``teacher_text``.

VoxCPM2 (``openbmb/VoxCPM2``, Apache-2.0, ``voxcpm`` from GitHub at commit 300e426: PyPI 2.0.3 has no ``seed``). What its code does, read before this run
(``src/voxcpm/core.py``, ``model/voxcpm2.py`` at commit 300e426): the length is not set from the text; the model
generates audio patches until it predicts a stop, capped at 6 audio patches per text token (+10), and with
``retry_badcase`` a clip that hits the cap is redone with seed + 1. A voice description in parentheses at the start
of the text designs a NEW voice on every call, so the narrator is designed once: four candidates of one calibration
sentence, the one nearest a moderate male pitch and a human pace is kept, and that synthetic clip is the reference
(``reference_wav_path``) for every sentence. No real person's voice is used. Two seeds per row (best of two).

Supertonic 3 (``supertone-oss-archive/supertonic-3`` pinned revision, OpenRAIL-M weights, MIT sample code; the
``Supertone/supertonic-3`` repo moved there). What its code does (``py/helper.py``): NFKD, a few symbol rewrites, a
final full stop, ``<ar>...</ar>`` tags, then one id per Unicode code point (the tashkeel marks have their own ids).
A duration predictor sets the clip length per sentence from the text and the style; ``speed`` divides it. The noise
comes from ``np.random``, so a seed is ``np.random.seed``. One male style: of M1 to M5, the one whose pitch is nearest
the VoxCPM2 narrator's (120 Hz if that is not known). One global ``speed`` puts its median pace on 13 phones/s,
measured on eight rows first. Two seeds per row, like VoxCPM2.

Every clip is written as 24 kHz mono FLAC (the v1 rate), loudness-normalized to -23 LUFS; the teacher's own level is
kept in the manifest as ``lufs_native``. The scorer adds Whisper large-v3-turbo (WER, digits, Latin terms), the
vowel judge of v1, pace, pitch spread, edge silence and a predicted MOS (UTMOS22 strong via SpeechMOS, MIT).
"""

import modal

app = modal.App("tiny-voca-ar-teacher-pilot")
pilot = modal.Volume.from_name("tiny-voca-teacher-pilot", create_if_missing=True)
hf_cache = modal.Volume.from_name("tiny-voca-hf-cache", create_if_missing=True)
VOLUMES = {"/root/pilot": pilot, "/root/.cache/huggingface": hf_cache}
TEXT = "data/text/teacher_pilot.jsonl"
RATE = 24000
LUFS = -23.0
TARGET_PACE = 13.0
SEEDS = (20261119, 20261120)
ST3_REPO, ST3_REVISION = "supertone-oss-archive/supertonic-3", "aafc6e32416a594460b32413efc49d7fe4ce6d46"
ST3_HELPER = "github.com/supertone-inc/supertonic@1e9799e py/helper.py"   # cloned to work/teacher-src/supertonic
DESIGN = ("(An adult Arab man in his thirties, a clear and warm school teacher narrating a lesson in Modern Standard "
          "Arabic, moderate pitch, calm and steady natural pace)")
CALIBRATION = "مَرْحَبًا بِكُمْ فِي دَرْسِ الْيَوْمِ، سَنَتَعَلَّمُ مَعًا شَيْئًا جَدِيدًا وَمُفِيدًا، فَلْنَبْدَأْ بِهُدُوءٍ وَتَرْكِيزٍ."


def _with_project(image):
    return (image.add_local_dir("src", "/root/src", ignore=["__pycache__"])
            .add_local_dir("scripts", "/root/scripts", ignore=["__pycache__"])
            .add_local_file(TEXT, "/root/" + TEXT))


voxcpm_image = _with_project(modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg", "git").pip_install(
    "voxcpm @ git+https://github.com/OpenBMB/VoxCPM@300e4260b509066151d623dc9c0aa922cf82232b", "soundfile", "librosa", "pyloudnorm", "scipy", "numpy"))
supertonic_image = _with_project(modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch~=2.9.0", index_url="https://download.pytorch.org/whl/cpu").pip_install(
    "onnxruntime==1.23.1", "numpy", "soundfile", "librosa", "pyloudnorm", "scipy", "huggingface_hub")
    .add_local_file("work/teacher-src/supertonic/py/helper.py", "/root/st3/helper.py"))
score_image = _with_project(modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg", "git").pip_install(
    "torch~=2.9.0", "torchaudio~=2.9.0", "faster-whisper", "jiwer", "transformers", "librosa", "soundfile", "scipy",
    "numpy", "pyloudnorm"))


# ---------------------------------------------------------------- shared helpers (run inside containers)

def _setup():
    import sys
    sys.path[:0] = ["/root/src", "/root/scripts"]


def _rows():
    import json
    return [json.loads(line) for line in open("/root/" + TEXT, encoding="utf-8") if line.strip()]


def _finish(wave, rate):
    """24 kHz, -23 LUFS, no clipping. Returns (wave, native LUFS)."""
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
    if np.isfinite(native):
        wave = pyloudnorm.normalize.loudness(wave, native, LUFS)
    peak = float(np.max(np.abs(wave))) if len(wave) else 0.0
    if peak > 0.99:
        wave = wave * (0.99 / peak)
    return wave.astype(np.float32), round(native, 2) if np.isfinite(native) else None


def _pace(wave, rate, text):
    """Phones per second over the speech between edge silences, plus the pitch median (for picking voices)."""
    import librosa
    import numpy as np
    from tiny_voca.sound import TOP_DB
    from tiny_voca.text import phonemize
    _, (start, end) = librosa.effects.trim(wave, top_db=TOP_DB)
    pace = len(phonemize(text).symbols) / (max(end - start, 1) / rate)
    f0, voiced, _ = librosa.pyin(wave[start:end], fmin=60, fmax=400, sr=rate, frame_length=2048)
    f0 = f0[voiced & np.isfinite(f0)]
    return round(float(pace), 2), round(float(np.median(f0)), 1) if len(f0) else None


def _clip_record(row, teacher, model, seed, wave, native, seconds, extra):
    return {"id": f"{row['id']}_{teacher}_s{seed}", "status": "generated", "attempt": 1, "text_id": row["id"],
            "voice_id": extra.pop("voice_id"), "text": row["text"], "teacher_text": row["teacher_text"],
            "input_form": row["input_form"], "split": row["split"], "category": row["category"],
            "subject": row["subject"], "grade": row["grade"], "has_latin": row["has_latin"],
            "origin": row["origin"], "source_id": row["source_id"], "source_license": row["source_license"],
            "source_url": row["source_url"], "teacher": teacher, "teacher_model": model,
            "audio": f"{teacher}/audio/{row['id']}_{teacher}_s{seed}.flac",
            "duration_seconds": round(len(wave) / RATE, 3), "generation_seed": seed,
            "generation_seconds": round(seconds, 2), "lufs_native": native, **extra}


def _write(teacher, records, meta):
    import json
    folder = f"/root/pilot/{teacher}"
    with open(f"{folder}/manifest.jsonl", "w", encoding="utf-8") as stream:
        stream.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    with open(f"{folder}/run.json", "w", encoding="utf-8") as stream:
        json.dump(meta, stream, ensure_ascii=False, indent=1)
    pilot.commit()


# ---------------------------------------------------------------- VoxCPM2

@app.function(image=voxcpm_image, gpu="A10G", timeout=3600, volumes=VOLUMES)
def voxcpm_batch(limit: int = 0):
    import os
    import time
    import numpy as np
    import soundfile as sf
    _setup()
    from voxcpm import VoxCPM
    begun = time.time()
    folder = "/root/pilot/voxcpm2"
    os.makedirs(f"{folder}/audio", exist_ok=True)
    os.makedirs(f"{folder}/design", exist_ok=True)
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
    hf_cache.commit()
    native_rate = model.tts_model.sample_rate
    settings = {"cfg_value": 2.0, "inference_timesteps": 10, "retry_badcase": True, "retry_badcase_max_times": 3,
                "retry_badcase_ratio_threshold": 6.0, "normalize": False, "denoise": False}
    print(f"[voxcpm] loaded in {time.time() - begun:.0f}s, native rate {native_rate}", flush=True)

    candidates = []
    for index in range(4):
        seed = 7000 + index
        wave = model.generate(text=DESIGN + CALIBRATION, seed=seed, **{k: settings[k] for k in ("cfg_value", "inference_timesteps")})
        path = f"{folder}/design/candidate-{index}.wav"
        sf.write(path, wave, native_rate)
        finished, _ = _finish(wave, native_rate)
        pace, f0 = _pace(finished, RATE, CALIBRATION)
        candidates.append({"index": index, "seed": seed, "path": path, "phones_per_second": pace, "f0_median_hz": f0,
                           "seconds": round(len(wave) / native_rate, 2)})
        print("[voxcpm] design", candidates[-1], flush=True)

    def distance(c):
        f0 = c["f0_median_hz"] or 0
        male = 0 if 85 <= f0 <= 155 else 100
        return male + abs(f0 - 120) / 10 + abs(c["phones_per_second"] - TARGET_PACE)

    chosen = min(candidates, key=distance)
    reference = f"{folder}/design/narrator.wav"
    os.replace(chosen["path"], reference)
    chosen["path"] = reference
    print("[voxcpm] narrator", chosen, flush=True)

    records = []
    rows = _rows()[:limit] if limit else _rows()
    for number, row in enumerate(rows, 1):
        for seed in SEEDS:
            start = time.time()
            wave = model.generate(text=row["teacher_text"], reference_wav_path=reference, seed=seed, **settings)
            used_seed = int(getattr(model.tts_model, "last_successful_seed", seed))
            seconds = time.time() - start
            finished, native = _finish(wave, native_rate)
            pace, f0 = _pace(finished, RATE, row["text"])
            record = _clip_record(row, "voxcpm2", "openbmb/VoxCPM2", seed, finished, native, seconds, {
                "voice_id": "designed-narrator", "reference_audio": "voxcpm2/design/narrator.wav (synthetic, voice-designed)",
                "design_params": {"description": DESIGN, "design_seed": chosen["seed"], **settings},
                "seed_used_after_retries": used_seed, "retried": used_seed != seed, "speed": None,
                "phones_per_second_quick": pace, "f0_median_hz": f0})
            sf.write(f"/root/pilot/{record['audio']}", finished, RATE, subtype="PCM_16")
            records.append(record)
            print(f"[voxcpm] {number}/{len(rows)} {record['id']} {record['duration_seconds']}s in {seconds:.1f}s "
                  f"pace {pace} retried {record['retried']}", flush=True)
        if number % 10 == 0:
            _write("voxcpm2", records, {"partial": True})
    _write("voxcpm2", records, {"teacher": "openbmb/VoxCPM2", "package": "voxcpm @ OpenBMB/VoxCPM 300e426", "native_rate": native_rate,
                                "design": DESIGN, "calibration_text": CALIBRATION, "candidates": candidates,
                                "chosen": chosen, "settings": settings, "seeds": SEEDS,
                                "container_seconds": round(time.time() - begun)})
    return {"clips": len(records), "seconds": round(time.time() - begun), "narrator": chosen}


# ---------------------------------------------------------------- Supertonic 3

@app.function(image=supertonic_image, cpu=4, memory=8192, timeout=3600, volumes=VOLUMES)
def supertonic_batch(limit: int = 0, total_step: int = 16):
    import json
    import os
    import time
    import numpy as np
    import soundfile as sf
    from huggingface_hub import snapshot_download
    _setup()
    begun = time.time()
    assets = snapshot_download(ST3_REPO, revision=ST3_REVISION)
    hf_cache.commit()
    import sys
    sys.path.insert(0, "/root/st3")
    from helper import load_text_to_speech, load_voice_style
    tts = load_text_to_speech(f"{assets}/onnx", use_gpu=False)
    native_rate = tts.sample_rate
    folder = "/root/pilot/supertonic3"
    os.makedirs(f"{folder}/audio", exist_ok=True)
    os.makedirs(f"{folder}/styles", exist_ok=True)

    def say(text, style, seed, speed):
        np.random.seed(seed)
        wave, duration = tts(text, "ar", style, total_step, speed)
        return np.asarray(wave, dtype=np.float32).reshape(-1)[: int(float(duration[0]) * native_rate)]

    target_f0 = 120.0
    try:
        target_f0 = float(json.load(open("/root/pilot/voxcpm2/run.json"))["chosen"]["f0_median_hz"]) or 120.0
    except Exception:
        pass
    styles = []
    for name in ("M1", "M2", "M3", "M4", "M5"):
        style = load_voice_style([f"{assets}/voice_styles/{name}.json"])
        wave = say(CALIBRATION, style, 7000, 1.05)
        finished, _ = _finish(wave, native_rate)
        sf.write(f"{folder}/styles/{name}.flac", finished, RATE, subtype="PCM_16")
        pace, f0 = _pace(finished, RATE, CALIBRATION)
        styles.append({"style": name, "phones_per_second": pace, "f0_median_hz": f0})
        print("[supertonic] style", styles[-1], flush=True)
    chosen = min(styles, key=lambda s: abs((s["f0_median_hz"] or 0) - target_f0))
    style = load_voice_style([f"{assets}/voice_styles/{chosen['style']}.json"])

    rows = _rows()[:limit] if limit else _rows()
    probe = [r for r in rows if not r["has_latin"] and r["input_form"] == "tashkeel"][:8]
    paces = []
    for row in probe:
        finished, _ = _finish(say(row["teacher_text"], style, SEEDS[0], 1.05), native_rate)
        paces.append(_pace(finished, RATE, row["text"])[0])
    speed = float(np.clip(1.05 * TARGET_PACE / float(np.median(paces)), 0.9, 1.6))
    print(f"[supertonic] style {chosen['style']} (target f0 {target_f0}), probe paces {paces} -> speed {speed:.3f}", flush=True)

    records = []
    for number, row in enumerate(rows, 1):
        for seed in SEEDS:
            start = time.time()
            wave = say(row["teacher_text"], style, seed, speed)
            seconds = time.time() - start
            finished, native = _finish(wave, native_rate)
            pace, f0 = _pace(finished, RATE, row["text"])
            record = _clip_record(row, "supertonic3", f"{ST3_REPO}@{ST3_REVISION[:7]}", seed, finished, native, seconds, {
                "voice_id": chosen["style"], "reference_audio": None,
                "design_params": {"style": chosen["style"], "total_step": total_step, "lang": "ar"},
                "speed": round(speed, 3), "phones_per_second_quick": pace, "f0_median_hz": f0})
            sf.write(f"/root/pilot/{record['audio']}", finished, RATE, subtype="PCM_16")
            records.append(record)
            print(f"[supertonic] {number}/{len(rows)} {record['id']} {record['duration_seconds']}s in {seconds:.1f}s pace {pace}",
                  flush=True)
    _write("supertonic3", records, {"teacher": ST3_REPO, "revision": ST3_REVISION, "native_rate": native_rate,
                                    "helper": ST3_HELPER, "styles": styles, "chosen": chosen,
                                    "target_f0": target_f0, "probe_paces": paces, "speed": speed,
                                    "total_step": total_step, "seeds": SEEDS,
                                    "container_seconds": round(time.time() - begun)})
    return {"clips": len(records), "seconds": round(time.time() - begun), "style": chosen, "speed": speed}


# ---------------------------------------------------------------- scoring

@app.function(image=score_image, gpu="T4", timeout=3600, volumes=VOLUMES)
def score(teachers: str = "voxcpm2,supertonic3"):
    import json
    import re
    import time
    import numpy as np
    import soundfile as sf
    import torch
    _setup()
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly
    from build_corpus import DIGIT_KINDS
    from run_evals import digit_accuracy
    from tiny_voca.align import PhoneRecognizer
    from tiny_voca.harakat import DEFAULT_VOWEL_FLOOR, DIGIT_VOWEL_FLOOR, vowel_margins
    from tiny_voca.sound import sound_measures
    from tiny_voca.text import scoring_text, transcript_errors
    begun = time.time()
    pilot.reload()
    rows = {r["id"]: r for r in _rows()}
    asr = WhisperModel("large-v3-turbo", device="cuda", compute_type="int8_float16")
    recognizer = PhoneRecognizer("cuda", local_files_only=False)
    mos_model = torch.hub.load("tarepan/SpeechMOS:v1.0.0", "utmos22_strong", trust_repo=True).cuda().eval()
    hf_cache.commit()

    def latin_hits(row, transcript):
        heard_text = scoring_text(transcript)
        arabic_part = scoring_text(re.sub(r"[A-Za-z][A-Za-z0-9 ]*", " ", row["text"]))
        hits = []
        for item in row["latin_terms"]:
            term = scoring_text(item["term"])
            forms = [term] + [scoring_text(a) for a in item["aliases"]]
            expected = 1 + sum(arabic_part.count(scoring_text(a)) for a in item["aliases"])
            heard = sum(heard_text.count(form) for form in forms if form)
            hits.append({"term": item["term"], "hit": heard >= expected, "expected": expected, "heard": heard})
        return hits

    summary = {}
    for teacher in teachers.split(","):
        path = f"/root/pilot/{teacher}/manifest.jsonl"
        records = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        for number, record in enumerate(records, 1):
            row = rows[record["text_id"]]
            wave, rate = sf.read(f"/root/pilot/{record['audio']}", dtype="float32")
            segments, _ = asr.transcribe(resample_poly(wave, 2, 3).astype(np.float32), language="ar", beam_size=5,
                                         condition_on_previous_text=False)
            transcript = " ".join(s.text.strip() for s in segments)
            error = transcript_errors(row["text"], transcript)[0]
            try:
                margins = vowel_margins(recognizer.log_probs(wave, rate), row["text"], recognizer.vocabulary.__getitem__,
                                        recognizer.blank)
                floor = DIGIT_VOWEL_FLOOR if row["category"] in DIGIT_KINDS else DEFAULT_VOWEL_FLOOR
                doubtful = [list(m) for m in margins if m[2] < floor]
                vowels = len(margins)
            except ValueError as failure:
                doubtful, vowels = [[-1, str(failure), 0.0]], 0
            digits = digit_accuracy(row["text"], transcript) if row["category"] in DIGIT_KINDS else None
            hits = latin_hits(row, transcript) if row["latin_terms"] else []
            sound = sound_measures(wave, rate, row["text"])
            with torch.inference_mode():
                audio16 = torch.from_numpy(resample_poly(wave, 2, 3).astype(np.float32))[None].cuda()
                mos = round(float(mos_model(audio16, 16000).item()), 3)
            pace = sound["phones_per_second"]
            pace_flag = None if row["has_latin"] else ("slow" if pace < 10 else "fast" if pace > 16 else None)
            reasons = []
            if error > 0.15:
                reasons.append("asr_mismatch")
            if doubtful:
                reasons.append("haraka_mismatch")
            if digits and digits["accuracy"] is not None and digits["accuracy"] < 1.0:
                reasons.append("digit_mismatch")
            if pace_flag:
                reasons.append(f"pace_{pace_flag}")
            if hits and not all(h["hit"] for h in hits):
                reasons.append("latin_term_missed")
            record.update({"asr_transcript": transcript, "normalized_wer": round(error, 4), "doubtful_vowels": doubtful,
                           "vowels_checked": vowels, "digits": digits,
                           "digits_correct": digits["correct"] if digits else None,
                           "digits_total": digits["expected"] if digits else None, "latin_terms_heard": hits,
                           "latin_term_hits": sum(h["hit"] for h in hits) if hits else None,
                           "latin_term_total": len(hits) if hits else None, "phones_per_second": pace,
                           "pace_flag": pace_flag, "f0_spread_semitones": sound["f0_spread_semitones"],
                           "f0_median_hz": sound["f0_median_hz"], "lufs": LUFS,
                           "edge_silence_s": {"lead": sound["lead_silence_seconds"], "trail": sound["trail_silence_seconds"]},
                           "pred_mos": mos, "pred_mos_model": "UTMOS22 strong (tarepan/SpeechMOS v1.0.0, MIT)",
                           "review_reasons": reasons, "status": "review" if reasons else "accepted"})
            print(f"[score] {teacher} {number}/{len(records)} {record['id']} wer {error:.3f} pace {pace} mos {mos} {reasons}",
                  flush=True)
        by_text = {}
        for record in records:
            by_text.setdefault(record["text_id"], []).append(record)
        for group in by_text.values():
            best = min(group, key=lambda r: (len(r["review_reasons"]), r["normalized_wer"], -r["pred_mos"]))
            for record in group:
                record["best_of_2"] = record is best
        with open(f"/root/pilot/{teacher}/manifest.jsonl", "w", encoding="utf-8") as stream:
            stream.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        summary[teacher] = len(records)
        pilot.commit()
    return {"scored": summary, "seconds": round(time.time() - begun)}


@app.local_entrypoint()
def main(stage: str, limit: int = 0):
    if stage == "voxcpm":
        print(voxcpm_batch.remote(limit))
    elif stage == "supertonic":
        print(supertonic_batch.remote(limit))
    elif stage == "score":
        print(score.remote())
    else:
        raise SystemExit(f"unknown stage {stage}")
