"""Batched VoxCPM2 teacher (nanovllm-voxcpm, MIT): the logic only; the Modal runner is
scripts/modal_corpus_v2.py (stage nano-*). Abdullah, 2026-11-21: "improve the dataset creation speed
(so we can have batching)".

Round 2 ran the PyTorch VoxCPM.generate() one clip at a time: RTF 0.82 on an A10G (about 4 s of GPU
per clip). nanovllm-voxcpm serves many requests at once (continuous batching), with the same
per-request inputs as Way 2:

  prompt audio + its exact transcript   (continuation cloning; latents encoded once per voice)
  reference audio                       (ref_audio_latents; the same narrator sample)
  cfg_value, seed                       (per request; inference_timesteps per server = 10)

What the PyTorch path did for us and this engine does not, done here:
  * retry_badcase: VoxCPM regenerates a take whose length is absurd for its text. Here every request
    is BOUNDED (max_generate_length from the phone count at the slowest sane pace), and a take outside
    PACE_SANITY gets one re-try at seed + 1, as in round 2.
  * determinism: seeds are per request (derive_step_seed), but the batch kernels are not the PyTorch
    ones, so a nano take is NOT the PyTorch take for the same seed. Every take is judged by the same
    gates; the engine is recorded in each record (teacher_engine).
"""

import asyncio
import io
import math
import time

from tiny_voca.config import Config

PACE_SANITY = (6.0, 24.0)       # phones per second; outside = babble or a stall (round-2 rule)
STEP_SECONDS = 0.16             # one generation step = one patch: 4 latent frames at 25 Hz
TAIL_STEPS = 6                  # ~1 s of room past the slowest sane pace (never cut a last syllable)
# The student drops a clip above Config.max_frames (prepare.py). The teacher must never
# spend GPU seconds producing a take that cannot be trained on. 3000 frames at hop 256
# and 24 kHz = 32 s = 200 generation steps.
MAX_SECONDS = Config().max_frames * Config().hop / Config().sample_rate
MAX_STEPS = int(MAX_SECONDS / STEP_SECONDS)


def max_steps(n_phones):
    """Generation bound for one request: the slowest sane pace, never past the student's frame cap."""
    return min(int(math.ceil(n_phones / PACE_SANITY[0] / STEP_SECONDS)) + TAIL_STEPS, MAX_STEPS)


def min_pace(n_phones):
    """Per-request floor. A long passage cannot take 32 s at 6 ph/s and still fit one model call."""
    return max(PACE_SANITY[0], n_phones / MAX_SECONDS)


class NanoTeacher:
    """One server pool per GPU; voices are registered once (their latents are reused per request)."""

    def __init__(self, model="openbmb/VoxCPM2", devices=(0,), max_num_seqs=32, inference_timesteps=10,
                 gpu_memory_utilization=0.9):
        self.options = dict(model=model, devices=list(devices), max_num_seqs=max_num_seqs,
                            inference_timesteps=inference_timesteps, gpu_memory_utilization=gpu_memory_utilization)
        self.server = None
        self.voices = {}
        self.sample_rate = None

    async def start(self):
        from nanovllm_voxcpm import VoxCPM
        self.server = VoxCPM.from_pretrained(**self.options)
        await self.server.wait_for_ready()
        self.sample_rate = int((await self.server.get_model_info())["sample_rate"])

    async def add_voice(self, voice_id, wav_path, prompt_text):
        data = open(wav_path, "rb").read()
        latents = await self.server.encode_latents(data, "wav")
        self.voices[voice_id] = {"latents": latents, "text": prompt_text}

    async def _take(self, text, voice_id, seed, steps, cfg_value):
        import numpy as np
        voice = self.voices[voice_id]
        chunks = [chunk async for chunk in self.server.generate(
            target_text=text, prompt_latents=voice["latents"], prompt_text=voice["text"],
            ref_audio_latents=voice["latents"], cfg_value=cfg_value, seed=seed, max_generate_length=steps)]
        return np.concatenate(chunks, axis=0) if chunks else np.zeros(0, dtype=np.float32)

    async def speak(self, request, cfg_value=2.0):
        """``request``: dict(key, text, voice_id, seed, n_phones). One re-try (seed + 1) when the
        take's pace is outside its per-request band or it hit the step bound. A take that still
        fails is marked ``usable=False``: the caller must drop it, never journal a clipped clip."""
        steps = max_steps(request["n_phones"])
        floor = min_pace(request["n_phones"])
        start = time.time()
        attempts = []
        for seed in (request["seed"], request["seed"] + 1):
            wave = await self._take(request["text"], request["voice_id"], seed, steps, cfg_value)
            seconds = len(wave) / self.sample_rate
            pace = request["n_phones"] / seconds if seconds else 0.0
            capped = seconds >= steps * STEP_SECONDS - 1e-6
            attempts.append({"seed": seed, "seconds": round(seconds, 3), "pace": round(pace, 2), "capped": capped})
            if floor <= pace <= PACE_SANITY[1] and not capped:
                break
        usable = floor <= pace <= PACE_SANITY[1] and not capped
        reason = None if usable else ("pace_cap" if capped else "pace_out_of_band")
        return {**request, "wave": wave, "seed_used": seed, "attempts": attempts,
                "steps": steps, "min_pace": round(floor, 2), "usable": usable, "reject_reason": reason,
                "generation_seconds": round(time.time() - start, 2), "sample_rate": self.sample_rate}

    async def speak_all(self, requests, concurrency=32, cfg_value=2.0, on_done=None):
        """All requests at once, at most ``concurrency`` in flight; ``on_done(result)`` per finished take
        (the runner journals there, so a killed container resumes)."""
        gate = asyncio.Semaphore(concurrency)

        async def one(request):
            async with gate:
                result = await self.speak(request, cfg_value)
            if on_done:
                on_done(result)
            return result

        return await asyncio.gather(*(one(r) for r in requests))

    async def stop(self):
        if self.server is not None:
            await self.server.stop()


def flac_bytes(wave, rate):
    import soundfile as sf
    buffer = io.BytesIO()
    sf.write(buffer, wave, rate, format="FLAC")
    return buffer.getvalue()
