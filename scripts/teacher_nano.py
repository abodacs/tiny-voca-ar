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

PACE_SANITY = (6.0, 24.0)       # phones per second; outside = babble or a stall (round-2 rule)
STEP_SECONDS = 0.16             # one generation step = one patch: 4 latent frames at 25 Hz
TAIL_STEPS = 6                  # ~1 s of room past the slowest sane pace (never cut a last syllable)


def max_steps(n_phones):
    """Upper bound on generation steps for a text: slower than PACE_SANITY[0] is a failure anyway."""
    return int(math.ceil(n_phones / PACE_SANITY[0] / STEP_SECONDS)) + TAIL_STEPS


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
        """``request``: dict(key, text, voice_id, seed, n_phones). One re-try (seed + 1) when the take's
        pace is outside PACE_SANITY or it hit its step bound (a stall that ran to the cap)."""
        steps = max_steps(request["n_phones"])
        start = time.time()
        attempts = []
        for seed in (request["seed"], request["seed"] + 1):
            wave = await self._take(request["text"], request["voice_id"], seed, steps, cfg_value)
            seconds = len(wave) / self.sample_rate
            pace = request["n_phones"] / seconds if seconds else 0.0
            capped = seconds >= steps * STEP_SECONDS - 1e-6
            attempts.append({"seed": seed, "seconds": round(seconds, 3), "pace": round(pace, 2), "capped": capped})
            if PACE_SANITY[0] <= pace <= PACE_SANITY[1] and not capped:
                break
        return {**request, "wave": wave, "seed_used": seed, "attempts": attempts,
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
