# Review: VoxCPM2 dataset-generation best practices vs our nano engine

Checked 2026-11-28 via Context7 (`/openbmb/voxcpm`) and DeepWiki (OpenBMB/VoxCPM).
Question: does our render pipeline follow the repo's own best practices for bulk corpus
generation? Verdict: aligned everywhere except one open lever (timesteps).

## Already aligned

- **Prompt + reference cloning** — the README's "ultimate cloning" recipe: the same clip as
  `prompt_wav_path` + exact transcript AND as `reference_wav_path`. `teacher_nano.py`
  registers exactly that (prompt audio + exact transcript + ref_audio_latents, same
  narrator sample).
- **Badcase retry** — the VoxCPM wrapper retries takes with absurd audio/text length ratios
  (threshold 6.0, ≤3 tries). Ours is a stricter equivalent: bounded `max_generate_length`
  from phone count + one seed+1 retry outside PACE_SANITY.
- **Text normalization** — `TextNormalizer` is optional and zh/en-centric. We bypass it
  with fully-vocalized, pre-expanded Arabic; keep `normalize=False`.
- **Chunking** — the repo gives no segment-length rule (one line → one WAV). Our
  ≤500-phone and 32 s caps are our own stricter bounds.
- **Filtering** — the repo ships no corpus filtering recipe (no SNR/clipping/human-review
  guidance). Our gates (WER median ≤0.055, harakat check, pace bands, canary every 50)
  exceed anything the repo asks.

## Open levers (engine changes — Abdullah's word)

1. **Timesteps A/B** — the server runs `inference_timesteps=10` (default); the CLI
   recommends 4–30; higher = cleaner audio, slower. Proposed: 10 vs 25 on the round-3
   smoke rows, accept rate vs ~2× GPU cost against the $0.006/accepted gate. CFG stays 2.0
   (recommended band 1.0–3.0).
2. **`trim_silence_vad`** — VoxCPM2-only option when encoding prompt/reference audio
   (trims silence >200 ms). Optional consistency gain for prompt latents; our design wavs
   are already clean.

## Not applicable

Their fine-tuning `validate_manifest` expects 16 kHz decoder audio and 0.3–30 s clips —
that validates their trainer, not our 24 kHz student corpus. Our duration caps are
stricter.

## Related

Term decode for vendor "quality recipe" phrases (fp16, CFM steps, emo_alpha, afftdn):
[docs/notes-tts-quality-recipe.md](../notes-tts-quality-recipe.md).
