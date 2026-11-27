# Notes: the "quality recipe" phrase (IndexTTS-2-style)

Vendors publish quality presets like: "full-precision fp16 + 40-step CFM diffusion + dual
long-segment micro-emotion (emo_alpha 0.25–0.30) + afftdn noise reduction". Decoded
2026-11-28; sources: IndexTTS GitHub, zread voice-cloning docs, LocalAIMaster, RunComfy.

- **Full-precision fp16** — plain half-precision weights, no int8/4-bit quantization, so
  fine mel detail survives; quantized variants sound muffled.
- **40-step CFM diffusion** — the acoustic model generates the mel spectrogram by
  Conditional Flow Matching: an ODE from noise to mel, integrated in 40 sampling passes.
  More steps = smoother, less artifact-y audio; roughly 2–3× the cost of the ~16–20-step
  defaults.
- **Dual long-segment micro-emotion** — emotion copied from two long reference segments
  (not short clips), so subtle mood dynamics transfer across the sentence instead of one
  flattened emotion. "Micro" = a faint tint, not acted speech.
- **`emo_alpha` 0.25–0.30** — IndexTTS-2's emotion blend weight (0–1, default 1.0; works
  with an emotion reference clip or text). Full strength bleeds pitch from the emotion
  reference and sounds theatrical; the README suggests ≤0.6. 0.25–0.30 is deliberately
  faint.
- **afftdn** — FFmpeg's FFT-based adaptive denoiser, run on the prompt/reference audio (or
  the output). Hiss and room tone confuse voice cloning; denoise first.

Net effect: a quality-max preset. The cost is dominated by the 40-step setting — the same
tradeoff as our timesteps A/B in
[docs/reviews/voxcpm2-dataset-gen-best-practices-2026-11-28.md](reviews/voxcpm2-dataset-gen-best-practices-2026-11-28.md).
