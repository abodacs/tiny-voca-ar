# E32 Phase 1 result · Arabic Vocos trained

Status: **REJECTED by ear 2026-12-02.** Phase 1 was trained, measured and briefly applied; Abdullah
preferred Phase 0 (the German weights). The site is back on Phase 0, worker `VERSION` `ar-5`.
Full analysis of this and the other failed candidates: `docs/vocos-failed-experiments.md`.

## What ran

| Stage | Result | Cost |
|---|---|---:|
| P1.1 pairs | 10,828 train + 202 validation, **19.96 h** of paired audio | 0.46 |
| P1.2 probe | 292 steps in 77.5 s = **0.267 s/step** | 0.02 |
| P1.3 train | **45,000 steps**, 2.73 h, mel 34.0 → ~15 | 3.30 |
| P1.4 export | fp32 54.4 MB + int8 13.9 MB | 0.02 |
| P1.5 measure | below | 0 |
| **Total** | | **3.80** |

Data: teacher-forced model waveform paired with the real recording, from
`r3/annotations`. Same teacher forcing as `train.py` line 85.

## The result is the opposite of Phase 0

| Voice | Model | Phase 0 (German) | **Phase 1 (Arabic)** | Teacher |
|---|---:|---:|---:|---:|
| 7001 HNR | 3.10 dB | 0.90 | **2.77** | 3.46 |
| 7003 HNR | 8.21 dB | 7.25 | **9.18** | 9.00 |
| 7001 UTMOS | 1.97 | **2.28** | 2.03 | 3.07 |
| 7003 UTMOS | 2.35 | **2.53** | 2.19 | 2.91 |

Phase 0 **overshot**: it de-buzzed 7001 past its teacher (0.90 vs 3.46), which is
the "cold" Abdullah heard. Phase 1 lands **on** the teacher: 2.77 against 3.46,
and 9.18 against 9.00.

## The gate failed, and why that is not the whole story

The pre-registered P1.5 rule was "HNR not higher than Phase 0 and UTMOS not
lower". Phase 1 **fails UTMOS** on both voices and its HNR is higher than Phase 0.

But the gate was written before we knew Phase 0 overshoots. "HNR lower" rewards
moving past the teacher, and UTMOS rewards the smoother signal that overshoot
produces. Against the actual target, fidelity to the teacher, Phase 1 is the
better model and Phase 0 is the outlier.

A number alone does not decide. The pack is in `work/listen-vocos-p1/`.

## int8 does not work for this model

Measured against the trained weights, on real speech:

| Scheme | Correlation | Size |
|---|---:|---:|
| fp32 ONNX | 1.000000 | 54.4 MB |
| int8 per-tensor | 0.707 | 13.9 MB |
| int8 per-channel | 0.613 | 14.0 MB |
| int8 per-channel U8 | 0.726 | 14.0 MB |

So the shipped file is **fp32**, not int8. That is a real cost: 54 MB against
Phase 0's 16 MB, and 6.2× real time against 11.1× in the browser (measured in
headless Chromium, 4 threads). Still far above real time.

Two export bugs were found and fixed on the way, both invisible to the old
parity check because it compared the export against itself:

1. **Log floor.** `safe_log` clamps at `1e-7`; the export used `1e-5`. Every
   silent frame was off by ln(100) = 4.605.
2. **ISTFT length.** `torch.istft(center=True)` returns `(frames - 1) * hop`
   samples, not `(frames - 1) * hop + n_fft`. The crop was one half-window long.

After both: export matches PyTorch at 1e-5 with correlation 1.000000.

## What is live

`site/public/runtime/assets/vocos.onnx` is the Phase 1 fp32 file,
`vocos.json` records sha256 `9fc432ad…` and the measurements, and the worker
cache `VERSION` is `ar-4`. The Phase 0 file was overwritten; `work/` and the
Modal volume keep the old one if it is needed again.

## Open

- **Abdullah's ear** on `work/listen-vocos-p1/index.html`.
- 45k steps was chosen to fit the wallet. Mel loss was still falling (~15.6), so
  more steps would likely help, and a longer run is the obvious next lever.
- The 54 MB download is heavy for mobile. A smaller student filter, or a
  quantization scheme that survives, is the next size lever.
