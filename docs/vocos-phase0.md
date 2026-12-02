# Vocos post-filter (Phase 0)

The waveform stage after the TTS model. It does not touch the TTS weights, the
text, or the timing. The exported TTS ONNX stays byte-identical; the site loads
one more ONNX file.

## Why

The model's own source-filter head is the buzz source (`docs/training.md` §9,
E26). Part A (stronger training critics) lost its A/B: arm B was worse on
high-band HNR and UTMOS. A post-filter learns the missing high frequencies
directly from the recordings, which the training critics cannot do.

## Source

- `charactr/vocos-mel-24khz` (MIT): ConvNeXt backbone, 13.5M parameters,
  predicts STFT magnitude and phase, reconstructs by inverse STFT.
- Phase 0 weights: `apptor/apptor-tiny-tts` (`apptor-vocos-de.int8.onnx`,
  16 MB, MIT). A German fine-tune of the same architecture on one tiny-voca
  model and two voices. It is the free baseline: no Arabic training, no spend.
- The ONNX takes the waveform plus three fixed STFT/ISTFT kernels. The kernels
  stay out of the int8 weights and out of the file. Both runtimes build them:
  `stft_kernels()` in `src/tiny_voca/vocos_filter.py`, `stftKernels()` in
  `site/public/runtime/worker.js`.

## Results (2026-12-02)

Phase 0 pack, 20 pairs, both voices, `scripts/buzz_meter.py --utmos`:

| Set | High-band HNR | UTMOS |
|---|---:|---:|
| 7001 before | 2.41 dB | 1.97 |
| 7001 after | 0.90 dB | 2.28 |
| 7003 before | 8.79 dB | 2.35 |
| 7003 after | 7.25 dB | 2.53 |

Both voices move toward the teacher on HNR and gain UTMOS. The teacher measures
7001 3.8 dB and 7003 9.0 dB on the round-3 set (`docs/training.md` §9), so 7003
still sits above its own teacher. The German weights are not a final answer for
7003.

Zero-shot copy-synthesis on clean teacher audio stayed close to the input
(7001 3.07 to 3.05, 7003 2.91 to 3.02): the filter is nearly transparent on
clean Arabic. The gain on model output is the artifact it removes.

## Browser cost (2026-12-02, headless Chromium, 4 threads)

Synthesis speed only; `modelTime` includes the post-filter when it is on.

| Path | 3.1 s clause | 7.7 s clause |
|---|---:|---:|
| TTS only | 24.9× real time | 24.7× |
| TTS + Vocos | 11.1× real time | 12.5× |

The filter costs 25 to 50% of the TTS time. It is still 8 to 12× faster than
real time. **Serve with the cross-origin isolation headers** (`site/public/_headers`
sets COOP and COEP): without them the worker runs one thread and the filter is
proportionally slower.

The int8 graph on the native CPU is 0.008 RTF at 4 threads, so the browser's
share is mostly WASM overhead, not the model.

## Limits

- German weights on Arabic audio. A blind pack decides; the numbers only inform.
- 7003's buzz is largely in the target (its teacher is 9.0 dB). A filter cannot
  remove what the target has. Judge 7003 separately.
- int8 weights: measure the browser cost before shipping.

## Commands

```bash
# One file or a folder through the filter (CPU)
PYTHONPATH=src python3 scripts/filter_audio.py site/public/runtime/assets/vocos.onnx <in> <out>

# Build the blind pack, then score it by voice
PYTHONPATH=src python3 scripts/make_vocos_phase0_pack.py --out work/listen-vocos-phase0
PYTHONPATH=src python3 scripts/measure_vocos_phase0.py --pack work/listen-vocos-phase0 --utmos

# Browser cost, with and without the filter
node site/proof/rtf_vocos.mjs http://127.0.0.1:4321 work/rtf 'نص عربي'
```

The page runs the filter by default. `?novocos` turns it off for an A/B in the
same browser.

## Next, if Phase 0 passes

Fine-tune the same architecture on paired (teacher-forced model wave, real
recording) data from the round-3 annotations. That is the paid Phase 1.
