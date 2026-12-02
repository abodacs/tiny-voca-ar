# E32 · Vocos post-filter

Register row: `docs/experiments.md` E32. Source of truth for the numbers:
`site/public/runtime/assets/vocos.onnx` + `work/listen-vocos-phase0/measure.json`.

The waveform stage after the TTS model. **The TTS weights and `model.onnx` never
change.** The site loads one more ONNX file and runs it per clause.

## The problem it solves

The model's own source-filter head is the buzz source (`training.md` §9). Part A
of E26 (stronger training critics) lost its A/B: arm B was worse on high-band HNR
and UTMOS. A critic cannot teach what the recording has and the head cannot make.
Inventing high frequencies is one thing; getting a small model to predict a
realistic phase is another. A post-filter learns it directly from the target.

## Phase 0 · done, free

apptor's German MIT fine-tune of `charactr/vocos-mel-24khz`, plugged in as-is.
No Arabic training, no Modal run, no spend.

### What ships

| Path | What |
|---|---|
| `src/tiny_voca/vocos_filter.py` | the chain on CPU: `stft_kernels`, `filter_wave`, `filter_file` |
| `scripts/filter_audio.py` | one file or a folder through the filter |
| `site/public/runtime/worker.js` | `loadVocos` / `filterAudio`, per clause, `?novocos` turns it off |
| `site/public/runtime/assets/vocos.onnx` | 16 MB int8, gitignored, ships as an HF release asset |
| `scripts/make_vocos_phase0_pack.py` | the 40-clip blind pack |
| `scripts/measure_vocos_phase0.py` | buzz meter + UTMOS by voice |
| `site/proof/rtf_vocos.mjs` | browser cost, real worker, plain vs `?novocos` |

The ONNX takes the waveform plus three fixed STFT/ISTFT kernels. They stay out
of the int8 weights and out of the file; both runtimes build them.

### Examples

```bash
# 1. One clip through the filter (CPU, no GPU)
PYTHONPATH=src python3 scripts/filter_audio.py \
  site/public/runtime/assets/vocos.onnx work/evals/student-v2a-final-7001 work/out-vocos

# 2. The blind pack, then score it
PYTHONPATH=src python3 scripts/make_vocos_phase0_pack.py --out work/listen-vocos-phase0
PYTHONPATH=src python3 scripts/measure_vocos_phase0.py --pack work/listen-vocos-phase0 --utmos

# 3. Browser cost, with and without the filter
node site/proof/rtf_vocos.mjs http://127.0.0.1:4321 work/rtf 'مَرْحَبًا، أَنَا جَاهِزٌ مَتَى شِئْتَ.'

# 4. Live A/B in the same browser
#    http://127.0.0.1:4321        filter on
#    http://127.0.0.1:4321?novocos  filter off
```

### Example output

20 pairs, both voices, `buzz_meter.py --utmos`:

| Set | High-band HNR | UTMOS |
|---|---:|---:|
| 7001 before → after | 2.41 → **0.90 dB** | 1.97 → **2.28** |
| 7003 before → after | 8.79 → **7.25 dB** | 2.35 → **2.53** |

Browser, headless Chromium, 4 threads, real worker:

| Path | 3.1 s clause | 7.7 s clause |
|---|---:|---:|
| TTS only | 24.9× real time | 24.7× |
| TTS + Vocos | 11.1× real time | 12.5× |

The filter costs 25 to 50%, still 8 to 12× faster than real time. Native CPU
int8 is 0.008 RTF, so the browser's share is WASM overhead, not the model.

### The one thing Phase 0 cannot fix

The German filter moves **the two voices in opposite directions**.

| Voice | Low band | Mid band |
|---|---:|---:|
| 7001 | 95.2% → 94.0% | 3.9% → **5.3%** |
| 7003 | 90.4% → 93.4% | 8.0% → **5.1%** |

### Verdict: B, the filter as it is (Abdullah, 2026-12-02) — final

**This is the deployed filter.** Phase 1, the Arabic fine-tune, was rejected by
ear on the same day. The failure analysis is `docs/vocos-failed-experiments.md`.

Abdullah listened to the four-way pack (`work/listen-vocos-ab/final`: teacher,
dry, Vocos, Vocos mixed 40%) and picked **B, Vocos unmodified**. Earlier the
same day: 7003 **much better**, 7001 **better but cold**.

The meter disagrees with the ear on 7001, and the ear wins (buzz handoff rule 7,
"A number alone does not decide"). What the meter says:

| Band, 7001 | Model | + Vocos | Teacher |
|---|---:|---:|---:|
| Buzz (3.5-8 kHz) HNR | 3.10 dB | **1.30 dB** | **3.46 dB** |
| Body (0.5-2 kHz) HNR | 7.99 dB | 7.37 dB | 6.84 dB |

So the filter **overshoots** what 7001's own teacher has in the buzz band.

Two corrections were tried and both failed:

1. An EQ fitted to the model's own dry balance. Wrong reference: it pulls the
   output *away* from the teacher (mid distance to teacher 2.45 → 2.87).
2. An EQ fitted to the teacher's band profile. Also overshoots (2.87 with the
   first EQ, and the mid band lands at 8.31% against the teacher's 11.09).

Mixing the dry signal back (0 to 50%) lowers buzz HNR further, 1.30 → 0.65 dB:
the lost high-band harmonic structure cannot be restored by blending.

Conclusion: the overshoot is in the weights. Only the Phase 1 Arabic fine-tune
moves it, so no EQ is shipped.

Not int8: the float32 version differs from the int8 by 0.02% in band balance.

## Limits

- German weights on Arabic audio. The ear decides; the numbers only inform.
- 7003's buzz is largely in its own teacher (9.0 dB). No filter can remove what
  the target has. Judge 7003 against its own teacher, not against 7001.
- The filter is a voice-quality stage only. It does not change the text, the
  timing, or the phones.

## Phase 1 · the Arabic fine-tune

Plan and budget: `docs/vocos-phase1.md`.
