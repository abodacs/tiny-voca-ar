# E32 Phase 1 · Arabic Vocos fine-tune

Status: **not started as of 2026-12-02.** Owner: one engineer. Final judge: Abdullah's ear.
Register row: `docs/experiments.md` E32. Phase 0 numbers: `docs/vocos-phase0.md`.

## Goal

Replace `vocos.onnx` (apptor's German weights) with a Vocos fine-tuned on our two
voices, so the two voices are no longer pulled in opposite directions. The TTS
weights and `model.onnx` stay byte-identical.

## Data

Pairs, one per accepted round-3 clip (11,030 rows):

| Side | What |
|---|---|
| input | the model's teacher-forced waveform: recorded durations, recorded prosody, recorded F0, **random phase** (the same call `train.py` uses at line 85) |
| target | the real recording `wave` from the feature file |

Why teacher-forced: the objective is "make this waveform sound like that
recording", which is exactly what the recording gives us. Free-running pairs
would double the cost and add pitch errors that are not the filter's job.

No audio editing. The rules of the buzz handoff still hold: no splicing, no
added silence, no gain changes between a pair.

## Steps

| # | Step | Where | Cost |
|---|---|---|---:|
| P1.1 | Pair render: read `r3/annotations` + features, run the vocoder, write input/target pairs | Modal A10G | **0.30** |
| P1.2 | Probe: 300 steps, measure real step time and memory | Modal A10G | **0.10** |
| P1.3 | Train 30k or 60k steps (decision below) | Modal A10G | 0.6–3.0 |
| P1.4 | Export int8 ONNX with a waveform-in wrapper; PyTorch/ONNX parity | Modal, ~5 min | **0.10** |
| P1.5 | Measure: blind pack, buzz meter, UTMOS, browser RTF | local CPU | **0** |

Fixed total before training: **0.50**.

## Budget, exact form

`cost = 1.21 USD/h × hours` (A10G $1.10 × 1.10 CPU overhead).

Anchor: our 4.5M model ran 0.40 s/step (`E17-a`, `E26-A7`, `E17-c`). Vocos is
13.5M parameters but its batch is 10.9 s of audio against our 96 s, and it runs
two optimizers. Step time is unknown until P1.2.

| Step time | 30k steps | 60k steps |
|---|---:|---:|
| 60 ms | 0.61 | 1.21 |
| 100 ms | 1.01 | 2.02 |
| 150 ms | 1.52 | 3.03 |

| Scenario | Total incl. 0.50 fixed |
|---|---:|
| 30k @ 60 ms | **1.01** |
| 60k @ 100 ms | **2.42** |
| 60k @ 150 ms | **3.43** |

Earlier estimate of 4–6 was too high. It assumed our model's step time.

**Free budget on 2026-12-02: 2.22 USD** (`scripts/budget.py status`). The 60k
run fits only if step time is ≤ 110 ms.

## Gate: the run may not pass the cap

1. `python3 scripts/budget.py check E32-p1 --cap <cap>` before P1.1.
2. P1.1 and P1.2 close with `budget.py done` and the measured numbers.
3. P1.3 starts only after P1.2 reports step time. The step count is then chosen
   so that `steps × step_time × 1.21 / 3600` stays under the cap.
4. If the projected cost passes the cap mid-run, stop and report. Do not raise
   the cap.

## Gates (pre-registered)

An arm passes only if all hold:

1. **HNR** on the Phase 0 pack: ≤ Phase 0 on both voices (7001 0.90, 7003 7.25),
   compared with the same meter and the same clips.
2. **UTMOS** ≥ Phase 0 (7001 2.28, 7003 2.53).
3. **Band balance**: 7001 mid band between 3.9% and 4.6% (its own recording
   balance, no more cold); 7003 mid band ≥ 6.5% (its own warm balance).
4. **TTS untouched**: `model.onnx` SHA-256 unchanged; durations identical.
5. **Browser**: still ≥ 8× real time with the filter on.
6. **Ear**: Abdullah prefers it over Phase 0, or hears no difference and gate 1
   is strictly better.

## Rollback

`vocos.onnx` is gitignored and served as an HF release asset. Keep Phase 0's
file as `vocos-phase0.onnx` next to it; the swap is one constant in
`site/public/runtime/assets/vocos.json`.

## Open questions for Abdullah

1. Step count: 30k (fast, cheaper) or 60k (the apptor recipe used 60k)?
   Default: **60k if the probe allows, else 30k.**
2. The per-voice EQ: keep it as a safety net, or drop it once the Arabic weights
   are in? Default: **drop it**, since its purpose is to patch German weights.
3. Voice 7003: match its own buzzier teacher, or smooth it toward 7001's
   brightness? Default: **match its own teacher.**
