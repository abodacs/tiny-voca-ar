# Why every Vocos candidate lost to the German weights

The deployed post-filter is the one we did not train: apptor's German int8
Vocos, sha256 `417f2413`, 16.7 MB. Everything we built on top of it failed the
ear, and most of it failed in a way the numbers did not predict. This page
records what each attempt did, what the meters said, and what the meters missed.

Register: E32 in `docs/experiments.md`. Live wire-up: `docs/vocos-phase0.md`.

## What we were trying to fix

The model's own source-filter head makes a buzzy sound. High-band HNR measures
it, and the target is the teacher recording, not zero.

| Voice | Model | Teacher |
|---|---:|---:|
| 7001 high-band HNR | 3.10 dB | **3.46 dB** |
| 7003 high-band HNR | 8.21 dB | **9.00 dB** |

The model was already close to its own teacher. That fact is the key to every
failure below, and we did not know it when the work started.

## The four attempts

### 1. German Vocos (Phase 0): overshoot, but the ear liked it

The German filter cut 7001's buzz to 0.90 dB, well **below** its teacher's
3.46 dB.

Abdullah heard 7003 as much better and 7001 as better but cold, "as if he has a
cold", and localized the coldness to the passages where the buzz was strongest.
That description was accurate. The filter removed more high-band harmonic
structure than the recording has, and the voice lost its body.

Phase 0 was still preferred over every later candidate.

### 2. Per-voice EQ: two fits, both wrong

The first EQ was fitted so the filtered output kept the model's **own** dry
band balance. That is the wrong reference. The correct one is the teacher. This
fit moved 7001 further from the teacher: mid-band distance went from 2.45 to
2.87 percentage points.

The second EQ was fitted against the teacher's long-term spectrum. It overshot
as well, because a per-bin magnitude ratio fitted across clips does not preserve
band proportions on any single clip.

Both fixes shared one mistake: we adjusted the output before establishing which
direction was correct. The measurement that resolved it was comparing against
the teacher, not against the dry signal. Run that comparison first.

### 3. Dry and wet mixing: cannot restore what is gone

Mixing 15, 25, 35, and 50% of the dry signal back into the filter output lowered
buzz HNR further, from 1.30 dB at 0% to 0.65 dB at 50%.

The explanation is simple in hindsight. The filter output does not contain the
high-band harmonic structure the teacher has. Blending in the dry signal adds
the model's buzzy version, which the metric counts as less harmonic, not more.
No mixture recovers information the filter discarded.

### 4. The Arabic fine-tune: correct by the meter, rejected by the ear

45,000 steps on 10,828 pairs, 19.96 h of paired audio, $3.30. This was the
intended fix, and it did exactly what the plan asked.

| Voice | Model | Phase 0 | Phase 1 | Teacher |
|---|---:|---:|---:|---:|
| 7001 HNR | 3.10 | 0.90 | **2.77** | 3.46 |
| 7003 HNR | 8.21 | 7.25 | **9.18** | 9.00 |
| 7001 UTMOS | 1.97 | **2.28** | 2.03 | 3.07 |
| 7003 UTMOS | 2.35 | **2.53** | 2.19 | 2.91 |

Phase 1 lands on the teacher's buzz level. Phase 0 sits below it. By the
project's own rule ("lower is better, down toward the teacher"), Phase 1 is the
better model, and its HNR numbers are the most faithful we have produced.

Abdullah heard Phase 0 as better. The ear wins; the rule was not.

Why the two disagree: HNR is one-sided. It rewards lowering the number and never
asks how far below the teacher the result landed. UTMOS is also imperfect here:
it prefers the smoother signal that overshoot produces. A two-sided measure, the
absolute distance to the teacher, would have ranked Phase 1 first and would have
predicted the ear less badly.

The lesson is not that the ear was wrong. It is that a one-sided metric cannot
choose between undershooting and overshooting a target.

## A defect that made the first measurements worthless

Phase 1's export was wrong twice, and both defects survived a "parity" check
that compared the exported graph against **itself**. It reported success while
the file differed from the model.

1. **Log floor.** Upstream `safe_log` clamps at `1e-7`. The export clamped at
   `1e-5`. Every silent frame was off by ln(100) = 4.605, and the error
   propagated through the whole backbone.
2. **ISTFT length.** `torch.istft(center=True)` returns `(frames - 1) * hop`
   samples. The export returned `(frames - 1) * hop + n_fft` and cropped the
   wrong half-window.

After both fixes, the export matches PyTorch at `1e-5` with correlation
`1.000000` on both voices.

The general rule: a parity check must compare against an implementation that
does not share code with the thing under test. Comparing an export to the module
you exported from proves only that the exporter is deterministic.

## int8 is not free

Correlation with the trained model on real speech:

| Scheme | Correlation | Size |
|---|---:|---:|
| fp32 ONNX | **1.000000** | 54.4 MB |
| int8, per-tensor | 0.707 | 13.9 MB |
| int8, per-channel | 0.613 | 14.0 MB |
| int8, per-channel U8 | 0.726 | 14.0 MB |

The German model tolerates int8; this one does not. Dynamic quantization is
usually described as a free 3× size win, and here it is not free at all. Any
shipped int8 filter needs a correlation check on real clips, not a size check.

## What we would do differently

1. **Measure the gap to the teacher before building anything.** One afternoon of
   measurement would have shown that the model sits 0.36 dB from its teacher on
   7001, which rules out a large correction and predicts overshoot.
2. **Use a two-sided target.** Score `|HNR - teacher|`, not `HNR`. A one-sided
   metric cannot distinguish better from past-the-target.
3. **Check parity against an independent path.** Compare ONNX to PyTorch, never
   ONNX to the exportable module.
4. **Hear the cheap candidate before paying for the expensive one.** Phase 0 cost
   nothing and won. Phase 1 cost $3.30 and lost.
5. **Do not tune an EQ before the direction is known.** Both EQ attempts fitted a
   signal to the wrong reference and made the result worse.

## Open questions

- 45k steps was a budget choice, not a converged one. Mel loss was still falling
  (~15.6). A longer run might change the ear's verdict, but the evidence so far
  points the other way: matching the teacher is not what Abdullah prefers.
- The teacher for 7003 measures 9.00 dB against the student's 8.21 dB. If the
  teacher is itself buzzy, no filter trained on it can remove that, and the
  ceiling for 7003 belongs to the dataset, not the filter.

## Current state

| | |
|---|---|
| Deployed filter | apptor German int8, sha256 `417f2413`, 16.7 MB |
| Worker cache version | `ar-5` |
| Phase 1 weights | `work/vocos-phase1/` and the Modal volume, not deployed |
| Spend | $3.81 on E32 Phase 1, $0 on Phase 0 |
| Listening packs | `work/listen-vocos-p1/` (Phase 1 against Phase 0), `work/listen-vocos-ab/` |
