# The v2 training plan, in one file

Consolidated 2026-12-01 from every plan, handoff, checklist and register row that constrains the second
training run. Nothing here is new: each statement cites the doc it came from. Where two docs disagree, the
disagreement is shown, not silently resolved.

Sources: `docs/eval.md` (E24), `docs/lessons/11-second-training-runbook.md`, `docs/plan-book-reading.md`,
`docs/handoff-buzz-reduction.md`, `docs/plan-parked.md`, `docs/plan-round3.md`,
`docs/handoff-round3-render.md`, `docs/notes-tts-quality-recipe.md`,
`docs/reviews/voxcpm2-dataset-gen-best-practices-2026-11-28.md`, `docs/experiments.md` (E16, E17, E23, E24,
E26, E27), `scripts/score_sheet_v3.json` (v3.2, frozen), `scripts/release_gates.json` (v1, frozen).

---

## 0. What exists today

| Thing | State | Where it came from |
|---|---|---|
| Corpus v2 round 3 audio | **11,066 of 15,343 accepted (72%), 20.06 h**; 7001 5,550/7,671, 7003 5,516/7,672. Train 10,864 clips, validation 202 clips | dataset card `abdullah/tiny-voca-ar-v2-r3`, commit `1092261c` |
| Round-3 text | 7,672 rows (prose 5,411, utility 1,918, course 343), train 7,525 / validation 147 | card + `corpus_v2_r3.build_stats.json` |
| v1 checkpoint | step 79,955, `work/release/runs/v1/` | E5b |
| Budget | cap 52.0, spent 48.1254, reserved 2.0, **free 1.8746 USD** | `scripts/budget.py status` |
| Local tests | 273 OK with `PYTHONPATH=src:tests` | run 2026-12-01 |
| Leak check | 7,672 rows, 0 hits | `leak_check.py` 2026-12-01 |

> **Correction to memory.** The tracker says 10,436 clips, 18.56 h. The published card says 11,066 /
> 20.06 h. The card is newer; trust the card.

---

## 1. What v2 is

Fine-tune v1 on corpus v2 round 3 (E17), then measure it against a frozen v1 baseline.

| | v1 | v2 | Source |
|---|---|---|---|
| Teacher | SILMA, cloned ASC voice | VoxCPM2 designed narrators 7001 + 7003 | lesson 11 |
| Start | from scratch | **fine-tune v1** with `--init-from` + `--new-data` (default) | lesson 11 decision 1 |
| Steps | 79,955 (plateau ≈40k) | +20,000 → `--steps 99955`, or +15,000 | lesson 11 decision 3 |
| Pace | 9.3 phones/s | 11–15 (7001), 13–20.5 (7003) | lesson 11, sheet v3.2 |
| Batch | 9000 frames / 32 clips | same defaults on A10G | lesson 11 "The batch on A10G" |
| Voice slots | F2, M2 | 7001 ← F2, 7003 ← M2, mapped in order by `--new-data` | lesson 11 decision 2 |

Why fine-tune: v1 already knows the Arabic front end, durations and the source-filter head. From scratch is
correct only if a `Config` field changes that cannot be carried over.

**Fine-tune risk to watch:** forgetting. A 20,000-step run on ~20 h can overwrite v1. Default is no v1 replay.
Stop early if `validation_pause_accuracy` falls for two saves in a row.

---

## 2. Frozen numbers the run is judged by

These are quoted, not invented. Do not edit either file for this plan.

**Clip gates — `scripts/score_sheet_v3.json` v3.2 (frozen):**

| Gate | Value |
|---|---|
| `wer_max` | 0.15 default |
| `pace_bands` | classical [10, 16], course [10.1, 16.5], utility [9.2, 16.9], prose [11.5, 16.4], poetry [10, 16] |
| `pace_bands_by_voice` | `designed-narrator-7003`: [13.0, 20.5] |
| `haraka_floor` | default −1.0; course −6.5; digits −6.5 |
| `f0_tolerance_ratio` | 0.2 |
| `mid_silence_max_s` | 0.8 |
| `clipped_max_ratio` | 0.001 |
| `buzz_max_flatness` | 0.45 (full band; **not** the buzz meter) |
| `digits_exact` | true |
| `gap_pf_max` | 0.2489 |
| `word_fails_max` | 3.0 |

**Model gates — `scripts/release_gates.json` v1 (frozen, one build):**

| Gate | Value |
|---|---|
| `digits_exact` | true |
| `h3_min_share` | 0.98 |
| `wer_margin` | 0.02 (v2 may be at most 0.02 worse than v1) |
| `pace_bands` | default [11.0, 15.0], 7003 [13.0, 20.5] |
| `f0_spread_share` | 0.8 |
| `level_db` | 3.0 |
| `lead_seconds` | 0.05 |

E24 also fixes: score sheet **v3.2**, gate file **v1**, `FRONTEND_VERSION = 4`, ASR `large-v3-turbo`.
Sheet **v3.3** (v3.2 + ق/ص/ط calibration + listening decisions) is still owed — lesson 11 blocker 3.

---

## 3. Order of work

Do it in this order. Steps 1–2 are free. Step 3 costs money.

### Step 1 — Freeze the front end before anything is annotated

Everything below changes text or the front end, and annotation identity embeds the front end. Do them first
or pay for annotations twice.

| Item | Doc | Default if skipped |
|---|---|---|
| P3.2 more book prose (modern, classical, dialogue) | book plan P3.2 | keep as is |
| P3.3 more punctuation kinds (commas, colons, brackets, quotes, lists) | book plan P3.3 | keep as is |
| P3.4 **pausal forms (waqf) at commas**, not only at full stops | book plan P3.4 | full stop only |
| E23 long passages finished (10 of 200 done) | plan-round3 E23, book P3.1 | one sentence at a time |
| P3.5 reading unit: sentence vs chunks ≤32 s | book decision 5 | one sentence at a time until E23 is done |
| P3.6 pause rule between units | book decision 6 | no added silence (audio rule) |
| Final text rebuild after adjudication (47 errors) + E22 entity ingestion | lesson 11 blockers 7–9 | do not freeze |
| Aligner onset AR calibration (measure-only) | plan-parked §1 | **not optional**; trigger is this step |
| F2/M2 tier-1 script defaults | plan-parked §2 T1 | eval scripts crash on a v2 checkpoint |

Aligner calibration decision rule: suggested offset within ±5 ms of −19 ms → keep the constant. Beyond →
Abdullah decides. Default: adopt **before** the v2 annotation run.

### Step 2 — Build corpus-v2-r3 annotations on Modal

**This is the hard blocker. Nothing before it, nothing after it can start.**

- No Modal stage currently writes corpus-v2/r3 features + alignments to a new folder (lesson 11 G3).
  Only v1 `/corpus/annotations` exists on the `tiny-voca-corpus` volume.
- Required pipeline, in order: `tiny-voca-prepare` → `tiny-voca-annotate` → folder on the corpus volume →
  `scripts/modal_train.py --annotations <folder>`.
- Volume layout the trainer expects (`scripts/modal_train.py:63-64`):
  `/root/corpus/<annotations>/train.jsonl`, `/root/corpus/<annotations>/validation.jsonl`, plus the
  per-split feature files.
- Admission checks that will bite: `prepare` rejects any clip whose split differs, and a train split runs
  `LeakFinder` — an eval sentence in the training audio is a hard reject.
- `prepare --speaker-column` defaults to `voice_id`; the round-3 rows carry
  `designed-narrator-7001` / `-7003`, which must map to `Config.speakers = ("7001", "7003")`.
- Owner cost driver: preparation and annotation are GPU jobs on A10G. Nothing is free here.

**Acceptance for this step:** annotation rejection under about 2%, and 6 alignment plots from different
kinds looked at by eye (lesson 11 pre-flight 3).

### Step 3 — Prove buzz Part A, before the long run

Abdullah's decision (2026-11-27): the buzz fix comes **before** v2 training. E26 Part A code is done
(A1–A4, 2026-11-29); A5 not started.

| Phase | What | State |
|---|---|---|
| A6 | Smoke: branch with all four critics for a few minutes on Modal | **never run** (local GPU is forbidden) |
| A7 | A/B: arm A `mpd,mrd` vs arm B `mpd,mrd,mrd-complex,msd`, same start, data, seed, steps | **never run** |

Arm B passes only if: buzz gap (1–4 kHz voiced flatness, model minus teacher) smaller; WER not worse by more
than 0.01; UTMOS not lower; Abdullah prefers B or hears no difference. Training-only parameter cost:
2.68M → 8.54M.

If Part A does not remove the buzz, Part B (new waveform head) is a separate decision.

### Step 4 — The E24 baseline (the docs' hard gate)

`docs/eval.md` **G1: all boxes A1 to F5 ticked. Only then start v2 training.** `plan-book-reading` P4.1
repeats it. Current state: almost everything open.

| Box | Check | State |
|---|---|---|
| A1 | Write down commit, ASR model, sheet v3.2, gates v1, `FRONTEND_VERSION` | values known, not written in the E24 row |
| A2 | Eval set does not leak into v2 corpus | **done**, 0 hits |
| A3 | Choose the v2 test voice | default **7001**, not written down |
| B1 | Score v1 at the A1 commit → `work/evals/baseline-v1` | **open** (`student-v1` exists, `baseline-v1` does not) |
| B2 | Score the VoxCPM2 teacher on the same 43 cases | **open** |
| B3 | Keep the baseline folders | n/a until B1 |
| B4 | Score v1 on the book test set | **open** |
| C1 | Label the v0.1.0 pack, 153 rows, `y`/`n` + type | **open, 0 of 153 filled** |
| C2 | Fault counts per type and severity into E24 | open (needs C1) |
| C3 | Detector precision and recall table | open; no detector is ear-checked yet |
| D1 | Long-form texts 1×/2×/4× + leak check | open |
| D2 | Render and score long-form with v1, listen to last third and joins | open |
| E1 | Every heard S1/S2 fault becomes a fixture; tests pass | open (needs C1) |
| F1–F5 | Rule for "better" written before v2 exists | defaults exist, not ticked |
| G1 | All of the above | **open** |

F defaults: v2 has no more S1 faults than v1; all digits correct; every release gate passes; WER at most
0.02 worse; fewer F1/F5/F6/F7 faults and no type worse; a fault the teacher also has counts as a teacher
fault; Abdullah listens to both and decides.

### Step 5 — Freeze sheet v3.3, then budget

Sheet v3.3 = v3.2 + ق/ص/ط calibration + listening decisions. Memory rule: no v3.3 before the ears.

Then:

1. `python3 scripts/budget.py check <id> --cap <usd>` — refuses any cap above free balance.
2. Cap must be Abdullah's (or already standing). Today free = **1.8746 USD**; a 20k-step A10G fine-tune is
   estimated at ~3.3 USD. **The current balance does not cover the estimate.**
3. E17's register cap is "about 3.00" and status is still "planned, needs budget".

### Step 6 — Rehearse, then launch

Rehearsal (free, but see the CPU rule):

```bash
modal volume get tiny-voca-runs v1/last.pt work/release/runs/v1/last.pt   # inference.pt is not enough
PYTHONPATH=src python3 -m tiny_voca.train --train <v2>/train.jsonl --validation <v2>/validation.jsonl \
  --output runs/v2-rehearsal --init-from work/release/runs/v1/last.pt --new-data \
  --steps 80255 --batch-frames 3000 --max-seconds 1800
```

- The laptop rehearsal keeps `--batch-frames 3000`; the GAN is on from step one.
- **It must not run on the local GPU.** A local GPU training run hard-froze the laptop on 2026-11-29.
  CPU only, under a `systemd-run` cgroup cap, or skip the rehearsal and use a short Modal smoke.
- Success looks like: starts, first printed line has `"branched": true`, losses finite, validation runs at
  the first save.

Launch:

```bash
modal run --detach scripts/modal_train.py --name v2 --annotations <v2 folder> \
  --init-from v1/last.pt --new-data --steps 99955 --cap <usd> --budget-id <E-id>
```

- `--detach` is mandatory.
- A name that already has `last.pt` is refused unless `--resume` (lesson 11 G2).
- `--init-from` must be a path on the `tiny-voca-runs` volume; the container cannot read the laptop.
- The wrapper lowers `--max-seconds` so the run stays inside `--cap`.

### Step 7 — Watch, stop, close

| When | Look at | Healthy | If not |
|---|---|---|---|
| first 100 steps | `loss`, `grad_norm` | finite, no lasting 10× jump | stop, lower LR |
| first save (1,000) | `validation_*` | present and finite | check the validation manifest |
| each save | `validation_predicted_mel` | falls, then flattens | — |
| each save | `validation_duration_length_ratio` | near 1.0 | check the alignment |
| each save | `validation_pause_accuracy` | does not fall for long | overfitting, stop earlier |
| each save | `gan_scale`, `discriminator` | no spike, not stuck at 2000 | chart-4 rules |
| every 5,000 | fetch and evaluate | gates pass, better by ear | stop |

- **Stop rule:** evaluate every 5,000 steps; stop when `validation_predicted_mel` improves less than 0.5%
  over 10,000 steps **and** the gates pass. Do not run to `--steps` by habit.
- Mid-run evaluation: `modal run scripts/modal_train.py --name v2 --fetch <dir>`, then
  `scripts/eval_student.sh <ckpt> v2-<step>-7001 7001` (and 7003).
- After: close the ledger with the **scaled** seconds the wrapper prints
  (`--seconds <wall × 13/11>`), run the full eval + `sound_report.py`, build a listening pack for Abdullah,
  run H4, write the E17 row.

---

## 4. Decisions that are Abdullah's, each with the doc's default

| # | Decision | Default | Source |
|---|---|---|---|
| 1 | Severity levels S1–S3 | use as written | eval decision 1 |
| 2 | F8/F9 in the pack's `problem` column | no, write in `note` | eval decision 2 |
| 3 | Windowed speaker check for F8 | not now | eval decision 3 |
| 4 | Second listener | only Abdullah | eval decision 4 |
| 5 | Fake bad audio as fixtures | no, real faults only | eval decision 5 |
| 6 | v2 test voice | 7001 | eval decision 6 |
| 7 | "Better" rule | as written | eval decision 7 |
| 8 | Must A–F be done before v2 training | yes | eval decision 8 |
| 9 | Reading unit (sentence vs ≤32 s chunks) | sentence until E23 done | book decision 5 |
| 10 | Pause between units | none | book decision 6 |
| 11 | Budget cap for E17 | none standing; free 1.8746 | lesson 11 decision 4 |
| 12 | Buzz Part B (new waveform head) | only if Part A fails | buzz handoff |
| 13 | VoxCPM2 `inference_timesteps` 10 vs 25 A/B | 10 (current) | review 2026-11-28, lever 1 |
| 14 | Voice rights / public flip | private until he listens | memory |
| 15 | Evalset dev/hidden split + k=3 | deferred | memory |

Lever 13 cost note: the "quality recipe" phrase vendors use (fp16 + 40-step CFM + `emo_alpha` 0.25–0.30 +
afftdn) is the same trade as our timesteps A/B. 40 steps ≈ 2–3× the ~16–20-step default. Our server runs
10. Higher = cleaner, slower; the gate to beat is $0.006 per accepted clip.

---

## 5. What is still open, honestly

1. **Annotations do not exist.** Step 2 is the long pole and it is not coded.
2. **Buzz Part A is unproven.** Code done; both the smoke and the A/B need Modal credit.
3. **E24 baseline is empty.** C1 (0/153 ear labels) is the largest single chunk of human work left.
4. **Sheet v3.3 is not frozen.** Blocks the final gates, not the annotation step.
5. **Budget does not cover the estimate.** Free 1.8746 vs ~3.3 estimated.
6. **CI is red for external reasons** (Actions quota). Run gates locally; the "exactly 13 files" pin is
   already fixed in PR #3.
7. **E22 and the text adjudication are open.** They block freezing the text, so they must land before
   Step 2.

---

## 6. The short version

Freeze front end → annotate round-3 audio on Modal → prove buzz Part A → finish the E24 baseline →
freeze sheet v3.3 → budget → rehearse → launch with `--detach` → stop at the plateau → close the ledger.

Two of those steps cost money, one costs ears, and the rest are local. The single thing to start today is
Step 2, because everything downstream waits on it — but only after Step 1 has frozen the front end.
