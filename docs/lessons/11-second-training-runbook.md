# Lesson 11: Runbook for the second training run

**Level:** intermediate to advanced. **Time:** 30 minutes to read. Use it as a checklist on the day.

After this lesson, you can:

- Make the four decisions of the second run, each with a default.
- Name the code gaps that must be closed before the run.
- Run the pre-flight checks, watch the run, and stop it at the right time.

This lesson assumes the teacher pilot (`docs/plan-teacher-pilot.md`) is finished and a teacher is picked. The second
run is E16 (corpus v2) plus E17 (training) in the register.

## What changes from v1

| | v1 | Second run |
|---|---|---|
| Teacher | SILMA, cloned ASC voice | VoxCPM2 designed narrator, or Supertonic 3 (licence question open) |
| Pace | 9.3 phones/s | Target 11 to 15 phones/s |
| Text | 80% Classical | Course narration, Latin terms, conversation, plus v1 utility kinds |
| Start | From scratch | Fine-tune from v1 (default) |
| Gates | Words and vowels | Plus pace, F0 spread, loudness, Latin terms, predicted MOS |

## Decision 1: fine-tune or from scratch

**Default: fine-tune from v1** (`--init-from` with `--new-data`).

Why: v1 already knows the Arabic front end, durations and the source-filter head. The retro estimates 15,000 to
25,000 steps for a fine-tune against about 40,000 to the plateau from scratch.

From scratch is the right choice only if you change a `Config` field (lesson 6, "Breaking").

Risk of a fine-tune: v1's pace (slow) and timbre (ASC) are the starting point. The new data must pull them away.
Watch `duration_length_ratio` and listen at the first evaluation.

Second risk: **forgetting**. Corpus v2 has about 2,650 clips. Fine-tuning 20,000 steps over so few clips can
overwrite what v1 knows. Default (2026-11-20): no v1 replay in the mix. Rely on the stop rule and the gates. If
`validation_pause_accuracy` falls for two saves in a row, stop early; mixing v1 clips into the annotations is the
fallback.

## Decision 2: which voice slot

`Config.speakers` is `("F2", "M2")`. Changing the names changes the config, and a fine-tune refuses it. So the new
voice must use one of the two names in the annotations.

| Option | Start point | Default |
|---|---|---|
| New male narrator in `M2` | The ASC voice embedding. Close for a male voice. | **Yes, for a male voice** |
| New voice in `F2` | An untrained embedding | For a female voice |

Write the choice in the register. Remember: the CLI default is `--voice F2` (retro 4.3). Check that every test and
the site use the trained slot.

## Decision 3: how many steps

With `--init-from`, the step counter continues from the old step. v1 ended at 79,955.

- For 20,000 new steps: `--steps 99955`.
- The LR decay uses the absolute step. At step 80,000 the LR is 57% of `--learning-rate`. With the default 3e-4 the
  peak is about 1.7e-4. That is a reasonable fine-tune LR. Keep the default.
- `--warmup 1000` counts from the branch step. Keep it. The GAN is already on, and the warm-up protects the first
  steps.
- Teacher forcing is already at 0. The critics are loaded (the old run was past step 8,000).

**Stop rule** (retro section 5): evaluate every 5,000 steps for a fine-tune. Stop when validation predicted mel improves
less than 0.5% over 10,000 steps **and** the gates pass. Do not run to `--steps` by habit.

Cost estimate: 20,000 steps at about 2.4 steps per second is about 2.3 hours on an A10G. At 1.10 USD per hour, times
1.3 for CPU and memory, that is about 3.3 USD.

## The batch on A10G

Decided (2026-11-20): train on the Modal A10G with the recipe defaults, `--batch-frames 9000 --max-batch 32`.
v1 ran the same defaults on the A10G, so the memory comfort is proven. The laptop rehearsal keeps
`--batch-frames 3000`.

Do not replace the frame budget with a clip-count batch (16 or 32 clips). Memory follows the longest clip in the
batch, so a batch size that fit once can run out of memory later. Lesson 4 has the argument.

Speed levers, in order:

1. The frame budget already fills the A10G. A bigger batch buys nothing.
2. G8, mixed precision (bf16 autocast, STFT in float32), is the only code lever left. Estimate: it may cut the run
   from about 2.3 hours to about 1.5, saving about 1.5 USD. Test 300 steps first: a fine-tune changes the numerics.
3. Batch size is not a lever, and not a quality knob (lesson 4).

## Decision 4: the budget

v0.1.0 spent 22.90 USD. The cap is now 35 USD (`BUDGET` in `scripts/budget.py`, raised for E16). The corpus v2
build is about 7.9 USD projected, and its ledger gate pauses the build at 7.5. Training on the A10G is about 3.3 USD
(Decision 3). Total: about 34.1 of 35 USD, so the headroom is under 1 USD. If the build lands above 8 USD, cut
training steps first (the stop rule allows it) before raising the cap.

## Code gaps to close before the run

These are real gaps in the repo today. Each one would break or spoil the run.

| # | Gap | Where | Why it matters | Fix |
|---|---|---|---|---|
| G1 | The Modal wrapper does not pass `--init-from`, `--new-data`, `--weights`, `--learning-rate`, or GAN flags | `scripts/modal_train.py` `train()` | A fine-tune is impossible from Modal as it is | Add the flags to `train()` and `main()`, and pass them to the command |
| G2 | The wrapper resumes when `<name>/last.pt` exists | same | Reusing the name `v1` would continue v1, not start v2 | Always use a new `--name`, for example `v2` |
| G3 | Annotation paths are fixed to `/corpus/annotations/` | same | Corpus v2 would overwrite v1's annotations | A `--annotations` path, or a new volume folder |
| G4 | The `--init-from` checkpoint must be on the Modal volume | Volume `tiny-voca-runs` | The container cannot read the laptop | Use `/root/runs/v1/step-00070000.pt` or `last.pt` from the volume |
| G5 | No sound gates in `release.py` | `scripts/release.py` `gates()` | A slow voice passes again | Add the rate, F0 spread, LUFS and Latin-term gates |
| G6 | `phonemize()` drops Latin without an error | `src/tiny_voca/text.py` | Course terms vanish silently | Raise on unknown script, or a Latin rule with tests |
| G7 | `--voice` defaults to `F2` | `src/tiny_voca/infer.py` | Untrained-voice noise | Default to the first trained voice |
| G8 | No mixed precision | `train.py` | Slower than needed | Optional: bf16 autocast, STFT in float32. Test at 300 steps. |

G1 to G4 block a fine-tune on Modal. G5 to G7 block a safe release. G8 only saves money.

**Status, 2026-11-21:** G1 to G7 are closed (lesson 13, Part 3, gives the detail). G3 has one part left: no Modal
stage writes corpus-v2 features and annotations to a new folder yet. G8 is open. The voice slots are now `7001`
and `7003`, the two male corpus-v2 narrators, so read `F2` and `M2` below as the v0.1.0 names.

## Pre-flight checklist

Do every item. Write the result next to it.

1. **Tests pass.** `PYTHONPATH=src:tests python3 -m unittest discover -s tests`. Confirm the test count in the output.
   Do not trust the exit code alone.
2. **Corpus v2 is checked.** Median 11 to 15 phones/s. Rejection under 10%, or the reasons are understood. Lead
   silence above 0. Loudness near -23 LUFS. The teacher's decisions are logged for every clip.
3. **Annotations are checked.** Rejection under about 2%. Look at 6 alignment plots (lesson 8) from different kinds.
4. **Front end is the same everywhere.** The `frontend_fingerprint()` of `src/`, the site's `text.py` and the
   annotation identity match.
5. **Rehearse on the laptop for free.** Run a 300-step branch before you pay for the real one.

   This needs a full checkpoint (`last.pt` or `step-*.pt`), not `inference.pt`. The laptop has only
   `inference.pt`, and `--fetch` copies only small files. Copy a full checkpoint from the volume first:

   ```bash
   modal volume ls tiny-voca-runs v1
   modal volume get tiny-voca-runs v1/last.pt work/release/runs/v1/last.pt
   ```

   Then branch for 300 steps. `last.pt` is at step 79,955, so `--steps 80255`:

   ```bash
   PYTHONPATH=src python3 -m tiny_voca.train --train <v2>/train.jsonl --validation <v2>/validation.jsonl \
     --output runs/v2-rehearsal --init-from work/release/runs/v1/last.pt --new-data \
     --steps 80255 --batch-frames 3000 --max-seconds 1800
   ```

   Confirm: it starts, the first printed line has `"branched": true`, losses are finite, and validation runs at the
   first save. The laptop needs `--batch-frames 3000`, because the GAN is on from the first step.
6. **Budget reserved.** `python3 scripts/budget.py check <id> --cap <usd>` passes.
7. **Detached.** The command starts with `modal run --detach`.

## Watching the run

| When | Look at | Healthy | Action if not |
|---|---|---|---|
| First 100 steps | `loss`, `grad_norm` | Finite. No 10 times jump that stays. | Stop. Lower LR. |
| First save (1,000 steps) | `validation_*` fields | Present, finite | Check the validation manifest |
| Each save | `validation_predicted_mel` | Falls, then flattens | |
| Each save | `validation_duration_length_ratio` | Near 1.0 | Check the alignment |
| Each save | `validation_pause_accuracy` | Does not fall for long | Overfitting: plan to stop earlier |
| Each save | `gan_scale`, `discriminator` | No spike. Not stuck at 2,000. | Chart 4 rules |
| Every 5,000 steps | Fetch and evaluate (below) | Gates pass; better than v1 by ear | |

To evaluate a run in the middle, fetch its current `inference.pt` (it is rewritten every 1,000 steps):

```bash
modal run scripts/modal_train.py --name v2 --fetch work/release/runs/v2-at-90k
scripts/eval_student.sh work/release/runs/v2-at-90k/inference.pt v2-90k
.venvs/teacher/bin/python scripts/plot_metrics.py --metrics work/release/runs/v2-at-90k/metrics.jsonl \
  --output work/release/runs/v2-at-90k/charts
```

To stop early on purpose, the trainer watches `--stop-file`. On Modal there is no flag for it in the wrapper today,
so the simple way is `--max-seconds` set to your plan.

## After the run

1. Close the ledger with the measured time: `python3 scripts/budget.py done <id> --gpu A10G --seconds <wall>`.
2. Run the full evaluation and `scripts/sound_report.py`. Compare with v1, the teacher, and the human ASC numbers.
3. Build a listening pack (`scripts/make_listening_pack.py`). Put 10 clips where Abdullah can find them in the morning.
4. H4: Abdullah listens before anything is public.
5. Write the register row: question, pass rule, cost, result.
6. Update the project memory and the project map.

## Where to go next

- Lesson 12: how to explain the run and its charts to others.
- Lesson 13: the gaps and the unknown unknowns.
