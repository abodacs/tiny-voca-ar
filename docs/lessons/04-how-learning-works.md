# Lesson 4: How training changes the numbers

**Level:** beginner to intermediate. **Time:** 35 minutes.

After this lesson, you can:

- Say what one training step does.
- Say what the learning rate, the batch, warm-up and gradient clipping do in this repo.
- Say the difference between `--resume` and `--init-from`.
- Say what overfitting is and how to see it.

The code is `src/tiny_voca/train.py`. The v1 recipe is `work/release/runs/v1/recipe.json`.

## One training step

A **step** is one update of all 4,537,867 parameters. Each step does five things:

1. Take a **batch**: a group of clips.
2. Run the model on the batch. This is the **forward pass**. The model predicts durations, prosody and a waveform.
3. Compare each prediction with its target. Each comparison gives a number, a **loss**. Lower is better. The
   **total loss** is the weighted sum of all losses (lesson 5).
4. Compute the **gradient**: for each parameter, which direction makes the total loss smaller, and how strongly.
   This is the **backward pass** (backpropagation).
5. Move each parameter a small distance in that direction. The **optimizer** does this.

Then the next step starts with a new batch. v1 did 79,955 steps.

## The batch: a frame budget, not a clip count

Clips have different lengths. To fill the GPU well, this repo does not use a fixed number of clips per batch. It
uses a **frame budget**: `--batch-frames 9000` padded frames, and at most `--max-batch 32` clips.

**Padding** is the empty space added so that all clips in a batch have the same length. The **bucket sampler**
(`BucketSampler` in `data.py`) groups clips of similar length, so there is little padding.

Measured on v1: a median batch had 12 clips and 8,144 real frames. That is 87 seconds of audio for each step.

The batch size is also the main lever for GPU memory. The laptop (6 GB) runs out of memory in the adversarial
phase at 9,000. Use `--batch-frames 3000` on the laptop.

### Why a bigger batch is not a quality knob

A bigger batch is a speed and memory lever, not a quality lever. The model learns from **updates**, not from
batches. At the same step count, a smaller batch gives more updates and more epochs over the data (the estimate
below). Two limits decide the size here:

- **Memory follows the longest clip in the batch, not the clip count.** A fixed batch of 32 clips can fit on a
  batch of short clips and run out of memory on the next batch of long clips. The frame budget makes memory
  predictable: 9,000 padded frames on the A10G, 3,000 on the laptop.
- **More epochs raise the overfit risk** that charts 2 and 6 show for v1. v1 heard each clip about 165 times;
  a half-size batch would make that 330.

So change `--batch-frames` for the GPU you have, not for quality.

### What an epoch is here

An **epoch** is one pass over all the training data. The sampler in this repo draws clips **with replacement**, so
the epoch is not exact. It is an estimate:

- v1 had 11.67 h of training audio. That is about 3.94 million frames.
- One step used about 8,144 frames. So one epoch is about 480 steps.
- 79,955 steps is about **165 epochs**. The model heard each clip about 165 times.

## The optimizer: AdamW

The optimizer is **AdamW** (`torch.optim.AdamW`). It keeps a running average of each parameter's gradient
(momentum) and of its size. So each parameter gets its own step size.

| Setting | v1 value | Meaning |
|---|---|---|
| `betas` | (0.8, 0.99) | How long the running averages remember. These are the usual values for GAN vocoders. |
| `weight_decay` | 0.01 | Pulls every weight a little towards zero. A mild guard against overfitting. |

These are set in code, not by a flag.

## The learning rate

The **learning rate** (LR) is the size of each step. Too high: the loss jumps or becomes `nan`. Too low: the model
learns slowly.

The schedule (`learning_rate()` in `train.py`) has two parts:

1. **Warm-up.** The LR rises in a straight line from 0 to `--learning-rate 3e-4` over `--warmup 1000` steps. A new
   model has random weights and large gradients. Small first steps keep it stable.
2. **Decay.** After warm-up, the LR halves every `--lr-half-life 100000` steps.

At step 79,955, the LR was 0.000172. That is 57% of the start value.

![Learning rate and teacher forcing over the v1 run](img/03-schedules.png)

The top panel is the LR schedule of v1. The rise at the start is the warm-up. The slow fall is the decay.

## Gradient clipping

Some batches give a very large gradient. One large step can break the model. **Gradient clipping** scales the
gradient down when its size (its **norm**) is above `--grad-clip 10`.

`train.py` also uses `error_if_nonfinite=True`. If a gradient becomes `nan` or infinite, training stops with an
error. It does not write a broken checkpoint.

v1 shows a surprise here. Lesson 7 has the chart: the gradient norm was above 10 in 99% to 100% of steps. So the
clip was active almost all the time. With AdamW this is mostly harmless, because AdamW divides by the gradient size
anyway. But it means the clip is not a "spike guard" in this recipe. It is part of every step.

## Teacher forcing for prosody

Frame transformer B reads pitch, voicing and energy (lesson 3). There are two sources for these:

- The **recorded** prosody from the clip (the truth).
- The model's own **predicted** prosody (what it gets at inference).

At the start, the predictions are bad. If B reads bad prosody, it learns nothing useful. So B first reads the
recorded prosody. This is **teacher forcing**. Note: "teacher" here is a training term. It is not the teacher TTS.

The schedule (`teacher_probability()`):

| Steps | Share of clips with recorded prosody |
|---|---|
| 0 to 3,000 (`--teacher-hold`) | 100% |
| 3,000 to 10,000 (`--teacher-ramp 7000`) | Falls in a straight line from 100% to `--teacher-final` |
| After 10,000 | `--teacher-final 0.0`: 0%. B reads only its own predictions. |

The bottom panel of the chart above shows `teacher_fraction`. It is noisy because each clip is a random draw.

Why go to 0%? At inference, B never sees recorded prosody. If B only trained on the truth, it would not cope with
its own small errors. This gap is called **exposure bias**.

The oscillator always uses the recorded pitch during training. The waveform target was made with that pitch, so
the two must match.

## Validation: the honest number

The model can learn the training clips by heart. That is **overfitting**. To catch it, the trainer keeps some clips
out of training: the **validation** set.

- At each save (every 1,000 steps), `validate()` runs the model on a fixed group of validation clips.
- `--validation-size 32` sets the group size. v1 had 122 validation clips, but it scored only 32 of them.
- It reports `validation_predicted_mel`: the mel distance when B reads its own predicted prosody. This is the
  closest number to real inference.

`check_leakage()` refuses to start if a validation sentence is also in the training set, in any voice. Without
this check, the validation number would be too good.

If the training loss falls and the validation loss stops falling, the model is learning the training clips, not
the language. Lesson 7 shows this on the v1 pause predictor.

## Checkpoints

The trainer writes three kinds of files into `--output`:

| File | When | Content | Use |
|---|---|---|---|
| `last.pt` | Every `--save-every 1000` steps, and at the stop | Everything: model, critics, both optimizers, sampler state, random number state | `--resume` |
| `inference.pt` | Same time | Only the model weights, config and front-end fingerprint | Evaluation, export, release |
| `step-XXXXXXXX.pt` | Every `--keep-every 10000` steps, and at `--gan-start` | Same as `last.pt` | Go back to an earlier point |

Files are written to a temporary name first, then renamed (`atomic_save`). A crash during a save cannot leave a
half-written `last.pt`.

## Resume or branch

These two flags look alike. They do different things.

| | `--resume last.pt` | `--init-from step-X.pt` |
|---|---|---|
| Purpose | Continue the **same** run after a stop | Start a **new** run from an old one's weights |
| Recipe | Must be identical. Else it refuses. | May change (LR, weights, GAN settings) |
| Data | Must be identical | Same, or new with `--new-data` |
| Step counter | Continues | Continues from the old step |
| Optimizer state | Restored | Restored only if no tensor changed shape |
| Critics | Restored | Restored if the old run was past `--gan-start` |
| Output folder | The same folder | Must be a new, empty folder |

Use `--resume` after a preemption or a time cap. Use `--init-from` for a fine-tune (lesson 11).

`--new-data` lets you branch onto a new annotation run or a new front end. The symbol inventory (79 symbols) and
the `Config` must stay the same.

## Stopping safely

The trainer stops at a step boundary and saves when any of these happen:

- `--steps` is reached.
- `--max-seconds` is reached. **The default is 3,600 (one hour).** On the laptop, set it higher for a long run.
- The time in `--deadline-file` is near (Modal uses this for the budget).
- The file named by `--stop-file` appears. Create it to stop a run cleanly.

## Number precision

`train.py` turns on **TF32** for matrix maths on the GPU (`allow_tf32 = True`). TF32 is a faster, slightly less exact
form of 32-bit floats on Ampere GPUs like the A10G. The STFT itself runs on 32-bit floats.

There is no **mixed precision** (bf16 autocast) yet. The retro estimates 1.3 to 2 times faster training with it. It
must be tested before use, because the STFT and the filters need full precision.

## Seeds

`--seed 20261113` fixes the random numbers: weight start values, batch order, teacher forcing draws. With the same
seed and data, two runs start the same way. GPU arithmetic is not fully exact, so long runs can still drift a
little.

## Where to go next

- Lesson 5 explains each loss in the total.
- Lesson 6 lists every flag in one table.
