# Lesson 7: Reading the training charts

**Level:** intermediate. **Time:** 45 minutes.

After this lesson, you can:

- Read any training chart in five checks.
- Read each v1 chart and say what is healthy and what is a warning.
- Find three real findings in the v1 run that the gates did not report.
- Look up any field of `metrics.jsonl`.

All charts here come from the real v1 log, `work/release/runs/v1/metrics.jsonl` (8,050 rows, steps 10 to 79,955).
To draw the same charts for any run:

```bash
.venvs/teacher/bin/python scripts/plot_metrics.py --metrics <run>/metrics.jsonl --output <folder> --gan-start 8000
```

The base miniconda environment has no matplotlib. The teacher virtualenv has it.

## Five checks for any chart

Do these in order, every time.

1. **Read the axes.** What is on the vertical axis? Is it a **log scale**? On a log scale, equal distances are equal
   ratios. A fall from 100 to 10 looks the same as 10 to 1.
2. **Find the phase lines.** In this repo, step 8,000 (the critics start) changes almost every curve. The charts mark
   it with a dashed line.
3. **Separate the noise from the trend.** Each logged row is the mean of 10 steps on random batches, so it is noisy.
   The charts draw the raw values light and a **smoothed** line dark (rolling median of 51 rows). Judge the dark line.
4. **Compare train with validation.** Train lines are smooth curves. Validation is dots, one for each save (every
   1,000 steps), on 32 fixed clips. The gap between them tells you about overfitting.
5. **Ask what the number means for the ear.** A loss is not a sound. After each chart, say what you expect to hear.

## Chart 1: total loss

![Total loss](img/01-total-loss.png)

- **What you see:** a fast fall in the first 1,000 steps. A jump at step 8,000. A slow fall after.
- **What it means:** the fast fall is the model learning the basics: rough durations, loudness, spectrum. The jump is
  the adversarial term entering the total (lesson 5). It is expected.
- **Healthy:** falls fast, jumps once at 8,000, then falls again.
- **Red flag:** a `nan`. A rise that continues for thousands of steps outside the GAN start. A flat line from the
  start (the model is not learning, often a data bug).

Do not compare the total loss before and after step 8,000. They are sums of different terms.

## Chart 2: mel distance, train against validation

![Mel distance](img/02-mel-train-vs-validation.png)

Three lines:

- `mel` (blue): on training batches.
- `validation_teacher_forced_mel` (green): validation, with B reading recorded prosody.
- `validation_predicted_mel` (red): validation, with B reading its own prosody. **This is the closest number to real
  use.**

What v1 shows:

| Step | Train `mel` | Validation, predicted | Validation, teacher-forced |
|---:|---:|---:|---:|
| 8,000 | 0.427 | 0.488 | 0.368 |
| 10,000 | | 0.578 | 0.494 |
| 20,000 | 0.446 | 0.479 | 0.443 |
| 40,000 | 0.375 | 0.470 | 0.439 |
| 79,955 | 0.328 | 0.470 | 0.437 |

Three things to read:

1. **The plateau.** Validation predicted mel was 0.470 at step 40,000 and 0.470 at step 79,955. The best value was
   0.465 at step 47,000. The last 40,000 steps (about 4.5 hours and 5 USD) did not improve this number.
2. **The gap.** At the end, train is 0.328 and validation is 0.470. The training number keeps falling. The validation
   number does not. The model learns the training clips more than the language. This is mild overfitting.
3. **The GAN step.** All curves rise after step 8,000 and come back by step 20,000. The teacher-forced line never
   returns to its pre-GAN value (0.368). After the GAN starts, mel distance is no longer a pure quality score. The
   critics push the audio towards texture that the mel distance does not reward.

Lesson for the second run: stop at the plateau, and judge "better" by listening and by the sound measures, not by the
mel number alone.

## Chart 3: the schedules

![Learning rate and teacher forcing](img/03-schedules.png)

These curves are set by the recipe, not learned. Check them to confirm that the run did what you asked.

- `learning_rate`: warm-up to 3e-4 over 1,000 steps, then a slow decay to 0.000172.
- `teacher_fraction`: 1.0 to step 3,000, then down to 0 at step 10,000. The noise is the random draw per clip.

**Red flag:** a schedule that does not match the recipe. For example, in a fine-tune from step 79,955 the LR starts
at 57% of its peak, because the decay uses the absolute step. If you expected the full LR, this chart shows it.

## Chart 4: adversarial phase health

![GAN health](img/04-gan-health.png)

Lesson 5 explains this chart in detail. In short:

- Critic loss fell from 0.75 to 0.15. Adversarial loss rose from 0.4 to 0.77. The critics win more and more clearly.
- `gan_scale` peaked near 30 at step 10,000, then settled near 0.7 to 0.9.

**Healthy:** both losses settle to a level. `gan_scale` settles. No sudden spikes.

**Red flags:**

- Critic loss goes to almost 0 and stays: the critics win completely. The student gets no useful signal. Listen
  for metallic noise.
- Adversarial loss goes to almost 0: the student fools the critics. Often the critics broke. Listen for artefacts.
- `gan_scale` hits `--gan-scale-max` (2,000) and stays there: the adversarial gradient vanished.

v1 is in the "critics win clearly, but stable" state. It is a finding, not a failure.

## Chart 5: gradient norm

![Gradient norm](img/05-grad-norm.png)

- **What you see:** about 200 at the start. About 40 before step 8,000. A peak of about 190 near step 10,000. A slow
  fall to about 14.
- **What it means:** the gradient norm measures how hard the loss pushes the weights. It is high when the task changes
  (start, GAN start) and falls as the model settles.

**Finding:** the median gradient norm was above the clip limit (10) in every phase. The share of steps above 10 was
100% before step 40,000 and 98.9% after. So clipping was active on almost every step. With AdamW this mostly does not
hurt. But a real spike would not look different from a normal step. A higher clip (for example 50 or 100) would make
the clip a true spike guard. Test it as an A/B before you trust it.

**Red flags:** a sudden jump of 10 times or more that does not come back, then a `nan`. A norm that rises steadily for
thousands of steps.

## Chart 6: pauses

![Pause loss and accuracy](img/06-pause-overfit.png)

This is the clearest overfitting signal in v1.

- **Top panel:** the train `pause` loss fell from 0.16 to 0.004, on a log scale. That is 40 times smaller.
- **Bottom panel:** train `pause_accuracy` rose to almost 100%. Validation pause accuracy peaked at 0.963 near step
  5,000, then fell slowly to 0.930 at step 79,955.

The pause predictor learned where the pauses are **in the training clips**, not where an Arabic speaker pauses. On new
text, it gets about 1 in 14 pause decisions wrong. For the ear: missing breaths between phrases, or a pause in the
wrong place.

Causes to consider: the teacher's pauses are not consistent, so they cannot be learned in general; and 165 epochs is a
lot of repetition for a small yes-or-no task. Fixes to test: stop earlier, more data, or more dropout on the duration
predictor.

## Chart 7: pitch

![Pitch spread and error](img/07-pitch.png)

- `pitch_spread_ratio`: train about 0.98. Validation about 0.88 to 0.91. The predicted melody on new text moves about
  10% less than the teacher's.
- `pitch_error_semitones`: train about 0.8. Validation about 1.0. The error is under one semitone on average.

The train and validation lines separate after about step 20,000. That is the same overfitting pattern as chart 2, in
a smaller form.

For the ear: a flatter melody. The free fix at inference is `--pitch-range 1.1` (lesson 3).

## Chart 8: training speed

![Steps per second](img/08-speed.png)

- About 7.75 steps per second before step 8,000. About 2.6 after. The critics cost 3 times the time.
- A drop from about 2.6 to about 2.3 at step 49,000. That is the resume after the network failure (E5b). The second
  leg ran on a new container and was about 10% slower. A small blip near step 76,000 is the preemption.

**Red flag:** speed falls slowly over time in one leg (a memory leak or a slow disk). Speed far below these numbers on
the same GPU (check `nvidia-smi`, retro section 5 item 5).

## Chart 9: an alignment plot

![Alignment](img/09-alignment.png)

This chart is not from training. It is from `scripts/plot_alignments.py`. It shows one clip with the aligner's phoneme
boundaries. Lesson 8 explains how to read it.

## Comparing two runs

`scripts/plot_metrics.py` draws one run. To compare two runs, do not overlay their validation numbers blindly.
First check that both use the **same validation clips**. A new corpus has a new validation set, so its mel numbers
are on a different scale. Compare runs on the fixed eval set with real audio (lesson 9) instead.

The trackio dashboard (`scripts/trackio_feed.py`, Space `abdullah/tiny-voca-ar-tracker`) can show several runs on one
chart. It replays `metrics.jsonl` after a run. It is not live.

## Every field in `metrics.jsonl`

Each row is the mean of `--log-every 10` steps. Rows at a save also have the `validation_*` fields.

### Losses (lower is better)

`duration`, `pause`, `pitch`, `pitch_spread`, `voicing`, `energy`, `mel_head`, `stft`, `mel`: lesson 5.
`base_loss`: the weighted sum without the adversarial term. `loss`: the total.

### Adversarial (from step 8,000)

| Field | Meaning |
|---|---|
| `discriminator` | Critic loss. 0.5 = cannot tell. Near 0 = always right. |
| `adversarial` | Student's adversarial loss. 0.25 = fools the critics half the time. |
| `feature_matching` | Distance of the critics' inner layers, real against fake |
| `gan_scale` | The automatic factor on the adversarial term |

### Monitors (read these; they are not losses)

| Field | Meaning | v1 end, validation | Good direction |
|---|---|---:|---|
| `pitch_error_semitones` | Mean pitch error on voiced frames | 1.00 | lower |
| `pitch_spread_ratio` | Predicted pitch spread / recorded | 0.91 | 1.0 |
| `voicing_accuracy` | Share of frames with the right voicing | 0.961 | higher |
| `pause_accuracy` | Share of pause decisions right | 0.930 | higher |
| `pause_length_ratio` | Predicted pause frames / aligned pause frames | | 1.0 |
| `duration_length_ratio` | Predicted clip length / real length | 0.984 | 1.0 |
| `duration_length_error` | Mean absolute length error, as a share | | lower |
| `teacher_fraction` | Share of clips with recorded prosody | 0 | (schedule) |

### Run state

| Field | Meaning |
|---|---|
| `step`, `elapsed_seconds` | Where the run is |
| `steps_per_second` | Speed |
| `audio_seconds_per_second` | Seconds of audio trained on, per second of wall time |
| `learning_rate` | Current LR |
| `grad_norm` | Gradient norm before clipping |
| `frames`, `utterances` | Sum over the 10 steps in the row |

## Where to go next

- Lesson 8 explains the data and the alignment plot.
- Lesson 10 maps each red flag to a cause and a fix.
- The [metrics reference](metrics.md) explains how each field is computed, and what can fool it.
