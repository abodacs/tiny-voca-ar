# Lesson 5: Every loss, and the adversarial phase

**Level:** intermediate. **Time:** 40 minutes.

After this lesson, you can:

- Name each loss in the total, what it measures and its weight.
- Say which losses carry most of the total.
- Say what the critics do, why the total loss jumps at step 8,000, and how `gan_scale` works.
- Say what a healthy adversarial phase looks like, and what v1 shows.

The code is `TrainingSystem.objective()` in `src/tiny_voca/train.py` and `src/tiny_voca/losses.py`.

## The total loss is a weighted sum

The trainer computes nine losses. It multiplies each by its weight and adds them. The weights are `WEIGHTS` in
`train.py`. You can change them with `--weights '{"mel": 5}'`.

| Loss | What it compares | How | Weight | v1 at step 1,000 | v1 at step 79,955 |
|---|---|---|---:|---:|---:|
| `duration` | Predicted and aligned frames per token | Squared error on log(1 + frames) | 1 | 0.095 | 0.048 |
| `pause` | Pause present or not, on pause-capable tokens | Binary cross-entropy | 1 | 0.164 | 0.0043 |
| `pitch` | Predicted and recorded log pitch | Absolute error. Untrusted frames count 10%. | 2 | 0.086 | 0.050 |
| `pitch_spread` | How much pitch moves in the sentence | Absolute error of the standard deviation | 2 | 0.019 | 0.0068 |
| `voicing` | Voiced or not, per frame | Binary cross-entropy | 1 | 0.122 | 0.049 |
| `energy` | Predicted and recorded energy | Absolute error | 1 | 0.221 | 0.105 |
| `mel_head` | Auxiliary mel head and the recorded mel | Absolute error | 2 | 0.190 | 0.114 |
| `stft` | The generated waveform's spectrum and the recording's | Multi-resolution STFT (3 sizes) | 2 | 1.129 | 0.950 |
| `mel` | The generated waveform's log-mel and the recording's | Absolute error | **10** | 0.477 | 0.328 |

### Which losses carry the total

Multiply each final value by its weight. At step 79,955:

- `mel`: 0.328 × 10 = 3.28
- `stft`: 0.950 × 2 = 1.90
- All other seven together: about 0.55

So `mel` and `stft` are about **90% of the non-adversarial loss**. The other losses are small numbers. A small number
does not mean "unimportant". The duration and pitch predictors decide the rhythm and the melody. But their loss
values will never dominate the total. Watch them on their own charts.

## Each loss, in plain words

### Duration and pause

`duration` uses log(1 + frames), not frames. A 2-frame error on a 4-frame consonant is big. A 2-frame error on a
40-frame pause is small. The log treats both fairly.

`duration` counts only tokens that have frames. `pause` is a separate yes-or-no for pause-capable tokens (lesson 3).

### Pitch and pitch spread

`pitch` is the absolute error of log pitch. The pitch tracker sometimes makes errors (octave jumps). Those frames are
marked "untrusted" by `continuous_pitch()` in `data.py`. They count only 10%.

`pitch_spread` exists because of a known effect. A model that minimises an average error predicts a contour that is
too flat. The safe guess is "near the middle". So the trainer also compares the spread (standard deviation) of
pitch in each sentence. This is the classic **global variance** correction.

The metric `pitch_spread_ratio` is predicted spread divided by recorded spread. 1.0 is perfect. v1 ended at 0.91 on
validation: its melody moves 9% less than the teacher's.

### The spectral losses: `stft` and `mel`

These compare the generated **waveform** with the recorded waveform. The waveform comes from the source-filter head.
So these losses train the whole model, from the encoder to the filters.

- `stft` uses three window sizes (512, 1,024 and 2,048 samples). A small window sees fast changes. A large window
  sees fine frequency detail. Each size adds a log-magnitude distance and a **spectral convergence** term.
- `mel` is the log-mel distance. It has the highest weight (10), because the mel scale matches the ear.

Both losses ignore **phase**: the exact position of each wave cycle. Two waveforms can sound the same and still
have very different samples. To make this real, the trainer starts the oscillator at a random phase
(`random_phase=True`). The model cannot learn one fixed phase.

### `mel_head`

The auxiliary mel head predicts the mel spectrogram straight from frame transformer B. It gives B a direct,
simple target. The waveform losses must pass through the filter maths first. The head is thrown away at export.

## The adversarial phase

The spectral losses have one weakness. They reward the **average** spectrum. Fine detail that varies from clip to
clip (breath, small noise, the texture of a voice) gets averaged away. The result sounds muffled and buzzy.

The fix is a **GAN** (generative adversarial network). It adds **critics** (also called discriminators). A critic
is a second network. It looks at short windows of audio and guesses: real (the teacher's clip) or fake (the
student's).

### The training game, step by step

Build it up in three parts.

First, the critic learns:

```mermaid
flowchart LR
    R[teacher window] --> C[Critic]
    F[student window] --> C
    C --> L[critic loss: say 1 for real, 0 for fake]
```

Then, add the student's reply. The student is now also trained to make the critic say "real":

```mermaid
flowchart LR
    R[teacher window] --> C[Critic]
    F[student window] --> C
    C --> L[critic loss]
    C --> A[adversarial loss: student wants 1 on fake]
```

Then, add **feature matching**. The critic's inner layers react to the real window in some pattern. The student is
also trained to cause the same pattern. This is a stable signal, even when the critic wins.

```mermaid
flowchart LR
    R[teacher window] --> C[Critic]
    F[student window] --> C
    C --> L[critic loss]
    C --> A[adversarial loss]
    C --> M[feature matching: inner layers alike]
```

### The critics in this repo

`Discriminators` in `losses.py` holds 8 critics:

- 5 **period critics** with periods 2, 3, 5, 7 and 11 samples. Each folds the waveform into rows of that length. It
  sees periodic structure: the pitch pulses.
- 3 **spectrogram critics** at the same 3 STFT sizes as the `stft` loss. They see texture in time and frequency.

The critics have 2,675,312 parameters. They are never exported.

Each step, the trainer takes `--crops 2` random windows of `--crop-samples 8192` samples (0.34 s) from each clip.
The critics see only these windows, not whole clips.

The loss form is **least squares** (LSGAN). The critic wants 1 on real and 0 on fake. The student wants 1 on fake.

### When it starts, and why the total loss jumps

The adversarial phase starts at `--gan-start 8000`. Before that, the student is too bad for a critic to teach it
anything. The critics would win at once.

At step 8,000, a new term enters the total. So the total loss jumps. In v1 it went from 7.3 at step 8,000 to about
41 at step 8,500. **This jump is expected. It is not a failure.**

![Total loss of the v1 run](img/01-total-loss.png)

Also expected: the spectral losses get a little worse after the start. The student now trades some average accuracy
for realism. Validation `mel` rose from 0.488 at step 8,000 to 0.578 at step 10,000. It came back to 0.479 at step
20,000.

### `gan_scale`: the automatic balance

Fixed weights do not work for the adversarial term. In an early test, its gradient at the waveform was under 1% of
the spectral gradient. It did nothing.

So the trainer measures both gradients at the waveform, inside the critic windows. Then it scales the adversarial
term so that its gradient is `--gan-ratio 0.7` times the spectral gradient. That factor is `gan_scale`.

- `--gan-ramp 3000`: the ratio rises from 0 to 0.7 over 3,000 steps. The critics need time to warm up.
- `--gan-scale-max 2000`: an upper limit on the factor.
- `--feature-matching 30`: the weight of feature matching inside the adversarial term.

![Critic loss, adversarial loss and gan_scale in v1](img/04-gan-health.png)

### What v1 shows

Read the top panel first:

- **Critic loss** (red) fell from 0.75 to 0.15.
- **Adversarial loss** (blue) rose from 0.4 to 0.77.

In least squares, a perfect stand-off is a critic loss near 0.5 and an adversarial loss near 0.25. That is the
point where the critic cannot tell real from fake. v1 moved steadily **away** from that point. The critics separated
real and fake windows more and more clearly over the run.

This is common in vocoder GANs, and the run was stable. But it carries a message: the critics can hear a difference
in almost every window. That fits the "vocoded colour" of the source-filter head (lesson 3). It is evidence for
cause 3 in the retro (section 3.2). It is not proof.

Now read the bottom panel:

- `gan_scale` rose to about 30 near step 10,000, then fell below 1 and stayed near 0.7 to 0.9.
- Early, the adversarial gradient was tiny, so the scale had to be large. Later, the critics became strong and their
  gradient grew, so the scale fell.

## The speed cost

The critics make each step about 3 times slower: 7.75 steps per second before step 8,000, about 2.5 after. Lesson
11 lists ways to make this phase cheaper.

## Where to go next

- Lesson 6 lists every flag in one table.
- Lesson 7 reads every chart of the v1 run.
- The [metrics reference](metrics.md) explains each training monitor and evaluation score in detail.
