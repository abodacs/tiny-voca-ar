# Lesson 3: Inside the model

**Level:** beginner to intermediate. **Time:** 30 minutes.

After this lesson, you can:

- Follow one sentence through the model, part by part.
- Say what each part predicts and how many parameters it has.
- Say why the model has no neural vocoder, and what that costs.

The code is `src/tiny_voca/model.py`. The sizes are in `src/tiny_voca/config.py`. To print the parameter table
yourself, run `PYTHONPATH=src python3 -m tiny_voca.inspect`.

## The model in one sentence

The model is a **feed-forward transformer** with a **source-filter** waveform head. "Feed-forward" means it makes
all frames at once, not one after another. The design follows FastSpeech 2 (explicit durations and pitch) and DDSP
(a signal-processing synthesizer driven by a network).

## Follow one sentence through the model

Take the sentence كَتَبَ. The front end gives the tokens `<bos> k a t a b a . <eos>`.

### Part 1: the text encoder

Each token becomes a vector of 192 numbers (`channels: 192`). The model adds two more vectors: one for the stress
of the syllable and one for the voice (`F2` or `M2`). Then 4 transformer blocks (`encoder_layers: 4`) mix
information between the tokens.

```mermaid
flowchart LR
    T[tokens + stress + voice] --> E[Text encoder<br/>4 blocks]
    E --> H[one 192-number vector per token]
```

Each block has two halves:

- **Self-attention** with 4 heads (`heads: 4`). Each token looks at every other token. Positions use **rotary
  embeddings**, which encode the distance between tokens, not the absolute position. So a sentence longer than any
  training sentence still works.
- A **depthwise convolution** (kernel 7) and a small feed-forward layer (640 wide). The convolution looks at 3
  neighbours on each side. This helps with local effects, like a vowel next to an emphatic consonant.

Each half is wrapped in the same way: a **layer norm** first (it rescales the numbers to a stable range), then the
half, then the input is added back (a **residual** connection). This order is called **pre-norm**. It keeps deep
stacks stable from random weights.

Each block also uses **dropout** (`dropout: 0.1`). During training, it sets 10% of the values to zero at random. The
model cannot rely on any single value, so it learns more general patterns. Dropout is off during validation and
inference. More dropout is one lever against overfitting (lesson 7).

### Part 2: add the duration predictor

The **duration predictor** reads each token vector and predicts two numbers:

1. `log(1 + frames)`: how many frames the token lasts.
2. For a pause-capable token (`<bos>`, `<eos>`, punctuation, word boundary `<sp>`): is there a pause at all?

Why two outputs? A word boundary has no pause most of the time. One number would average "no pause" and "a long
pause" into a short pause everywhere. A yes-or-no output for presence avoids that.

```mermaid
flowchart LR
    T[tokens + stress + voice] --> E[Text encoder]
    E --> D[Duration predictor<br/>frames per token, pause yes/no]
```

During training, the model does not use its own durations. It uses the durations from the annotations (the
aligner). This is called **supervised durations**. During inference, the model uses its own predictions.

### Part 3: add the expansion

The **expansion** repeats each token vector by its number of frames. If `a` lasts 8 frames, its vector appears 8
times. Each copy also gets its position inside the token (start, middle, end). Now the model has one vector per
frame, not per token.

```mermaid
flowchart LR
    T[tokens + stress + voice] --> E[Text encoder]
    E --> D[Duration predictor]
    E --> X[Expand: repeat each token by its frames]
    D --> X
    X --> F[one vector per frame]
```

### Part 4: add frame transformer A and the prosody head

**Frame transformer A** has 2 blocks (`prosody_layers: 2`). It works on frames. Its head predicts three numbers
for each frame: pitch, voicing and energy. Together these are the **prosody**.

```mermaid
flowchart LR
    T[tokens + stress + voice] --> E[Text encoder]
    E --> D[Duration predictor]
    E --> X[Expand]
    D --> X
    X --> A[Frame transformer A<br/>2 blocks]
    A --> R[pitch, voicing, energy]
```

### Part 5: add frame transformer B

**Frame transformer B** has 5 blocks (`acoustic_layers: 5`). It is the biggest part. It reads the output of A and
the prosody, and it predicts the shape of the spectrum for each frame.

Before B reads the prosody, the prosody is made "hard": voicing becomes exactly 0 or 1, and pitch and energy are
clipped to a safe range (`hard_prosody` in `model.py`). This is the same thing B receives at inference.

```mermaid
flowchart LR
    T[tokens + stress + voice] --> E[Text encoder]
    E --> D[Duration predictor]
    E --> X[Expand]
    D --> X
    X --> A[Frame transformer A]
    A --> R[pitch, voicing, energy]
    A --> B[Frame transformer B<br/>5 blocks]
    R --> B
    B --> P[filter shape per frame]
```

### Part 6: add the source-filter head

The last part makes the waveform. It does not use a neural network for this. It uses classic signal processing:

1. A **pulse train** at the predicted pitch. This is a buzz with all the harmonics. It is the "source" for voiced
   sounds.
2. A **noise** signal. This is the source for breath and for س ش ف.
3. A **filter** for each source. Frame transformer B predicts the filter of each frame as a short list of numbers
   (a **cepstrum**). The filter shapes the buzz into a vowel, and the noise into a fricative.
4. The two filtered signals are added. The result is a 24 kHz waveform.

```mermaid
flowchart LR
    T[tokens + stress + voice] --> E[Text encoder]
    E --> D[Duration predictor]
    E --> X[Expand]
    D --> X
    X --> A[Frame transformer A]
    A --> R[pitch, voicing, energy]
    A --> B[Frame transformer B]
    R --> B
    B --> P[filter shapes]
    R --> O[pulse train at pitch + noise]
    O --> S[Filter the sources]
    P --> S
    S --> W[waveform, 24 kHz]
```

This is the full model.

## Why there is no neural vocoder

A neural vocoder (like HiFi-GAN) has millions of parameters. Its job is to make periodic waves from a spectrum.
A tiny network does this badly: the voice becomes buzzy or unstable.

The source-filter head moves the hard part out of the network. The oscillator makes the periodic wave exactly. The
network only predicts slow changes in the filter. That head has only 25,862 parameters.

The cost: the voice has a "vocoded" colour by design. Real vocal folds make pulses that are not perfect. The
adversarial phase (lesson 5) reduces this colour. It cannot remove it completely. The retro (section 3.2, cause 3)
lists this as a likely part of "robotic".

## Parameter table (measured)

From `python3 -m tiny_voca.inspect` on the current config:

| Part | Parameters | Share |
|---|---:|---:|
| Token, stress and voice embeddings | 17,280 | 0.4% |
| Text encoder (4 blocks) | 1,588,864 | 35.0% |
| Duration predictor | 123,906 | 2.7% |
| Frame transformer A + prosody head | 795,971 | 17.5% |
| Frame transformer B (5 blocks) | 1,985,984 | 43.8% |
| Source-filter head | 25,862 | 0.6% |
| **Total at inference** | **4,537,867** | |

Two parts exist only during training. They are not in the ONNX file:

| Training-only part | Parameters | Job |
|---|---:|---|
| Auxiliary mel head | 15,440 | Predicts the mel spectrogram from B's output. It gives B a direct target. |
| Waveform discriminators | 2,675,312 | The critics of the adversarial phase (lesson 5). |

`train.py` refuses to start if the inference model has more than 5,000,000 parameters.

## Inference controls

These settings change the audio at inference. They do not need retraining.

| Control | What it does | Free fix for v1 |
|---|---|---|
| `--speed` | Divides every predicted duration. 1.3 = 30% faster. | `--speed 1.3` gives 13.6 phones/s, the human pace. |
| `--pitch-shift` | Adds to log pitch. 0.058 is about one semitone. | |
| `--pitch-range` | Scales pitch movement around the sentence mean. Above 1 = livelier. | 1.1 to 1.2 |
| Voiced vowels | Every vowel frame is forced voiced. | On by default. It stops whispered vowels (lesson 10). |
| `pitch_jitter` | Small random pitch wobble, for a less perfect pulse. | In `synthesize()` only. Not a CLI flag yet. |

The model is **deterministic**. The same text, voice and settings give the same audio every time. Every "مرحبا"
is identical. The retro lists this as a blind spot for a conversational avatar.

## Where to go next

- Lesson 4 explains how training changes the 4.5 million numbers.
- Lesson 5 explains each loss, one for each prediction in this lesson.
