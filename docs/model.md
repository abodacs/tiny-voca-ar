# Model and data

## Model

```mermaid
flowchart LR
    T[Text] --> P[Phonemes + stress]
    P --> E[Text encoder, 4 blocks]
    V[Voice] --> E
    E --> D[Duration predictor]
    E --> X[Repeat by duration]
    D --> X
    X --> A[Frame transformer A, 2 blocks]
    A --> R[Pitch, voicing, energy]
    R --> B[Frame transformer B, 5 blocks]
    A --> B
    B --> H[Filter parameters]
    R --> O[Pulse train + noise]
    O --> S[Source-filter synthesis]
    H --> S
    S --> W[Waveform]
```

The text encoder and the two frame-level transformers use pre-norm blocks with
rotary position embeddings (192 channels, 4 heads). Durations, pitch, voicing
and energy are predicted explicitly, as in FastSpeech 2.

The waveform is produced by a source-filter synthesizer instead of a neural
vocoder. A band-limited pulse train at the predicted pitch and a noise signal
are each shaped by a time-varying filter, whose cepstrum the network predicts
once per frame (hop 256 samples, 10.7 ms). This part has 25,862 parameters.

| Component | Parameters |
|---|---:|
| Embeddings (phoneme, stress, voice) | 16,704 |
| Text encoder | 1,588,864 |
| Duration and pause predictor | 123,906 |
| Frame transformer A, prosody head | 795,971 |
| Frame transformer B | 1,985,984 |
| Source-filter waveform head | 25,862 |
| Total at inference | 4,537,291 |

Two modules exist only during training: an auxiliary mel head (15,440
parameters) and the waveform discriminators (2,675,312).

## Voices

Two voice slots, named in `Config.speakers`. Both voices of the next model are male.

| Model | Slots | Trained voices |
|---|---|---|
| v0.1.0 (released, private) | `F2`, `M2` (the upstream layout) | `M2` only: the Arabic Speech Corpus speaker as SILMA rendered him. `F2` is untrained and makes noise. |
| Next (corpus v2) | `7001`, `7003` (the default since 2026-11-21) | Both. Two male VoxCPM2 voice-designed narrators: 7001 (median F0 ≈ 118.6 Hz) and 7003 (≈ 106.9 Hz, a faster reader). See `docs/dataset-card/release-v2.md`. |

A fine-tune from v0.1.0 (`--init-from ... --new-data`) renames the slots in order, `F2` -> `7001` and
`M2` -> `7003`, and records the mapping in `recipe.json` (`branched_from.voice_slots`). Feature files store the
slot number, so renaming keeps them readable. `infer.py` takes the voices from the checkpoint and, with no
`--voice`, uses the first trained one (`M2` for v0.1.0, `7001` otherwise).

## Data

v0.1.0 (corpus v1, E3 and E4 in `docs/experiments.md`): the audio is synthetic. SILMA TTS (`silma-ai/silma-tts`,
Apache-2.0 weights) read every sentence at 48 sampling steps in one voice, cloned from a 14-second clip of the
Arabic Speech Corpus speaker. SILMA's own normalizer and diacritizer were off, so it read exactly what the front
end reads.

| | Clips | Hours |
|---|---:|---:|
| Accepted by screening | 6,179 | 12.12 |
| Aligned, train | 5,968 | 11.67 (train + validation) |
| Aligned, validation | 122 | |

Text: 80% of accepted clips are human-diacritized ClArTTS transcripts (CC BY 4.0, Classical Arabic; text only).
17% are structured text written from templates (phone numbers, dates, order ids, one-time codes, IBANs, clock
times, amounts). The rest is conversation, questions, support phrases, names, drills, and 65 sentences from the
Arabic Speech Corpus. Screening per clip: Whisper large-v3-turbo WER 0.15 or less, the vowel judge on every vowel,
every digit right on digit kinds, and duration, rate and silence limits. 1,550 clips (20.1%) were rejected.

Next model (corpus v2, E16): VoxCPM2 audio only, two male narrators (7001, 7003) on every sentence. Round 2 is
published privately as `abdullah/tiny-voca-ar-v2`: 1,438 accepted clips, 2.26 h. Round 3 is planned toward 15 h
(`docs/plan-round3.md`).

Phoneme durations come from forced alignment with `facebook/wav2vec2-lv-60-espeak-cv-ft`, used only to label the
training data. The annotation format is described in [annotations-v3.md](annotations-v3.md).

## Training

Two phases: spectral losses only for the first 8,000 steps, then an added adversarial loss with multi-period and
multi-resolution discriminators (training only, 2,675,312 parameters). v0.1.0 trained from scratch for 79,955
steps on a Modal A10G, in two legs (E5, E5b), on the 5,968 train clips.

The next run fine-tunes from v0.1.0 on corpus v2 through `scripts/modal_train.py` (`--init-from`, `--new-data`,
`--annotations`; lesson 11). Validation now scores 122 clips by default (`--validation-size`, was 32).

## Evaluation

The fixed eval set (`tiny_voca.evalset`, 43 sentences of ten kinds), read by v0.1.0 and by the teacher in the
same voice (E6):

| Check | v0.1.0 | Teacher (SILMA) |
|---|---:|---:|
| Whisper large-v3-turbo WER, diacritics stripped | 0.053 | 0.070 |
| Judge 1: vowels heard as written | 99.13% | 98.98% |
| Judge 2: vowels agreeing with a diacritizing ASR | 98.87% | 98.39% |
| Digits heard back right | 67/67 | 65/67 |
| Harakat minimal pairs (H3 student, H2 teacher) | 91/92 | 90/92 |

Sound measures (`scripts/sound_report.py`, medians): pace 10.0 phones/s against 11.6 for the human speaker, and
speech starts at sample 0. Since 2026-11-21 `scripts/release.py` gates pace, pitch movement, level, lead silence
and skipped Latin terms; v0.1.0 would fail the pace and lead-silence gates. Eval case `short-3` is not clean for
v0.1.0: training row `written_v1-0005` contains it (`docs/plan-round3.md`, L4). H4, the native listening test, has
not run.

## Third-party components

Front end: rule-based, written for this project (no dizione, no eSpeak NG at inference). SILMA TTS (Apache-2.0,
v0.1.0 training audio), VoxCPM2 (corpus v2 audio), `facebook/wav2vec2-lv-60-espeak-cv-ft` (Apache-2.0, alignment
and judge 1), Whisper large-v3-turbo (MIT, screening and evaluation), ClArTTS transcripts and the Arabic Speech
Corpus (CC BY 4.0).

The design builds on FastSpeech 2, DDSP and the neural homomorphic vocoder,
and HiFi-GAN and UnivNet. No code or weights from these projects are used.
