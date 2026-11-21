# Lesson 9: Evaluation: what each number can and cannot tell you

**Level:** intermediate. **Time:** 35 minutes.

After this lesson, you can:

- Say what WER, the two judges, digit accuracy and the H gates measure.
- Read the sound measures (pace, pitch spread, level, silence).
- Say why v1 passed every gate and still sounds slow.
- Decide how big a difference must be before you trust it.

## Two kinds of numbers

- **Training monitors** (lesson 7) are computed on mel and pitch during training. They tell you whether training
  works. They do not tell you whether the voice is good.
- **Evaluation numbers** are computed on real synthesized audio, with the same settings a user has. This lesson is
  about these.

`scripts/eval_student.sh <checkpoint> <name>` runs the evaluation on the laptop for free, in about 2 minutes:

```bash
scripts/eval_student.sh work/release/runs/v1/inference.pt v1
```

It writes `work/evals/student-<name>` and `work/h3-<name>`.

## The eval set

43 sentences in 10 kinds: short, medium, long, numbers, phone, date, order id, question, Arabic names, code switch.
None is in the training corpus.

43 is small. One wrong word moves the WER by about 0.002. One wrong digit moves digit accuracy by 1.5%. Keep this in
mind for every comparison below.

## Words: WER

**Word error rate** (WER) = (substituted + deleted + inserted words) / words in the text. Whisper (`large-v3-turbo`,
language `ar`) transcribes the audio. Both the text and the transcript are normalised first (`scoring_text`): the
tashkeel is removed, and some letter forms are unified. So **WER cannot see a wrong haraka.**

| | WER |
|---|---:|
| Teacher (SILMA) on the eval set | 0.070 |
| Student v1, step 79,955 | 0.053 |
| Student, step 30,000 | 0.065 |

Gate: student WER no more than 2 points above the teacher.

## Vowels: the two judges and the H gates

### Judge 1

A phoneme recogniser (`wav2vec2-lv-60-espeak-cv-ft`, the same model as the aligner) scores each written vowel against
the other vowels. v1: 99.13% of vowels agree (teacher 98.98%).

### Judge 2

A second recogniser with a different design: a Whisper-small model fine-tuned to write full tashkeel
(`NightPrince/stt-arabic-whisper-finetuned-diactires`). v1: 98.87% (teacher 98.39%). It was trained on Quranic
recitation, so its letters can differ. Words that do not align are reported, not hidden.

Two judges of different design catch different errors. When both flag the same vowel, trust it more.

### The H gates (`docs/experiments.md`)

| Gate | Question | v1 |
|---|---|---|
| H1 | Does the front end turn text into the right phonemes? | Tests pass. 97.35% agreement with reference phonemes on 1,812 sentences. |
| H2 | Does the teacher say what the marks say? | SILMA 90 of 92 minimal pairs |
| H3 | Does the student say what the marks say? | 91 of 92 at step 79,955. 92 of 92 at step 30,000. |
| H4 | Does a native listener hear no wrong haraka? | **Not run before release.** |
| H5 | How good is automatic tashkeel on bare text? | Reported only |

A **minimal pair** is two words that differ only in the harakat: كَتَبَ, كُتِبَ, كُتُبٌ. For each, the audio must
match its own spelling better than its twin's. The one v1 failure is عِقْدٌ. The teacher fails it too. The student
copied the teacher's error.

### What the judges cannot hear

The recogniser has no labels for shadda, merges ظ with ذ, and has weak labels for emphatic consonants. So H2 and H3
say nothing about these. Only H4 (a human ear) covers them.

### The human ceiling

On real recordings of the ASC speaker, judge 1 agrees on 98.49% of vowels. The student's 99.13% is higher than the
real human. That does not mean the student is better than a human. It means the judge is not exact, and 99% is about
as high as this judge can measure. Differences below about 1 point are not meaningful with this judge.

## Digits

On phone numbers and order ids, Whisper's transcript is turned back into digits and compared with the text. v1: 67 of
67 (teacher 65 of 67). Gate: 100%.

Known gap: Whisper writes IBANs as `03.8.0.0...`. The scorer under-counts until the separators are normalised.

## Sound: the numbers added after v1

`src/tiny_voca/sound.py` and `scripts/sound_report.py` (E15) measure how a clip sounds.

| Measure | How | Student v1 | Teacher | Human ASC |
|---|---|---:|---:|---:|
| Phones per second | Phonemes / speech time (edge silence removed) | 10.0 | 9.63 | 11.56 |
| F0 spread (semitones) | Standard deviation of pitch around its median | 1.74 | 1.66 | 2.00 |
| Median F0 (Hz) | | 115.9 | 115.9 | 123.5 |
| Voiced share | | 0.87 | 0.84 | 0.81 |
| Speech level (dBFS) | RMS of the speech part | -14.0 | -14.9 | -14.8 |
| Lead silence (s) | Silence before speech | **0.00** | **0.00** | 0.09 |
| Trail silence (s) | Silence after speech | 0.38 | 0.35 | 0.08 |

(Medians over 43 eval clips; 40 for the human. The ClArTTS narrator, a different human, reads at 13.5 phones/s.)

How to read this table:

- **Pace:** the student is slower than both humans. It copied the teacher.
- **Pitch spread:** the student moves its pitch less than the human. This matches the `pitch_spread_ratio` of 0.91
  in lesson 7.
- **Lead silence of 0.00:** speech starts at the very first sample, for both the teacher and the student. A human
  clip has 0.09 s of silence first. Zero lead silence means the first phone may be cut, or starts with a click. It
  fits the "swallowed first words" seen in the pace A/B. Check this on the pilot teachers.
- **Trail silence:** the student keeps about 0.4 s of silence at the end. In a conversation that is a slow reply.

**Predicted MOS** (mean opinion score) estimates how natural a clip sounds, from 1 to 5. The pilot uses UTMOS22
through SpeechMOS (MIT). Treat it as a reported number until it is calibrated against Abdullah's listening.

## The release gates (`scripts/release.py`)

v0.1.0 had three gates: digits 100%, H3 at least 98%, WER within 2 points of the teacher. All passed.

**None of them can fail on how the voice sounds.** The voice was 45% slower than a human narrator and nothing
refused it. The pilot plan and the next release add: 11 to 15 phones/s, WER at most 0.053, Latin terms at least
95%, F0 spread at least 1.7 semitones, -23 LUFS.

## More steps are not always better

| Checkpoint | WER | H3 | Training time |
|---|---:|---:|---:|
| Step 30,000 | 0.065 | 92 / 92 | about 2.7 h |
| Step 79,955 | 0.053 | 91 / 92 | about 8.4 h |

The WER difference is 0.012: about 6 words in 43 sentences. The H3 difference is one word. With sets this small,
both differences are near the noise. The retro's rule: evaluate every 10,000 steps, and stop when the predicted mel
improves less than 0.5% in 10,000 steps and the gates pass.

## How big must a difference be?

Rough rules for this repo's eval set:

- WER: under 0.01 (5 words) is noise. Look at the words that changed, not the number.
- Judges: under 1 point is noise.
- H3: one pair is noise. A pattern (the same vowel type failing) is real.
- Sound measures: compare medians over at least 20 clips.
- Listening: the final judge. Use an A/B with the same sentences.

## The listening gate (H4)

`docs/listening.md` explains how to listen to the pack in `work/listen-v0.1.0/`. The retro adds a rule: give 3 native
listeners the pack and an open field, "what sounds wrong?". Group the answers. A new group is an unknown unknown.

## Where to go next

- Lesson 10 turns each bad number into a cause and a fix.
- The [metrics reference](metrics.md) gives the formula, unit and blind spots of each score on this page.
