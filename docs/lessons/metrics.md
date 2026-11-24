# Metrics reference: every training and evaluation number, explained

**Level:** intermediate. **Time:** 45 minutes the first time. After that, a reference.

Lessons 5, 7 and 9 name the numbers. This page explains them: how each one is computed, its unit, which direction is
good, what v1 shows, and what can fool it. Every formula points to the code that computes it.

After this page, you can:

- Say how each training monitor is computed and what a healthy value is.
- Read the gap between the two validation mel numbers.
- Say how each evaluation score is computed, and what it cannot see.
- Avoid the six traps that caught this project.

## Five questions for any number

Ask these five questions before you trust a number:

1. **What does it compare?** Two things, always. For example, the predicted pitch and the recorded pitch.
2. **What is its unit?** Log-mel units, semitones, a share, a ratio, a log probability.
3. **Which direction is good?** Lower, higher, or near 1.0 (a ratio).
4. **How big is the noise?** How much does it move when nothing real changes?
5. **What can it not see?** Every judge is blind to something. Know what.

## Part 1: training numbers

The trainer writes one row to `metrics.jsonl` every `--log-every 10` steps. A row is the mean of those 10 steps. At
each save, the row also gets the `validation_*` fields. The code is `TrainingSystem.objective()` (`train.py` lines
96 to 103) and `validate()` (`train.py` line 240).

### Three kinds of training number

| Kind | Examples | What it is for |
|---|---|---|
| **Losses** | `mel`, `duration`, `pitch` | The optimizer makes these smaller. Lesson 5. |
| **Monitors** | `pitch_error_semitones`, `pause_accuracy` | Easy-to-read checks. The optimizer never sees them. |
| **Run state** | `grad_norm`, `learning_rate`, `steps_per_second` | Is the run healthy and fast? Lesson 7. |

A loss is shaped for the optimizer: smooth, on a log scale, weighted. A monitor is shaped for you: a share, a ratio,
or a unit you can hear (semitones). When a loss and its monitor disagree, trust the monitor for meaning and the loss
for the trend.

### Train rows and validation rows are not the same measurement

A train row and a validation row of the same name differ in three ways:

- **Different clips.** Validation clips are never trained on. `check_leakage()` refuses a run where a validation
  text is also a train text.
- **Different conditions.** Training uses a random oscillator phase (`random_phase=True`). Validation uses a fixed
  phase. Training rows after step 8,000 also include the adversarial phase.
- **Different averages.** A train row is 10 steps of random batches. A validation row is a fixed, balanced subset.

So do not compare a train value with a validation value as "the overfitting". Compare each one with itself over time.
A real overfitting sign is: train keeps improving while validation gets worse.

### The two validation mel numbers

`validate()` runs each validation batch twice:

| Field | The decoder gets | Answers |
|---|---|---|
| `validation_teacher_forced_mel` | The recorded prosody (durations, pitch, voicing, energy) | How good is the sound part, when the melody and rhythm are right? |
| `validation_predicted_mel` | The model's own predicted prosody | How good is the whole model, free-running? |

Both runs use the recorded durations and pitch for the oscillator. So both spectra line up in time with the
recording, and the mel distance is fair.

**The gap** (predicted minus teacher forced) is the cost of the model's own prosody predictions.

| v1 step | Teacher forced | Predicted | Gap |
|---:|---:|---:|---:|
| 1,000 | 0.477 | 0.667 | 0.190 |
| 8,000 | 0.368 | 0.488 | 0.120 |
| 79,955 | 0.437 | 0.470 | 0.033 |

How to read this table:

- The gap closed from 0.190 to 0.033. The prosody predictors learned most of what the teacher's prosody gives.
- The teacher-forced value **rose** after step 8,000 (0.368 to 0.437). This is the adversarial phase trading average
  accuracy for realism (lesson 5). It is expected.
- A gap that stops closing means the prosody predictors are the bottleneck. A gap that widens means they are getting
  worse.
- The same pair exists for `stft`: `validation_teacher_forced_stft` and `validation_predicted_stft`.

The unit is the mean absolute difference of log-mel values. 0.47 is not "47%". It is a distance on a log scale. Use it
only to compare runs with the same mel settings.

### Each monitor

The table gives v1 values at steps 1,000, 8,000 and 79,955. "Val" is validation. "Train" is the last train row.

#### `pitch_error_semitones`

- **Computed as:** mean of |predicted log pitch - recorded log pitch| over voiced frames, times 12 / ln 2
  (`SEMITONES`). The factor turns a natural-log difference into semitones.
- **Unit:** semitones. 1 semitone is about a 6% change in frequency. 12 semitones is one octave.
- **Good:** lower. Below 1 is good for speech. A listener notices about 1 to 2 semitones on a stressed syllable.
- **v1 val:** 1.19, 1.06, 1.00. Train end: 0.79.
- **Can fool you:** it is an average. A model that is 0.5 semitones off everywhere and a model that is right except
  for one 10-semitone jump can have the same value. The second one sounds broken. Listen to the worst clips.

#### `pitch_spread_ratio`

- **Computed as:** for each sentence with enough voiced frames, (standard deviation of predicted log pitch) / (standard
  deviation of recorded log pitch). Then the mean over sentences.
- **Unit:** a ratio.
- **Good:** near 1.0. Below 1 means the melody is too flat. Above 1 means it moves too much.
- **v1 val:** 0.83, 0.94, 0.91. Train end: 0.97.
- **Why it exists:** a model that minimises an average error predicts a flat, safe melody (lesson 5). `pitch_error`
  can improve while the voice gets more monotone. This ratio catches that.
- **Can fool you:** a ratio of 1.0 says the spread is right, not that the peaks are in the right places. Read it next
  to `pitch_error_semitones`.

#### `voicing_accuracy`

- **Computed as:** share of frames where (predicted voicing > 0) equals the recorded voiced flag.
- **Unit:** a share, 0 to 1.
- **Good:** higher.
- **v1 val:** 0.950, 0.962, 0.961. Train end: 0.979.
- **Can fool you:** most speech frames are voiced (about 0.84 in the teacher's clips, lesson 9). A model that always
  says "voiced" gets about 0.84 for free. So 0.96 is not "96% of the work done". Compare it with the voiced share.
  The errors are usually at the edges of voiced stretches, where a buzz or a cut-off sound comes from.

#### `pause_accuracy`

- **Computed as:** share of pause-capable tokens (lesson 3) where (predicted pause logit > 0) equals
  "the alignment found a pause here".
- **Unit:** a share.
- **Good:** higher.
- **v1 val:** 0.954, 0.961, 0.930. Train end: 0.998.
- **Read this one carefully.** At the end, train is 0.998 and validation is 0.930, and validation **fell** after step
  8,000. This is the one clear overfitting sign in v1: the model memorised where the training sentences pause. Pauses
  depend on meaning, and 11.7 hours of text cannot teach that well. More varied text is the likely fix. Listen for
  pauses in the wrong place on novel sentences.

#### `pause_length_ratio`

- **Computed as:** (sum of predicted frames on pause-capable tokens) / (sum of aligned pause frames), over the batch.
- **Unit:** a ratio.
- **Good:** near 1.0. Below 1 means pauses are too short. Above 1 means too long.
- **v1 val:** 0.88, 0.72, 1.03. Train end: 0.80.
- **Can fool you:** it is one ratio for the whole batch. Too-long pauses in some sentences and missing pauses in others
  can cancel out. Read it next to `pause_accuracy`.

#### `duration_length_ratio` and `duration_length_error`

- **Computed as:** for each clip, predicted total frames / real total frames. The ratio is the mean of that. The error
  is the mean of |predicted - real| / real.
- **Unit:** a ratio, and a share.
- **Good:** ratio near 1.0, error lower.
- **v1 val ratio:** 0.951, 0.963, 0.984. **v1 val error:** 0.060, 0.042, 0.048.
- **How they differ:** the ratio shows a bias (always too fast or always too slow). The error shows the size of the
  mistakes, in both directions. A ratio of 1.0 with an error of 0.10 means "right on average, but 10% off per clip".
- **Can fool you:** both compare with the **teacher's** length. v1 matched the teacher's length well (0.984). Its pace was
  still about 26% lower than the human narrator's. The teacher's roughly 45%-longer duration explains the gap. A
  training monitor can only tell you that the student copies the teacher. Lesson 9's pace measure compares with humans.

#### `duration` (validation)

The validation `duration` field is the duration loss itself: squared error on log(1 + frames) per token. v1 val:
0.064, 0.055, 0.058. It is the per-token view. `duration_length_error` is the per-clip view. A model can get each
token roughly right and still drift on whole clips, if the small errors all go the same way.

#### `teacher_fraction`

The share of clips in the batch that got the recorded prosody instead of the predicted prosody (teacher forcing,
lesson 4). It follows the schedule. It is not a quality number. v1 ends at 0.

### The run state numbers

Lesson 7 reads their charts. Here is what each one measures:

- `grad_norm`: the size of the whole gradient before clipping. It tells you how hard the step wants to push. A spike far
  above its usual range comes before a `nan` (lesson 10). v1 end: 14.1.
- `learning_rate`: the step size after warmup and decay. v1 end: 0.000172.
- `steps_per_second`: speed. It drops about 3 times at step 8,000 (the critics).
- `audio_seconds_per_second`: seconds of audio trained on, per second of wall time. Better than steps per second for
  comparing runs with different batch sizes. v1 end: 199.
- `base_loss` and `loss`: the weighted sum without and with the adversarial term (lesson 5). `loss` jumps at step
  8,000. That jump is the new term, not a failure.

## Part 2: evaluation numbers

Evaluation scores **free-running audio**: text in, waveform out, with the same settings a user has. Nothing from the
recording helps. The main scripts are `scripts/run_evals.py` (the 43-sentence eval set),
`src/tiny_voca/evaluate.py` (train, validation, test and novel sentences), `src/tiny_voca/sound.py` (how a clip
sounds) and `scripts/wsp_score.py` (speaker and transition checks).

### Words

#### WER (word error rate)

- **Computed as:** (substituted + deleted + inserted words) / words in the reference text. `jiwer` counts the edits.
  Whisper `large-v3-turbo`, language `ar`, beam 5, temperature 0, makes the transcript.
- **Both texts are normalised first** (`scoring_text`): tashkeel removed, hamza seats unified (أ إ آ to ا).
- **Unit:** a share. It can be **above 1**, because inserted words count. A babbled take of an acronym in corpus v2
  scored 7.4.
- **Worked example:** text "ذَهَبَ الْوَلَدُ إِلَى الْمَدْرَسَةِ" (4 words). Transcript "ذهب الولد الى مدرسة". One
  substitution (المدرسة to مدرسة). WER = 1 / 4 = 0.25.
- **Mean or median:** a few bad clips pull the mean up. VoxCPM2 in the teacher pilot had a mean of 0.053 and a median
  of 0. Report both. The median says "the usual clip", the mean says "how bad the bad ones are".
- **Cannot see:** any haraka. Some letter swaps Whisper "corrects" from context. Whisper's own spelling choices count
  as errors: numerals against spelled digits, Latin letter names ("QR"), foreign names. Human clips of classical text
  score above 0.15 on 26% of clips. So a WER line must come from human recordings, not from a guess.

#### `generated_wer` and `reference_wer` (`evaluate.py`)

For train, validation and test sentences there is a recording. `evaluate.py` runs Whisper on both: the student's clip
(`generated_wer`) and the teacher's recording of the same text (`reference_wer`). The reference value is the floor for
that sentence: the part of the error that comes from Whisper and the text, not from the student. Read the difference,
not the student value alone.

#### CER (character error rate)

The same formula, on characters instead of words. The corpus audit uses it on course rows (`audit_corpus_v2.py`),
where one wrong letter in a long word should not count as a whole wrong word. It is more sensitive and also more
sensitive to spelling conventions.

#### Digit accuracy

- **Computed as:** the digits the text says (numerals, and digit words such as خمسة) against the digits in Whisper's
  transcript, in order (`run_evals.digit_accuracy`). Only phone numbers and order ids.
- **Unit:** digits right / digits said. v1: 67 of 67.
- **Gate:** 100%. A wrong digit in a phone number is worse than a wrong word.
- **Trap:** in corpus v2 round 1, the digit gate read reference digits from numerals only. The texts spell numbers
  out, so the gate found no digits and never fired. A gate that cannot fail is not a gate. Test each gate with one
  bad clip.

#### Latin terms

The share of Latin-script terms (CO2, Python) that Whisper writes back. It is a floor: most misses are Whisper
spellings (حيدروجين), not wrong speech. 13 of 18 for both teachers in the pilot.

### Vowels and phones

#### Doubtful vowels (judge 1, `harakat.vowel_margins`)

- **Computed as:** the phoneme recogniser gives a log probability for each label in each frame. The forced alignment
  gives each written vowel a stretch of frames (plus one frame on each side). In that stretch:
  `margin = best log probability of the written vowel - best log probability of any rival vowel of the same length`.
  A vowel is **doubtful** when its margin is below `--min-vowel-margin` (default -1.0).
- **Unit:** the margin is a difference of natural-log probabilities. -1.0 means a rival vowel is about e = 2.7 times
  more likely than the written one.
- **Reported as:** doubtful vowels / all vowels. "99.13% of vowels agree" is 1 minus that share.
- **Vowel level and clip level are different numbers.** A real human (the ASC speaker, E11) has 1.51% doubtful
  vowels. On human ClArTTS recordings, 56.6% of clips have at least one doubtful vowel. So a clip gate "no doubtful
  vowel" rejects more than half of a real human's clips, even though almost every vowel passes.
- **Cannot see:** shadda (the recogniser has no label for it), ظ against ذ (merged), emphatic consonants (it hears ص as
  س on 74% of human ص). It also gave false alarms on digit-word runs (margins down to -5.9 on correct audio).

#### Judge 2 (`scripts/judge2.py`)

A Whisper-small fine-tuned to write full tashkeel. It compares short vowels letter by letter, on words whose letters
match the text. Words that do not line up are reported, not dropped. v1: 98.87% agreement. Its design differs from
judge 1, so its errors differ too. A vowel both judges flag is much more likely to be a real error.

#### Label fit (`harakat.label_fit`)

A third check, added in the corpus v2 audit. It asks: does the audio fit the **whole** phone string of its label, or
some other string better?

- `gap_pf`: (log-likelihood of the best free decoding - log-likelihood of the label) per frame. Near 0 when the audio
  says its label. Large when it says something else.
- `word_fails`: words where at least 3 phones and at least 60% of the phones are wrong. This catches a dropped word.
- `rival_gaps`: the same gap for other spellings, to ask which spelling the audio says.

It catches what WER and vowel margins both miss: a dropped word, a babbled take, a bare alif read without its ʔ.
Its thresholds come from human recordings (human p99 of `gap_pf` is 0.249).

#### Minimal pairs (H2 and H3)

92 words in 30 groups that differ only in their harakat (كَتَبَ, كُتِبَ, كُتُبٌ), each inside the same carrier sentence.
A case passes when the audio fits its own spelling better than every twin. The score is cases passed / cases. v1: 91
of 92. Only some cases are decidable by the recogniser at all (`harakat.decidable_share()`). The rest need a listener.

### How it sounds

`sound.py` computes these per clip. Reports give the median over clips.

| Measure | Computed as | Unit | Good |
|---|---|---|---|
| `phones_per_second` | Phonemes in the text / speech time. Edge silence is cut first: anything 35 dB below the peak. | phones/s | 11 to 15 (human readers) |
| `f0_spread_semitones` | Standard deviation of 12 × log2(f0 / median f0) over voiced frames (pYIN, 60 to 400 Hz) | semitones | At least 1.7. Too low is monotone. |
| `f0_median_hz` | Median pitch | Hz | Near the narrator's |
| `voiced_share` | Share of frames pYIN calls voiced | share | Near the human's |
| `speech_rms_dbfs` | RMS level of the speech part | dB below full scale | Consistent across clips |
| `lead_silence_seconds`, `trail_silence_seconds` | Silence before and after the speech | seconds | Near a human: 0.09 lead, 0.08 trail |

Two level units appear in reports. **dBFS** is a plain level: 0 is the loudest sample possible. **LUFS** is a loudness
that weights frequencies the way the ear does. The pilot matched clips to -23 LUFS before listening, so loudness does
not decide a listening test.

#### `mel_dtw` (`evaluate.py`)

The student's clip and the recording have different lengths. Dynamic time warping finds the best monotonic match of
their frames. `mel_dtw` is the mean absolute log-mel difference along that path. Lower is closer to the recording.
It ignores timing (the warp removes it), so read it next to `duration_ratio`.

#### Predicted MOS

A **mean opinion score** is a 1-to-5 naturalness rating by listeners. A **predicted** MOS is a model that guesses it:
UTMOS22 in the teacher pilot, DNSMOS in the corpus score sheet. Teacher pilot: VoxCPM2 2.61, Supertonic 3.57. Abdullah
picked VoxCPM2 by ear. So treat predicted MOS as a reported number, not a gate, until it agrees with your listening.

### Voice and stability

#### Speaker similarity

- **Computed as:** cosine similarity of two speaker embeddings (resemblyzer, 256 numbers each)
  (`corpus_v2_report.speaker_similarity`).
- **Unit:** -1 to 1. 1 means the same direction in "voice space".
- **Values here:** v1 against the narrator: 0.902. The same model with two different seeds: 0.9991.
- **The seed floor.** The two-seed value is the noise: how much the voice moves when nothing changes. The weight-space
  experiment (E19) required an edited model to stay within 0.02 of the floor against its base, and within 0.02 of the
  base's 0.902 against the narrator. The edited models scored about 0.86 against the narrator, and the gate caught
  it.
- **Cannot see:** pronunciation. Two clips with the same voice and different words still score high.

#### Spectral flux agreement (`wsp_score.flux_agreement`)

Spectral flux is how much the log-mel spectrum changes from one frame to the next. It is high at transitions between
phones. The agreement is the Pearson correlation of two clips' flux curves, frame by frame, over all frames and over
the top 10% (the transitions). Near 1 means the two clips change at the same moments. It compares an edited model
with its base, at the same seed.

#### Real-time factor (RTF)

Two conventions appear in this repo. Check which one before you compare:

- **Time per audio** (the teacher pilot): generation seconds / audio seconds. Lower is faster. Below 1 is faster than
  real time. VoxCPM2: 0.72 on an A10G.
- **Audio per time** (the student, E19): audio seconds / generation seconds. Higher is faster. v1: about 200 times
  real time.

### Corpus numbers

When the teacher makes a corpus, each clip passes or fails a frozen **score sheet** (`scripts/score_sheet_v*.json`).

- **Acceptance rate:** accepted clips / generated clips. Corpus v2 round 1: 49%. Round 2: 79%.
- **Failure buckets:** each rejected clip gets its first failed check (`asr_mismatch`, `pace_fast`,
  `haraka_mismatch`, and so on). The biggest bucket tells you what to fix first.
- **A very high rate is also a warning.** Above about 90%, check that the gates can fail at all.

## Part 3: comparing numbers

Lesson 9 gives the noise rules for the 43-sentence eval set. Four more rules:

1. **Find the floor first.** For each number, measure the same thing where nothing should change: two seeds of the
   same model, the teacher's recording, a human recording. A difference smaller than the floor is noise.
2. **Compare medians over clips.** Use at least 20 clips. Report the mean too, when the tail matters (WER, digits).
3. **Same settings.** Same eval set, same seed, same Whisper model, same normaliser, same score sheet version. The
   score sheet is frozen before a run for this reason.
4. **Look at the clips behind a change.** A WER drop of 0.012 is about 6 words. Read the 6 words.

## Part 4: six traps this project fell into

1. **The gate that never fired.** The corpus v2 digit gate found no digits, so it passed every clip. Test each gate
   with a clip that must fail.
2. **The single-metric inversion.** In E19, doubtful vowels improved (1.02% to 0.15%) while WER tripled. A model that
   mumbles gives the vowel judge less to doubt. Never accept a change on one number.
3. **Copying the teacher looks perfect.** Training monitors compare with the teacher. v1 matched the teacher's length
   (0.984). Its pace was still about 26% lower than a human narrator's. The teacher's roughly 45%-longer duration
   explains the gap. Some numbers must compare with humans.
4. **No gate on sound.** v0.1.0 passed every gate (digits, H3, WER) and still sounded slow. None of its gates could fail
   on pace. Every property you care about needs a number that can fail.
5. **Human calibration bounds noise. It does not set the line.** A vowel floor of -6.5 matched human recordings, and
   recovered 159 teacher clips. Abdullah's ears rejected most of them. The floor stayed at -1.0.
6. **Mixed units.** RTF with two conventions, WER above 1, mel distances that are not percentages. Read the unit before
   the value.

## Where to go next

- Lesson 7 shows these training numbers as charts.
- Lesson 9 gives the v1 evaluation results and the release gates.
- Lesson 10 maps a bad number to a cause and a fix.
