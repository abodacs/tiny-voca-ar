# Eval: failure types and how to find them (E24)

This file names each way the voice can fail. For each failure type, it tells you:

- how a script finds it (the detector),
- the limit that makes a clip fail (from the frozen sheets),
- what to listen for,
- how bad it is (severity).

Read it before you train. Use it when you score a model.

## Read this first: what is true now

- **No clip has an ear label yet.** `work/listen-v0.1.0/score_sheet.csv` has 153 rows. All 153 have an empty
  `ok (y/n)` cell. So this file gives no ear-confirmed bad clip.
- The examples below come from two sources:
  - **Measured.** A gate or a doc recorded the failure (for example, `docs/retro-2026-11-18-release-v0.1.0.md`).
  - **Flag only.** A detector flagged the clip in `work/evals/student-v1/results.jsonl`. Nobody listened to
    confirm it.
- **No detector is checked against ears yet.** Precision and recall are unknown for each type. The section
  "How to check a detector" tells you how to measure them.
- The limits come from `scripts/score_sheet_v3.json` (v3.2, frozen: one clip of corpus audio) and
  `scripts/release_gates.json` (v1, frozen: one model build). **Do not change these files here.** The sheet stays
  at v3.2 until the ear review of ق is done.

## The failure types

There are 9 types. Each type has a code (F1 to F9). Write the code in the score sheet.

Types F1 to F7 match the six words in the `problem` column of the listening pack:

| Pack word | Type |
|---|---|
| vowel | F1 |
| shadda | F2 |
| letter | F3 |
| number | F4 |
| rhythm | F5 or F6 |
| noise | F7 |

F8 and F9 have no pack word yet. For them, write the code in the `note` column.

### Severity

These are proposed severity levels. Abdullah decides. If he does not answer, use them as the default.

- **S1: blocks release.** The listener gets a wrong fact: a wrong number, a missing word, or a different voice.
- **S2: fix before the model goes public.** The word is wrong, but the meaning is often still clear: a vowel, a
  shadda or a letter.
- **S3: quality.** The words are correct, but the voice sounds bad: melody, pace or noise.

---

### F1. Wrong vowel (harakat)

- **What:** the model says a different short vowel from the one written. This includes case endings (ـُ ـَ ـِ,
  ـٌ ـً ـٍ).
- **Severity:** S2.
- **Detector:** the phone recogniser margin, `harakat.vowel_margins`. It is the `doubtful_vowels` field in
  `results.jsonl`. The label judge `harakat.label_fit` is the second detector.
- **Limits:**
  - `haraka_floor`: −1.0 by default, −6.5 for course and digit rows.
  - `gap_pf_max` = 0.2489 (label fit).
- **Known false alarms:** 3 in 89 clean clips. The −1.0 floor flags 56.6% of real human clips. So listen to a
  flag before you believe it.
- **Example (flag only):** `date-3`, with 2 doubtful vowels.
- **Listen for:** each vowel as written. The harakat pairs in pack section 3 must sound different.
- **Fixtures:** `wrong_vowel`, `label_misfit`.

### F2. Missing shadda

- **What:** the model does not hold a doubled consonant (الطُّلَّابُ, وُقِّعَ).
- **Severity:** S2.
- **Detector:** none. No judge hears shadda.
- **Listen for:** a short consonant where the text has a shadda.
- **Fixtures:** none.

### F3. Wrong letter

- **What:** the model mixes up the letters in these pairs: ظ/ذ, ص/س, ض/د and ط/ت. It can also say ق wrong.
- **Severity:** S2.
- **Detector:** none. The judges cannot tell these letters apart.
- **Listen for:** a plain letter where the text has an emphatic letter, or the opposite.
- **Fixtures:** none. Rows with many ق or ض stay held (`written_r3_hold/`).

### F4. Wrong number

- **What:** a digit is wrong, missing, extra or in the wrong order. This can be in a phone number, order id, code,
  IBAN, date, time or amount.
- **Severity:** S1.
- **Detector:** `digit_accuracy` in `summary.json`, and WER on the digit kinds.
- **Limit:** `digits_exact` = true. Every digit must be correct.
- **Known false alarm:** Whisper writes digits as numbers, but the text spells them out as words. This makes the
  WER high when the audio is correct.
- **Example (flag only):** `order_id-3` has WER 0.5 but digit accuracy 1.0. This is probably a Whisper spelling,
  not a wrong number.
- **Listen for:** each digit, in order. A date must sound like a date, and a time like a time.
- **Fixture:** `wrong_digit`.

### F5. Alignment drift (skipped, repeated or extra words)

- **What:** the speech gets out of step with the text. The model skips a word, says it twice, or adds a word.
- **Severity:** S1 for a skipped word. S2 for a repeated word.
- **Detector:** Whisper WER, and the deletions and insertions in it. `word_fails` counts the words that fail.
- **Limits:** `wer_max` = 0.15. `word_fails_max` = 3.
- **Known false alarm:** Whisper fails on 26.3% of human classical clips.
- **Example (flag only):** `code_switch-1`, WER 0.286.
- **Listen for:** each word, once, in order. Listen most carefully to the first word and the last word.
- **Fixtures:** `dropped_word`, `asr_mismatch`.

### F6. Flat prosody and wrong pace

- **What:** the voice has no melody, sounds like a robot, or reads too fast or too slow. A question (؟) does not
  rise.
- **Severity:** S3.
- **Detectors:** `scripts/sound_report.py`, which calls `tiny_voca.sound.sound_measures`:
  - `f0_spread_semitones` (melody),
  - `phones_per_second` (pace).
- **Limits:**
  - Release: pitch movement must be at least 0.8 of the teacher's (`f0_spread_share`).
  - Release: pace must be 11 to 15 phones/s. For voice 7003 it is 13 to 20.5.
  - Corpus: `pace_bands` for each block.
- **No detector yet:** for a question that does not rise.
- **Example (measured):** v0.1.0 failed the pace gate at 10.0 phones/s. The retro calls it "slow and robotic".
- **Listen for:** a flat or bored voice, a question that sounds like a statement, and the pace.
- **Fixtures:** `fast_take`, `slow_take`.

### F7. Noise (buzz, breath, clicks, pauses)

- **What:** a sound that is not speech, or a pause that is too long.
- **Severity:** S3. Clipping is S2.
- **Detectors:**
  - spectral flatness (buzz),
  - mid-clip silence,
  - clipping,
  - lead silence (`lead_silence_seconds`).
- **Limits:**
  - `buzz_max_flatness` = 0.45.
  - `mid_silence_max_s` = 0.8.
  - `clipped_max_ratio` = 0.001.
  - Release: lead silence of at least 0.05 s.
- **No detector yet:** for breath and clicks.
- **Examples (measured):**
  - v0.1.0 failed the lead silence gate (0.0 s).
  - Buzz in voiced sounds is a known fault (`docs/handoff-buzz-reduction.md`).
- **Listen for:** buzz, breath, clicks, long pauses, and a sentence that ends too soon.
- **Ear finding, 2026-11-27 (Abdullah, book read pilot, v1):** F7 is the most common fault, with a robotic sound.
  - The buzz detector **missed all of it**: the median spectral flatness was about 0.000 on all 50 clips, and
    the limit is 0.45.
  - Flatness rises with hiss (noise-like sound). This buzz is the opposite: voiced sound that is too regular
    (`docs/handoff-buzz-reduction.md`). So `buzz_max_flatness` cannot catch it.
  - **Candidate detector found (2026-11-27, local, not yet in code):** harmonicity of the 3.5–8 kHz band.
    Filter the clip to that band (Praat Hann band filter), then take the mean HNR (cc) of its voiced frames.
    Median, with the 10th and 90th percentiles:

    | Set | Clips | High-band HNR |
    |---|---|---|
    | v1 book pilot | 50 | 6.6 dB (5.7–7.2) |
    | v1 eval set | 43 | 6.4 dB (5.5–7.1) |
    | SILMA teacher (v1's teacher) | 43 | 6.8 dB (5.3–8.2) |
    | VoxCPM2 teacher (v2's teacher) | 40 | 3.7 dB (1.7–5.1) |
    | Human ASC | 40 | 4.2 dB (3.3–5.0) |

    - The v1 and human ranges do not overlap. The buzz is too much harmonic energy in the high band.
    - v1 copied it from SILMA. The v2 teacher is close to the human voice.
    - The measures for the whole band do **not** separate them: full-band HNR (15.5 against 15.0 dB), jitter,
      shimmer and spectral flatness.
    - Not yet checked against your labels clip by clip. Do that first when you label the pilot sheets.
- **Fixtures:** `buzz`, `mid_silence`, `clipping`.

### F8. Speaker drift (a different voice)

- **What:** the voice changes into a different person, in the whole clip or only in part of it.
- **Severity:** S1.
- **Detectors (partial):**
  - Median pitch against the reference voice (`f0_off`). Each clip gives one value.
  - `scripts/wsp_score.py` measures speaker cosine with resemblyzer. Each clip gives one value.
- **No detector yet:** for drift inside one clip. A windowed speaker-embedding check is not built. Default: do not
  add a new dependency for it now.
- **Limits:**
  - `f0_tolerance_ratio` = 0.2 around `f0_ref_hz` (7001: 119.3 Hz, 7003: 103.6 Hz).
- **Listen for:** a voice that does not sound like the reference speaker. In a long clip, compare the end with the
  start.
- **Fixture:** `wrong_voice`.

### F9. Long-form instability

- **What:** long text goes wrong. The voice mumbles, loops, speeds up, slows down, or stops early.
- **Severity:** S1 if words are lost. S3 if not.
- **Detector:** none yet. The eval set has three long cases. Their clips are `long-1` (36.0 s), `long-2` (27.0 s)
  and `long-3` (24.2 s). Each case gives one WER for the whole clip, so the WER cannot show where in the clip the
  error is.
- **Note:** the model splits input longer than `max_frames` (3000 frames, about 32 s). So a long-form test also
  tests the joins between the parts.
- **Listen for:** the last third of the clip, and each join.
- **Fixtures:** none.

---

## How to use this file

### 1. Score the model with the scripts

```bash
cd ~/personal/tiny-voca-ar
PYTHONPATH=src python scripts/run_evals.py --checkpoint runs/NAME/inference.pt --voice M2 \
    --output work/evals/student-NAME
PYTHONPATH=src python3 scripts/sound_report.py \
    --eval student=work/evals/student-NAME --eval teacher=work/evals/silma-asc48 --asc 40 \
    --output work/release/sound_report-NAME.json
```

Always use `--voice M2`. The default voice was never trained, and it makes noise.

### 2. Make the listening pack

```bash
PYTHONPATH=src python3 scripts/make_listening_pack.py \
    --checkpoint runs/NAME/inference.pt --tag NAME --student-evals work/evals/student-NAME
```

### 3. Listen first, then look at the numbers

1. Open the pack. Do not open `results.jsonl` or `summary.json` yet.
2. Listen to each clip.
3. In `score_sheet.csv`, put `y` or `n` in `ok (y/n)`.
4. For each `n`, give **one** type. Use the pack word, or write F8 or F9 in `note`. Also write the word you heard.
5. If a clip has two faults, use the one with the higher severity. Write the other in `note`.

You listen first so that the flags cannot change what you hear.

### 4. Check each detector against your ears

Do this for each type that has a detector (F1, F4, F5, F6, F7, F8):

1. Count three groups of clips:
   - **TP:** the detector flags the clip, and you marked `n` with this type.
   - **FP:** the detector flags the clip, but you marked `y`.
   - **FN:** you marked `n` with this type, but the detector did not flag the clip.
2. Calculate precision = TP / (TP + FP). This is how often a flag is right.
3. Calculate recall = TP / (TP + FN). This is how many of the real faults the detector finds.
4. Write the counts, not only the two numbers. With fewer than 10 faults, a percentage tells you little.
5. Put the result in the table below. Change "unchecked" to the date.

| Type | Detector | Precision | Recall | Checked |
|---|---|---|---|---|
| F1 | `doubtful_vowels` | | | unchecked |
| F4 | `digit_accuracy` | | | unchecked |
| F5 | WER, `word_fails` | | | unchecked |
| F6 | `f0_spread_semitones`, `phones_per_second` | | | unchecked |
| F7 | flatness, mid silence, lead silence | | | unchecked |
| F8 | `f0_off`, resemblyzer cosine | | | unchecked |

### 5. Test long-form (F9)

1. Write texts at 1×, 2× and 4× of the longest training clip (about 32 s, 64 s and 128 s). Join
   `data/text/written_r3_long/` passages to get them. These texts do not exist yet.
2. Render each text with the model.
3. Cut the WER up by sentence. Plot the WER against the position of the sentence in the clip.
4. Listen to the last third of each clip and to each join.
5. A rise in WER near the end, or a fault at a join, is an F9 fault.

### 6. Turn each real fault into a fixture

Use only faults you heard. Do not make fake bad audio, because the rule is to never edit speech audio.

1. Find the clip's row in `results.jsonl` and its sound measures.
2. Add one case to `tests/known_bad/gate_cases.json`. Give it a `name`, the gate that must reject it, and its
   `features`. Copy the shape of an existing case.
3. Run the tests:

   ```bash
   PYTHONPATH=src:tests python -m unittest discover -s tests
   ```

4. `tests/test_gate_self_test.py` must pass. Each bad case must fail only at the gate you named. Each good case
   must pass.

F2, F3 and F9 have no gate. A heard fault of these types becomes a row in a new listening pack, not a fixture.

## Before training v2: make the baseline

Do every step below **before** v2 training starts. Each step writes down a v1 result, so that v2 can be compared
with it later. If you skip a step, you cannot compare that part. Write each result in the E24 row of
`docs/experiments.md`, and tick its box.

### A. Fix the test, so v1 and v2 get the same test

- [ ] **A1. Record what the test uses.** Write down:
  - the git commit (`git rev-parse HEAD`),
  - the Whisper model (`--asr-model`, default `large-v3-turbo`),
  - the score sheet (v3.2),
  - the release gates (v1),
  - `FRONTEND_VERSION`.

  When you test v2, use the same values. If one of them must change, test v1 again with the new value.
- [ ] **A2. Make sure the eval set does not leak into the v2 corpus.**

  ```bash
  python3 scripts/leak_check.py data/text/corpus_v2_r3.jsonl   # must exit 0
  ```

  If an eval sentence is in the training text, v2 can memorize it, and its score then looks better than it is.
- [ ] **A3. Choose the v2 voice for the test.** v1 speaks as M2. v2 is trained on the narrators 7001 and 7003.
  The voices differ, so F6 (melody, pace) and F8 (voice) must be compared with each model's own reference voice.
  Do not compare them with each other. The words, digits and vowels (F1, F4, F5) can be compared directly.
  Default: 7001.

### B. Score v1 with the scripts

- [ ] **B1. Run v1 on the eval set.** `work/evals/student-v1` already exists. Run it again at the A1 commit, so
  that the numbers come from the same code:

  ```bash
  PYTHONPATH=src python scripts/run_evals.py --checkpoint work/release/runs/v1/inference.pt --voice M2 \
      --output work/evals/baseline-v1
  PYTHONPATH=src python3 scripts/sound_report.py \
      --eval student=work/evals/baseline-v1 --eval teacher=work/evals/silma-asc48 --asc 40 \
      --output work/release/sound_report-baseline-v1.json
  ```

- [ ] **B2. Score the v2 teacher (VoxCPM2, voice from A3) on the same 43 cases.** v2 learns from this teacher. If
  the teacher has a fault, v2 can copy it. This score tells you which v2 faults came from the teacher.
- [ ] **B4. Score v1 on the book test set** (`docs/plan-book-reading.md`, P2.4 and P2.5).
- [ ] **B3. Keep the baseline folders.** Do not overwrite `work/evals/baseline-v1` or its sound report.

### C. Listen to v1

- [ ] **C1. Label the v0.1.0 pack.** Follow "How to use this file", step 3. Every one of the 153 rows must get `y`
  or `n`, and every `n` must get a type.
- [ ] **C2. Count the faults for each type and each severity.** Write the counts in the E24 row. This is the
  baseline that v2 must beat.
- [ ] **C3. Check each detector.** Follow step 4. Fill in the precision and recall table.

### D. Long-form for v1

- [ ] **D1. Write the long-form texts** (1×, 2× and 4×, from step 5). Run `leak_check.py` on them too.
- [ ] **D2. Render them with v1 and score them.** Listen to the last third of each clip and to each join.
  Write the WER for each position in the E24 row.

### E. Fixtures

- [ ] **E1. Add each heard S1 or S2 fault as a fixture** (step 6). Run the tests. They must pass.

### F. Decide what "better" means, before v2 exists

Write the rule down now, before you hear v2. Then the v2 result cannot change the rule. Default rule:

- [ ] **F1.** v2 has **no more S1 faults** than v1 on the same 43 cases. Digits must all be correct
  (`digits_exact`).
- [ ] **F2.** v2 passes every gate in `release_gates.json` v1. The WER may be at most 0.02 worse than v1
  (`wer_margin`).
- [ ] **F3.** For F1, F5, F6 and F7, v2 has **fewer** ear-counted faults than v1, and no type gets worse.
- [ ] **F4.** Any v2 fault that the v2 teacher (B2) also has is counted as a teacher fault, not a student fault.
- [ ] **F5.** Abdullah listens to v1 and v2 side by side and decides.

### G. The gate

- [ ] **G1. All boxes from A1 to F5 are ticked.** Only then start v2 training.

## Decisions waiting on Abdullah

Each item has a default. If he does not answer, use the default.

1. **Severity levels (S1 to S3) above.** Default: use them as written.
2. **Add F8 and F9 to the pack's `problem` column** (in `make_listening_pack.py`). Default: no. Write them in
   `note`.
3. **Windowed speaker check for F8.** Default: not now. No new dependency.
4. **Second listener, for agreement between listeners.** Default: only Abdullah.
5. **Fake bad audio as fixtures.** Default: no. Use real faults only.
6. **The v2 voice for the test (A3).** Default: 7001.
7. **The "better" rule (F1 to F5).** Default: use it as written.
8. **Must all of A to F be done before v2 training starts?** Default: yes. Without the baseline, v1 and v2 cannot
   be compared.
