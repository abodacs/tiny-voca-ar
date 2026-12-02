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
  - **Measured.** A gate or a doc recorded the failure (for example, `docs/archive/retro-2026-11-18-release-v0.1.0.md`).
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
  - Buzz in voiced sounds is a known fault (`docs/training.md` §9).
- **Listen for:** buzz, breath, clicks, long pauses, and a sentence that ends too soon.
- **Ear finding, 2026-11-27 (Abdullah, book read pilot, v1):** F7 is the most common fault, with a robotic sound.
  - The buzz detector **missed all of it**: the median spectral flatness was about 0.000 on all 50 clips, and
    the limit is 0.45.
  - Flatness rises with hiss (noise-like sound). This buzz is the opposite: voiced sound that is too regular
    (`docs/training.md` §9). So `buzz_max_flatness` cannot catch it.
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
    | VoxCPM2 7001, round-3 validation (2026-12-02) | 96 | 3.8 dB (2.8–4.7) |
    | VoxCPM2 7003, round-3 validation (2026-12-02) | 106 | 9.0 dB (7.8–10.2) |
    | v2 arm A at step 14,000, 7001 / 7003 (X4) | 43 / 43 | 1.0 / 7.6 dB |

    - The value depends on the voice: VoxCPM2 7003 is 9.0 dB by itself. Compare each student voice with
      the same teacher voice.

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
PYTHONPATH=src python scripts/run_evals.py --checkpoint runs/NAME/inference.pt --voice <voice> \
    --output work/evals/student-NAME
PYTHONPATH=src python3 scripts/sound_report.py \
    --eval student=work/evals/student-NAME --eval teacher=work/evals/silma-asc48 --asc 40 \
    --output work/release/sound_report-NAME.json
```

`--voice` is required and the release pace gate reads it, so name the voice you are testing: `<voice>` is
`7001` or `7003` for a corpus-v2 checkpoint, `M2` for v0.1.0 (F2 was never trained on Arabic and is noise).
Never copy a voice name from another run's command line — read it off the checkpoint.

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

- [x] **A1. Record what the test uses.** Write down:
  - the git commit (`git rev-parse HEAD`),
  - the Whisper model (`--asr-model`, default `large-v3-turbo`),
  - the score sheet (v3.2),
  - the release gates (v1),
  - `FRONTEND_VERSION`.

  When you test v2, use the same values. If one of them must change, test v1 again with the new value.
- [x] **A2. Make sure the eval set does not leak into the v2 corpus.**

  ```bash
  python3 scripts/leak_check.py data/text/corpus_v2_r3.jsonl   # must exit 0
  ```

  If an eval sentence is in the training text, v2 can memorize it, and its score then looks better than it is.
- [x] **A3. Choose the v2 voice for the test.** v1 speaks as M2. v2 is trained on the narrators 7001 and 7003.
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

  `M2` is correct here and only here: it is the v0.1.0 checkpoint's trained voice. When B1 is repeated for the
  v2 checkpoint, the voice is `7001` (A3), not `M2`.

- [x] **B2. Score the v2 teacher (VoxCPM2, voice from A3) on the same 43 cases.** v2 learns from this teacher. If
  the teacher has a fault, v2 can copy it. This score tells you which v2 faults came from the teacher.
  **Done 2026-12-02 (X3, 0.04 USD).** `modal_corpus_v2.py --stage x3-teacher` rendered the 43 cases × 2 voices
  with the round-3 engine and settings (nano, continuation, 86 of 86 clips). Scored with
  `run_evals.py --audio` into `work/evals/teacher-voxcpm2-7001` and `-7003`; buzz and UTMOS in
  `work/evals/x3-teacher-buzz.json`. Both voices are scored; 7001 is the A3 voice.

  | Teacher | WER | Digits | Judge 1 agreement | High-band HNR | UTMOS |
  |---|---:|---:|---:|---:|---:|
  | VoxCPM2 7001 | 0.0298 | 67/67 | 0.9936 | 3.5 dB | 2.67 |
  | VoxCPM2 7003 | 0.0353 | 67/67 | 0.9922 | 8.7 dB | 2.59 |
- [ ] **B4. Score v1 on the book test set** (`docs/dataset.md §8`, P2.4 and P2.5).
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

- [x] **F1.** v2 has **no more S1 faults** than v1 on the same 43 cases. Digits must all be correct
  (`digits_exact`).
- [x] **F2.** v2 passes every gate in `release_gates.json` v1. The WER may be at most 0.02 worse than v1
  (`wer_margin`).
- [x] **F3.** For F1, F5, F6 and F7, v2 has **fewer** ear-counted faults than v1, and no type gets worse.
- [x] **F4.** Any v2 fault that the v2 teacher (B2) also has is counted as a teacher fault, not a student fault.
- [x] **F5.** Abdullah listens to v1 and v2 side by side and decides.

**Ticked 2026-12-01 (before any v2 audio):** A1, A2, A3 and F1–F5. The values are in the E24 row of
`docs/experiments.md`. Still open: B1, B4, C1–C3, D1–D2, E1.

**G1 broken 2026-12-02:** Abdullah heard the v2 packs (`work/listen-x4-*`, `work/listen-x5-*`) before C1. His C1
labels may now lean on what he heard in v2; note this beside any F3 or F5 comparison that uses them.

**How the overnight v2 run honours G1 (2026-12-01, Abdullah said "never block"):** v2 trains from scratch tonight
and the buzz A/B winner is picked by the measured part of the E26 rule. Nobody listens to v2 audio before C1 (the
153 v1 labels) is done, so the v1 labels cannot be biased by v2. If Abdullah's ears later prefer the other arm, the
loser's step-14,000 checkpoint is kept and can continue instead.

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

---

## Testing for free: CPU and browser

> Merged from `docs/testing.md` on 2026-12-01 (original kept in `docs/archive/`).

Everything here runs on a laptop with no GPU and costs nothing. Sections 1 and 2 work today. Sections 3 to 5 need
a trained checkpoint (v0.1.0 is released, see [experiments.md](experiments.md)).

### 1. The code

```bash
pip install -e . scipy jiwer librosa
PYTHONPATH=src:tests python -m unittest discover -s tests
```

About 200 tests, under a minute. The tests of the browser worker need `node` and are skipped without it. The suite
includes the known-bad gate fixtures (`tests/known_bad/gate_cases.json`) and the release-gate file check.

### 1b. Quality gates on every push

`.github/workflows/quality.yml` runs the suite plus both text gates on the 13 vocalized round-3 files. Run the same
gates locally before pushing (the two bare utility files `question.txt` and `service.txt` predate them):

```bash
mapfile -t FILES < <(find data/text/written_r3 -maxdepth 1 -name '*.txt' \
  ! -name 'question.txt' ! -name 'service.txt' | sort)
python scripts/check_written_r3.py "${FILES[@]}"
python scripts/scan_text_quality.py --strict "${FILES[@]}"
```

`scan_text_quality.py` without `--strict` is a report and always exits 0; `--strict` fails on typo/haraka hits.
Release thresholds live in `scripts/release_gates.json`, not in `scripts/release.py`; corpus thresholds live in
`scripts/score_sheet_v3.json`. A gate change must add or update a known-bad fixture in `tests/known_bad/`.

### 2. Harakat, without any model

The front end turns diacritized text into phonemes. Check a sentence by eye before blaming the voice:

```bash
PYTHONPATH=src python -c "
from tiny_voca.text import phonemize, needs_tashkeel
text = 'كَتَبَ الطَّالِبُ الدَّرْسَ. كُتِبَ الدَّرْسُ.'
print('needs tashkeel:', needs_tashkeel(text))
print(' '.join(phonemize(text).symbols))"
```

Expected:

```
needs tashkeel: False
<bos> k a t a b a <sp> tˤː aː l i b u <sp> dː a r s . k u t i b a <sp> dː a r s . <eos>
```

How to read it: `ː` after a consonant is a shadda, after a vowel a long vowel. `<sp>` is a word boundary. The last
word before a pause is in its pausal form (no final short vowel). A hamzat al-wasl inside a phrase is silent.

If a word is read wrong here, the fault is in the text or in the rules, and no amount of training fixes it. Add
the word to `tests/test_frontend.py` first, then fix `src/tiny_voca/text.py`.

### 3. The model on the CPU (PyTorch)

```bash
python -m tiny_voca.infer --checkpoint runs/NAME/inference.pt \
  --text "مَرْحَبًا! هَذَا نَمُوذَجٌ صَغِيرٌ." --output hello.wav
```

`--voice` is optional and defaults to the checkpoint's first trained voice. Naming a voice the checkpoint does
not have is an error, so `--voice F2` fails on a corpus-v2 checkpoint and `--voice 7001` fails on v0.1.0.
`--device` defaults to `cpu`. Use `--text-file` for long text. Upstream measured about 70 times real time on four
CPU threads for the same network; measure ours with step 4.

### 4. The model on the CPU (ONNX Runtime)

```bash
pip install onnx onnxruntime
python -m tiny_voca.export --checkpoint runs/NAME/inference.pt --output build/test.onnx --external-noise
python -m tiny_voca.export --checkpoint runs/NAME/inference.pt --output build/model.onnx
PYTHONPATH=src python scripts/check_onnx.py --checkpoint runs/NAME/inference.pt --onnx build/test.onnx --release build/model.onnx
```

The script compares the ONNX audio with PyTorch sample by sample, times the release file on the CPU and writes
audio to listen to. `build/model.json` is written next to the model; the browser needs it in step 5.

#### Optimized ONNX graph

Add `--optimized` to both export commands to write the faster graph. Then run the same check. The default graph does
not change: without the flag, the export of the v0.2.0 checkpoint is byte-identical to the released `onnx/model.onnx`.

Measured on 2026-12-02 with the v0.2.0 checkpoint (E31). The numbers show how much less time the optimized graph takes:

| Clip length | Chrome, ONNX Runtime Web 1.20.1, 1 thread | ONNX Runtime 1.32.0, 1 thread | ONNX Runtime 1.32.0, 4 threads |
|---|---:|---:|---:|
| under 1 s | 4% | 4% | not measurable |
| 5 s | 7% | 16% | 30% |
| 10 s | 10% | 25% | 40% |
| 21 s | 14% | 34% | 51% |
| 28 to 29 s | 16% | 44% | 53% |

- **Method.** The released graph, a second copy of it, and the optimized graph ran in random order in each round. The
  second copy is the control. It shows the noise of the test. Each number is a median of 11 to 25 rounds on an
  i7-11800H laptop.
- **Noise.** With 1 thread, the control is within 1% of the released graph, and within 3% at 28 s. With 4 threads, it
  is within 3% from 2 s up. Under 3 s, the 4-thread gain is inside the noise.
- **Audio.** With the same noise signal, 510 renderings (85 Arabic texts, both voices, three settings) have the same
  durations and the same length. The largest difference is 3.0e-7 of full scale, at most 1 step in 16-bit audio.
  170 renderings in Chrome give the same result.
- **Why it is faster.** It finds the token of each frame with a running count, and not with a comparison of every
  frame with every token. It also removes masks that are always true, and merges pairs of convolutions.
- **File size.** The file is only 0.1% smaller (21.36 MB against 21.39 MB). The gain is speed, not size.

### 5. The model in the browser

```bash
bash web/fetch_assets.sh --local build/model.onnx build/model.json
cd web/public && python3 -m http.server 8000
```

Open http://localhost:8000. No account, no server-side code: the page downloads Pyodide and ONNX Runtime Web from
a CDN (first visit only, then cached), runs `src/tiny_voca/text.py` as the phonemizer and the ONNX file as the
voice. Nothing typed leaves the machine.

Check, in this order:

1. The status line reaches "ready" and the browser console shows no error.
2. Each example button speaks. "Harakat" reads كَتَبَ, كُتِبَ and كُتُب: three different words must be heard.
3. Text with no tashkeel comes out as bare consonants and sounds broken. That is the current behaviour, on
   purpose: there is no diacritizer in the demo yet, and a broken sound is safer than a confident wrong reading.
4. A Latin-only text gives the message "tiny-voca-ar only reads Arabic for now."

After the weights are on Hugging Face, `bash web/fetch_assets.sh <account>/tiny-voca-ar` fetches them instead of
`--local`.

### 6. The site, measured (v0.2.0)

The site (`site/`) runs the released model in the browser. `site/proof/site_proof.mjs` makes the built site's own
worker read the 43 eval sentences and the 92 harakat sentences in both voices in headless Chromium. Then
`site/proof/score_site_proof.sh` scores those clips with the release checks. The commands are in the script header.

Result on 2026-12-02 (local build, v0.2.0 step 35,000; PyTorch release numbers in brackets):

| Voice | Digits | Harakat (H3) | Word error rate | Judge 1 | Speed |
|---|---|---|---|---|---|
| `7001` | 67/67 (67/67) | 90/92, misses شِعْرٌ, عِقْدٌ (90/92, the same words) | 0.034 (0.026) | 99.4% (99.9%) | 12.5× real time |
| `7003` | 67/67 (67/67) | 89/92 (91/92) | 0.041 (0.029) | 99.2% (99.6%) | 12.4× real time |

All 270 clips came back, with no error and no console error, and both voice buttons speak on the page. The browser
splits text into clauses with short pauses, and its noise is not seeded like the PyTorch run. These are the likely
causes of the higher word error rate (still inside the release margin of 0.02 over the teacher) and of the one-word
harakat move. Neither cause has been measured on its own yet. A one-word move is within the noise between
checkpoints (`docs/training.md` §6).

### What these tests do not tell you

They show that the pipeline runs and that the phonemes are right. Whether the voice is good enough for a client is
decided by the harakat gates H3 and H4 in [experiments.md](experiments.md): measured minimal pairs and a native
listener.

---

## Listening guide (copied into every listening pack)

> Merged from `docs/listening.md` on 2026-12-01 (original kept in `docs/archive/`).

<!-- listening-pack:start -->

This is the listening gate H4 in [experiments.md](experiments.md): a native speaker hears no wrong haraka in 100
sentences across the domains. The pack below has 153 clips for H4, every one in voice `M2`, plus the speed A/Bs:

| Section | Clips | What it is |
|---|---|---|
| 1. New sentences | 18 | Support phrases, questions, order ids, codes, phone, dates, clock, amount, IBAN, shadda, ظ/ذ, passive voice, one long sentence. None is in the training corpus or the eval set. |
| 2. Eval set | 43 pairs | The sentences behind the model card's numbers. Each has the student (this model) next to the teacher (SILMA, same voice), with what Whisper heard. |
| 3. Harakat pairs | 92 | Words that differ only in their vowels (كَتَبَ, كُتِبَ, كُتُبٌ ...). The judge failed one: عِقْدٌ. |
| 4. Speed A/Bs | 18 + 30 | The student at `--speed 1.3` (human pace) and with a wider pitch range, and the teacher at five paces. Why the voice is slow: [the retro](retro-2026-11-18-release-v0.1.0.md), section 3.1. |

### Step 1. Open the pack

The pack is already built in `work/listen-v0.1.0/`. Open it in the browser:

```bash
cd ~/personal/tiny-voca-ar
xdg-open work/listen-v0.1.0/index.html
```

Each row has the text and a play button. Section 2 has two buttons: the student and the teacher.

To play from the terminal instead (`q` skips to the next clip):

```bash
cd ~/personal/tiny-voca-ar/work/listen-v0.1.0
for f in new/*.wav; do echo "$f"; ffplay -nodisp -autoexit -loglevel quiet "$f"; done
```

The texts for the terminal are in `score_sheet.csv` (same order, column `file`).

### Step 2. Listen for these

1. **Vowels as written.** Fatha, damma and kasra on every letter, case endings included (ـُ ـَ ـِ, ـٌ ـً ـٍ).
   The harakat pairs in section 3 must each sound different.
2. **Shadda.** A doubled consonant is held longer (الطُّلَّابُ, وُقِّعَ). No automatic judge can hear this.
3. **Letters the judges cannot tell apart.** ظ against ذ, ص against س, ض against د, ط against ت.
4. **Numbers.** Every digit of the phone number, the order id, the code and the IBAN, in order. Dates and clock
   times read as dates and times, amounts as amounts.
5. **Questions.** Sentences ending in ؟ should rise or sound like a question.
6. **Sound.** Clicks, buzz, robotic tone, words swallowed at the end of a sentence, long pauses.
7. **Student against teacher (section 2).** Where the student sounds worse than the teacher, note it. Where both
   are wrong, the fault came from the teacher.

### Step 3. Write it down

Open `work/listen-v0.1.0/score_sheet.csv` in LibreOffice Calc or Google Sheets. It opens with Arabic shown
correctly. For each clip, put `y` or `n` in `ok (y/n)`. For each `n`, say which kind of problem (vowel, shadda,
letter, number, rhythm, noise) and write the word you heard.

H4 passes with zero uncorrected errors. Each error found becomes a test case, and is fixed in the front end, the
corpus or training before the model goes public.

### Step 4. Try your own sentence

The text must be fully diacritized. Text without tashkeel is refused (`needs_tashkeel`). For this v0.1.0
pack, pass `--voice M2`: omitting it picks the checkpoint's safe default, which for v0.1.0 is `M2` because the
`F2` slot was never trained on Arabic and makes noise. For a corpus-v2 checkpoint the voices are `7001` and
`7003`, and `M2` is rejected.

```bash
cd ~/personal/tiny-voca-ar
PYTHONPATH=src python3 -m tiny_voca.infer \
    --checkpoint work/release/verify/download/tiny-voca-ar.pt --voice M2 \
    --text "سَيَصِلُكَ الطَّلَبُ غَدًا قَبْلَ السَّاعَةِ 5:00 مَسَاءً." --output work/mine.wav
ffplay -nodisp -autoexit work/mine.wav
```

The model speaks slower than a person, because it learned the teacher's pace. `--speed 1.3` brings it to the
human pace (13.6 phones/s) with no loss in Whisper's word error rate on the test sentences; add
`--pitch-range 1.15` for a livelier pitch. Compare them in section 4a of the pack.

The command prints the phonemes it read, one line per sentence, so a wrong vowel can be traced to the text or
the front end. Useful options: `--speed 0.9` (slower), `--text-file my.txt` (a whole text, read sentence by
sentence).

### Step 5. Test it the way a user would (optional)

This downloads the tagged release from the private Hugging Face repo into a clean virtualenv and installs the
wheel shipped with it. Nothing from this checkout is used. Then it speaks the 3 sample sentences and Whisper
scores them:

```bash
cd ~/personal/tiny-voca-ar
scripts/verify_release.sh abdullah/tiny-voca-ar v0.1.0 work/release/verify
ffplay -nodisp -autoexit work/release/verify/phone.wav
cat work/release/verify/report.json
```

On 2026-11-18 it gave word error rate 0 on all three and 10 of 10 phone digits.

### Rebuild the pack

After a new checkpoint, or to change the new sentences (the `NEW` list in the script):

```bash
cd ~/personal/tiny-voca-ar
PYTHONPATH=src python3 scripts/make_listening_pack.py \
    --checkpoint work/release/runs/v1/inference.pt --tag v0.1.0
```

Section 1 is made fresh from the checkpoint, which takes about 10 seconds on the CPU. Sections 2 and 3 are copied
from the last `scripts/eval_student.sh` run (`work/evals/student-<name>`, `work/h3-<name>`). Point `--student-evals`
and `--h3` at the run that matches the checkpoint.

<!-- listening-pack:end -->
