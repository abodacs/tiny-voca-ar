# Retro: release v0.1.0 (2026-11-18)

What this covers: the overnight run that generated the corpus, trained v1, evaluated it and released it privately
on Hugging Face. Then the question Abdullah asked after listening: why only one voice, and why the voice sounds
slow and robotic. Every number below is measured unless it says *estimate*.

## 1. What shipped

| Item | Result |
|---|---|
| Model | `abdullah/tiny-voca-ar` (private, tag v0.1.0), 4,537,867 parameters, step 79,955, voice M2 |
| Dataset | `abdullah/tiny-voca-ar` (private, tag v0.1.0), 6,056 train + 123 validation clips, 12.1 h, 1.09 GB |
| Gates | WER 0.0532 (teacher 0.070), judge 1 99.13%, judge 2 98.87%, digits 67/67, H3 91/92 |
| Clean-venv check | 3 smoke sentences, WER 0, phone digits 10/10 |
| Money | 22.90 of 25 USD. Corpus 8.2, features and alignment 1.4, training 12.2 (two legs), dataset upload 0.03 |
| Listening pack | `work/listen-v0.1.0/index.html`, steps in [listening.md](../listening.md) |

The gates passed. That is the main lesson of this retro: **they measured whether the words and vowels were right,
not whether the voice sounds human.** Nothing in the pipeline could fail on "slow" or "robotic".

## 2. Why only one voice

1. **Consent and licence.** SILMA only clones a voice from a reference clip. A reference needs a speaker who agreed
   to it. The only studio voice found with a written consent and an open licence was the Arabic Speech Corpus
   talent (Halabi 2016, CC BY 4.0). The clip bundled with SILMA has an unknown speaker, so it was used only for
   the rehearsal.
2. **Budget.** At 48 sampling steps, one voice of about 12 h cost 8.2 USD. A second voice at the same size would
   have cost about 8 USD more, past the 25 USD cap with training included. Splitting the same hours over two voices
   halves the data for each.
3. **The checkpoint keeps two slots** (`F2`, `M2`) from upstream. Only `M2` is trained. `tiny-voca-speak` defaults
   to `--voice F2`, which makes noise. This is a trap for every user (see 4.3).

How to get a second voice, best first:

| Option | Cost | Caveat |
|---|---|---|
| Record a consenting speaker (for example a female voice), 30 to 60 min in a quiet room, read from the corpus text. Use 3 to 5 clips under 8 s, each with its exact diacritized transcript, as SILMA references | Recording time; corpus about 8 USD | Written consent that names voice cloning and avatar use |
| ClArTTS recordings: 12 h of real human speech, one male speaker, CC BY 4.0, made for TTS | 0 USD for audio (features about 1 USD) | Also male; Classical reading style; the same personality-rights question as ASC |
| A voice-design model with a licence that allows commercial output | Unknown | None was found in the bake-off (E9) |

Common Voice (CC0) is not an option for cloning: the donors agreed to speech recognition research, and Mozilla's
terms forbid trying to identify them.

## 3. Why it sounds slow and robotic

### 3.1 Slow: found and confirmed

| Measure | Value |
|---|---|
| Human ClArTTS narrator, same 4,934 corpus sentences | 13.5 phones/s (median, clip length) |
| Teacher (SILMA) in the corpus | 9.3 phones/s. Teacher clips are **1.45 times** as long as the human reading (p10 1.17, p90 1.73) |
| Student v1 on the eval set | 0.97 times the teacher's duration. It learned the teacher's pace exactly |

**Cause.** SILMA (F5-TTS) sets the length of a clip from character counts, in
`silma_tts/infer/utils_infer.py` lines 733-736:

```python
speed_frames_per_char = ref_audio_len / len(ref_text)
duration = ref_audio_len + int(speed_frames_per_char * len(gen_text) / speed)
```

Two things combine:

- Python's `len()` counts every haraka. The corpus text is fully diacritized, with a median of **1.68 times** the
  characters of the bare text.
- The reference clip was 14 s. SILMA cut it to 8 s and **re-transcribed the cut with its own ASR**, which writes no
  tashkeel. So the reference rate is in bare characters and the target length is in diacritized characters.

**A/B on the laptop** (`scripts/teacher_pace_test.py`, same 6 new sentences, seed and 48 steps; clips are in
`work/listen-v0.1.0/teacher-pace/`):

| Condition | phones/s | Mean WER | Notes |
|---|---:|---:|---|
| A. As the corpus was made: 14 s reference, speed 1.0 | 9.35 | 0.079 | Reproduces the corpus pace |
| B. Same reference, speed 1.5 | 14.25 | 0.248 | Too fast. Swallows the first words ("أهلا بك", "نعتذر عن") |
| C. 6.45 s ASC clip with its own diacritized transcript, speed 1.0 | 14.8 | 0.210 | Too fast for the same reason, and drops first words |
| D. 14 s reference, speed 1.25 | 11.7 | 0.095 | The best trade so far: 25% faster than the corpus, all first words kept, WER close to A |
| E. Short reference, length fixed from the phonemes at 12.5 phones/s | 13.45 | 0.144 | Human pace and clean on 5 short sentences. The long one broke (22.7 s, "جي جي جي"): SILMA splits long text into chunks and gives *each chunk* the whole `fix_duration`. Usable only with a per-chunk length |

So the corpus can be made faster by a setting, without new models. With 6 sentences each, the WER differences are
noise-sized, so E14 repeats this on 20 sentences, by ear and by WER. Pushing too far eats the start of the sentence.
My pick to try first: D (speed 1.25), or E with the length computed per chunk.

**Free fix for v0.1.0, no retraining:** `--speed 1.3` gives 13.6 phones/s, the human pace. Clips are in
`work/listen-v0.1.0/student-settings/` (`default`, `faster`, `faster-livelier`). Whisper heard all 6 sentences with WER 0 at every setting (`wer.json`), so the faster speed costs no
intelligibility on this sample.

### 3.2 Robotic: likely causes, most likely first

1. **The pace itself.** Even, stretched syllables at 9 to 10 phones/s sound mechanical. This part is fixed by 3.1.
2. **Synthetic on synthetic.** The student only heard the teacher. It copies the teacher's artifacts and averages
   them. An L1 or mel loss on many similar clips smooths the spectrum, which sounds muffled and buzzy.
3. **The model's sound head.** v2 makes the waveform from a pulse train and noise shaped by predicted filters, with
   no neural vocoder. That keeps a 4.5M model stable, but it has a "vocoded" colour by design. The GAN phase (MPD and
   MRD critics) reduces it. Nothing measures it yet.
4. **Flatter pitch.** On validation the predicted pitch moves about 10% less than the target
   (`pitch_spread_ratio` 0.87 to 0.91). On 12 eval clips the F0 spread is 1.69 semitones for the student, 1.81 for
   the teacher and 1.73 for the human ASC reference. The ASC talent is a flat newsreader voice to begin with.
5. **Deterministic rhythm.** The duration and pitch predictors give the same answer every time, with no
   sentence-level variety.
6. **Text style.** 80% of the clips are Classical book text, read in a reading style. The avatar needs
   conversational prosody.

## 4. Agent-environment retro

These are candidates for the setup that runs the agents, most severe first. Each says what happened and the edit that
fixes it.

### 4.1 No gate can fail on how the voice sounds (severe)

- **What happened:** all release gates passed while the voice is 45% slower than a human reading. The agent
  released without a listener and without any measure of pace or naturalness.
- **Fix:** in `scripts/run_evals.py`, report phones per second (trimmed), F0 spread in semitones, and a predicted MOS.
  In `scripts/release.py` `gates()`, add the gate: speaking rate between 11 and 15 phones/s. Add MOS as a reported
  number until it is calibrated against Abdullah's listening. Before it is used, check the licence of the MOS model
  (UTMOS, UTMOSv2, or DNSMOS/NISQA).
- **Fix:** in `experiments.md`, make H4 a pass-before-upload gate for anything client-facing. For the agent, add a
  rule: before spending a second training leg, put 10 clips in `work/listen-*` and write their path into the map,
  where Abdullah can check them in the morning.

### 4.2 A long Modal job died with the laptop's network (severe, cost 1 restart)

- **What happened:** `modal run` without `--detach`. A DNS loss at 10:35 stopped the remote app.
- **Fix, done:** memory note, and every usage line in the docstrings of `scripts/modal_train.py` and
  `scripts/modal_corpus.py` now says `modal run --detach`, so the command an agent copies is the safe one.

### 4.3 `tiny-voca-speak` defaults to the untrained voice (severe for users)

- **Fix:** store the trained voices in the checkpoint (for example `config.trained_speakers = ("M2",)`). In
  `src/tiny_voca/infer.py`, make the default `--voice` the first trained voice, and refuse an untrained one unless
  `--allow-untrained-voice` is given. Add a test in `tests/`.

### 4.4 Release code that ran for the first time at release (medium)

- **What happened:** `release.py stage` called `check_onnx.py` on exports that did not exist. `verify_release.sh`
  scoring crashed on an `av` version mismatch. The dry run caught both, but only because it was run by chance.
- **Fix:** add `tests/test_release_dry_run.py`. It builds a random tiny checkpoint, then runs `stage
  --allow-failed-gates` into a temporary folder and checks the files and the card (no `{{`). Move the Whisper
  scoring of a WAV into one helper (`tiny_voca.evaluate.transcribe_array`), so `run_evals.py`, `generate_audio.py`
  and `verify_release.sh` cannot drift apart.

### 4.5 No guardrail in the repo (medium)

- **What happened:** there is no CI and no pre-commit hook (`.github/` holds only `FUNDING.yml`). The test command is
  only in the README (`PYTHONPATH=src:tests python -m unittest discover -s tests`); `pytest` is not installed, and
  the agent tried it first.
- **Fix:** add `.github/workflows/tests.yml`, which runs the unittest command on CPU. Add a repo `AGENTS.md` of 5
  lines: the test command, `work/` is git-ignored scratch, the `--detach` rule, and pointers to `docs/experiments.md`
  and `docs/listening.md`.

### 4.6 The ledger got the wrong time after a preemption (low)

- **What happened:** after the restart, `modal_train.py` printed `seconds: 1692`, the life of the last container
  only. The real app time was 13,503 s.
- **Fix, done:** `main()` times the `train.remote(...)` call on the laptop (`wall_seconds`) and prints the ledger
  command with that time, scaled 13/11.

### 4.7 The teacher's preprocessing was a black box (medium, cost: the slow corpus)

- **What happened:** the reference cut, the ASR re-transcription, the 1 s of silence and the character-count
  duration were all inside SILMA. They were found only after release, by reading `utils_infer.py`.
- **Fix:** add a rule to `docs/experiments.md` (teacher section): *read the teacher's inference code before
  generating, and log the reference text it actually used and the duration it chose for every clip.* In
  `generate_audio.py`, add `phones_per_second` to each manifest row, and reject clips outside 10 to 16.

## 5. The next training run, faster

Measured on v1 (A10G, batch-frames 9000):

| Phase | Steps/s | Time |
|---|---:|---:|
| Before the GAN (0 to 8k) | 7.75 | 0.29 h |
| GAN warm-up (8k to 11k) | 2.58 | 0.32 h |
| 11k to 30k | 2.58 | 2.05 h |
| 30k to 80k | 2.43 | 5.72 h |

Validation predicted mel: 0.479 at 20k, 0.470 at 40k, **0.470 at 79,955**. The loss was flat after about 40k.

Steps, in order of payoff:

1. **Stop at the plateau.** Evaluate every 10k on the laptop (`scripts/eval_student.sh`, 2 min). Stop when the
   predicted mel improves less than 0.5% over 10k steps and the gates pass. On v1 that is about 40k steps, 3.6 h
   instead of 8.4 h, about 5 USD saved.
2. **Fine-tune; do not start from scratch** when the voice and front end stay the same. Start from v1
   (`--resume` from a copy, or a branch option). *Estimate:* 15 to 25k steps.
3. **Mixed precision.** `train.py` has no `autocast`. bf16 on the A10G (Ampere): *estimate* 1.3 to 2 times faster.
   Keep the STFT and iSTFT in float32.
4. **Make the GAN phase cheaper.** It is 3 times slower than the phase before it. Options: update the critics every
   second step, use one crop instead of two (`--crops 1`), or use fewer periods. Measure each one at 300 steps with
   `--max-seconds`.
5. **Profile before buying a bigger GPU.** Log `nvidia-smi --query-gpu=utilization.gpu` every 30 s inside the
   container. If the GPU is under 70% busy, the 2 CPUs are the bottleneck; raise `cpu=` before changing the GPU.
6. **Shorter clips.** A corpus at human pace has about 30% fewer frames for the same text, so each epoch costs about
   30% less. Corpus generation gets about 30% faster too.
7. **Always `--detach`.** Resume and preemption already work. They were tested twice in this run.

## 6. How to improve the quality: my view

Ranked by gain per dollar:

1. **Regenerate the corpus at human pace** (E14). Use a reference under 8 s with its exact diacritized transcript,
   and the winning setting from the A/B in 3.1. Rotate 3 to 5 ASC reference clips for prosody variety. Pick the
   clips by ear: lively, conversational. About 8 USD with the new GPU-seconds per clip; fewer frames make it cheaper.
2. **Add real speech of the same speaker.** The ASC recordings are the voice the teacher clones: about 4 h of the
   real talent (the train split before the diphone-coverage nonsense). Run them through `prepare` and `annotate`,
   then fine-tune on a mix: real ASC for timbre and rhythm, synthetic for numbers and domains. This is the strongest
   lever against "robotic". Real and synthetic clips of one voice are a known recipe for small distilled models.
3. **Best of N, not first pass.** Generate 2 seeds per sentence and keep the better clip by predicted MOS and WER,
   not just the first that passes. *Estimate:* about 1.6 times the corpus cost.
4. **Gates for sound** (4.1): speaking rate, F0 spread, predicted MOS, speaker similarity to the reference
   (WavLM or ECAPA speaker verification), loudness (LUFS) and edge silence.
5. **More conversational text.** Lower the Classical share from 80% to about 50%. Add written support dialogues,
   questions and short replies, which are what the avatar says.
6. **Model-side, after the data.** Weight the pitch-spread loss higher, so the 0.90 ratio moves towards 1.0. Add a
   small sentence-level prosody embedding, or noise in the duration and pitch predictors, for variety. Test explicit
   emphatic vowel allophones (tafkhim near ص ض ط ظ ق and in the name of God) as extra tokens. A 4.5M model may not
   learn the backing from context alone. Each is one A/B at 20k steps.
7. **Free now:** `--speed 1.3` and `--pitch-range 1.1 to 1.2` at inference, for v0.1.0 as it is.

## 7. Gaps, blind spots, unknown unknowns

**Known gaps:**

- No measure of naturalness, pace, loudness or speaker similarity (4.1).
- H4 (native listening) has not run. Nobody listened before release.
- The judges cannot hear shadda, emphatic consonants or ظ against ذ.
- The eval set has 43 sentences: one error moves WER by about 0.002 and digits by 1.5%.
- The front end reads a code as a quantity when words come between the carrier and the number:
  `رَقْمُ التَّحَقُّقِ الْخَاصُّ بِكَ هُوَ 739204` becomes سَبْعُمِئَة وَتِسْعَة وَثَلَاثُون أَلْف…. It needs a test
  and a rule.
- Whisper writes IBANs as `03.8.0.0…`, so the digit scorer under-counts. Normalize separators before scoring.
- The student repeats the teacher's errors (عِقْدٌ fails in both).

**Blind spots** (things not looked at):

- Browser speed and quality: ONNX in WASM and WebGPU on a low-end phone, and int8 quantization. None has been
  measured for v1.
- Long form: pauses between sentences, paragraph pitch reset, lists, a 2-minute answer.
- Names, foreign words and code-switching beyond the 4 eval cases.
- Loudness and edge silence across clips. The corpus has no LUFS normalization.
- How the output changes across runs: none, because it is deterministic. Every "مرحبا" is identical, and users
  notice that in a conversation.

**Unknown unknowns** (how to find them):

- Teacher behaviour: log everything the teacher decides (reference text used, duration, cut). The pace bug was
  invisible because it was not logged.
- Listener complaints: give 3 native listeners the pack and an open "what sounds wrong?" field, not only y/n.
  Classify the answers. New classes are the unknown unknowns.
- Compare with a human, not only with the teacher: every gate today compares student with teacher. Add one
  comparison with the human ClArTTS and ASC recordings (rate, F0 spread, MOS). The teacher can be wrong in ways
  student-teacher metrics never show.
- Legal: whether the ASC consent covers cloning for an avatar is unknown. Ask a lawyer or the corpus author before
  anything is public.

## 8. Hidden gems for small TTS, and how to use them in Arabic

| Gem | Why it works | In Arabic, here |
|---|---|---|
| Count phonemes, not characters, for the teacher's duration | F5 and E2-style teachers spread time per character; tashkeel inflates the count by 1.68 | Pass `fix_duration` = reference + phones / target rate, or bare-letter counts. Found in this retro |
| A short reference with an exact transcript | It skips the teacher's cut-and-ASR path, and the reference text matches the audio | The ASC transcripts are diacritized; pick clips under 8 s |
| Real speech of the reference speaker | The student hears real timbre and rhythm, not only the teacher's copy | ASC is the very speaker of M2: fine-tune on it |
| Rhythm from humans, timbre from the teacher | Durations are easy to align and carry most of the "natural" feel | Train the duration predictor on human-aligned ClArTTS or ASC durations |
| Best-of-N teacher sampling with a MOS predictor | It removes the worst takes, not only the failures | 2 seeds per sentence, keep the higher MOS with WER ≤ 0.15 |
| Loudness and silence normalization | The model stops spending capacity on level and silence | Trim edges to 0.1 s, normalize to −23 LUFS, before `prepare` |
| Pausal forms and phrase breaks | Arabic drops final short vowels at a pause (waqf); bookish full endings everywhere sound robotic | Already in the front end; extend it to commas, and test sentence-final lengthening |
| Inference controls | Speed and pitch range lift prosody at zero cost | `--speed 1.3 --pitch-range 1.15` |
| Explicit allophones for a tiny model | A small model cannot always infer vowel backing from context | Backed a/aː near emphatics and ق, and the heavy lam in الله |

## 9. Next experiments

| ID | What | Cost | Pass |
|---|---|---:|---|
| E14 | Teacher pace: D (speed 1.25), 1.15, and E with a per-chunk length, by ear and WER on 20 sentences | 0 (laptop) | 11 to 14 phones/s, WER no worse than A, no swallowed words |
| E15 | Sound gates in `run_evals.py` and `release.py` (rate, F0 spread, MOS, speaker similarity) | 0 | Numbers for v1, teacher and human ASC |
| E16 | Corpus v2 at human pace, 3 to 5 references, 50% conversational | about 7 USD | 12 h accepted, rate 11 to 15 |
| E17 | Fine-tune v1 on corpus v2 plus real ASC, bf16, stop at the plateau | about 3 USD | Gates pass, MOS above v1, H4 by Abdullah |

That totals about 10 USD, over the 2.10 USD left. This needs Abdullah's decision on more budget. Default: do E14
and E15 now, since they are free on the laptop, and wait for his word before E16.
