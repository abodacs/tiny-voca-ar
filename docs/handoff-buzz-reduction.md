# Handoff: reduce the buzz in the model voice

Status: **scheduled before v2 training** (Abdullah, 2026-11-27, after hearing the v1 book pilot: buzz was the most
common fault). Measure it with the high-band harmonicity detector (`docs/eval.md`, F7: v1 6.5 dB against human 4.2
dB). Still ask Abdullah for the budget cap first, and **no Modal run without his go**.

Owner after handoff: one engineer. Reviewer and final judge: Abdullah (ears).

## Summary

- **Problem.** Some voiced sounds from the model have a buzzy, machine-like tone.
- **Cause (most likely).** The waveform head shapes a perfect pulse train with a smooth cepstrum. The pulse phase
  stays too clean. The current spectrogram critic cannot hear phase, so training does not push back.
- **Goal.** Reduce the buzz. Keep the model size, the speed and the word accuracy.
- **Method.** Two independent changes, each tested as an A/B against the current model:
  - Part A: stronger training critics. These change training only. The exported model does not change.
  - Part B: a new waveform head. This changes the exported model.
- **Order.** Do Part A first. Start Part B only if Part A does not remove the buzz.

## Before you start

Do each item. Tick each box.

- [ ] Read this file to the end. It takes about 10 minutes.
- [ ] Read `docs/plan-round3.md`, the section "Possible enhancement: less buzz in the model's voice".
- [ ] Read `docs/training.md`, from "Then train" to the end. It tells you how to run training on Modal.
- [ ] Read `src/tiny_voca/losses.py`, lines 66–130. These are the critics.
- [ ] Read `src/tiny_voca/model.py`, lines 118–240. This is the waveform head (`SourceFilter`).
- [ ] Get the next free experiment number. Open `docs/experiments.md`. Use the next number after the
  highest one listed. This file calls it **E-buzz**.
- [ ] Add one row for E-buzz to `docs/experiments.md`. Use status "planned".
- [ ] Ask Abdullah for the budget cap. Do not spend money before he gives it.

## Words used in this file

| Word | Meaning |
|---|---|
| Critic (discriminator) | A small network used only in training. It tries to tell real audio from model audio. |
| MPD | Multi-period discriminator. It looks at the waveform folded at periods 2, 3, 5, 7, 11. |
| MSD | Multi-scale discriminator (HiFi-GAN). It looks at the raw waveform at 1×, 2× and 4× down-sampling. |
| MRD | Multi-resolution spectrogram discriminator. Ours looks at STFT magnitude only. |
| Head | `SourceFilter` in `model.py`. It turns frame features into a waveform. |
| Arm | One version in an A/B test. Arm A is the current code. Arm B is the change. |
| Buzz meter | The measurement in "How to measure" below. |

## Rules (do not break these)

1. Do not edit, splice or add silence to speech audio. This applies to training data and to test clips.
2. Do not change the pace or pitch settings of voice 7003.
3. Run `python3 scripts/budget.py check <id> --cap <cap>` before each paid run.
4. Close each paid run with `python3 scripts/budget.py done <id> --gpu <gpu> --seconds <billed>`.
5. Give both arms the same start checkpoint, the same data, the same seed and the same number of steps.
6. One change per arm. If you change two things in one arm, you cannot know which one helped.
7. A number alone does not decide. Abdullah's ears decide.

## How to measure

Do this for every arm. Use the same eval sentences for every arm.

1. Render the eval set with the arm's checkpoint.
2. Measure word accuracy with `src/tiny_voca/evaluate.py` (Whisper WER).
3. Measure UTMOS (the quality score). The scorer code is in `scripts/modal_corpus_v2.py`.
4. Measure the buzz meter:
   - Take voiced frames only.
   - Keep the 1–4 kHz band only.
   - Calculate spectral flatness in that band.
   - Do the same for the teacher audio of the same sentences.
   - Record the gap: model flatness minus teacher flatness.

   Buzz is too little noise, so a buzzy voice has a **lower** flatness than the teacher. A smaller gap is better.

   Note: the corpus gate `buzz_max_flatness` (`scripts/score_sheet_v3.json`) measures the full band and flags
   clips that are too noisy. It is not this meter. Do not use it to judge this work.
5. Make a blind listening pack with arm A and arm B, same sentences, random order. Give it to Abdullah.

   Note: `scripts/regate_corpus_v2.py listen` makes packs of corpus clips, not of model output. Use its
   `listen_pack()` as a pattern, or write a small script that does the same for two arms.

An arm passes only if all of these are true:

- The buzz gap is smaller than in arm A.
- WER is not worse than arm A by more than 0.01.
- UTMOS is not lower than arm A.
- Abdullah prefers the arm, or hears no difference and the buzz gap is smaller.

## Part A: stronger critics (training only)

Time box: 2 working days for code and tests. Then one paid run per arm.

Do the steps in order. Each step is one change. Make one commit per step.

### A1. Add a phase-aware spectrogram critic

1. In `src/tiny_voca/losses.py`, copy `SpectrogramDiscriminator` to a new class `ComplexSpectrogramDiscriminator`.
2. In the new class, use the complex STFT, not `magnitude()`.
3. Stack the real part and the imaginary part as 2 input channels. Change the first `Conv2d` to take 2 channels.
4. Keep the other layers the same.
5. Add a test in `tests/test_model.py`. The test feeds a short random wave and checks the output shapes.

Done when: the test passes and the old tests still pass.

### A2. Add the HiFi-GAN MSD

1. In `src/tiny_voca/losses.py`, add a class `ScaleDiscriminator`. It uses 1-D convolutions on the raw waveform.
2. Use three instances: no pooling, average pool ×2, average pool ×4.
3. Return `(output, features)`, the same as the other critics. `generator_gan_loss` needs this form.
4. Add a shape test.

Done when: the test passes.

### A3. Make the critic set configurable

1. Add an argument to `Discriminators.__init__` that selects which critics to build.
2. Add a CLI flag to `src/tiny_voca/train.py`, for example `--critics mpd,mrd,mrd-complex,msd`.
3. The default must build the current set (`mpd,mrd`). Then old runs do not change.
4. Put the flag value into the recipe. Then `--resume` refuses a changed critic set.

Done when: a run with no flag gives the same critics as before.

### A4. Handle checkpoints with a different critic set

Problem: `--init-from` loads old critics with a strict `load_state_dict` (`train.py`, near line 432). A new critic
set fails to load, or new untrained critics send strong gradients at once.

1. Load the old critic weights that match. Leave the new critics fresh.
2. When a new critic is fresh, restart the GAN ramp (`--gan-ramp`) for the run.
3. Log which critics were loaded and which are new.

Done when: a branch from an old checkpoint with a new critic set starts and logs the list.

### A5. Optional: wider MPD and longer crops

Do these only after A1–A4 are tested.

- Wider MPD: change channels from `(1, 32, 96, 192, 384)` towards `(1, 32, 128, 512, 1024)`.
- Longer crops: change `--crop-samples` from 8192 to 16384.

Each one is its own arm.

### A6. Local smoke test (free)

Run the laptop trainer for a few hundred steps with `--gan-start 100` and the new critics
(command in `docs/training.md`, "For a smoke test on the laptop only").

Done when: the loss goes down, no `nan` appears, and the log shows the new critics.

Note: the laptop GPU can run out of memory in the adversarial phase. If it does, use a smaller `--batch-frames`.

### A7. Paid A/B run

1. Arm A: current critics. Arm B: add `mrd-complex` and `msd`.
2. Start both from the same checkpoint with `--init-from` and the same `--steps`.
3. Measure both arms (see "How to measure").
4. Write the result in the E-buzz row of `docs/experiments.md`.

Done when: the result row has the numbers and Abdullah's verdict.

**Stop here.** If Part A passes and Abdullah is happy, do not start Part B.

## Part B: new waveform head (changes the exported model)

Start Part B only if Part A did not remove the buzz, and Abdullah agrees.

Time box: 4 working days for code and tests.

This part borrows ideas from [nano-edge-tts](https://huggingface.co/drmhse/nano-edge-tts) (Apache-2.0). Do not
use its weights: they are English only. Read its `paper.pdf` first. It describes the same buzz and two fixes that
did not work.

### B1. Per-bin pulse gain and phase

1. In `SourceFilter`, add a second way to build `harmonic_response`: a gain and a phase rotation for each
   frequency bin, predicted by the linear head.
2. Keep the cepstrum way. Add a config field to choose between the two.
3. The default must stay the cepstrum. Then old checkpoints still load.

### B2. Shorter noise window

1. Add a config value for a noise window of about 5 ms (128 points at 24 kHz, hop 32).
2. Check the rule in `config.py` line 64: the window must be 4 × the hop, and the hop must divide 256.

### B3. Tests and export

1. Add tests in `tests/test_model.py` for both new options.
2. Run `tests/test_export.py`. The ONNX export must work with the new head.
3. Record the new parameter count. It must stay close to the current count. Ask Abdullah if it grows by more
   than 10%.

### B4. Paid A/B run

Same as A7. Arm A: the best result from Part A. Arm B: the new head.

Note: a new head changes model tensors. `load_compatible` keeps the matching weights and starts the new ones
fresh. Check its report in the log.

## When you are blocked

- If a step takes more than its time box, stop. Write down what blocks you. Ask Abdullah.
- If a test fails and you do not know why after 30 minutes, stop and ask.
- If a paid run will go over its cap, stop it. Do not raise the cap yourself.

## When you finish

- [ ] Every result is in the E-buzz row of `docs/experiments.md`.
- [ ] `docs/plan-round3.md` says which candidates were tested and what happened.
- [ ] All tests pass: `rtk test python3 -m pytest tests`. Check the test count in the output.
- [ ] Every paid run is closed in the budget ledger.
- [ ] Abdullah has the listening packs and has given a verdict.
