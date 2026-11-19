# Lesson 10: Debugging and the glitch catalogue

**Level:** intermediate to advanced. **Time:** 45 minutes, then reference.

After this lesson, you can:

- Use one method to find the cause of any problem.
- Map a symptom (an error, a chart, a sound) to the stage that causes it.
- Fix the glitches that this project has already met.

## The method

Do these steps in order. Do not skip to a fix.

1. **Describe the symptom exactly.** "Robotic" is not exact. "The first word is cut on 4 of 18 clips" is exact. Name
   the clips.
2. **Find the stage.** Make the same sentence with the **teacher**. If the teacher has the problem, the student
   copied it: fix the data, not the training. If only the student has it, look at the training or the inference.
3. **Find the evidence.** Read the log, the chart, the manifest row, the alignment plot. Listen.
4. **Write one hypothesis.** "The lead silence is 0, so the first phone has no onset."
5. **Change one thing. Compare A against B** on the same sentences, with the same seed.
6. **Write a test** if the cause was in code. Each bug found becomes a test (rule of H4).

The second step saves the most time. In this project, most "student" problems were teacher or front-end problems.

```mermaid
flowchart TD
    S[Symptom in student audio] --> T{Same problem in the teacher clip?}
    T -->|yes| D[Data problem: teacher, screening, text]
    T -->|no| F{Same problem on plain words?}
    F -->|no, only dates or numbers| FE[Front end: text.py version, fingerprint]
    F -->|yes| TR{Visible in training charts?}
    TR -->|yes| R[Recipe: losses, overfitting, steps]
    TR -->|no| I[Inference: settings, voice, export, browser]
```

## Errors that stop training

These are real messages from `src/tiny_voca/train.py`.

| Message | Cause | Fix |
|---|---|---|
| `CUDA out of memory` | Batch too big for the GPU. Most often in the adversarial phase. | `--batch-frames 3000` on 6 GB. Or train on Modal. |
| `RuntimeError: The total norm ... is non-finite` | A gradient became `nan` or infinite. `error_if_nonfinite=True` stopped the run before a bad save. | Go back to the last good `step-*.pt`. Branch with a lower `--learning-rate`. Look for a bad clip in the batch. |
| `train/validation leakage; split by sentence/text_id across BOTH voices` | A validation text is also in training | Fix the split. Never turn the check off. |
| `train and validation manifests come from different annotation runs` | You mixed two `annotate` outputs | Use both files from one annotation folder |
| `durations do not sum to the acoustic frame count` | Annotations and features do not match | Run `annotate` again on these features |
| `output directory is not empty; use --resume or a new directory` | The folder has an old run | New folder, or `--resume` |
| `resume recipe or dataset mismatch` | A flag or the data changed since the run started | Same flags for `--resume`. For a change, use `--init-from`. |
| `checkpoint was trained with a different front end or annotation run` | `text.py` or the annotations changed | `--init-from` with `--new-data` |
| `checkpoint was trained with a different model configuration` | A `Config` field changed | Train from scratch, or restore the config |
| `cannot branch: X changed shape` | A tensor got smaller or changed rank | Not supported. Train from scratch. |
| `checkpoint already reached requested total steps` | `--steps` is not above the checkpoint's step | With `--init-from` the step counter continues. Set `--steps` to old step + new steps. |
| `inference parameter budget exceeded` | The model is over 5M parameters | Make the config smaller |
| `the cloud budget deadline has passed` | The deadline file is in the past | New reservation (`scripts/budget.py`) |

## Modal and budget failures

| Symptom | Cause | Fix |
|---|---|---|
| The run stopped when the laptop lost its network (seen, E5) | `modal run` without `--detach` | Always `modal run --detach`. Resume: the wrapper resumes when `last.pt` exists. |
| The container restarted in the middle (seen, E5b, step 76,060) | **Preemption**: Modal moved the job | Nothing. The wrapper resumes from `last.pt`. You lose at most 1,000 steps. |
| The ledger shows a short time after a preemption (seen) | The container time counts only the last container | Use the `wall_seconds` the wrapper prints |
| `budget.py check` refuses | Spend plus the cap would pass 25 USD | A budget decision, not a code fix |
| The run stops early with time left | `--max-seconds` was lowered to fit `--cap` | Read the "max-seconds lowered" line; raise the cap on purpose |
| A new run continues an old one | Same `--name`, and `last.pt` exists | New `--name` for every new run |

## Chart symptoms

| Chart symptom | Likely cause | Check | Fix |
|---|---|---|---|
| Loss flat from step 0 | No learning: wrong data, LR 0, or frozen weights | `learning_rate` chart; a `--subset 8` run | Fix the data path or the LR |
| Loss jumps at 8,000 | The adversarial term starts | `gan_scale` appears | None. Expected. |
| Loss jumps at another step and stays | A bad clip, or LR too high | Find the step; look at the batch | Lower LR; remove the clip |
| `nan` | Explosion | `grad_norm` before it | Last good checkpoint, lower LR |
| Train falls, validation flat or up | Overfitting or plateau | Chart 2, chart 6 | Stop; more data; more dropout |
| Validation noisy, jumps up and down | Only 32 validation clips | | `--validation-size 122` |
| Critic loss near 0 for a long time | Critics win completely | Chart 4 | Listen first. `--gan-ratio` changes the student's side only. No flag slows the critics today; that needs a code change (for example, a critic update every second step). |
| `gan_scale` stuck at 2,000 | The adversarial gradient vanished | Chart 4 | Check the critic crops and the GAN settings |
| Speed drops in the middle | New container, slow disk, CPU bound | `steps_per_second` | `nvidia-smi` utilisation; raise `cpu=` in `modal_train.py` |
| `duration_length_ratio` far from 1 | Duration predictor wrong | Validation monitor | Check the alignment plots |

### The memorisation check

If you do not know whether the model can learn at all, use `--subset 8`. The model trains on 8 clips. In a few
thousand steps, the training loss must fall very low, and the audio of those 8 clips must sound close to the
originals. If it does not, the bug is in the data or the code, not in the amount of data.

## Sound symptoms: the catalogue

Each row is a real or likely glitch in this project. "Seen" means it happened here.

| You hear | Stage | Cause | How to confirm | Fix |
|---|---|---|---|---|
| Slow, even, stretched speech (seen, v1) | Teacher | SILMA set length from diacritized character counts | phones/s: student 10.0, human 13.5 | Fix the teacher's length; inference `--speed 1.3` for v1 |
| The first word is swallowed (seen, pace A/B) | Teacher | Speed too high, or no lead silence | Lead silence 0.00 s; compare with the text | Lower speed; pad 0.1 s of silence before `prepare` |
| A word repeats in a loop, "جي جي جي" (seen, pace A/B E) | Teacher | SILMA gave each text chunk the whole fixed duration | Long sentence only; clip much too long | Length per chunk, not per sentence |
| A vowel is whispered (seen, early runs) | Data + model | Pitch tracker missed creaky vowels; voicing predictor learned to drop vowels | Dotted pitch over vowels in the alignment plot | Voiced-vowel targets (default) and forced voiced vowels at inference |
| Confident wrong words, only on dates or codes (seen, session 13) | Front end | Browser used front end v1, model trained on v2 | Compare `frontend_fingerprint()` with the checkpoint | Copy the right `text.py`; bump the cache `VERSION` in `worker.js` |
| Noise instead of speech (seen) | Inference | `--voice F2`, the untrained voice slot | Try `--voice M2` | Use `M2`. Retro 4.3 asks for a safe default. |
| A wrong vowel, same as the teacher (seen: عِقْدٌ) | Teacher | The teacher falls back to the common twin word | The teacher clip has the same error | Remove such clips; minimal-pair screening |
| A Latin term is missing (known) | Front end | `phonemize()` drops Latin without an error | The phonemes of the sentence | Arabic alias in the text, then a front-end rule |
| A number read as a quantity (known) | Front end | Words between the carrier and the number, `رَقْمُ التَّحَقُّقِ الْخَاصُّ بِكَ هُوَ 739204` | The spoken text from `normalize_text` | A rule and a test in `text.py` |
| Flat melody (seen, mild) | Model | Regression to the mean; `pitch_spread_ratio` 0.91 | Chart 7; F0 spread 1.74 against 2.0 | `--pitch-range 1.1`; higher `pitch_spread` weight |
| Buzzy or "vocoded" colour (seen) | Model | Source-filter head; perfect pulses | Critics win (chart 4) | GAN tuning; real speech in the data; `pitch_jitter` |
| Muffled, smooth sound | Training | Spectral losses average the detail; GAN too weak | Compare before and after step 8,000 | Keep the GAN on; check `gan_scale` |
| Metallic ringing, chirps | Training | GAN too strong, or critics broken | Chart 4 for spikes | Lower `--gan-ratio`; go back a checkpoint |
| Pause in the wrong place, or no breath | Model | Pause predictor overfit (chart 6) | `validation_pause_accuracy` 0.93 | Stop earlier; more varied data |
| Long silence after the last word | Teacher + model | Teacher trail silence 0.35 s, copied | Trail silence measure | Trim edges to 0.1 s before `prepare` |
| Every "مرحبا" is identical | Model design | Deterministic synthesis | Synthesize twice | Prosody noise or a sentence embedding (future) |
| Click at the start or end | Data or export | No fade at the edges | Look at the waveform start | Short fade-in and fade-out |
| Browser audio differs from Python | Export or browser | ONNX mismatch, stale cache, or front end | `scripts/check_onnx.py`; the fingerprint check | Re-export; bump `VERSION` |

## Data symptoms

| Symptom | Cause | Fix |
|---|---|---|
| Rejection rate over 10% | Whisper misreads rare words, or the teacher is bad | Read `review.jsonl`. Group the reasons. Fix the biggest group. |
| Many `overlong_phone` rejections | Teacher stretches or hesitates | Listen to 10 rejected clips |
| Many `weak_alignment` | Text and audio do not match | Check the label map and the text the teacher read |
| Accepted hours far below the plan | Strict gates on hard text | Accept the bias, or change the judge, not only the threshold |

## Case study: the stale phonemizer (session 13)

The user reported "broken output audio" and suspected the ONNX conversion. The chain of evidence:

1. The Hugging Face model was unchanged since v0.1.0. The site's `model.onnx` was byte-identical to it.
2. `scripts/check_onnx.py` compared 10 renderings: ONNX and PyTorch matched (error at most 0.024, bar 0.05). The
   conversion was clean.
3. Then the front end. The site served `text.py` with `FRONTEND_VERSION 1`. The model was trained on version 2. The
   symbols were the same, so nothing crashed. But dates and order ids gave different tokens. The model read the wrong
   tokens with full confidence.
4. Plain words did not change from v1 to v2. That is why the preset sentences sounded fine.

The lessons: test the cheap, likely things in order. The symptom ("broken audio") pointed at the wrong stage. And a
silent mismatch is the worst kind: add a check that fails loudly. The fix added the fingerprint check to the browser
worker and a cache version bump.

## Where to go next

- Lesson 11 is the runbook for the second training run.
