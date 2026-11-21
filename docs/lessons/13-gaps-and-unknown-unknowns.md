# Lesson 13: Gaps, blind spots and unknown unknowns

**Level:** advanced. **Time:** 30 minutes. Read it again before every paid run.

After this lesson, you can:

- Name the gaps that the review of this course found, and how each was fixed.
- Name the gaps in the repo that are still open.
- Use four methods to find the problems that nobody has named yet.

## Three kinds of not knowing

- **Known gaps:** you know the problem and you know it is not solved. Example: H4 has not run.
- **Blind spots:** you know the area exists, but nobody has looked. Example: browser speed on a low-end phone.
- **Unknown unknowns:** problems nobody has named. Example, before the retro: the teacher counting harakat as
  characters. You cannot list these. You can only use methods that bring them to light.

## Part 1: gaps found in this course, and the fix

Each lesson was checked against the code after the first draft. These gaps were found and fixed in the lessons.

| Lesson | Gap in the first draft | Fix |
|---|---|---|
| 1 | Used "phones per second", dBFS and LUFS before defining them | Added the "Pace" and "Loudness units" sections |
| 2 | Did not say where each file lives (laptop, Modal volumes, Hugging Face) | Added "Where things live" |
| 3 | Lesson 7 says "more dropout" but dropout was never explained. Layer norm and residuals were missing. | Added pre-norm, residual and dropout |
| 4 | No word on number precision (TF32 is on, bf16 is not) | Added "Number precision" |
| 6 | No `prepare` or export flags. No warning that voice names must be `F2` or `M2`. | Added both tables |
| 7 | Did not warn that two runs with different validation sets cannot be compared | Added "Comparing two runs" |
| 10 | No Modal failures (detach, preemption, ledger time, auto-resume) | Added "Modal and budget failures" |
| 10 | Said "fewer critic updates" as if it were a flag | Corrected: it needs a code change |
| 11 | The rehearsal command used a checkpoint the laptop does not have | Added `modal volume get` for `last.pt` |

## Part 2: findings in the v1 run that no gate reported

These came from reading the v1 charts and sound report for this course (`scripts/plot_metrics.py`, lesson 7). The
retro names edge silence only as a blind spot, and it does not name the others.

Status checked against the code on 2026-11-21.

| Finding | Evidence | Why it matters | What to do | Status |
|---|---|---|---|---|
| Gradient clipping is active on almost every step | `grad_norm` above 10 on 98.9% to 100% of steps | The clip is not a spike guard in this recipe | A/B a higher `--grad-clip` (50 or 100) at a few thousand steps | Open: default still 10.0, no A/B yet |
| The pause predictor overfits | Train pause accuracy near 100%, validation down from 0.963 to 0.930 | Wrong or missing pauses on new text | Stop earlier; check pauses by ear | Watch in the next run's charts |
| The critics win more and more | Critic loss 0.75 to 0.15; balance point 0.5 | Supports "vocoded colour" as a cause of robotic sound | Listen; consider waveform-head work later | Watch in the next run's charts |
| After the GAN start, teacher-forced mel never returns to its pre-GAN value | 0.368 at step 8,000, 0.437 at the end | Mel distance is not a quality score after step 8,000 | Judge with sound measures and listening | Handled: the release now gates sound measures |
| Speech starts at sample 0 in teacher and student clips | Lead silence 0.00 s against 0.09 s for the human | Possible cut first phones and clicks | Pad 0.1 s before `prepare`; check the pilot teachers | **Closed**: corpus v2 adds a 0.1 s lead pad; the release gates lead silence ≥ 0.05 s |
| Validation scores only 32 of 122 clips | `--validation-size 32` | Noisy validation curves | `--validation-size 122` for the next run | **Closed**: default is 122 |

## Part 3: open gaps in the repo

Status checked against the code on 2026-11-21.

| Gap | Where | Lesson | Status |
|---|---|---|---|
| `modal_train.py` cannot fine-tune (no `--init-from` pass-through), resumes by name, and has fixed annotation paths | `scripts/modal_train.py` | 11 (G1 to G4) | **Closed**: `--init-from` (a runs-volume path), `--new-data`, `--annotations`, `--learning-rate`, `--weights`, `--gan-start`, `--validation-size`; a used name is refused without `--resume`. Still open: no Modal stage writes corpus-v2 features to a new annotations folder. |
| No sound gates in the release | `scripts/release.py` | 9, 11 | **Closed**: pace per voice, pitch movement, level, lead silence, skipped Latin terms (`--sound`). v0.1.0 would fail pace and lead silence. |
| `phonemize()` drops Latin text without an error | `src/tiny_voca/text.py` | 8, 11 | **Closed for users**: `infer.py` prints a warning naming every skipped word; the release gates skipped terms. |
| `--voice` defaults to the untrained `F2` | `src/tiny_voca/infer.py` | 3, 6 | **Closed**: voices come from the checkpoint; the default is the first trained one. The voice slots are now the two male narrators `7001` and `7003`. |
| The pilot sentence builder does not drop eval-set sentences. `build_corpus.py` does. | `scripts/build_teacher_pilot.py` | below | **Closed**: `tiny_voca.prepare` rejects any train row that leaks an eval sentence, whatever built it |
| `docs/model.md` still describes the upstream English model (Qwen3-TTS teacher, LibriTTS, 104,737 steps) | `docs/model.md` | below | **Closed**: rewritten for v0.1.0 and corpus v2 |
| `docs/training.md` says the teacher is SILMA and that nothing is on Hugging Face. Both are out of date. | `docs/training.md` | below | **Closed**: VoxCPM2, the fine-tune command, the release gates |
| No CI. The test command is only in the README. | `.github/` | retro 4.5 | Open |
| H4 (native listening) has never run | `docs/experiments.md` | 9 | Open |

### Eval-set leakage into a new corpus

`check_leakage()` in `train.py` compares train with **validation** only. It does not know the eval set. The eval set
was protected only because `scripts/build_corpus.py` dropped sentences that are in `tiny_voca.evalset`, and only
exact matches.

**Fixed 2026-11-21.** `tiny_voca.evalset.LeakFinder` finds an eval sentence that is exact, inside a longer row, or
sharing an 8-word run (numerals ignored). Both builders drop such rows, `tiny_voca.prepare` rejects them from the
train split, and `scripts/leak_check.py` lists them. The first scan found one real leak: `written_v1-0005` holds
eval case `short-3` and was in v0.1.0's training set.

## Part 4: unknown unknowns for the second run

These are the risks most likely to surprise you in the second run. Each has a way to detect it.

| Risk | Why it can happen | How to detect it |
|---|---|---|
| v1 skills get lost (**forgetting**) | Corpus v2 has a new mix. Kinds with few clips can get worse. | Evaluate per kind (phone, date, order id). Compare with v1 per kind, not only the mean. |
| The new teacher's pace is not uniform | Pace can vary by sentence length, by Latin terms, or by chunking | Plot phones/s against sentence length for the pilot clips |
| The new teacher reads tashkeel differently | Supertonic's text handling is unknown (bare or diacritized) | The tashkeel A/B in the pilot; judge 1 and judge 2 on the clips |
| The voice slot carries the old voice | A fine-tune maps `F2` -> `7001` and `M2` -> `7003`; `M2` starts as the ASC timbre, `F2` as noise | Listen at the first evaluation; speaker similarity to each narrator sample |
| The critics expect the old voice | They are loaded from v1 | `discriminator` and `adversarial` in the first 2,000 steps |
| A licence restriction travels into the student | OpenRAIL-M "Derivative of the Model" clause | Read the licence before training, not before upload |
| Whisper's errors shape the corpus | Screening rejects words Whisper does not know (course terms, Latin) | Read 20 rejected clips per category. Count teacher errors against Whisper errors. |
| Validation numbers are compared across corpora | v2 has new validation clips | Never compare v1 and v2 validation mel. Compare eval-set audio. |
| The fine-tune LR is lower than you think | The decay uses the absolute step: 57% at step 80,000 | The `learning_rate` chart |
| A local run stops after one hour | `--max-seconds` default 3,600 | The last log line says why it stopped |
| The browser serves stale files | The cache `VERSION` in `worker.js` was not bumped | The fingerprint check error in the browser |
| Text over 32 s in one sentence fails | `max_frames` 3,000 | `UtteranceTooLong`; long course paragraphs need sentence splits |
| The model has no compression headroom | Weight-space round 1 (E19): SVD at rank 23% tripled WER; at 5× the model collapses — a 4.5M student trained on 11.7 h keeps no spare rank, unlike the 300M+ models the compression article measured | Any future "make it smaller/faster" claim goes through the E19 harness (matched-rank control, red lines), never through one metric |
| One judge improves while the model breaks | Doubtful vowels fell (1.02% → 0.15%) at the same compression where WER tripled — a degraded render is spectrally cleaner to the vowel judge | The E19 red-line set: WER + per-kind + digits + two speaker cosines + flux, all in the same gate |

## Part 5: methods that find unknown unknowns

You cannot list unknown unknowns in advance. These four methods bring them out.

1. **Log every decision, then read the logs.** The pace bug was invisible because SILMA's length choice was not
   logged. For every stage, ask: "What did this program decide that I did not set?" Log it per clip. Then plot it.
2. **Compare with a human, not only with the teacher.** Every v1 gate compared student with teacher. The teacher was
   wrong in a way those gates could not show. Keep a human reference (ASC, ClArTTS) in every report.
3. **Ask open questions.** Give 3 native listeners the pack and one field: "What sounds wrong?" Group the answers. A
   group you did not expect is an unknown unknown.
4. **Plot what you have never plotted.** This course plotted the v1 log for the first time and found 6 things in Part
   2. Do the same for the teacher manifest (phones/s, lead silence, LUFS per clip) and for the annotations (phone
   length per phoneme type).

## Where to go next

- Back to the [course index](README.md).
- Before the second run: lesson 11, then this lesson again.
