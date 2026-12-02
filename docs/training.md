# Training: the one guide and the v2 plan

This is the only training document. It merges the training guide, the v2 plan, the buzz handoff, the model notes,
the annotation format and the parked plans (list at the end). Read sections 0 to 11 once. Then use sections 5 to 8
as the checklist on the day. Sections 15 to 17 are reference material, merged unchanged.

The four project documents are `docs/training.md` (this file), `docs/dataset.md`, `docs/eval.md` and
`docs/experiments.md`.

It uses Simplified Technical English (ASD-STE100 style). Each sentence gives one instruction or one fact.

Status checked on 2026-12-02. Register rows: E17 (the v2 training run), E24 (eval baseline), E26 (buzz Part A),
E29 (aligner check), E30 (round-3 annotations, new).

---

## 0. Where we are now

| Thing | State | Source |
|---|---|---|
| Round-3 audio | **11,066 of 15,343 clips accepted (72%), 20.06 h.** 7001: 5,550. 7003: 5,516. Train 10,864, validation 202. On Modal Volume `tiny-voca-corpus-v2` and private HF `abdullah/tiny-voca-ar-v2-r3` | E28, dataset card |
| Round-3 text | 7,672 rows: prose 5,411, utility 1,918, course 343. Includes the 200 E23 long passages | `data/text/corpus_v2_r3.jsonl` |
| v1 checkpoint | step 79,955, `v1/last.pt` on Volume `tiny-voca-runs` | E5b |
| Training annotations for round 3 | **done 2026-12-02 (E30).** 11,030 of 11,066 clips accepted (36 annotation rejects, 0.33%). Train 10,828, validation 202. `tiny-voca-corpus:r3/annotations`. 2.18 USD | gap G3 closed |
| v2 training | **Released 2026-12-02: `abdullah/tiny-voca-ar-v2` tag `v0.2.0`, public since 2026-12-02 (Abdullah) (HF commit `7cf94986`), checkpoint 35k, both voices.** X4: arm A won (ears: tie). X5: `v2-a` 14,000 → 40,000, stop rule met at 40k; ears heard no difference between 20k and 40k. Teacher H2: 7001 90/92, 7003 84/92. At 35k, 7003 passes every gate (H3 91/92); 7001 passes all but H3 (90/92, equal to its teacher), **accepted on record by Abdullah** (`--accept-miss 7001:H3`). The dataset `abdullah/tiny-voca-ar-v2-r3` stays private | E17, section 6 |
| Buzz Part A code | done (A1 to A4). **Ran in X4 (E26 A7): arm B lost** (UTMOS lower on 7001, high-band HNR higher on both voices) | E26 |
| Eval baseline (E24) | almost empty. 0 of 153 v1 clips labelled by ear | `docs/eval.md` |
| Aligner offset | **keep −19 ms.** Synthetic clips measured +4.2 ms (weak). A human ClArTTS control measured −14.7 ms, inside the ±5 ms keep window | E29, `work/corpus-v2/audit/aligner_onset_ar_human.json` |
| Budget | cap **62.00** (raised by 6 and then 4 on 2026-12-01, Abdullah: "fine with both cases"). 2026-12-02 12:00: spent 59.48; reserved 0.30 (E29 aligner tests by another tool); free 2.22. v2 cost 11.27 in total (incl. teacher H2 0.03) | `python3 scripts/budget.py status` |
| Local tests | 279 OK on CPU (15 release tests) | 2026-12-02 |
| Front end | `FRONTEND_VERSION = 4` | `src/tiny_voca/text.py:32` |

### Older docs that are now wrong

Trust this file over these statements:

- "E23 long passages: 10 of 200 done" (`dataset.md` §8 P3.1, old v2 plan). **All 200 are written and are
  in the render input.**
- "47 adjudicated text errors block the text freeze" (lesson 11, blockers 7 to 9). **All 47 are in the E22 `.tsv`
  entity files.** No builder reads those files, so none of the 47 is in the rendered corpus. They do not block v2.
- "Free budget 0.1517 USD" (lesson 11) or "1.8746 USD" (old v2 plan). **The cap is now 62 USD.**
- "10,436 clips, 18.56 h" (tracker). **The card says 11,066 clips, 20.06 h.** The card is newer.
- "The Modal wrapper passes all fine-tune flags" (lesson 11, G1). It did not pass `--critics`. **Fixed
  2026-12-01 (G9):** `modal run scripts/modal_train.py ... --critics mpd,mrd,mrd-complex,msd`.
- "Sheet v3.3 must be frozen before training." **It does not block E17.** The corpus is already scored with v3.2,
  and the model is judged by `release_gates.json` v1. v3.3 blocks only the next corpus re-score.

---

## 1. How training works

### The idea in five sentences

The model is a program with about 4,500,000 adjustable numbers inside it.
Training changes these numbers until audio made from them sounds like a real voice.
v1 started from random numbers. v2 does too (Abdullah, 2026-12-01).
The teacher does not teach the model. The teacher makes the audio that the model learns from.
You do not need the mathematics. You need to run the commands in order and watch a few numbers.

### The stages

1. **Make the audio.** The teacher (VoxCPM2, voices 7001 and 7003) reads every sentence on Modal. For round 3
   this is done. The runbook is `docs/dataset.md §2`. (v0.1.0 used SILMA and
   `scripts/generate_audio.py`. Do not use that script for new data.)
2. **Check each clip.** Whisper and a phoneme recogniser check words, vowels, digits, pace and silence against
   `scripts/score_sheet_v3.json`. A clip that fails twice is dropped. Never edit the audio.
3. **Annotate.** Turn each accepted clip into spectrogram frames (`tiny_voca.prepare`). Then mark the time of
   each phoneme (`tiny_voca.annotate`). The result pairs frames with phonemes.
4. **Train.** On Modal only. Three phases: warm-up, main, adversarial. The adversarial phase needs the most memory.
5. **Export and listen.** The model becomes an ONNX file that runs in the browser.
6. **Gate.** `scripts/release.py stage` checks digits, H3, WER, pace, pitch movement, level, lead silence and
   skipped Latin terms. A failed gate stops the release.

### Annotation (stage 3) in detail

The commands that do the work:

```bash
PYTHONPATH=src python3 -m tiny_voca.prepare --inputs <manifest.jsonl> --output <features> --split train
PYTHONPATH=src python3 -m tiny_voca.annotate --features <features> --output <annotations> \
  --dataset-revision <hash>
```

Rules:

- Do not run these on the laptop for the full corpus. The laptop has 3.8 GB RAM and 4.8 GB free disk.
- The trainer reads `/root/corpus/<folder>/train.jsonl` and `validation.jsonl` on Volume `tiny-voca-corpus`
  (`scripts/modal_train.py:63-64`). The features must be on the same Volume. Round-3 audio is on Volume
  `tiny-voca-corpus-v2`. The new stage must read one Volume and write the other.
- Put round 3 in a new folder, for example `annotations-r3`. Do not write over `annotations` (that is v1).
- `prepare` rejects a clip whose split differs. On the train split it runs `LeakFinder`: an eval sentence in the
  training audio is a hard reject.
- `prepare --speaker-column` defaults to `voice_id`. The trainer needs the names in `Config.speakers`,
  `("7001", "7003")`. Check that the manifest names map to these two names.
- The annotation identity contains the front end version and `AlignmentSettings.to_dict()`. A change to either
  after annotation means you annotate again.

### Training (stage 4) on Modal

```bash
modal run --detach scripts/modal_train.py --name <new name> --annotations <folder> \
  --init-from v1/last.pt --new-data --steps <absolute step> --cap <usd> --budget-id <E-id>
```

- `--detach` is mandatory. Without it, a network drop on the laptop stops the run (it did on 2026-11-18).
- `--name` must be new. The wrapper refuses a name that already has `last.pt`, unless you give `--resume`.
- `--init-from` is a path on Volume `tiny-voca-runs`. The container cannot read the laptop.
- `--new-data` allows new annotations. It renames the voice slots in order: `F2` becomes 7001, `M2` becomes 7003.
- `--learning-rate`, `--weights`, `--gan-start`, `--validation-size` and `--critics` reach the trainer.
- Without `--init-from`, the run starts from scratch.
- The wrapper reserves `--cap` USD in the ledger before it launches. It refuses if the total would pass the limit.
- The wrapper lowers `--max-seconds` so the run stays inside `--cap`.
- A checkpoint is written every 1,000 steps to Volume `tiny-voca-runs`.

Continue a stopped run:

```bash
modal run --detach scripts/modal_train.py --name <same name> --resume --annotations <folder> \
  --steps <absolute step> --cap <usd> --budget-id <new E-id>
```

`--resume` refuses a changed critic set. `--steps` may grow.

### Export and listen (stage 5)

```bash
PYTHONPATH=src python3 scripts/export_checkpoint.py --checkpoint <run>/inference.pt --output build/model.onnx
PYTHONPATH=src python3 scripts/check_onnx.py --checkpoint <run>/inference.pt \
  --onnx build/test.onnx --release build/model.onnx
cd web/public && python3 -m http.server 8000
```

Open `http://localhost:8000`. The page serves v0.1.0. A new model needs new assets and a new `VERSION` in
`web/public/worker.js`. Site voice labels change only with the v2 export (`docs/training.md §17` §2, tier 3).

### The local GPU rule

**Never train on the laptop GPU.** A local GPU training run hard-froze the whole system on 2026-11-29. Use the CPU
for unit tests. Use Modal for every training step, including smoke tests.

---

## 2. The v2 recipe (decided)

| | v1 | v2 | Source |
|---|---|---|---|
| Teacher | SILMA, cloned ASC voice | VoxCPM2, designed narrators 7001 + 7003 | E18 |
| Data | corpus v1, 5,968 train clips, 11.67 h | round 3, 10,864 train clips, about 20 h | E28 |
| Start | from scratch | **from scratch** (Abdullah, 2026-12-01; was: fine-tune v1) | decision below |
| Steps | 79,955 (plateau near 40k) | about 40,000. Stop rule decides | v1 plateau |
| Pace | 9.3 phones/s | 11 to 15 (7001), 13 to 20.5 (7003) | `release_gates.json` |
| Batch | `--batch-frames 9000 --max-batch 32` on A10G | same | lesson 11 |
| Voice slots | F2, M2 | 7001, 7003 (`Config.speakers`; fresh, no slot mapping) | `config.py` |
| Critics | `mpd,mrd` | `mpd,mrd` or `mpd,mrd,mrd-complex,msd`, decided by the buzz A/B after step 8,000 | E26 |

**Decision (Abdullah, 2026-12-01): v2 trains from scratch, not from v1.** Nothing of v1 is carried over: no SILMA
timbre, no slow pace, no old buzz, no ASC voice slot. The cost is about 2× the fine-tune (40,000 steps against
20,000). The fine-tune notes below are kept for a later run.

**The buzz A/B shares one start.** The critics act only from step 8,000 (`--gan-start 8000`). So one run
(`v2-base`) trains steps 0 to 8,000 once. Both arms branch from its `last.pt` with `--init-from`. At step 8,000 no
critic has trained yet (`train.py` takes critics over only when `step > gan_start`), so both arms start fresh
critics with the same fade-in. The only difference between the arms is the critic set. A branch restarts the
1,000-step warm-up; it does so in both arms.

**Risk: classical text.** Round 3 has no ClArTTS classical text, and v2 never sees v1's. Watch the per-kind WER of
the classical eval cases.

**Fine-tune notes (not used for v2).** A branch from v1 continues the step counter from 79,955 and restarts the
warm-up. X2 showed v1 adapts fast: in 300 steps the length ratio went from 1.38 to 1.00. Replay of v1 clips is hard:
they carry speaker `M2`, which `--new-data` maps to 7003, so they would pull 7003 toward the ASC voice.

**Speed.** The 9,000-frame batch already fills the A10G. A bigger batch buys nothing. The only code lever is G8
(bf16 autocast, STFT in float32). It may save about 1.5 USD. It is optional and needs its own 300-step test.

---

## 3. Frozen numbers

Quoted from the files. Do not edit either file for this run.

**Clip gates: `scripts/score_sheet_v3.json` v3.2.**

| Gate | Value |
|---|---|
| `wer_max` | 0.15 |
| `pace_bands` | classical [10, 16], course [10.1, 16.5], utility [9.2, 16.9], prose [11.5, 16.4], poetry [10, 16] |
| `pace_bands_by_voice` | `designed-narrator-7003`: [13.0, 20.5] |
| `haraka_floor` | default −1.0, course −6.5, digits −6.5 |
| `f0_tolerance_ratio` | 0.2 |
| `mid_silence_max_s` | 0.8 |
| `clipped_max_ratio` | 0.001 |
| `buzz_max_flatness` | 0.45 (full band; **this is not the buzz meter**) |
| `digits_exact` | true |
| `gap_pf_max` / `word_fails_max` | 0.2489 / 3.0 |

**Model gates: `scripts/release_gates.json` v1.**

| Gate | Value |
|---|---|
| `digits_exact` | true |
| `h3_min_share` | 0.98 |
| `wer_margin` | 0.02 (v2 may be at most 0.02 worse than v1) |
| `pace_bands` | default [11.0, 15.0], 7003 [13.0, 20.5] |
| `f0_spread_share` | 0.8 |
| `level_db` | 3.0 |
| `lead_seconds` | 0.05 |

E24 also fixes: Whisper `large-v3-turbo`, `FRONTEND_VERSION = 4`.

---

## 4. Code gaps

Only the gaps that are still open. Closed gaps (G1, G2, G4, G7) are in lesson 11.

| # | Gap | Where | Blocks | Fix |
|---|---|---|---|---|
| G3 | No Modal stage made round-3 features and annotations | `scripts/modal_annotate_r3.py` (**written 2026-12-01**) | everything | `--stage smoke` (X1) then `--stage full --shards 16` (E30). Output `r3/annotations` on Volume `tiny-voca-corpus`; train with `--annotations r3/annotations` |
| G9 | `modal_train.py` did not pass `--critics` | `scripts/modal_train.py` `main()` | buzz A/B | **Closed 2026-12-01:** `--critics <list>` reaches the trainer |
| T1 | Eval scripts default to `M2` | `scripts/eval_student.sh:10`, `make_listening_pack.py`, `release.py:187-188`, `check_harakat.py:38` | the first v2 evaluation | Use `default_voice(model)` or the checkpoint's voices. List: `docs/training.md §17` §2, tier 1 |
| — | Speaker names | `scripts/modal_annotate_r3.py` | annotation | **Closed 2026-12-01:** the input rows carry `7001` / `7003` |
| G8 | No mixed precision | `src/tiny_voca/train.py` | nothing (cost only) | Optional |
| G5 | No −23 LUFS gate, no predicted-MOS gate | `scripts/release.py` | public release only | Report-only for now |

---

## 5. The plan for v2, in order

Four tracks. Tracks 1 and 2 are free and run at the same time. Track 3 is small paid tests. Track 4 is the run.

### Track 1: code and paperwork (free, start now)

1. Write the E24 A1 values in the E24 row: commit, `large-v3-turbo`, sheet v3.2, gates v1, `FRONTEND_VERSION 4`.
2. Write the A3 choice: test voice 7001. Score 7003 too.
3. Write the "better" rule (F1 to F5, section 8) in the E24 row **now, before any v2 audio exists.**
4. Register E30 (round-3 annotations) in `docs/experiments.md`.
5. Close G3, G9, T1 and the speaker map (section 4). Add tests. Run the suite on the CPU and check the count:
   `PYTHONPATH=src:tests python3 -m unittest discover -s tests`.
6. Freeze the front end at version 4 for v2. Book items P3.2 to P3.4 (more book prose, more punctuation, waqf at
   commas) change text or the front end. They go to the next data round, not to v2.

### Track 2: the v1 baseline (free, needs Abdullah's ears)

1. **C1.** Abdullah labels the v0.1.0 pack: 153 rows, each `y` or `n`, each `n` with a type (`docs/eval.md`,
   step 3). This is the largest piece of human work left.
2. **C2, C3.** Count faults per type and severity. Fill the detector precision and recall table.
3. **B1.** Score v1 at the A1 commit into `work/evals/baseline-v1` (command in `docs/eval.md`, B1). Use the CPU or
   a Modal T4. Not the laptop GPU.
4. **D1, D2.** Write the 1×/2×/4× long-form texts. Run `leak_check.py`. Render with v1 and score. Listen to the
   last third and the joins.
5. **E1.** Make each heard S1 or S2 fault a fixture.
6. **B4.** Score v1 on the book test set (`docs/dataset.md §8`, P2.4 and P2.5).

**Rule:** C1 must be done before anyone hears a v2 checkpoint. Then v2 audio cannot bias the v1 labels.

### Track 3: first paid tests (about 0.40 USD, fits the free credit)

X1, X2 and X3 in section 6. Each answers a question that would waste the big spend if it went wrong.

### Track 4: the run (needs a budget raise)

1. Full annotation (E30), only after X1 passes.
2. **Gate G1** (`docs/eval.md`): A1 to F5 are ticked. Then start.
3. X4: the buzz A/B. Both arms are the first leg of v2.
4. X5: continue the winning arm to the plateau.
5. Close the ledger, run the full eval, build the listening pack, run H4, write the E17 row.

The short version: **code + v1 labels → X1 X2 X3 → annotate → G1 → buzz A/B as leg 1 → continue the winner →
stop at the plateau → close.**

---

## 6. Experiments to run first

Run them in this order. Each one is cheap, and each one protects a bigger spend.

| # | Question | How | Pass rule | Cost (est.) | Register |
|---|---|---|---|---|---|
| **X1** | Does round-3 audio annotate cleanly? | The new G3 stage on the 202 validation clips plus about 300 train clips | Reject under 2%. Speaker names map to 7001/7003. `LeakFinder` 0 hits. Front-end fingerprint is v4. 6 alignment plots from different kinds look right by eye | 0.10 | E30 smoke |
| **X2** | Does the fine-tune start, fit in memory, and how fast is it? | 300-step branch from `v1/last.pt` on the X1 annotations, twice: arm A critics `mpd,mrd`, arm B `mpd,mrd,mrd-complex,msd`. Full batch (9,000 frames) | First line has `"branched": true`. Losses finite. Arm B logs which critics are loaded and which are new. Validation runs. No out-of-memory error. **Record steps/s for each arm** | 0.20 | E26 A6 + E17 rehearsal |
| **X3** | What does the teacher sound like on the eval set? | Render the 43 eval cases with VoxCPM2 7001 and 7003. Score them. Measure the teacher's buzz meter value | Scores written (E24 B2). Teacher 1–4 kHz voiced flatness recorded | 0.10 | E24 B2 |
| **X4** | Do the stronger critics remove the buzz? | `v2-base` trains from scratch to step 8,000 (no critics yet). Two arms branch from its `last.pt` with `--init-from`, same data and seed, to `--steps 14000`. Arm A `mpd,mrd`. Arm B adds `mrd-complex,msd`. Evaluate both. Blind A/B pack for Abdullah | Arm B wins only if: high-band HNR lower (closer to the teacher's 3.7 dB); WER not worse than A by more than 0.01; UTMOS not lower; Abdullah prefers B or hears no difference. Else A wins. Meter: `scripts/buzz_meter.py` | 0.55 base + 1.10 A + 1.70 B | E17 base + E17 arm A + E26 A7 |
| **X5** | How good is v2 at the plateau? | `--resume` the winning arm to `--steps 40000` (arm B also needs `--critics mpd,mrd,mrd-complex,msd`). Evaluate every 5,000 steps | Stop rule (section 7). Then the "better" rule (section 8) | 4.60 (A wins) or 7.20 (B wins) | E17 |

**Results so far (2026-12-01):**

- **X1 passed** (0.09 USD). 502 of 502 clips prepared and annotated, 0 rejects. Voices map to 7001/7003. Median
  pace 11.4 phones/s (8.6 to 16.3). Annotation took 253 s on a T4. The first try was cancelled when the laptop lost
  DNS: a `.remote()` call dies with the client even under `--detach`. Both launchers now use `.spawn()`.
- **X2 passed** (0.18 USD). Both arms branched from `v1/last.pt`, finite losses, exit 0, no out-of-memory at
  9,000 frames.

  | | Arm A `mpd,mrd` | Arm B `mpd,mrd,mrd-complex,msd` |
  |---|---:|---:|
  | Critic parameters | 2.69M | 8.56M (8 loaded, 6 fresh) |
  | Speed | **2.47 steps/s** | **1.57 steps/s** |
  | Loss, first → step 80,255 | 29.7 → 10.6 | 29.0 → 9.7 |
  | `validation_predicted_mel`, step 80,000 → 80,255 | 1.24 → 0.594 | 1.24 → 0.590 |
  | `validation_duration_length_ratio` | 1.38 → 1.00 | 1.38 → 1.00 |
  | `validation_pause_accuracy` | 0.872 → 0.974 | 0.872 → 0.974 |

  v1's slow pace (length ratio 1.38) is gone after 300 steps. Pause accuracy 0.974 says the −19 ms aligner offset
  is fine. These are 300 smoke clips, so the numbers show the code works, not the quality.
- **Memory fix before X4:** the round-3 feature cache is about 8.4 GiB of tensors (v1: 5.0). The trainer container
  had 12 GiB, so `scripts/modal_train.py` now asks for 24 GiB (the scale for the ledger is 29/23).

- **E30 passed** (2.18 USD: prepare 0.70 on CPU, annotate 1.48 on one T4). 11,030 of 11,066 clips accepted. 36
  annotation rejects (0.33%), 0 feature rejects. Train 10,828, validation 202.
- **v2-base** (0.83 USD): from scratch to step 8,000 in about 33 minutes. `validation_predicted_mel` 0.511 (2k) →
  0.421 (8k). `validation_pause_accuracy` 0.989 → 0.992. The −19 ms aligner offset is fine.
- **X4 done: arm A wins** (arm A 1.20 USD, arm B 1.86 USD). Both arms from `v2-base/last.pt`, 8,000 → 14,000.
  CPU evals on the 43 eval cases, `scripts/buzz_meter.py --utmos`:

  | Step 14,000 | A 7001 | B 7001 | A 7003 | B 7003 |
  |---|---:|---:|---:|---:|
  | Mean WER | **0.0308** | 0.0337 | 0.0390 | **0.0365** |
  | Digits | 67/67 | 67/67 | 67/67 | 67/67 |
  | Judge 1 agreement | 1.0 | 1.0 | 0.9993 | 0.9986 |
  | High-band HNR, median (dB) | **1.04** | 1.40 | **7.64** | 8.60 |
  | UTMOS, median | **2.13** | 1.86 | 2.21 | 2.21 |
  | 1–4 kHz flatness (report only) | 0.037 | 0.036 | 0.109 | 0.116 |
  | `validation_predicted_mel` | **0.4302** | 0.4327 | (both voices) | |
  | Speed (steps/s) | 2.47 | 1.57 | | |

  Rule (section 6, X4): B wins only if its HNR is lower, its WER is not worse by more than 0.01 and its UTMOS is not
  lower. **B fails two clauses:** its HNR is higher on both voices, and its UTMOS is lower on 7001 (1.86 against
  2.13). So A continues (X5). Abdullah's blind packs: `work/listen-x4-7001`, `work/listen-x4-7003` (43 sentences
  each). If his ears prefer B, B can resume from its own `v2-b/last.pt` (section 9).
  **Abdullah listened 2026-12-02: a tie.** B needed both the numbers and his ears, so A stays the winner.
- **The teacher measured per voice (2026-12-02, CPU, free).** The 202 round-3 validation clips from the HF dataset:
  VoxCPM2 7001 **3.8 dB** (2.8–4.7, 96 clips); VoxCPM2 7003 **9.0 dB** (7.8–10.2, 106 clips). Teacher UTMOS
  (`pred_mos`): 2.65 and 2.61. So high-band HNR depends on the voice. **Both arms are below their own teacher on
  both voices: v2 does not add buzz over its teacher.** v1's buzz came from SILMA (6.8 dB). Voice 7001 at 1.0 dB
  is *under* its teacher's 3.8 dB: listen for hiss or rough high sounds there, not buzz.

- **X5 done** (E17-c, 4.86 USD, 11,462 s wall). `v2-a --resume`, 14,000 → 40,000 at about 2.5 steps/s. CPU eval
  every 5,000 steps (`work/evals/student-v2a-<step>-<voice>`, `work/evals/x5-buzz-<step>.json`):

  | Step | `validation_predicted_mel` | Gain over 10k | WER 7001 / 7003 | Digits 7001 / 7003 | HNR 7001 / 7003 (dB) | UTMOS 7001 / 7003 |
  |---|---:|---:|---|---|---|---|
  | 14k | 0.4302 | — | 0.031 / 0.039 | 100% / 100% | 1.0 / 7.6 | 2.13 / 2.21 |
  | 20k | 0.4263 | 1.9% | 0.028 / **0.029** | 100% / 100% | 1.1 / 8.5 | 1.94 / **2.32** |
  | 25k | 0.4061 | 5.6% | 0.023 / 0.035 | 100% / 100% | 1.8 / 8.2 | 1.85 / 2.25 |
  | 30k | 0.4033 | 5.4% | **0.022** / 0.035 | 100% / **98.5%** | 1.3 / 8.5 | 1.79 / 2.17 |
  | 35k | 0.4029 | 0.8% | 0.026 / 0.029 | 100% / 100% | 2.5 / 8.4 | 1.89 / 2.13 |
  | 40k | **0.4019** | **0.3%** | 0.025 / 0.039 | 100% / 100% | 2.6 / 8.6 | 1.93 / 1.96 |
  | Teacher (validation clips) | | | | | 3.8 / 9.0 | 2.65 / 2.61 |

  - **Stop rule met at 40,000:** 0.33% gain over 10,000 steps, under 0.5%, and the checks we can run pass. The run
    ended at its `--steps` at the same time. Do not train further.
  - **UTMOS for 7003 falls after step 20,000. This is real, not noise.** Paired by clip, 40k is lower than 20k on 42
    of 43 clips (mean −0.37, 95% interval −0.42 to −0.32). For 7001, 40k and 20k are equal (−0.01, −0.05 to
    +0.03); 14k is the highest.
  - The mel stop rule did not see this. `validation_predicted_mel` measures the spectrum, not how natural it
    sounds. The high-band HNR of 7001 moved toward its teacher (1.0 → 2.6 dB; teacher 3.8).
  - **Which checkpoint to release is Abdullah's call** (section 8, F5). Blind packs 20k against 40k:
    `work/listen-x5-7001`, `work/listen-x5-7003` (A = 20k, B = 40k in `key.json`). Default if he does not choose:
    40k, the checkpoint the registered stop rule picked. UTMOS favours 20k; that is a post-hoc reading, not a rule.
  - **Abdullah listened 2026-12-02:** he chose Y on all 43 sentences in both packs. Unblinded: 20k 26, 40k 17 in
    each pack. That is the key's own split of Y between the arms (X and Y swap at random), so the answers follow
    the player side, not the checkpoint (26 of 43, two-sided p = 0.22). **His ears hear no difference.** So the
    default holds: **release checkpoint 40k.** For 7001, the likely release voice, 40k is also closer to its
    teacher's high-band HNR (2.6 against 1.1 dB; teacher 3.8) with equal UTMOS.
  - Checkpoints: `step-00020000.pt`, `step-00030000.pt`, `step-00040000.pt` and `last.pt` on Volume
    `tiny-voca-runs:v2-a`; `inference.pt` for each 5k step in `work/release/runs/v2-a-<step>`.
- **X3 done** (0.04 USD): the VoxCPM2 teacher read the 43 eval cases in both voices. Numbers in `docs/eval.md` B2.
- **Release gates** (`release_gates.json` v1, frozen; student against the VoxCPM2 teacher of the same voice;
  `work/release/gates-v2a-<step>-<voice>.json`; nothing staged):

  | Gate | 20k 7001 | 40k 7001 | 20k 7003 | 40k 7003 |
  |---|---|---|---|---|
  | Digits 100% | 67/67 | 67/67 | 67/67 | 67/67 |
  | **H3 minimal pairs ≥ 98%** | **92/92** | 91/92 | **88/92 FAIL** | **89/92 FAIL** |
  | WER within 0.02 of the teacher | 0.028 vs 0.030 | 0.025 vs 0.030 | 0.029 vs 0.035 | 0.039 vs 0.035 |
  | Pace in band | 12.7 | 13.0 | 17.6 | 17.6 |
  | Pitch movement ≥ 80% of the teacher's | 1.60 vs 1.59 | 1.47 vs 1.59 | 2.80 vs 2.49 | 2.47 vs 2.49 |
  | Level within 3 dB, lead silence, Latin terms | pass | pass | pass | pass |
  | **All gates** | **pass** | **pass** | fail | fail |

  **25k and 35k added 2026-12-02** (Abdullah wants 7003 released, both voices if possible):

  | Checkpoint | H3 7001 | H3 7003 | WER 7001 / 7003 | All gates 7001 | All gates 7003 |
  |---|---|---|---|---|---|
  | 20k | 92/92 | 88/92 | 0.028 / 0.029 | pass | fail (H3) |
  | 25k | 92/92 | 90/92 (عِقْدٌ, بَعُدَ) | 0.023 / 0.035 | pass | fail (H3) |
  | 30k | not run | not run | 0.022 / 0.035 | — | fail (digits 98.5%) |
  | **35k** | 90/92 (شِعْرٌ, عِقْدٌ) | **91/92** (عِقْدٌ) | 0.026 / 0.029 | fail (H3) | **pass** |
  | 40k | 91/92 | 89/92 | 0.025 / 0.039 | pass | fail (H3) |
  | Teacher (H2) | 90/92 | **84/92** | 0.030 / 0.035 | — | — |

  No checkpoint passes every gate in both voices. H3 moves by 1 to 3 words between checkpoints and most margins are
  under 0.5, so the 98% line sits inside the noise; a checkpoint picked because it crosses the line is partly luck
  (4 checkpoints were tried). Other gates pass everywhere except 30k digits.

  **Release (2026-12-02, Abdullah):** checkpoint **35k**, both voices. 7001's H3 miss (90/92, equal to its teacher)
  is accepted on record (`release.py stage --accept-miss 7001:H3 --accept-note ...`; it is in `evaluation.json` and
  on the card). Uploaded with `release.py upload` to the new **private** repo `abdullah/tiny-voca-ar-v2`, tag
  `v0.2.0` (HF commit `7cf94986`). Card: `docs/model-card/release-v2.md`; notice `docs/model-card/NOTICE-v2.md`;
  corpus numbers `work/release/corpus_stats_v2.json`. The old public repo `abdullah/tiny-voca-ar` (v0.1.0) is
  untouched: the script never publishes to a public repo. **Abdullah made v2 public on 2026-12-02**
  (`HfApi.update_repo_settings(private=False)`). The training dataset stays private, so the card's dataset link
  works only for its owner. Gate H4 (native listening) has still not run; the card says so.

  - H3 fails for 7003 at 40k: عِقْدٌ (also fails for v1 and 7001), قَبَّلَ heard as قَبْلَ (margin −0.22), بَعُدَ heard as
    بَعْدَ (−0.07). At 20k: شِعْرٌ, عِقْدٌ, يُعْلَمُ, بَعُدَ (−0.2 to −0.5). The margins are small. 7003 reads fast
    (17.6 phones/s, its teacher 17.2), which can blur doubling and short vowels.
  - **Teacher H2 done 2026-12-02** (E24-H2-teacher, 0.03 USD; `modal_corpus_v2.py --stage h2-teacher`, scored with
    `check_harakat.py --audio`; `work/h2-voxcpm2-<voice>`). The round-3 teacher fails the 98% line in both voices:
    7001 **90/92** (نَصْرٌ, حَسَنٌ), 7003 **84/92** (شِعْرٌ, عَقْدٌ, بِرٌّ, ذَهَبٌ, حَسَنٌ, حُسْنٌ, بُعْدٌ, ظُهْرٌ). The student
    reads harakat better than its teacher in 7003 at every checkpoint. Its fails sit in the same word sets as the
    teacher's (شعر, عقد, بعد), though rarely on the same word. So these are data faults (section 8, F4): the fix is
    in the data (more and cleaner minimal-pair coverage in the next round), not in training.

**Why 6,000 steps per arm.** The GAN fades in over 3,000 steps (`--gan-ramp 3000`). At 6,000 steps, both arms have
had 3,000 steps at full strength. A shorter arm would compare critics that have barely started.

**Commands (from scratch; launch only after Abdullah's go on the budget):**

```bash
modal run --detach scripts/modal_train.py --name v2-base --annotations r3/annotations \
  --steps 8000 --cap 1.2 --budget-id E17-base
modal run --detach scripts/modal_train.py --name v2-a --annotations r3/annotations \
  --init-from v2-base/last.pt --steps 14000 --cap 1.6 --budget-id E17-a
modal run --detach scripts/modal_train.py --name v2-b --annotations r3/annotations \
  --init-from v2-base/last.pt --steps 14000 --critics mpd,mrd,mrd-complex,msd --cap 2.3 --budget-id E26-A7
# winner, for example arm B:
modal run --detach scripts/modal_train.py --name v2-b --resume --annotations r3/annotations \
  --steps 40000 --critics mpd,mrd,mrd-complex,msd --cap <usd> --budget-id E17-c
```

**Why X4 is not wasted money.** Both arms train v2 on the real data. The winner simply continues. The loser's
6,000 steps are the only extra cost.

**What to watch inside X4 and X5 (no extra cost):**

- Pace: does `validation_duration_length_ratio` stay near 1.0, and does pace move into the band?
- Forgetting: per-kind WER at each 5,000-step evaluation. Classical cases first.
- Aligner: E29 default is to keep −19 ms and judge it here. If `validation_pause_accuracy` or
  `validation_duration_length_error` is clearly worse than v1 at the first save, stop and tell Abdullah.

**Not first (later, or only if needed):**

| Item | When |
|---|---|
| G8 bf16 (300-step test) | Only if the budget is short after X2 |
| Aligner option (b): re-measure with a stricter voicing rule | Only if the first save shows bad pauses |
| A5: wider MPD, longer critic crops | Only after X4, each as its own arm |
| Part B: new waveform head | Only if X4 does not remove the buzz, and Abdullah agrees (section 9) |
| VoxCPM2 `inference_timesteps` 10 vs 25 | Teacher change, next data round |
| E22 entity rows, book prose, punctuation, waqf at commas | Next data round |

---

## 7. Watch, stop, close

| When | Look at | Healthy | If not |
|---|---|---|---|
| first 100 steps | `loss`, `grad_norm` | finite, no lasting 10× jump | stop, lower the learning rate |
| first save (1,000 steps) | `validation_*` | present and finite | check the validation manifest |
| each save | `validation_predicted_mel` | falls, then flattens | — |
| each save | `validation_duration_length_ratio` | near 1.0 | check the alignment |
| each save | `validation_pause_accuracy` | does not fall for long | stop earlier (overfitting) |
| each save | `gan_scale`, `discriminator` | no spike, not stuck at 2,000 | lesson 7, chart 4 |
| every 5,000 steps | fetch and evaluate | gates pass, better by ear | stop |

A loss of `nan` means the model broke. Stop. Lower the learning rate. Start from the last good checkpoint.

**Tracking in trackio.** The free HF plan has no live trackio Space, so a watcher replays the run near-live:

```bash
INTERVAL=600 scripts/trackio_watch.sh tiny-voca-ar v2-base v2-a v2-b    # stop: touch work/trackio-watch.stop
```

Every 10 minutes it fetches each run's `metrics.jsonl`, feeds only the new lines into trackio at their training step
(`scripts/trackio_feed.py --incremental`), and syncs to the static Space `abdullah/tiny-voca-ar-tracker`. Use
project `tiny-voca-ar`: the static Space is bound to that one project, so v1 and v2 runs appear side by side. A
resumed run keeps its name, so X5 continues the same trackio run. Eval numbers go in with
`trackio_feed.py --values '{...}' --step <step>`.

**Stop rule.** Evaluate every 5,000 steps. Stop when `validation_predicted_mel` improves less than 0.5% over
10,000 steps **and** the gates pass. Do not run to `--steps` by habit.

Evaluate in the middle of a run (`inference.pt` is rewritten every 1,000 steps):

```bash
modal run scripts/modal_train.py --name <run> --fetch work/release/runs/<run>-<step>
scripts/eval_student.sh work/release/runs/<run>-<step>/inference.pt <run>-<step>-7001 7001
scripts/eval_student.sh work/release/runs/<run>-<step>/inference.pt <run>-<step>-7003 7003
.venvs/teacher/bin/python scripts/plot_metrics.py --metrics work/release/runs/<run>-<step>/metrics.jsonl \
  --output work/release/runs/<run>-<step>/charts
```

Always give the voice. Never copy it from another run.

After the run:

1. Close the ledger with the scaled seconds the wrapper prints:
   `python3 scripts/budget.py done <id> --gpu A10G --seconds <printed scaled seconds> --note "..."`.
2. Run the full eval and `scripts/sound_report.py`. Compare with v1, the teacher and the human ASC numbers.
3. Run the gates:

   ```bash
   PYTHONPATH=src python3 scripts/release.py stage --run work/release/runs/v2 --evals work/evals/student-v2-7001 \
     --teacher-evals <teacher eval folder> --h3 work/h3-v2-7001 --h2 <teacher h2 folder> \
     --corpus <corpus stats> --sound work/release/sound_report.json
   ```

4. Build a listening pack (`scripts/make_listening_pack.py`). Abdullah listens. Run H4 before anything is public.
5. Write the E17 row: question, pass rule, cost, result. Update the project memory and the project map.

---

## 8. The "better" rule (write it in E24 before v2 exists)

Default rule. Abdullah may change it, but only before he hears v2.

- **F1.** v2 has no more S1 faults than v1 on the same 43 cases. All digits correct.
- **F2.** v2 passes every gate in `release_gates.json` v1. WER at most 0.02 worse than v1.
- **F3.** For F1, F5, F6 and F7 faults, v2 has fewer ear-counted faults than v1, and no type is worse.
- **F4.** A v2 fault that the teacher also has (X3) counts as a teacher fault.
- **F5.** Abdullah listens to v1 and v2 side by side and decides.

Voice note: v1 speaks as M2; v2 speaks as 7001 and 7003. Compare words, digits and vowels directly. Compare
melody, pace and voice only with each model's own reference voice.

---

## 9. Buzz work (E26) reference

**Problem.** Some voiced sounds have a buzzy, machine-like tone. v1 measures 6.5 dB on the high-band harmonicity
detector against 4.2 dB for a human (`docs/eval.md`, F7).

**Likely cause.** The waveform head makes a pulse train that is too clean. The current spectrogram critic sees
magnitude only, so it cannot hear phase.

**Part A (code done, X4 tests it).** Training-only critics. The exported model does not change.

- `mrd-complex`: spectrogram critic on the real and imaginary STFT (2 channels).
- `msd`: HiFi-GAN multi-scale waveform critic at 1×, 2×, 4× pooling.
- `--critics` flag. Default `mpd,mrd` is the old set, so old runs still resume.
- A branch with a new critic set keeps the matching trained critics, starts the new ones fresh, and restarts the
  GAN fade-in.
- Critic parameters: 2.68M (old set) to 8.54M (all four). Training memory and time grow. X2 measures it.

**The buzz meter: `scripts/buzz_meter.py`.** Use it for every arm, on the same eval sentences:

```bash
python3 scripts/buzz_meter.py work/evals/student-<arm A> work/evals/student-<arm B> --output <file>.json
```

- **Decides: `hnr_high_db`.** Filter each clip to 3.5–8 kHz (Praat Hann band), then take the mean HNR (cc) of
  its voiced frames. Median over clips, with the 10th and 90th percentiles. Buzz is too much harmonic energy up
  high, so **lower is better**, down toward the teacher.
- **Reference values** (`docs/eval.md` F7; the script reproduces the first two exactly):

  | Set | High-band HNR |
  |---|---|
  | v1 eval set | 6.4 dB (5.5–7.1) |
  | SILMA, v1's teacher | 6.8 dB (5.3–8.2) |
  | VoxCPM2, v2's teacher | 3.7 dB (1.7–5.1) |
  | Human ASC | 4.2 dB (3.3–5.0) |
  | VoxCPM2 7001, round-3 validation (96 clips, 2026-12-02) | 3.8 dB (2.8–4.7) |
  | VoxCPM2 7003, round-3 validation (106 clips, 2026-12-02) | **9.0 dB (7.8–10.2)** |

  The meter depends on the voice. Compare a student with its own teacher voice, not with one number.

- **Report only: `flatness_1_4k`**, the 1–4 kHz voiced flatness that the buzz handoff first planned. It cannot see
  this buzz: v1 measures 0.099 and its own teacher SILMA 0.088, so the buzzy student looks *less* buzzy.
- **Changed 2026-12-01, before any arm ran:** the E26 pass rule used the 1–4 kHz flatness gap. It now uses
  high-band HNR, because only that measure separates v1 from a human voice.
- v1's buzz came from its teacher (SILMA 6.8 dB). The v2 teacher is close to human, so v2 may lose much of the buzz
  from the data alone. Arm A measures that; arm B measures what the critics add.

The corpus gate `buzz_max_flatness` is a different, full-band check. Do not use it to judge this work.

**Listening pack.** `scripts/regate_corpus_v2.py listen` makes packs of corpus clips, not of model output. Use its
`listen_pack()` as a pattern for a two-arm blind pack.

**Rules for every arm.**

1. Never edit, splice or add silence to speech audio.
2. Do not change the pace or pitch settings of voice 7003.
3. Same start checkpoint, data, seed and steps for both arms. One change per arm.
4. `budget.py check` before each paid run. `budget.py done` after it.
5. A number alone does not decide. Abdullah's ears decide.

**Part B (only if Part A fails and Abdullah agrees).** A new waveform head. It changes the exported model.

- B1: in `SourceFilter`, add a per-bin pulse gain and phase rotation as a second option. The cepstrum stays the
  default, so old checkpoints still load.
- B2: a shorter noise window of about 5 ms (128 points at 24 kHz, hop 32). The window must be 4 × the hop, and the
  hop must divide 256 (`config.py`).
- B3: tests for both options. ONNX export must work. The inference model must stay under the 5,000,000-parameter
  limit in `train.py`. Ask Abdullah if it grows by more than 10%.
- B4: A/B against the best Part A arm.
- Idea source: [nano-edge-tts](https://huggingface.co/drmhse/nano-edge-tts) (Apache-2.0). Read its `paper.pdf`.
  Do not use its weights: they are English only.
- Time box: 4 working days of code. Stop and ask if a step runs over.

---

## 10. Cost and budget

Basis: E4 (v1 annotation, 6,179 clips: prepare 0.38 + annotate 1.01 USD) and the X2 speeds with the 24 GiB
container: arm A about **0.17 USD per 1,000 steps** (2.47 steps/s), arm B about **0.27 USD** (1.57 steps/s).

| Item | Estimate | Measured |
|---|---:|---:|
| X1 annotation smoke | 0.05–0.10 | **0.09** |
| X2 trainer smoke, both arms | 0.10–0.20 | **0.18** |
| X3 teacher on 43 cases | 0.05–0.10 | **0.04** |
| E30 full annotation (11,066 clips) | 2.00–2.60 | **2.18** |
| X4 from scratch: shared start 0 → 8,000 (no critics, about 8 steps/s) | 0.55 | **0.83** |
| X4 arms, 8,000 → 14,000: A 1.10 + B 1.70 | 2.80 | **3.06** (A 1.20, B 1.86) |
| X5 winner, 14,000 → 40,000 | 4.60 (A wins) or 7.20 (B wins) | **4.86** (A) |
| Evaluations every 5,000 steps (laptop CPU) | 0 | — |
| Export to ONNX, release gates, HF model upload, site (local + free HF) | 0 | — |
| Safety margin for a preemption or a failed try (about 10%) | 1.00 | — |
| **Full training, from the X1 test to the published model** | **about 10.70 (A wins) or 13.30 (B wins)** | **11.27** (2026-12-02, with the teacher H2 check; uploaded, public) |
| Every 10,000 extra steps, if v2 still improves at 40,000 | A 1.72, B 2.70 | — |

**From scratch (decided 2026-12-01) costs more than the fine-tune.** Abdullah has about 12 USD for the whole
training. If arm B wins, the plan is about 0.85 over; the stop rule may end it earlier, and stopping B near
35,000 steps saves about 1.35.

**Approved 2026-12-01 (Abdullah):** first +6 USD (52 → 58), then, after checking his budget, "fine with both cases":
+4 more (58 → 62), which covers the from-scratch plan if either arm wins. The caps in the commands are reservations
with headroom for start-up and preload; the ledger is closed with the measured time.

Price each stage before it runs. Round 3 showed why: the render cap did not cover scoring, and the real cost was
about 10.60 USD, not 8 (`docs/dataset.md §3`).

### What v0.1.0 and v0.2.0 cost

All numbers are USD from `experiments/ledger.jsonl`. The ledger uses Modal list prices plus 10% for CPU and memory, so
the bill on the Modal dashboard can differ. Work on the laptop costs 0. Failed runs are included.

| Step | v0.1.0 | Ledger IDs | v0.2.0 | Ledger IDs |
|---|---:|---|---:|---|
| Speech corpus: render, screen, and publish | 8.85 | E7-pilot, E13, E3, E7-dataset | 9.26 | E28 |
| Features and alignment | 1.42 | E4 | 2.28 | E30 |
| Training | 12.63 | E5 | 8.92 | E17, E26 |
| Teacher evaluation | 0 | local | 0.07 | E24 |
| **Total** | **22.90** | | **20.53** | |
| Accepted speech | 12.12 h | | 20.06 h | |
| Corpus cost per accepted hour | 0.73 | | 0.46 | |
| Training steps in the release | 79,955 | | 35,000 | |

Why the numbers differ:

- **Corpus.** Batched rendering made the teacher cheap: 15,343 clips cost 2.56. Screening then became the largest part.
  It cost 6.67, and 3.45 of that was one run that failed on a number in a transcript.
- **Training.** v0.2.0 trained for half the steps (40,000 against 79,955). Its 8.92 includes 1.86 for critic arm B,
  which lost the A/B test.

Experiments that are in neither total cost 16.05:

| Experiment | Cost |
|---|---:|
| Corpus rounds 1 and 2 (E16). They set the voices and the score sheet, but v0.2.0 trained on round 3 only | 12.14 |
| Batched rendering tests (E23, E27) | 2.03 |
| Teacher pilot (E18), weight compression (E19), and aligner calibration (E29) | 1.88 |

The whole project cost **59.48**: 36.85 in November 2026 and 22.63 in December 2026. Modal gives 30 USD of free credits
a month on its Starter plan. Those credits helped pay for this project.

---

## 11. Decisions waiting on Abdullah

Each item has a default. If he does not answer, use the default.

| # | Decision | Default |
|---|---|---|
| 1 | Raise the ledger cap for annotation + A/B + run | **Answered 2026-12-01: yes, cap 62 (both A/B outcomes)** |
| 2 | Buzz A/B before the long run, arm length | **Answered 2026-12-01: A/B first, the winner continues.** 6,000 steps per arm |
| 3 | Aligner offset (E29) | **Settled by the rule: keep −19 ms** (human control −14.7 ms) |
| 4 | Must C1 (153 labels) be done before X4? | **Changed in practice 2026-12-01:** X4 and X5 ran unattended, and G1 is kept because nobody listens to v2 before C1. **G1 broken 2026-12-02:** Abdullah heard the v2 packs before C1. C1 is still due; note the bias beside F3 and F5 |
| 5 | Sheet v3.3 blocks E17? | No. It blocks the next corpus re-score only |
| 6 | v2 test voice | 7001; score 7003 too |
| 7 | Book items P3.2 to P3.4 | Next data round, not v2 |
| 8 | v1 replay if forgetting shows | No replay. Stop early instead |
| 9 | Part B (new waveform head) | Only if X4 fails |
| 10 | Severity levels, "better" rule, second listener | As written in `docs/eval.md` |
| 11 | Voice rights and a public flip | Private until he listens |

---

## 12. What can go wrong

- A run name already exists: pick a new `--name`, or pass `--resume` on purpose.
- A checkpoint does not load: the front-end fingerprint differs. Use the matching code or annotate again.
- Arm B runs out of memory: X2 shows it first. Lower `--batch-frames` for both arms, never for one arm only.
- The voice sounds robotic after many steps: check the rejection rate and alignment plots first. Then train longer.
- A judge crashes on one bad input: catch the known error at the judge boundary. Keep the score sheet frozen.
- `modal app logs` shows nothing for a running app. Do not pipe `modal run` through `tail`.

## 13. Words with one meaning each

- **Model**: the 4.5M-parameter program you train.
- **Teacher**: VoxCPM2 for v2 (SILMA for v0.1.0). It makes audio. It never trains.
- **Voice**: a slot in the model. v2 has 7001 and 7003.
- **Front end**: the rules that turn Arabic text into phonemes.
- **Checkpoint**: a saved copy of the model numbers. `inference.pt` is enough to render. `last.pt` is needed to
  resume or branch.
- **Critic**: a small network used only in training. It tries to tell real audio from model audio.
- **Arm**: one version in an A/B test.
- **Manifest**: the list of accepted clips.
- **Annotation**: spectrogram frames paired with timed phonemes.

## 14. Facts about this repo

- Training uses only Apache-licence-clean audio. `docs/experiments.md` row E9 records why.
- A teacher cannot be continued into this model. The designs differ. The teacher only makes data.
- v0.1.0 is on Hugging Face (`abdullah/tiny-voca-ar`). The round-3 dataset is private. Only Abdullah changes
  visibility.

---

## 15. The model

> Merged from `docs/model.md` on 2026-12-01 (original kept in `docs/archive/`).

### Model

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

### Voices

Two voice slots, named in `Config.speakers`. Both voices of the next model are male.

| Model | Slots | Trained voices |
|---|---|---|
| v0.1.0 (released, private) | `F2`, `M2` (the upstream layout) | `M2` only: the Arabic Speech Corpus speaker as SILMA rendered him. `F2` is untrained and makes noise. |
| Next (corpus v2) | `7001`, `7003` (the default since 2026-11-21) | Both. Two male VoxCPM2 voice-designed narrators: 7001 (median F0 ≈ 118.6 Hz) and 7003 (≈ 106.9 Hz, a faster reader). See `docs/dataset-card/release-v2.md`. |

A fine-tune from v0.1.0 (`--init-from ... --new-data`) renames the slots in order, `F2` -> `7001` and
`M2` -> `7003`, and records the mapping in `recipe.json` (`branched_from.voice_slots`). Feature files store the
slot number, so renaming keeps them readable. `infer.py` takes the voices from the checkpoint and, with no
`--voice`, uses the first trained one (`M2` for v0.1.0, `7001` otherwise).

### Data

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
(`docs/dataset.md §1`).

Phoneme durations come from forced alignment with `facebook/wav2vec2-lv-60-espeak-cv-ft`, used only to label the
training data. The annotation format is described in [annotations-v3.md](training.md).

### Training

Two phases: spectral losses only for the first 8,000 steps, then an added adversarial loss with multi-period and
multi-resolution discriminators (training only, 2,675,312 parameters). v0.1.0 trained from scratch for 79,955
steps on a Modal A10G, in two legs (E5, E5b), on the 5,968 train clips.

The next run fine-tunes from v0.1.0 on corpus v2 through `scripts/modal_train.py` (`--init-from`, `--new-data`,
`--annotations`; lesson 11). Validation now scores 122 clips by default (`--validation-size`, was 32).

### Evaluation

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
v0.1.0: training row `written_v1-0005` contains it (`docs/dataset.md §1`, L4). H4, the native listening test, has
not run.

### Third-party components

Front end: rule-based, written for this project (no dizione, no eSpeak NG at inference). SILMA TTS (Apache-2.0,
v0.1.0 training audio), VoxCPM2 (corpus v2 audio), `facebook/wav2vec2-lv-60-espeak-cv-ft` (Apache-2.0, alignment
and judge 1), Whisper large-v3-turbo (MIT, screening and evaluation), ClArTTS transcripts and the Arabic Speech
Corpus (CC BY 4.0).

The design builds on FastSpeech 2, DDSP and the neural homomorphic vocoder,
and HiFi-GAN and UnivNet. No code or weights from these projects are used.

---

## 16. Annotation format (v3)

> Merged from `docs/annotations-v3.md` on 2026-12-01 (original kept in `docs/archive/`).

Annotation layer for the recordings in this dataset at revision
`93dfa15bf40ec278a3ea1b418294c5620d850a8f`. It adds, for every accepted
recording, the phoneme token sequence and the number of acoustic frames each
token lasts. The audio shards are untouched; nothing here replaces them.

The repository history was squashed before release, so that revision can no
longer be fetched. The batch 1 audio shards in `data/` are the same files in
the current revision.

Annotation fingerprint: `ebed758f71eb2af6d241a1badd9ee951ceb05e7605ad719507d77468a6341bdd`
(training checkpoints record it and refuse manifests from another run).

### What was wrong before

* The old front end piped text to `espeak-ng --stdin` without a final newline.
  eSpeak NG 1.51 then drops the last character of the input, so the last
  phonemes of every clause were wrong ("lips" became `l ɪ p`, "forever" became
  `f ɔː ɹ v`). 294 of 300 sampled rows were affected.
* Tokens were the UTF-8 bytes of the IPA string: 2.5 byte tokens per phoneme,
  3.3 frames per token, and each byte (including stress marks, length marks and
  spaces) had to own at least one frame.
* Durations came from a learned aligner that collapsed in all three attempts.

### How these annotations were made

1. **Text to phonemes.** eSpeak NG 1.51, voice `en-us`, `--ipa --sep=_`, input
   terminated by a newline. One token per eSpeak phoneme (59 phones), stress as
   a separate 0/1/2 feature, explicit tokens for utterance edges, word
   boundaries and punctuation. 76 symbols in total; no unknown phoneme occurs
   in the corpus.
2. **Forced alignment.** A pretrained phoneme recogniser,
   `facebook/wav2vec2-lv-60-espeak-cv-ft` (revision
   `ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4`, Apache-2.0), aligned each phoneme
   sequence to its recording with CTC Viterbi. **It was used only to annotate
   this data. None of its weights or outputs are part of the TTS model.** Its
   label inventory is the same eSpeak phoneme set, so one aligned label is one
   token.
3. **Boundaries.** This recogniser emits each label at the start of the phone.
   Measured against the pitch tracker's voicing flips on 300 recordings, a
   phone starts 19 ms before the start of its first emission frame (both
   voices). A phone lasts from its onset to the next phone's onset.
4. **Pauses.** Silence (frame level below the recording's loud level minus
   45 dB) between two phones is given to the pause-capable token there: BOS,
   EOS, punctuation, or the word boundary. At least 75 ms of silence is needed,
   otherwise the gap stays with the phones (stop closures).
5. **Frame grid.** Durations are counted in 256-sample frames at 24 kHz, frame
   `i` centred on sample `i * 256`, the same grid as the stored mel and pitch
   features. They sum to the frame count exactly and every phoneme has at least
   one frame.

A second pass that re-timed boundaries with a small classifier trained from
scratch on these labels was evaluated (`refined-1`, `refined-2`). It did not
improve the timing probe below, so it is **not** used. The files are kept for
reference.

### Quality checks

| Split | Accepted | Rejected | Hours accepted |
|---|---:|---:|---:|
| train | 8,186 | 40 | 10.02 |
| validation | 714 | 4 | 0.74 |
| test | 590 | 6 | 0.70 |

Rejected rows are listed with reasons in `<split>.rejected.jsonl`: 30 where the
pitch tracker found voicing in under half of the vowel frames (creaky or
breathy recordings), 19 with more than a quarter of phonemes weakly matched and
2 with low mean confidence. The weak matches are mostly numbers that eSpeak and
the teacher TTS read differently ("1-800-555-0147", "In 1681", "12/09/2026").
Sentence-level split isolation is unchanged: no text occurs in two splits.

Label-free timing probe over all accepted rows: at vowel to voiceless-consonant
and voiceless-fricative to vowel boundaries the voicing must flip.

| Voice | Boundary type | Boundaries | Flip within 1 frame (10.7 ms) | within 2 frames |
|---|---|---:|---:|---:|
| F2 | vowel to voiceless | 29,597 | 63.8% | 85.6% |
| F2 | fricative to vowel | 10,625 | 66.3% | 89.0% |
| M2 | vowel to voiceless | 29,617 | 58.0% | 81.2% |
| M2 | fricative to vowel | 10,685 | 65.9% | 85.6% |

The probe includes the pitch tracker's own jitter, so these are lower bounds on
boundary accuracy, not a comparison with hand labels (there are none).

Other statistics (`summary.json` has all of them, per voice and per phoneme):
mean phone length 7.5 frames (F2) and 7.0 frames (M2); 0.2% of phones last one
frame (97 to 99% did in the collapsed runs); a word boundary carries a pause in
0.8% of cases, a comma in 47%, a semicolon in 76%.

### Files

| File | Content |
|---|---|
| `train.jsonl`, `validation.jsonl`, `test.jsonl` | accepted rows: `id`, `speaker`, `text`, `symbols`, `tokens`, `stress`, `durations`, `frames`, `qc`, `provenance`, fingerprints |
| `*.rejected.jsonl` | rejected rows with reasons |
| `annotations.json` | identity of this run (front end, aligner revision, settings, source hashes), completion flag |
| `summary.json` | QC quantiles, timing probe, duration tables |
| `phonemes.jsonl` | front-end output per distinct text |
| `raw/` | per-recording alignment journal (resumable) |
| `refined-1/`, `refined-2/` | the evaluated, unused refinement passes |

`path` in a row is relative to the acoustic feature directory on the training
machine. Provenance fields (`text_id`, `origin`, `source_id`, `source_license`,
`source_url`, `teacher_model`, `reference_audio`) are copied from the source
rows; the dataset's `LICENSE.md` continues to apply.

### Limits

* No hand-labelled boundaries exist for this corpus; accuracy is estimated from
  the voicing probe and from whether a TTS model trained on these durations
  speaks intelligibly.
* A pause inside an eSpeak word group has no token and stays with a phone.
* Where eSpeak and the teacher TTS pronounce a word differently (heteronyms,
  some numbers), the token is eSpeak's and the audio is the teacher's.

Reproduce on the training machine:

```bash
python -m tiny_voca.annotate --features <acoustic feature dir> \
  --output <new directory> --dataset-revision 93dfa15bf40ec278a3ea1b418294c5620d850a8f
```

---

## 17. Parked plans: aligner calibration and voice names

> Merged from `docs/plan-parked.md` on 2026-12-01 (original kept in `docs/archive/`).

Plans approved but parked by Abdullah's word, awaiting their trigger. Each section is the
full plan; [docs/dataset.md §2 §7](dataset.md) carries the one-line
pointers. Executing any section still needs its trigger (or his explicit go).

### 1. Aligner onset AR calibration (measure-only)

Parked 2026-11-28. Trigger: the moment we adjust training scripts before the v2 training
run. Measure only — no adoption inside this plan.

Why: the onset offset is language-dependent. A Portuguese re-calibration measured −12 ms on
814 utterances vs the −19 ms English value; pauses did not move; phoneme durations shifted
1–3 ms. Our constant is English-era: `AlignmentSettings.onset_offset_seconds = -0.019`
(src/tiny_voca/align.py:61), measured on the v1 voices via
`scripts/calibrate_aligner_timing.py`; no report JSON was ever saved.

Changes at execution:

1. `scripts/calibrate_aligner_timing_ar.py` — adaptation of the existing script with
   Arabic voiceless sets: FRICATIVES = f θ s ʃ sˤ x ħ h (voiced ð z ɣ ðˤ excluded — no
   voicing flip); STOPS = t k q ʔ tˤ (no "p" exists; emphatic tˤ maps via `aligner_label`
   → "t̪"). Reuses `PhoneRecognizer`, `token_spans`, `phonemize`, `PHONE_SET`/`VOWEL_SET`
   (run with `PYTHONPATH=src`). Same report shape plus
   `suggested_onset_offset_seconds` = mean of per-speaker medians. `--count` default 800
   (mirrors the Portuguese sample); `--output` default
   `work/corpus-v2/audit/aligner_onset_ar.json`. New `--compare-offsets` flag: re-run
   `align_utterance` with −19 ms vs the measured offset on a sample; report per-phone
   duration deltas and pause-frame deltas (the Portuguese-style evidence).
2. Probe fix: extend `FRICATIVES` at src/tiny_voca/annotate.py:36 with x ħ h sˤ —
   Arabicizes the `fricative_to_vowel` timing probe; probe output only, no
   annotation-identity impact.
3. Smoke run (validates mechanics, not the number): build a tiny features dir from
   `work/teacher-pilot/voxcpm2/audio` (132 clips, voices 7001/7003) via `tiny-voca-prepare`;
   run the new script on the local RTX 3060 (CPU fallback); persist the smoke JSON under
   `work/`.
4. Real run: corpus-v2 features, `--split validation --count 800`, both voices; write the
   report JSON and record the result in docs/experiments.md.

Decision rule: suggested offset within ±5 ms of −19 ms → keep the constant; beyond →
Abdullah decides; default adopt BEFORE the v2 annotation run (`AlignmentSettings.to_dict()`
is embedded in annotation identity, so adopting before annotation avoids a re-annotate).

**Measured 2026-12-01 (E29, $0.0303, Modal cpu).** Suggested **+4.2 ms** (7001 +1.3,
7003 +7.0) against the current −19 ms, so the keep-window test fails and the constant is
unchanged. The measurement itself is weak: the slow narrator's voicing flips are found only
28–43% of the time, the two bracketing transition kinds mirror each other, and the sample is
the published validation split's **202** clips rather than 800. `--compare-offsets` shows
0/60 clips with identical durations and a 5.98 ms mean shift (the Portuguese re-calibration
moved 1–3 ms). Not enough to justify +4.2 ms. Options and the default are in `E29` of
`docs/experiments.md`.

Defaults: local RTX 3060 over Modal (modal CLI not installed locally); e0 features excluded
(77 .pt, F2/M2 — may hold English audio); teacher venv needs `PYTHONPATH=src` (tiny_voca is
not installed in it); torchaudio optional (align.py falls back to the numpy CTC path).

### 2. F2/M2 → 7001/7003 cleanup (3 tiers)

Parked 2026-11-28. Full trace done; nothing in the core pipeline breaks: speaker identity
is index-based (`nn.Embedding(len(c.speakers))`, src/tiny_voca/model.py:247); names flow
from each checkpoint's own saved config; `train.py compatible()` relabels by position
(F2→7001, M2→7003) and records it in `recipe.json`; `default_voice()` (infer.py:106) is the
one intentional F2/M2 branch, for v1 checkpoints.

Tier 1 — scripts. Trigger: WSP round 2, or any eval against a v2 checkpoint.

- `scripts/modal_wsp.py:167` `speakers.index("M2")` → ValueError crash on a v2 checkpoint
  (also M2 defaults at :79,141,244)
- `wsp_core.py:4,103`, `wsp_score.py:83`, `wsp_release.py:175`,
  `make_listening_pack.py:5,59,143`, `eval_student.sh:10` (`VOICE=${3:-M2}`),
  `teacher_pace_e14.py:53` + `teacher_pace_test.py:72` (v1 voices.json),
  `release.py:187-188` (literal "F2" filter), `check_harakat.py:38` (name-keyed
  voices.json lookup, incompatible with the `data/voices/voxcpm2/voices.json` schema),
  scratch `code/wsp_loader.py:5,55`
- Fix: defaults → `default_voice(model)` / checkpoint-driven lookup; guard the `index()`
  call; make `check_harakat.py` schema-aware.

Tier 2 — docs, **done 2026-12-01**:

- `PRODUCT.md:27,32` — no longer names F2/M2; the voice list now follows the shipped checkpoint.
- `docs/eval.md ("Testing for free"):60` — dropped `--voice F2`; the section now states that `--voice` defaults to the
  checkpoint's first trained voice and that a voice the checkpoint lacks is an error.
- `docs/eval.md:206,213` — `--voice <voice>` plus the rule "name the voice you are testing, never copy it from
  another run". The B1 command at :317 keeps `--voice M2` (correct: it scores v0.1.0) with a note that a v2
  repeat uses `7001`.
- Also fixed: `docs/eval.md ("Listening guide"):58` ("the default is F2" was wrong since G7), and
  `docs/model-card/release-v1.md:87` (now scoped to this build, with a pointer to the corpus-v2 names).
- Left alone on purpose: `docs/dataset.md §8:102` (dated v1 pilot record),
  `docs/training.md §16` and `docs/dataset.md §1` (F2 = acoustic formant), `docs/eval.md` F1–F9 codes,
  `docs/model-card/README.md` (upstream tiny-voca's English card, not ours).

Tier 3 — site labels. Trigger: v2 export/release ONLY, together with the runtime
config.json regeneration: `site/src/pages/index.astro:28,31,87` hardcodes F2/M2 labels over
index-valued radios; `site/public/runtime/assets/config.json` still ships v0.1.0 names
(`"voices": ["F2","M2"]`). The worker (worker.js:141) and `studio.ts:199-200` are
index-based and name-agnostic — swapping labels before the export mislabels whichever
model ships. lessons/11 rule: never hardcode voice names in the site.

Never touch: legacy-compat tests (test_infer.py:271-276, test_data.py:26-105,
test_web.py:439-445 pins), e0 artifacts, the `web/` demo, "F2" = acoustic formant in
plan-round3.md, F2/F3/F9 eval fixtures in eval.md, M1–M5 style presets in
modal_teacher_pilot.py:244.

---

## Sources merged into this file

| File | What happened to it |
|---|---|
| `docs/training.md` (old first-timer guide) | Rewritten here, sections 1 and 12 to 14 |
| `docs/plan-v2-training.md` | Merged here, sections 0, 2, 3, 5, 7. Moved to `docs/archive/` |
| `docs/handoff-buzz-reduction.md` | Merged here, sections 6 and 9. A1 to A4 are done. Moved to `docs/archive/` |
| `docs/lessons/11-second-training-runbook.md` | Kept as a lesson. Its status section is dated 2026-11-25. Live status is here |
| `docs/eval.md` "Before training v2" | Kept. Sections 5 and 8 point to it |

| `docs/model.md` | Merged here unchanged as section 15. Moved to `docs/archive/` |
| `docs/annotations-v3.md` | Merged here unchanged as section 16. Moved to `docs/archive/` |
| `docs/plan-parked.md` | Merged here unchanged as section 17. Moved to `docs/archive/` |

The other project documents: `docs/dataset.md` (how the audio is made), `docs/eval.md` (how a model is tested),
`docs/experiments.md` (the register).
