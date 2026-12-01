# Dataset creation

This is the only dataset document. It holds everything about the text, the teacher audio, the quality gates and
the published datasets. It merges eight files (list in the contents below). The original files are kept in
`docs/archive/` as history.

The four project documents are:

- `docs/dataset.md` (this file): how the training data is made.
- `docs/training.md`: how the model is trained, and the v2 plan.
- `docs/eval.md`: how a model is tested, by script and by ear.
- `docs/experiments.md`: the register of every experiment, its pass rule, cost and result.

Sections 1 to 8 are the merged files, unchanged except for heading levels and links. Their own "status" lines are
dated. **Section 0 is the current state; trust it over older status lines below.**

---

## 0. Where the dataset is now (2026-12-01)

**Round 3 is done and published.**

| Thing | Value | Source |
|---|---|---|
| Dataset | private HF `abdullah/tiny-voca-ar-v2-r3` (card `docs/dataset-card/release-r3.md`, no model weights) | E28 |
| Accepted clips | **11,066 of 15,343 (72.1%), 20.06 h**. 7001: 5,550. 7003: 5,516 | E28, card |
| Splits | train 10,864 clips, validation 202 clips | card |
| Text | `data/text/corpus_v2_r3.jsonl`, 7,672 rows: prose 5,411, utility 1,918, course 343. Includes the 200 E23 long passages. Train 7,525 rows, validation 147 | build stats |
| Teacher | VoxCPM2 through the batched nanovllm engine (`--stage nano-full`), narrators 7001 and 7003, 8 A10G shards. Generation 89× faster than PyTorch | E27, E28 |
| Gates | frozen score sheet v3.2 (`scripts/score_sheet_v3.json`), 8 T4 shards | E28 |
| Where the audio is | Modal Volume `tiny-voca-corpus-v2`; scores in `score-1796130544/` | `scripts/modal_publish_r3.py` |
| Cost | about 9.26 USD: render 2.56, failed score 3.45, score 3.22, publish 0.04 | ledger |
| Leak check | 0 eval sentences in the text | `scripts/leak_check.py` |

**Not in round 3** (each is a candidate for the next data round):

- The 900 E22 entity rows (`.tsv` files). No builder reads them. The 47 open adjudicated text errors are all in
  these files, so none is in the rendered audio.
- More book prose, more punctuation kinds and pausal forms (waqf) at commas (book plan P3.2 to P3.4, section 8).
  These change text or the front end, so they wait for the next round.
- ClArTTS classical text.
- A VoxCPM2 `inference_timesteps` A/B (10 against 25 steps).

**Next step for this data:** turn the accepted clips into training annotations (E30,
`scripts/modal_annotate_r3.py`). That step is in `docs/training.md`.

### How to make the next dataset round, in order

1. Write or collect text. Fully vocalized. Run `check_written_r3.py` and `scan_text_quality.py --strict`
   (section 1).
2. Run a char-3gram near-duplicate scan. The text checks see only exact 8-word runs, but the builder drops
   near-duplicates without a warning (section 1).
3. Build: `build_corpus_v2_r3.py --cap-per-file 250`. Then `preflight_corpus_v2.py launch` and `leak_check.py`
   (section 2).
4. Price the render **and** the scoring before you start. Reserve one cap for each. Run a 200-clip score smoke
   first (section 3).
5. Render with `nano-full`, score with `score-scale`, combine the shards with `combine_score_shards.py`
   (section 2).
6. Publish with `modal_publish_r3.py`. Card counts come from `publish_corpus_v2.fill_card`; never type a count
   (section 2).

Rules that never change: never edit, splice or add silence to speech audio; never change the pace of voice 7003;
no Modal spend without Abdullah's go; never generate a Quran verse.

### Contents

| § | Topic | Merged from |
|---|---|---|
| 1 | Round-3 text plan: size, blocks, hard cases, measurement rules, long passages (E23) | `docs/archive/plan-round3.md` |
| 2 | Round-3 render runbook: frozen sheet, reject analysis, render sequence, reproducibility | `docs/archive/handoff-round3-render.md` |
| 3 | Lessons from the round-3 run: budget, crash guard, GPU memory, speed | `docs/archive/lessons-round3-dataset.md` |
| 4 | Corpus quality design: text contract, voice contract, best-of-N, judges, coverage, ears | `docs/archive/corpus-quality-design.md` |
| 5 | Education diversity (E21) | `docs/archive/plan-dataset-v2-education-diversity.md` |
| 6 | Entity rows and front end v4 (E22) | `docs/archive/plan-entities-r3.md` |
| 7 | Teacher settings: the "quality recipe" phrase | `docs/archive/notes-tts-quality-recipe.md` |
| 8 | Reading a whole book (E25): book text, book test set, done rule | `docs/archive/plan-book-reading.md` |

---

## 1. Round-3 text plan

> Merged from `docs/plan-round3.md` on 2026-12-01 (original kept in `docs/archive/`).

Abdullah, 2026-11-21: reach **15 final hours**. Round 3 adds hard sentences only, all of them correct. The core
keeps the round-2 block mix. About 15% are rare cases, and the set is chosen to fill measured gaps and blind spots.

### Status (2026-11-21, evening)

| item | state |
|---|---|
| `data/text/corpus_v2_r3.jsonl` | **Not built.** A test build (`work/corpus-v2/r3_test.build_stats.json`) made 367 rows: course 229, utility 92, prose 46. Target is 6,800. |
| Authored text | `written_r3/question.txt` 41 lines, `written_r3/service.txt` 62 lines, the domain batch (2026-11-22): `airline.txt`, `banking.txt`, `retail.txt`, `telecom.txt`, 250 lines each = 1,000, and the Arabic-primary batch (2026-11-22, Abdullah's order): `arabic_primary_grammar.txt` 500 + `arabic_primary_reading.txt` 500 = 1,000 (grades 1-6 register: grammar patterns and 2-3 sentence mini-passages). Held: `written_r3_hold/dad.txt` 41 lines. |
| Arabic-primary checks (2026-11-22) | Both files pass all local gates: fully vocalized (`mark_ratio ≥ 0.5`), 40-160 stripped chars, no digits/Latin/dialect, no 8-word near-duplicates within or across files, no eval-set leaks, front end clean of unknown phones, lam-shadda convention normalized. |
| Advanced Arabic + sciences batches (2026-11-22, Abdullah's order, executed) | **Done: 1,000 rows in 7 files** — `arabic_advanced_grammar.txt` 150, `arabic_advanced_stories.txt` 150, `arabic_advanced_literature.txt` 100, `arabic_advanced_essays.txt` 100; `science_biology.txt` 200, `science_chemistry.txt` 150, `science_physics.txt` 150 (no formulas, numbers spelled). All gates green (checker: `scripts/check_written_r3.py`, new — runs marks/length/digits/Latin/dialect/contract/lam-shadda/8-word dups/leaks/front-end per chunk and cross-file, plus skeleton-drift warnings and punctuation stats). Corpus-wide across the 13 vocalized files: ؟ 20.4%, ! 0, ، 0.17 per sentence, 0 duplicate 8-word runs. Known polish item: the filler adjective الْمُمْتَدّ remains dense in the science files (~0.6 per line after a mechanical rotation pass) — a later hand pass can vary it. Authoring gotchas found this round: bare-form dialect collisions (دُوَلَ، شَكَوَ) get dropped by the builder's `dialect_hits` even when the vocalized word is correct MSA — avoid them; the sukun-on-lam-before-sun-letter article form (الْرِّمَلِ) crept in repeatedly and was normalized to الرِّمَلِ by a script; two lint rows in the committed arabic_primary_grammar (letter-teaching sentences) and one telecom row were fixed pre-build. |
| Domain batch checks (2026-11-22) | All four domain files pass locally: fully vocalized (`mark_ratio ≥ 0.5`), 40–160 stripped chars, no digits, no Latin, no dialect words, no 8-word near-duplicates within or across the four files, no eval-set leaks (`evalset.LeakFinder`), front end reads every line with no unknown phones. Punctuation: `؟` 41% (target ≥ 6%), `!` 0 (target ≤ 1%), `،` 0.43 per sentence (target ≤ 1). The build must raise `--cap-per-file` (default 30 picks per file; pass `--cap-per-file 250` or higher). Provenance (Abdullah, 2026-11-22): the four domains are the spoken domains of SpeechGym (arXiv 2608.26432, Aug 2026) — airline, retail, telecom, banking on τ²-bench; our sentences are original, only the domain choice follows it. |
| Score sheet | Still v3.2 (`scripts/score_sheet_v3.json`). v3.3 (ق, ص/ط, speaker and digit-row rules) is not written. |
| ق line | **Decided by ear (Abdullah, 2026-11-29): no ق line, and the ق hold is lifted.** He heard a real ق in all 40 blind 7003 clips of `work/listen-qaf/`, including the 14 where the recogniser's k-over-q margin was above 2 (32 of 40 clips had k ahead). The k-vs-q margin is not a valid ق detector for 7003, so the 22% ق→ك figure is a recogniser artefact. The ق rows (subject rows and ق-dense passages) go back into the render input. |
| Leak check (L4) | Done: `scripts/leak_check.py`, pre-flight check `evalset.no_near_leak`. |
| Budget | 36.85 of 37 USD spent, 0.15 free. Checklist step 1 needs 0.25, so **every paid step is refused** until Abdullah raises the budget. |
| Release gates | `scripts/release.py` now gates pace, pitch movement, level, lead silence and Latin terms (E15, in progress). |

### Size

- Published so far: 1.97 h (1,297 clips).
- Hard sentences fail more often: about 38% vs 28% in round 2.
- **6,800 sentences × 2 voices × ~5.5 s × ~62% pass ≈ 13 h**, for about 15 h in total.
- Rendering needs about $48. That budget is Abdullah's decision; the text is free.

### Core: 5,780 sentences (85%), using the round-2 block mix without ClArTTS classical

| block | rows | source |
|---|---|---|
| utility | 2,953 | Round-3 templates (`templates_r3.py`), plus v1 phone/order/OTP/IBAN kinds, capped so numbers stay ≤ 25% of all rows. The rest is written service, talk and question sentences. |
| prose | 1,037 | Written fully marked (`data/text/written_r3/*.txt`). |
| course | 1,275 | Textbook OCR. About 550 raw rows are left, so the remaining scan-band pages get OCR. **Default:** any shortfall becomes textbook-subject prose (science, history, grammar). |
| poetry | 515 | Public-domain verses, fully marked. A verse is kept only if the voters agree, or if I review the words where they differ. **Default:** any shortfall goes to prose. |

Every core sentence is chosen for a high `scripts/hardness.py` score, and the batch must move the gap phones toward
natural MSA.

| measured gap (round 2 / natural share per phone) | target |
|---|---|
| ه 0.52, ذ 0.65, ض 0.67, long و 0.72, ك 0.73, ز 0.78, و 0.79 | ≥ 1.0 in round 3 |
| `؟` 8 of 1,268 sentences | ≥ 6% of sentences |
| `!` 13×, `،` 10× too many | `!` ≤ 1%, `،` ≤ 1 per sentence on average |

### Rule for hard cases (Abdullah, 2026-11-21)

A sound the teacher gets wrong, taught as-is, gets learned wrong by the student. A hard case goes in only
when **both** of these hold:

1. **A gate can prove each clip is right.** A clip that fails is dropped or retried; it is never kept.
2. **The teacher can say it right**: an accepted share large enough to be worth rendering, either as it is
   now or after a fix proven by an A/B plus Abdullah's ears.

If either fails, the case is **held** (`data/text/written_r3_hold/`) until both hold.

### Rare cases: 1,020 sentences (15%), each with its status

| case | rows | gate that proves it | teacher today | status |
|---|---|---|---|---|
| questions with هَلْ / أَ / مَاذَا / لِمَاذَا, vocative يَا | 80 + core | WER, label fit | question reject 10–17% (below average) | **in** |
| wasl after a long vowel (فِي الْبَيْتِ) | 100 | label fit: a broken wasl adds phones | caught by gates in round 2 | **in** |
| و followed by ا (كَتَبُوا) | 80 | label fit | ears found errors; gates now catch them | **in** |
| sentence-initial ال, hamzat al-wasl verbs | 80 | initial ʔV LLR, label fit | ears: wrong | in, once the initial-LLR gate is calibrated |
| إِلَّا، إِنَّ، أَنَّ | 80 | label fit (the إ kasra is now written) | relabel proof 160/174 | **in** |
| hamza seats (سُؤَال، شَيْء، آ) | 120 | label fit | average | **in** |
| ة inside an idafa, read as t | 60 | label fit | average | **in** |
| ق dense | 90 | rivals check: q vs k / ʔ / ɡ (human: q wins 94%) | 7003 30% toward ك | in **only** if the gate drops the ك takes (being measured now) |
| ص / ط before /a/ | 90 | F2 check (human AUC 1.00 / 0.98) | being measured now | in once the teacher's F2 is near human |
| ض / ظ dense | 140 | rivals check, F2 (AUC 0.80, weak) | **soft in 69–78%** | **HELD** (`written_r3_hold/dad.txt`). Possible fix: a narrator prompt that contains emphatics (the current one has none). Needs credit for an A/B. |
| rare dense forms (هَنَّأُوا) | 100 | label fit | falls back to the common form | **HELD** until an A/B of a lighter-tashkeel teacher input |
| shadda after a long vowel (دَابَّة) | in the 90 above | none: shadda length can't be measured yet | unknown | **HELD** until a duration check works on human speech |

Held rows are replaced by core rows, so the total stays 6,800.

### Speed: batched teacher (needs credit)

- Round 2 used the PyTorch `generate()`, one clip at a time: RTF 0.82 on an A10G.
- `scripts/teacher_nano.py` (logic) plus the `modal_corpus_v2.py --stage nano-smoke` runner use nanovllm-voxcpm,
  which supports VoxCPM2, Way 2 prompt + reference, and a seed per request. Its README benchmark shows about
  95× the throughput per GPU at 64 concurrent requests (VoxCPM 1.5).
- Every request has a length cap set from its phone count. A take that is too slow or too fast for its pace,
  or that hits the cap, gets one retry at seed + 1.
- Gate: the stage launches only if `budget.py check` finds its full cap free, and the function timeout is derived
  from that cap. Today it is **refused** ($0.15 free, $0.25 cap).
- Before round 3: run the smoke on the 40 A/B rows × 2 voices, then compare the gates and Abdullah's ears against
  the PyTorch Way 2 takes.
- **Measured 2026-12-01 (E27, not the upstream claim):** `gpu_memory_utilization=0.9` OOMed at 64 concurrency on
  A10G; 0.7 works. One A10G, 64 concurrent requests: RTF 0.065 = 11.3× the PyTorch Way 2 A10G baseline (0.732).
  Split across 12 concurrent A10G shards: generation RTF 0.0221 = 33.1×, but 8.5× end-to-end because each shard
  spends about 50 s loading the model. Across 24 shards: generation 43.7×, end-to-end 7.0×. Across 48 shards:
  generation 48.3×, end-to-end 4.4×. With 600 rows (1,200 clips) on 12 full shards: generation **75.7×**,
  end-to-end **28.3×**. Small shards give fewer requests per shard, so batching gets weaker and model load dominates.
  The 100× target is **not proven on this setup**; best measured generation speedup is 75.7×. Pilot spend $1.97 of
  $5. Quality on the 120-clip one-GPU pilot: frozen sheet accepted 77/120 (64.2%); on the 80 rows with a
  PyTorch twin, nano 56/80 vs PyTorch 34/80. Blind A/B pack is in `work/listen-nano-vs-pytorch/`: all 80 tied.
  Full round-3 render (E28, 8 A10G shards, 15,343 clips): generation RTF 0.0082 = 89.0x, end-to-end 81.4x.
  100x is still not reached on this setup. Scoring runs on 8 T4 shards. Budget and crash lessons:
  `docs/dataset.md §3`.

### "Correct" means all of these

1. I write the sentence fully marked (marks on at least half its letters, so `mark_ratio ≥ 0.5`). The builder keeps
   it verbatim.
2. Three diacritizers read the bare line. Every word where they read differently is listed in `disagreements`, and I
   review each one. They never change the text.
3. The text contract (`text_contract.lint`), the front end with no unknown phones, the eval-set drop, and the
   near-duplicate drop against all round-2 rows.
4. Textbook rows: if a voter contradicts the source's own marks, the row is dropped (`transfer_marks`).
5. Left out: phonics drills (100% fail; a text problem) and acronyms without an alias (50–100% fail).

### Next dataset run: checklist (run in order, only when credit is free)

Every step must first pass `python3 scripts/budget.py check <id> --cap <cap>`; the Modal stages call it
themselves and refuse otherwise. After each run, close it with `budget.py done <id> --gpu <gpu> --seconds <billed>`.

| # | step | command | cap | go / no-go |
|---|---|---|---|---|
| 1 | Batched-engine smoke: 40 A/B rows × 2 voices, Way 2 | `modal run --detach scripts/modal_corpus_v2.py --stage nano-smoke` | $0.25 (A10G, timeout ≈ 12 min) | Records throughput RTF and load time. |
| 2 | Score the smoke | `--stage score --manifests nano-smoke --text data/text/ab_smoke_r2.jsonl --sheet scripts/score_sheet_v3.json` | ≈ $0.10 (T4) | Gate yield within 5 points of the PyTorch Way 2 takes (7001 30/40, 7003 28/40); pace per voice unchanged (7003 is **not** retuned without Abdullah). |
| 3 | Ears: listening pack of nano vs PyTorch, same rows, blind | `scripts/regate_corpus_v2.py listen` (local, free) | — | Abdullah judges them equal or better. Otherwise the bulk run stays on PyTorch. |
| 4 | Emphatic-prompt A/B for the soft ض | A new narrator prompt whose text contains ض ظ ص ط ق, made from an existing accepted clip of the same voice (never an edited sample). Run it on the held `written_r3_hold/dad.txt` rows. | ≈ $0.30 | The rivals and F2 checks must move toward the human figures, and Abdullah's ears must agree. Only then are the ض/ظ rows released from hold. |
| 5 | Lighter-tashkeel teacher input A/B for rare dense forms (هَنَّأُوا) | the A/B stage with two `teacher_text` forms | ≈ $0.20 | Label fit passes more often, with no new errors. Only then are the rare dense forms released from hold. |
| 6 | Round-3 bulk render, 6,800 rows × 2 voices | nano if steps 1–3 pass, else `--stage generate --out r3` | nano: estimate after step 1; PyTorch ≈ $48 | Abdullah approves the cap first. |

What has to be true before step 6 (all free, local):
- `data/text/corpus_v2_r3.jsonl` is built and passes the text contract.
- The disagreement list for the authored text has been reviewed.
- The ق and ص/ط gates are calibrated from `work/corpus-v2/audit-r2/` (rivals, F2, speaker, tail fit) and written
  into score sheet v3.3.
- The L3 digit-row WER normalization and the L4 containment and near-duplicate checks are in place
  (see "Lessons from the ABBL benchmark paper").
- Each gate of score sheet v3.3 has failed its own bad clip (see "Measurement rules for round 3", rule 1).

### Lessons from the ABBL benchmark paper (2026-11-21)

Source: Ouda, "ABBL: An Advanced Benchmark and Leaderboard for Comprehensive Evaluation of Arabic Language
Models", SILMA AI, 2025. It is an LLM benchmark, so its tasks do not transfer to TTS, but three of its method
lessons do. Each one below says what exists already and what round 3 adds.

#### L3. One judge rule per kind of row

ABBL found that one generic judge prompt failed, and moved to judging rules for each category.

- Exists: pace bands per block (score sheet v3.2), a separate vowel floor for course and digit rows (−6.5), and a
  digit gate that reads numerals and digit words on both sides (`scripts/run_evals.py`, audit 2026-11-21).
- Round 3 adds:
  - **Digit rows: WER after normalization.** Before WER is computed, convert the numerals that Whisper writes
    into the spelled digit words of the reference. In round 1, 174 digit rows failed `asr_mismatch` only because
    of this. The digit gate stays the judge of which digits were said; WER then judges only the other words.
    **Default:** if this normalization is not ready before step 6, digit rows are judged by the digit gate plus
    WER on their non-digit words only.
  - **Template rows (OTP, IBAN, phone, order):** each kind keeps the digit gate and adds a check on its format
    words (for example, the separator words that are said between digit groups).
  - Every new rule is written into score sheet v3.3 and frozen before the bulk render, the same as v3.2.

#### L4. The eval set must not leak into training (contamination)

ABBL trained small models on its own test set on purpose and got scores up to 9.8 out of 10. A 4.5M model can
memorize too, so a leaked eval sentence would make H3 and H4 look better than the model really is.

- Exists: `scripts/preflight_corpus_v2.py` check `evalset.drop_verified` drops a training row when its
  `scoring_text` is **exactly** an eval sentence.
- Round 3 adds two checks to the pre-flight, run on `data/text/corpus_v2_r3.jsonl`:
  - **Containment:** fail when an eval sentence appears inside a longer training row (after `scoring_text`).
  - **Near-duplicate:** fail when a training row shares any 8-word run with an eval sentence. Templates make
    near-duplicates likely, so a hit lists both texts for review instead of dropping the row on its own.
- The harakat minimal-pair words (`src/tiny_voca/harakat.py`) may appear in training sentences: the gates test
  words in new sentences, not the sentences themselves. The H2/H3 **test sentences** must not appear.
- **Default:** a row that hits either check is dropped from round 3.
- Built 2026-11-21: `scripts/leak_check.py` (tests in `tests/test_leak_check.py`), wired into the pre-flight as
  `evalset.no_near_leak`. First scan: `corpus_v2.jsonl` (round 1) and `corpus_v2_r2.jsonl` each hold one leak,
  `written_v1-0005` "نَعَمْ، هَذَا صَحِيحٌ تَمَامًا." contains eval case `short-3` "نَعَمْ، هَذَا صَحِيحٌ.". That row
  was in the v0.1.0 training set (`work/release/shards/1/manifest.jsonl`, split train), so the released model's
  score on `short-3` is not clean. The round-2 render set (`corpus_v2_r2_render.jsonl`, 865 rows) has 0 hits,
  so the published round-2 dataset is clean.
- Fixed 2026-11-21 (Abdullah: "fix both"):
  - The rule lives in `tiny_voca.evalset.LeakFinder`. Both corpus builders (`build_corpus.py`,
    `build_corpus_v2.assemble`, which round 3 uses) drop every hit, and `tiny_voca.prepare` rejects a **train**
    row that leaks ("leaks eval case short-3 (contained)"). So `written_v1-0005` cannot reach any future training,
    even from the v1 manifest. The text files of record are left as they were.
  - The shared-run check ignores numerals. Otherwise phone templates that share "+966 50" with eval case
    `phone-2` (7 digit words, plus "اتصل على") were flagged: `tpl-00037` in corpus v1 was the one such hit.
  - `scripts/preflight_corpus_v2.py` now reads `data/text/corpus_v2_r3.jsonl` by default (`--text` picks another
    build), and fails `text.exists` until round 3 is built.

#### L5. No verdict from fewer than 10 items

ABBL notes that 11 of its 22 categories have fewer than 10 questions, which is too few for a firm result.

- Exists: `harakat.GROUPS` has 30 groups and 92 words. Group sizes are 2 to 5 words, and 9 groups have only 2.
- Round 3 adds:
  - **Report rule:** a pass rate for a category, a group, a block or a voice is reported only when it rests on
    at least 10 clips. Below 10, the figure is shown with its count and marked "too few to judge", and it
    cannot pass or fail a gate on its own.
  - **More minimal pairs:** grow the vowel test toward at least 10 clips per contrast type (active/passive,
    shadda/no shadda, noun/verb, case ending), by adding groups and by rendering each word in more than one
    sentence. Shadda-only pairs stay `undecidable` for the recogniser and go to listening.
  - The rare cases in this plan get the same rule: a rare case with fewer than 10 accepted clips is reported,
    not gated.

### Measurement rules for round 3 (from `docs/lessons/metrics.md`, 2026-11-21)

The metrics review of v1 and the corpus rounds gives five rules. Each one applies to the gates and reports of
round 3.

1. **Every gate must be able to fail.** Before the bulk render, feed each gate of score sheet v3.3 one clip that
   must fail: a wrong digit, a dropped word, a wrong vowel, a fast take, a wrong voice. A gate that passes its bad
   clip is a bug. (Round 1's digit gate never fired.)
2. **No change is accepted on one number.** A gate change (a new floor, a new line) is reported with its effect on
   all gates and on the listening pack. (In E19 doubtful vowels improved while WER tripled.)
3. **Gate at the clip level with clip-level floors.** Vowel, label-fit and speaker lines are set per clip, from the
   share of human clips they reject. A per-vowel rate does not set a per-clip line: 1.5% doubtful vowels is 56.6% of
   human clips with at least one.
4. **Report the mean and the median.** Acceptance, WER and pace are reported per voice and per block as both. A
   median of 0 can hide a bad tail.
5. **Name the RTF convention.** Teacher figures are generation time / audio time (lower is faster). The batched
   engine smoke (step 1) reports the same convention, so it compares with round 2's 0.82.

One finding is about the text. In v1, validation `pause_accuracy` fell from 0.961 (step 8,000) to 0.930 while
training reached 0.998. The model memorised where its training sentences pause. Round 3's targets for `؟`, `،` and
`!` already add pause variety. **Default:** keep those targets; do not add more comma-heavy rows to fix it.

### Audit results so far (round-2 audio, local CPU, `work/corpus-v2/audit-r2/`)

- **Endings (signal):** no cut clips. Every clip ends with ≥ 90 ms of silence (median 130 ms) and decaying energy,
  and spaced vs attached final punctuation makes no difference.
- **Speaker similarity:** no drift. Teacher median 0.95 (7001) / 0.91 (7003), human same-voice median 0.82. The
  only clips below the human 1% line (0.724) are one-word clips under 1 s; the encoder can't judge audio that short.
  Gate for v3.3: similarity ≥ 0.724 when the clip is ≥ 2 s; shorter clips are marked unjudgeable. It removes 0 clips
  from round 2.
- **Emphasis, measured by F2 of /a/ (Hz drop vs the plain consonant, AUC):**

  | sound | human | 7001 | 7003 |
  |---|---|---|---|
  | ص | 416, 0.98 | 286, 0.91 | 371, 0.92 |
  | ط | 401, 0.94 | 258, 0.91 | 380, 0.90 |
  | ض | 400, 0.90 | 335, 0.95 | 376, 0.93 |

  The teacher's emphasis is there; it is weaker in 7001.
- **ض is not "softened toward د."** The teacher says the modern MSA emphatic stop [dˤ]: the recognizer hears d in
  70–77%, but F2 shows the emphasis. The human ClArTTS reader says a classical ظ-like ض (ð in 81%). The old card
  claim compared against that classical reader. Whether the ض rows come off hold is decided by Abdullah's ears, not
  by this measure.
- **ق → ك:** human 6%, 7001 4%, 7003 **22%**. A per-clip line where k beats q by more than 1 nat rejects 3.3% of human
  clips and 3.4% of 7001's, but **102 accepted 7003 clips (23%)**. Before the line is set, Abdullah checks it by ear:
  `work/listen-qaf/index.html` has 40 blind 7003 clips across the margin bands, and the key is in `key.json`.
  **Result (2026-11-29):** Abdullah heard ق in 40 of 40, across every band (14 clips at k > q by more than 2).
  The line is not set; the recogniser margin is not used as a ق gate.
- **Endings (fit):** the last two phones fit worse than a shortened label in 6.9% (7001) / 14.1% (7003), against
  19% for the human. That is no evidence of a lost final syllable. Spaced punctuation looks slightly better, but
  those are number rows (confounded), so the text does not change.

### Possible enhancement: voice-pack smoothing (not scheduled)

Abdullah, 2026-11-23 — a possible prosody upgrade from **voice-pack smoothing**. Reported effects to evaluate, not
current gates and not part of round 3:

- **Wider pitch contour**, without warble.
- **Longer comma pauses: 80 → 165 ms.**
- **Slightly slower pace.**
- **Cleaner short sentences.**

Default: record as a candidate only. No text, gate or budget change until an A/B plus Abdullah's ears prove it; the
round-3 pause targets and the "do not add comma-heavy rows" rule above still stand.

### Possible enhancement: less buzz in the model's voice (not scheduled)

Abdullah, 2026-11-27: a model-side idea for later. It is not the next training run. The next run focuses on the
higher-quality dataset. Candidates, most promising first:

- **Phase-aware spectrogram critic.** Give it the complex STFT (real and imaginary parts), like EnCodec's MS-STFT
  discriminator. The current `SpectrogramDiscriminator` (`src/tiny_voca/losses.py:85`) sees magnitude only, so it
  cannot hear the over-pure phase that the cepstrum head produces.
- **HiFi-GAN MSD.** Add raw-waveform critics at 1×, 2× and 4× average-pooled scale to `Discriminators.networks`.
  Today the critics are MPD (periods 2, 3, 5, 7, 11) plus a magnitude-only MRD.
- **Wider MPD.** Move channels from `(1, 32, 96, 192, 384)` towards HiFi-GAN's `(1, 32, 128, 512, 1024)`. This costs
  training time only, because critics are never exported.
- **Longer critic crops.** Raise them from 8,192 to 16,384 samples.
- **Head changes, borrowed from [nano-edge-tts](https://huggingface.co/drmhse/nano-edge-tts) (Apache-2.0).** Give
  each pulse bin its own gain and phase rotation in place of the smooth cepstrum, and use a shorter noise window
  (about 5 ms) for sharper stops. That decoder is English-only and still keeps a faint 1–4 kHz tone, so borrow its
  ideas rather than its weights.

Default: record these as candidates only. When this is scheduled, register an E-number, then run an A/B from the same
checkpoint with the same number of steps. Compare the 1–4 kHz voiced-band flatness gap against the teacher, UTMOS
and Whisper WER, then decide by ear. Step-by-step handoff: `docs/training.md` §9.

### Possible enhancement: speaking styles (not scheduled)

Abdullah, 2026-11-27: an idea for later. It is not part of the next training run, which focuses on the
higher-quality dataset. This reopens the "10-emotion matrix" that `docs/experiments.md` rejected because "the
architecture has no emotion conditioning". The model below shows that the existing speaker table is enough.

How [Tiny Voca Hindi 5M](https://huggingface.co/RL10x/tiny-voca-hindi-5m) (CC BY 4.0) does it:

- It has no style module. `config.speakers` lists eight styles (`neutral`, `conv`, `happy`, `sad`, `anger`, `fear`,
  `surprise`, `disgust`) for one female voice. Its `config.py` says the speaker embedding "carries the STYLE label
  instead".
- `model.py` uses the same two tables as ours (`voices` in `encode`, `frame_voices` in `expand`), and `--style` is
  only a speaker index. The GGUF file and the C++ engine are unchanged.
- The styles come from the data. [Rasa](https://huggingface.co/datasets/ai4bharat/Rasa) (AI4Bharat) has a real actor
  reading text written for each emotion, with roughly balanced clips per label.

Candidate route for this project:

- **Labels, no code change.** Use a voice-and-style speaker list such as `7001_neutral`, `7001_happy` or `7003_sad`.
  Change `config.speakers` (`src/tiny_voca/config.py:25`), the corpus speaker column and the export `voices`
  (`src/tiny_voca/export.py:228`), then retrain. The web page and the engine get styles for free. A separate style
  table added in `encode` and `expand` would share styles between the two voices with less data, but it changes the
  model, the export and the engine. Try it only if the label route runs short of data.
- **Teacher.** VoxCPM2 takes a style instruction together with a reference clone:
  `text="(cheerful, happy tone)<text>"` with `reference_wav_path=`. This keeps the 7001 and 7003 timbres. The README
  shows only a cheerful example. Not yet verified: other emotions, Arabic text with full tashkeel, and whether the
  teacher reads the instruction aloud.
- **Text.** Each style needs its own sentences, written for that emotion, with full tashkeel and the same round-3
  gates. Reading the same flat text in a different tone teaches little.
- **Gates.** Pace and pitch bounds must be set per style, because sad reads slower and anger faster. The harakat
  gates stay the same for every style. The "never change 7003 pacing" rule still stands.
- **Balance.** Each style needs a clip count close to neutral, or its label stays weak.

Default: record as a candidate only. When it is scheduled, register an E-number and run a small pilot first: two or
three styles (for example `happy`, `sad` and `conv`), about 50 clips each from 7001. The harakat gates must pass and
Abdullah must judge the pilot by ear before it grows.

### Long passages (E23, started 2026-11-27)

Abdullah, 2026-11-27: add long passages to every round-3 category, 10 per category (200 in all), so the model hears
prosody across several sentences in one take. He first asked for 30-60 s. The model cannot take that: `max_frames`
3000 at hop 256 and 24 kHz is 32 s (`src/tiny_voca/config.py:49`), `max_tokens` is 512 phonemes, and
`prepare.py:156` drops longer clips. Abdullah chose 20-30 s instead.

- **Where.** `data/text/written_r3_long/<category>.txt`, one passage per line, with a `# @length=200-250` header.
  200-250 stripped characters is 20-30 s at the round-3 rate of 8-12 characters a second; the slowest take still
  fits in 32 s. `check_written_r3.py` reads the header and also fails a line over 500 phonemes.
- **Text.** Two to four sentences that tell one small scene or idea, written for the category's register. Same
  rules as other round-3 rows: full tashkeel, MSA, no digits or Latin, the avoid-list, no Quran verse.
- **Hold.** ض/ظ-dense and ق-dense passages go to `written_r3_hold/`. Ordinary passages with ص or ط stay in.
- **Builder wired (2026-11-27).** `build_corpus_v2_r3.py` reads `written_r3_long/` with each file's
  `# @length` band (200-250) and the 500-phone cap (`config.max_tokens` 512 minus infer's 12-phoneme margin).
  The rows go through the same consensus and front-end pipeline, keep their category, and carry a `long_passage`
  tag. A throwaway build (`--cap-per-file 250`) landed all 10 pilot passages: 200-228 stripped chars, 248-303
  phonemes, prose block, train split. Still open: the teacher's pace gates on 20-30 s takes (VoxCPM2 babbles
  more on long input).
- **Authored (2026-11-27).** All 20 categories × 10 passages are in `data/text/written_r3_long/` (200 lines,
  200–249 stripped chars). `check_written_r3.py` over all long files plus `written_r3/` reports 0 issues,
  0 duplicate 8-word runs and 0 drift; a char-3gram Jaccard ≥ 0.8 scan against `written_r3/` finds 0 hits.
  Still open: Abdullah's read of the passages and the teacher's pace gates on 20–30 s takes.

---

## 2. Round-3 render runbook (E28)

> Merged from `docs/handoff-round3-render.md` on 2026-12-01 (original kept in `docs/archive/`).

Written 2026-11-28 from the audit of the committed tree. The tree is the only truth;
memory and old reports are stale where they disagree with this file. Owner after handoff:
one agent. Reviewer and final judge: Abdullah (ears, budget).

### 0. Ground truth (audited state)

- HEAD `2200b69` (tag `audit-r3-20261128`), tree clean. Audit commits: `d1a31b1` (E24 doc),
  `5a8914c` (E25 P0), `7953deb` (buzz scheduled), `59060f8` (18 strict-scan text fixes),
  `2200b69` (audit script).
- Gates green on the committed tree: `check_written_r3.py` 0 issues on 5,211 + 200 + 40 lines,
  0 dup-8, 0 drift; `scan_text_quality.py --strict` 0 hard hits; `entity_rows.py` 900 ok;
  full suite 269 tests OK. Note: strict scan was RED at `7953deb` (9 lam-sukun
  assimilations, 8 bare-`اُ` seats, 1 repeated word — fixed in `59060f8`).
- Dry-run proof (`--cap-per-file 250`): rows **7,672**, blocks prose 5,411 / utility 1,918 /
  course 343 — identical to `work/corpus-v2/r3_long_200_build.build_stats.json`; every drop
  counter identical (only consensus-cache counters differ). Validation share 147 (2%).
- Known gate drift: (a) `check_written_r3.py` hardcodes `MAX_PHONES=500` (matches
  `Config().max_tokens − 12` today; drifts if config changes); (b) `--cap-per-file` caps
  course files only — written prose and long passages are NOT capped by it (file size
  governs); (c) the E22 `.tsv` entity rows are gated by `entity_rows.py` and read by NO
  builder (decision open, below); (d) the builder normalizes article-lam sukun but never
  adds an assimilation shadda or fixes bare `اُ` — authored-file hygiene is load-bearing.

### 1. Frozen score sheet (constants)

`scripts/score_sheet_v3.json` stays **v3.2, frozen** — no bump before ear calibration.
Constants for this run, frozen at pre-registration:

| constant | value | last-run reference |
|---|---|---|
| accept rate, short/medium rows | **≥ 0.55** | 0.492 raw; **0.574** re-gated under v3.2 (`audit_r3_quality.py rejects`) |
| hard abort | accept < 0.492, or canary trips | sheet `canary`: every 50, pause at review-share 0.3 / 3 hard artifacts |
| WER median, all rendered clips | **≤ 0.055** | 0.0455 (accepted-only median 0.0) |
| cost per accepted clip | **≤ $0.006** | $0.005 |
| cost per rendered clip (old-engine ceiling) | $0.00244 | $6.19 / 2,542 |
| cap per file (course files) | **250** | builder flag |
| ledger hard stop | **$52.00 total** (ledger at $36.85 + $15.00 approved E23 pool) | `scripts/budget.py` |
| nano-bulk spend cap | **$10.00 per run** | `NANO_CAPS` in `scripts/modal_corpus_v2.py` |
| render sanity (engine side) | pace 6.0–24.0 phones/s, one retry at seed+1, no capped take journaled | `scripts/teacher_nano.py` |

### 2. What the last bulk's rejects say about the TEXT

Last bulk (E16, 2026-11-21, seed 20261121, 1,271 rows): 2,542 clips → 1,251 accepted (49.2%),
all-clip WER median 0.0455, pace median 13.72, $0.005/accepted. Reasons (multi-label):
asr_mismatch 741, pace_fast 471, haraka_mismatch 436, pace_slow 137, cer_flag 88,
latin_term_missed 32, f0_off 18, mid_silence 3. Reject rates: 7001 36.4%, 7003 65.2%.

| reason | n | what it says about the TEXT | fix |
|---|---|---|---|
| asr_mismatch | 741 | mostly ASR spelling/domain, not the audio; catastrophic only on letter sequences (acronym 97% reject) and isolated syllables (phonics 0/16) | keep acronyms in spoken-alias form (E22 shape); never re-add raw-Latin or letter-drill rows; per-block WER max stays 0.15 |
| pace_fast | 471 | nothing — 100% voice 7003 (median 17.35) | sheet v3.2 per-voice band [13.0, 20.5] already answers it; never change 7003 pacing |
| haraka_mismatch | 436 | short-vowel margins (i 280 / a 186 / u 117 at −1.3..−2.4 vs floor −1.0), worse at fast pace | no text fix exists; keep floor, ear-review the worst margins (listen pack) |
| pace_slow | 137 | ultra-short rows (لَا. عَفْوًا.) cannot reach the band | 40-char floor already enforced in round-3 bands; add no sub-band family |
| cer_flag | 88 | OCR-derived course words | keep flag; course_moe_v2 is hand-reviewed |
| latin_term_missed | 32 | teacher reads Latin as written, ASR cannot hear it | gate OFF in v3.2; prefer the Arabic alias inside the text (E22 does) |
| f0_off, mid_silence | 21 | voice/engine level, not text | keep gates |

Transfer to round 3: classical/poetry (ASR domain gap) are not in this round; the round-3
prose is authored-vocalized (exempt from consensus drops); the danger families the round-1
rates name are none of the round-3 shapes — the new risk is only the long passages (below).

### 3. Dry-run table (must match the build exactly — it does)

`python3 scripts/build_corpus_v2_r3.py --cap-per-file 250 --output work/corpus-v2/audit_dryrun_r3.jsonl`
→ 7,672 rows. Clips = rows × 2 voices. $ column = old-engine basis ($0.00244/clip),
a ceiling, NOT the plan — the E23 nano engine must price this run, measured at the smoke:

| family | rows | clips | $ (r1 basis) |
|---|---|---|---|
| subjects | 1076 | 2152 | 5.25 |
| classroom | 671 | 1342 | 3.27 |
| arabic_primary_reading | 510 | 1020 | 2.49 |
| arabic_primary_grammar | 510 | 1020 | 2.49 |
| date | 458 | 916 | 2.24 |
| money | 445 | 890 | 2.17 |
| course | 343 | 686 | 1.67 |
| datetime | 279 | 558 | 1.36 |
| telecom | 260 | 520 | 1.27 |
| banking | 260 | 520 | 1.27 |
| retail | 260 | 520 | 1.27 |
| airline | 260 | 520 | 1.27 |
| science_biology | 210 | 420 | 1.02 |
| questions_subject | 202 | 404 | 0.99 |
| clock | 175 | 350 | 0.85 |
| science_physics | 160 | 320 | 0.78 |
| science_chemistry | 160 | 320 | 0.78 |
| arabic_advanced_grammar | 160 | 320 | 0.78 |
| arabic_advanced_stories | 160 | 320 | 0.78 |
| dialogue | 142 | 284 | 0.69 |
| percent | 116 | 232 | 0.57 |
| phone | 110 | 220 | 0.54 |
| arabic_advanced_literature | 110 | 220 | 0.54 |
| arabic_advanced_essays | 110 | 220 | 0.54 |
| order_id | 101 | 202 | 0.49 |
| temperature | 95 | 190 | 0.46 |
| feedback | 70 | 140 | 0.34 |
| service | 70 | 140 | 0.34 |
| year_range | 63 | 126 | 0.31 |
| otp | 51 | 102 | 0.25 |
| question | 50 | 100 | 0.24 |
| iban | 25 | 50 | 0.12 |
| **total** | **7672** | **15344** | **37.44** |

Long passages: 200 rows (10 × 20 files), median 289 phones ≤ 500 cap, all in the 200–250 band.
Hours: ~24 h raw audio at full render → ~13–15 h accepted at 55% (ق hold lifted 2026-11-29); with the old ق hold
~12–14 h accepted — the "at least 15 h" target needs either the full render or Abdullah's word.

### 4. Render sequence (no Modal without Abdullah's go)

```
M=/home/abdullah/miniconda3/bin; export PATH=$M:$PATH
# 1. paired smoke: 40 round-1 rows + 20 long passages, both voices, nano engine ($0.60 cap)
python3 scripts/budget.py check E23-smoke-r3 --cap 0.60
modal run --detach scripts/modal_corpus_v2.py --stage nano-smoke-r3
modal run --detach scripts/modal_corpus_v2.py --stage score --manifests nano-smoke-r3 \
    --text data/text/nano_smoke_r3.jsonl --sheet scripts/score_sheet_v3.json
# 2. GO gate: nano takes' accept rate within 5 pt of the same rows' pytorch takes;
#    zero clipped/capped takes; long-passage pace distribution recorded.
#    Measure RTF here -> project bulk cost = audio_s / RTF × $1.21/h; abort if > $15.00.
# 3. bulk (journal resumes; $10 cap per run):
python3 scripts/budget.py check E23-bulk --cap 10.0
modal run --detach scripts/modal_corpus_v2.py --stage nano-bulk \
    --text <render_r3_input.jsonl>            # derived file: dry-run rows minus holds
modal run --detach scripts/modal_corpus_v2.py --stage score --manifests nano-r3 \
    --text <render_r3_input.jsonl> --sheet scripts/score_sheet_v3.json
```

Speaker pacing rule for 7003: score sheet band [13.0, 20.5] phones/s governs scoring; the
engine keeps PACE_SANITY (6.0, 24.0) with one seed+1 retry; **never change 7003's speed
params and never edit/splice audio** (Abdullah rule). Long passages: score pace only, no
gate, report the distribution — the sheet has no long_passage band and stays frozen until
Abdullah's ears calibrate one (a 20–30 s take runs ~5–9 phones/s, far below the prose band;
without this carve-out every long take would flag pace_slow).

### 5. Open decisions (default applies if Abdullah does not answer)

1. **ق render hold scope — DECIDED 2026-11-29: no hold.** Abdullah heard a real ق in all 40
   blind 7003 clips of `work/listen-qaf/` (32 had the recogniser's k ahead, 14 by more than 2).
   The 22% ق→ك figure is a recogniser artefact. No ق gate; the 791 ق subject rows and the
   ق-dense long passages go into the render input.
2. **E22 entity `.tsv` rows (900) into the corpus** — no builder reads them. Default: stay
   out of this render; convert the `spoken` column to prose `.txt` in a later round after
   his go.
3. **15 h target vs holds** — default render yields ~12–14 h accepted. Default: proceed at
   the default hold scope; revisit the target with him before adding families.
4. **Front-end v4 annotation rebuild** (E22 fingerprint changed; v3 annotations stale) and
   **Cohere ASR wiring** (keyword rule, not built). Default: not this run; both are eval-side.
5. **Buzz fix** is scheduled before v2 training (Abdullah, 2026-11-27, `docs/training.md` §9)
   — budget cap for it still his call. Default: propose Part-A-scoped cap.

### 6. Reproducibility (fresh agent rebuilds every count from this file alone)

```
git checkout audit-r3-20261128   # HEAD 2200b69
PYTHONPATH=src .venvs/teacher/bin/python -m unittest discover -s tests          # 269 OK
python3 scripts/check_written_r3.py data/text/written_r3/*.txt                  # 0 issues, 0 dup-8
python3 scripts/check_written_r3.py data/text/written_r3_long/*.txt             # 0 issues
python3 scripts/scan_text_quality.py --strict data/text/written_r3/*.txt \
    data/text/written_r3_long/*.txt data/text/written_r3_hold/*.txt             # 0 hard hits
python3 scripts/entity_rows.py data/text/written_r3/*.tsv \
    data/text/written_r3_hold/entities_hard.tsv                                 # 900 ok
python3 scripts/audit_r3_quality.py text                                        # coverage table
python3 scripts/audit_r3_quality.py rejects                                     # reject mining
PYTHONPATH=src python3 scripts/build_corpus_v2_r3.py --cap-per-file 250 \
    --output work/corpus-v2/audit_dryrun_r3.jsonl                               # 7,672 rows
```

Expected counts are in §3; any drift from them is a finding, not noise (templates are seeded
20261124; consensus is memoized in `work/corpus-v2/consensus_cache.json`).

### 7. Parked plans (full detail in docs, awaiting trigger)

1. **Aligner onset AR calibration** — measure-only; run BEFORE adjusting v2 training
   scripts. New `calibrate_aligner_timing_ar.py` (Arabic voiceless fricatives/stops), smoke
   on the 132 pilot clips, real run on corpus-v2 features `--split validation --count 800`;
   within ±5 ms of −19 ms keep the constant, else adopt before the v2 annotation run
   (identity embeds AlignmentSettings). Details: [docs/training.md §17, part 1](training.md).
2. **F2/M2 → 7001/7003 cleanup, 3 tiers** — tier 1: WSP scripts (`modal_wsp.py:167`
   crashes on a v2 checkpoint) at WSP round 2; tier 2: three stale doc lines, anytime;
   tier 3: site voice labels only with the v2 export + runtime config.json regeneration.
   Never-touch list applies. Details: [docs/training.md §17, part 2](training.md).
3. **VoxCPM2 timesteps A/B** — 10 vs 25 steps on round-3 smoke rows, accept rate vs ~2×
   GPU cost; engine change, Abdullah's word; CFG stays 2.0. Details:
   [docs/reviews/voxcpm2-dataset-gen-best-practices-2026-11-28.md](reviews/voxcpm2-dataset-gen-best-practices-2026-11-28.md).

---

## 3. Lessons from the round-3 run

> Merged from `docs/lessons-round3-dataset.md` on 2026-12-01 (original kept in `docs/archive/`).

### Budget

The $8 cap covered the render, not the scoring. The render cost $2.56. The first
score run cost $3.45 and crashed. The retry needs about $4.60. The dataset work
therefore costs about $10.60, not $8.

The cause is simple. One T4 cannot score 15,344 clips in an hour. Scoring needed
eight T4 shards. The first score run also paid for model loads and a long partial
pass before the crash.

Next time, price the scorer before the render. Reserve one cap for render and one
cap for score. Run a 200-clip score smoke before the full pass. Check that the
score stage can finish before it starts.

### Crash guard

`_spell_percent` called `cardinal` on a number from a Whisper transcript. One
transcript held a number past `cardinal`'s range. The scorer died after 11,388
clips. The fix returns the original text when `cardinal` raises `ValueError`.
`tests/test_numbers.py` now covers that case.

A judge must not be able to kill a long run on one bad input. Catch the known
range error at the judge boundary. Keep the score sheet frozen.

### GPU memory

`gpu_memory_utilization=0.9` OOMed on an A10G at 64 concurrent requests. The
nanovllm prefill graph needs more memory than its KV-cache budget reserves.
`0.7` works. The value is now `NANO_GPU_MEMORY_UTILIZATION`.

### Speed

The full render used eight A10G shards. It made 15,343 clips in 936 seconds of
wall time. Generation RTF was 0.0082, or 89× the PyTorch Way 2 baseline.
End-to-end RTF was 0.0090, or 81×. The 100× target was not reached on this
setup. One dropped clip failed its pace gate after the retry.

Eight shards was the right batch size for this run. More shards on a small pilot
gave fewer requests per shard, so batching got weaker and model load dominated.

### Quality

The 120-clip pilot passed the frozen v3.2 sheet at 77/120. On the 80 rows with a
PyTorch twin, the batch engine accepted 56 and PyTorch accepted 34. Abdullah
listened to 80 blind pairs and called every pair a tie. The batch engine keeps
the quality bar.

### Publish

Card counts come from `publish_corpus_v2.fill_card`. No count is typed in the
card. `scripts/combine_score_shards.py` fails loud on duplicate clip keys so the
card cannot double-count a clip.

---

## 4. Corpus quality design

> Merged from `docs/corpus-quality-design.md` on 2026-12-01 (original kept in `docs/archive/`).

Status: adopted for corpus v2 round 2 and later. Supersedes the "score once, gate on a
frozen sheet" shape of round 1 (docs/archive/plan-corpus-v2.md). Evidence: the round-1 audit
(`scripts/audit_corpus_v2.py`, `work/corpus-v2/audit/`, project memory 2026-11-21).

### 1. What a corpus clip is for

The student learns one mapping: **label phones → audio in one voice**. The label is
the rules front end applied to the row text. So a clip is good training data only if:

| # | Property | Failure it prevents |
|---|---|---|
| Q1 | The audio says **exactly the label phones**: vowels, hamza, gemination, pausal endings, sun/moon lam | The student learns a wrong haraka. This is priority 1. |
| Q2 | The text is **real, fully marked MSA**, punctuated as written | The teacher guesses, a label lacks a spoken ʔ + vowel, questions lose their intonation |
| Q3 | **One stable voice** per voice id, at a **human pace** | The student learns timbre drift, or speech it cannot follow |
| Q4 | **Clean signal**: no babble, cut words, clicks, buzz or long gaps | The student learns artifacts |
| Q5 | **Coverage** of what the student must say (categories, phones) | Gates that empty a category (acronyms 1/34, phonics 0/16) remove what the product needs |

Round 1 measured none of Q1 directly. Whisper WER cannot see tashkeel and folds hamza seats.
The vowel-margin judge only compares a written vowel with other vowels. A dropped word, a
babbled take, or a label missing a spoken ʔ + vowel passed both judges.

### 2. The pipeline, redesigned

```
text ─▶ [A text contract] ─▶ label + teacher input ─▶ [B voice contract] ─▶ [C render + select]
     ─▶ [D calibrated judges] ─▶ [E coverage check] ─▶ [F targeted ears] ─▶ publish
```

#### A. Text contract: hard gate before any GPU second

The text is not the product; the label is. A row is renderable only if its text gives a
correct label. These are invariants. A row that breaks one is dropped or fixed. It is never
rendered and filtered later.

1. **Diacritizers may only add marks.** The corpus text is the source string, letter for
   letter, with the diacritizer's marks copied on (`diacritize.transfer_marks`). The only
   letter change allowed is restoring a hamza seat inside the alif family. Any other letter
   difference drops the row. In round 1 a regex deleted alifs and CATT dropped all
   punctuation.
2. **Source text carries its hamzas and punctuation.** Written prose is authored with أ/إ/آ,
   ؟ and !. In round 1, 122 prose sentences lacked hamzas, so the front end read a bare alif
   as hamzat wasl and the label lost the ʔ + vowel the teacher spoke.
3. **Lint passes** (`audit_corpus_v2.py lint`): no mark at word start, no mark+tanween pair,
   no hamza-less function word, ؟ on questions and ! on exclamations, skeleton unchanged
   from source. It runs inside the builder, not after rendering.
4. **Aliases are words.** Every Latin alias is checked once by a human and by the
   front end. Round 1 shipped `الاستعنائي` for AI and "kilometre" for kg.
5. **The front end decides by letter class.** Sun/moon lam must follow the letter, not a
   missing or stray shadda (FRONTEND_VERSION 3 at E17 prep; it changes labels and the
   fingerprint, so it ships with a retrain).

#### B. Voice contract: a narrator earns bulk spend

A narrator enters the bulk render only after its calibration rows pass the **same judges
as the corpus** (D), not a pace check alone. In round 1, 7003 failed the pace line at
calibration (16.05 phones/s), went ahead on "proceed + flag", and kept 35% of its clips
against 64% for 7001. Its fast takes garble first words, and ق comes out as k.

- Reference clip: 3–10 s, clean and dry (VoxCPM2 guidance). Its exact transcript is kept,
  so continuation cloning (`prompt_wav_path` + `prompt_text`) can be compared with
  reference-only cloning. VoxCPM documents no stability difference between them, so this
  is an A/B on the smoke set, scored by D.
- Pace target: the human reference (ClArTTS 13.5 phones/s). A narrator whose calibration
  median is outside the human interquartile band is redesigned or replaced. It is not
  bulk-rendered.

- **Speech audio is never edited** (Abdullah, 2026-11-21). No splicing, no silence inserted
  inside speech, no time-stretch, in narrator samples or corpus clips. A 7003 sample with
  silence spliced in at its commas (to teach comma pauses) sounded cut. Pause and pace come
  from the voice itself, and a voice that pauses too little is a voice choice, not an edit.
  The committed samples are pinned by SHA-256 (`modal_corpus_v2.VOICE_SHA256`), and any stage
  refuses a changed file. Edge trim, the 0.1 s lead pad and loudness normalization are the only
  signal changes, and they act outside the speech.
- Way 2 (continuation cloning) copies the sample's rhythm. The 7003 sample has no comma pauses,
  so 7003 skips 35% of comma pauses (7001: 15%). This is accepted as 7003's style.

#### C. Render + select: sampling is part of the design

A diffusion/AR teacher is a sampler. One seed per clip, then reject, wastes the rows it
fails on, and they are often the hard rows (digits, Latin, classical). Redesign:

1. **Sanity at generation.** Pace outside 6–24 phones/s means one immediate retry
   (`PACE_SANITY`). VoxCPM2's `retry_badcase` is only a length guard; it let a 28.6 s
   babble take through.
2. **Adaptive best-of-N after scoring.** Clips that fail D are re-rendered with seed + k
   (k = 1, 2), and the best candidate by label fit (then WER) is kept. This is not blind
   best-of-2: only failures are re-sampled, and each candidate passes the same judges.
   Cost is proportional to the failure rate, which the measurement fixes already lower.
3. A row that fails all N candidates in both voices is a **text problem** until shown
   otherwise. It goes back to A, not into the dataset.

#### D. Judges: independent, calibrated on human speech

Rule: **a judge may reject only what it rarely rejects on correct human speech**, with one
asymmetry. A false reject costs one re-render (C2). A false accept teaches the student a wrong
sound. So a judge whose human false-reject rate is high is *re-sampled through*, not loosened:
its fails go to best-of-N. Whisper WER at 0.15 fails 26% of human classical clips. Relaxing it
to the human p95 (0.4) let in real slips (ه→ح, ق→ك, ض→د, a garbled first word) that label fit
cannot see on short words, so the line stays at 0.15. Second correction, from Abdullah's ears: **human calibration bounds a judge's noise; it does not set
its line on teacher audio.** The recogniser fits synthetic speech far better than human speech
(label-fit gap median 0.03 vs 0.08), so a human-calibrated vowel floor (−6.5) recovered 159 clips
that only the −1.0 floor rejected, and most of them are bad. The floor stays at −1.0. Acceptance
lines are calibrated on teacher audio against listener verdicts (F), and the human set only says
which judges are blind (the recogniser hears ص as س on 74% of human ص, so emphasis and shadda
need their own instrument: `audit_corpus_v2.py contrasts`). Each
threshold is a percentile of the same judge on human ClArTTS recordings with their own
text (`regate_corpus_v2.py calibrate`). It is fixed before the corpus is gated and
written into a versioned score sheet. In round 1 the vowel floor −1.0 rejected 57% of
human clips.

| Judge | Measures | Property |
|---|---|---|
| Label fit (`harakat.label_fit`): `gap_pf`, `word_fails` | audio fits its label phones; no word mostly missing | Q1, Q4 |
| Vowel margins at a human-calibrated floor | written vowel heard, not a rival vowel | Q1 |
| Whisper words (`text.transcript_errors`) + digits (`run_evals.digit_accuracy`) | right words; every digit right (hard) | Q1 |
| Speaker similarity to the narrator reference (WavLM-ECAPA, the F5-TTS/Seed-TTS standard; resemblyzer until then) | one voice | Q3 |
| Pace as a corpus-relative outlier: Tukey IQR per voice × block (Emilia-Pipe rule), inside the human band | human pace, no rushed or dragged takes | Q3 |
| Signal: DNSMOS OVRL ≥ 3 (Emilia-Pipe), SNR/C50 (brouhaha, dataspeech), clipping, buzz, mid-silence, ending energy | clean audio | Q4 |

Measurement code is shared and lives in `src/tiny_voca` or `scripts/run_evals.py`. The
scorer, evals, audit and release use the same functions; round 1 had six copies of the
WER line and a digit gate that never ran. A missing input fails the stage. It is never
skipped.

#### E. Coverage check: a gate that empties a category is a finding

The report shows yield per category and voice. When a category's yield is under half of the
corpus median, the cause goes to A (text) or B (voice). It is fixed there, and the gate is
not loosened. Examples: phonics drills are unmeasurable by ASR and need label fit alone;
acronym rows need letter-name aliases the teacher can read.

#### F. Ears go where machines disagree

The listening pack is drawn from judge disagreements (label fit passes but Whisper fails,
or the reverse) and from each category's worst accepted clips. Random highlights miss
these. Abdullah's verdicts become calibration data for the next sheet.

### 3. Delivery (incremental)

| Step | What | Cost | State |
|---|---|---|---|
| 1 | Root-cause fixes: text contract 1, 2, 4; shared scorers; label fit; fail-loud stages; generation sanity | free | done (tests/test_corpus_v2_text.py) |
| 2 | Human calibration + score sheet v3.1; re-gate round 1 from stored audio (1,251 → 1,234 accepted: 75 bad accepts out, 58 recovered; 82 accepted clips carry a verified relabel) | 0.29 USD | done |
| 3 | Lint as a hard gate inside `build_corpus_v2.py`; rebuild text (`corpus_v2_r2.jsonl`, 1,268 rows) | free | done |
| 4 | Smoke: 7001 vs 7003 × reference-only vs continuation, scored by D | ~0.5 USD | proposed, needs OK |
| 5 | Adaptive best-of-N `regenerate` stage for failed clips + fixed-text rows | ~1–2 USD | proposed, needs OK |
| 6 | DNSMOS + WavLM-ECAPA similarity in the scorer | ~0.1 USD | proposed |
| 7 | Front end v3 (sun/moon by letter class) with E17 | free, retrain | E17 prep |

---

## 5. Education diversity (E21)

> Merged from `docs/plan-dataset-v2-education-diversity.md` on 2026-12-01 (original kept in `docs/archive/`).

> **Scope: education and learning only.** This plan adds diversity *inside* the education domain: school books,
> classroom speech, lessons, exams, teacher and student turns. It does **not** touch the other domains (service,
> airline, banking, retail, telecom, question, utility/numbers templates, poetry, classical). Those stay as
> `docs/dataset.md §1` defines them, and no row in this plan is written for them.

Abdullah, 2026-11-24: the education part of V2 still misses diversity. Build high-quality text from `data/text/raw/` and the Arabic
general-education (تعليم عام) books in `/mnt/f32b06de-7703-4583-ba3f-b589b79c0001/home/abdullah/personal/books/moe_pdfs`,
ready to render once Modal credit exists. **No Modal call in this plan.** Everything runs on the laptop.

### What we have (measured 2026-11-24)

#### `data/text/raw/` (6 files, LLM-written teacher utterances, Egyptian curriculum)

Files renamed 2026-11-24 to grade order: `00_kg.md`, `01_grade1.md`, `02_grades2-3.md` (was `grade1and 3.md`; it
holds grades 2 and 3), `03_grades4-6.md`, `04_grades7-9.md`, `05_grades10-12.md`. Audit numbers below come from
the full audit of 2026-11-24 (847 utterances parsed).

| fact | value | problem |
|---|---|---|
| Arabic utterances in «» | 717: KG 74, G1 44, G2-3 73, G4-6 203, G7-9 160, G10-12 163 | G1 is thin (44) |
| English utterances | 130 | out of scope (Arabic model); dropped |
| marks | mark ratio 0.004 | bare text; must be fully vocalized before use |
| dialect | `01_grade1.md`: **40 of 44 rows are Egyptian colloquial** (النهارده, عشان, اللي, هنتعرف, بصوا, إزاي). Other files: 0 real hits (6 flags are MSA ركزوا/حاجة or the DNA letters) | G1 must be rewritten in MSA, not vocalized as is |
| chat residue | `01_grade1.md` opens with the model asking 4 setting questions and ends with a JSONL sample block that repeats 3 rows | strip before parsing |
| questions | 25/717 (3.5%); G10-12 has 0 | target ≥ 6% |
| speech act (heuristic) | statement 377, "we" hortative 172, "when/before" conditional 72, plural imperative 60, question 25, greeting 11 | one act family: teacher to whole class |
| addressee | 0 rows address girls (يا طالبات, feminine imperatives اكتبي/اكتبن); 4 rows address one student; 1 row in teacher first person singular | feminine and singular verb endings are missing phones/forms |
| stamped openers | نتعرف اليوم 9, أهلا بكم 8, عند كتابة 8; first word في 7.1%, عند 4.6%; اليوم in 74 rows, بينما 30 | template feel; the student learns the stamp |
| length | 40-70 chars: 2 rows; 70-110: 299; 110-160: 406; >160: 8 | no short utterances at all |
| duplicates | 1 exact row shared by `00_kg.md` and `01_grade1.md`; 0 shared 8-word runs with round 2 or `written_r3/`; 0 eval leaks | fine after one drop |
| front end | 0 unknown words on the bare text | fine |
| facts | decree numbers, unit names, curriculum claims unverified | fine for speech, never quoted as fact |

#### MoE books (Arabic-medium only)

- 98 Arabic-medium PDFs, 997 pages: Arabic 10, History 10, Geography 10, Biology 10, Chemistry 9, Physics 10,
  Applied Math 10, Pure Math 10, Statistics 10. French/English/German files are excluded.
- Quality classifier: all clean text layer except 1 broken, but the text layer has the lam-alef CMap bug, so OCR
  stays the route (indra CPU ONNX, tesseract `ara` fallback; both installed).
- Used so far: **24 files** (`work/corpus-v2/course_moe.jsonl`, 336 rows: Arabic 158, Physics 156, History 14,
  Geography 8). **Biology, Chemistry, Math, Statistics: 0 rows.** Subject tags are wrong (261 rows "general").
- Pages are exam models: reading passages, poetry quotes, questions, instructions. Many passages repeat across
  models (same exam family).

### Goal

An education text set for V2 that adds new **classroom registers, speech acts, school subjects and grade
bands**, each row correct, without adding new
template stamps. Target ~2,000 new education rows into round 3 (fills the course shortfall of ~725 and adds a
classroom block), all passing the existing gates.

### Education diversity axes (measured, not guessed)

New `scripts/diversity_report.py` (local) reports on the **education rows only** (course block + education
`written_r3/` files: `arabic_*`, `science_*`, and the new files below), before and after. Other domains are
excluded from the report and from its targets.

1. education register: lesson explanation, classroom instruction, textbook passage, exam question, teacher-student
   dialogue turn, student answer, feedback/praise, educational story
2. speech act: statement / question / imperative / vocative / conditional
3. subject × grade band (KG, G1-3, G4-6, G7-9, G10-12)
4. length bins (40-70, 70-110, 110-160 chars)
5. opener entropy: top 2-word opener share ≤ 1% each; no first word > 4%
6. phone gaps (`hardness.py` GAP_PHONES): ه ذ ض long و ك ز و toward ≥ 1.0
7. punctuation: ؟ ≥ 6%, ! ≤ 1%, ، ≤ 1 per row

Pass rule: the education rows of V2 move every axis toward target and make none worse than the education rows of
round 2.

### Work, in order (all local)

| # | step | output | gate |
|---|---|---|---|
| 0 | Register E21 in `docs/experiments.md` (done 2026-11-24) | row | — |
| 1 | `diversity_report.py` on the education rows of round 2 + education `written_r3/` files + raw | baseline table | — |
| 2 | OCR the 74 unused Arabic-medium MoE files (`extract_course_text.py`, subject from filename, grade from filename). Pilot 10 pages first: time per page, 20-line hand CER check | `work/corpus-v2/course_moe_v2.jsonl` | CER spot check ≤ 2% per page; else tesseract fallback for that file |
| 3 | Clean OCR rows: drop formulas, figure refs, answer keys, MCQ option lists; dedupe repeated passages across models (8-word run); keep author marks (`transfer_marks`, contradiction = drop) | candidate pool | existing filters + `LeakFinder` |
| 4 | Convert exam text to speech forms, close to source: passage sentences verbatim; questions kept as questions (raises ؟); math/stat items only as verbal sentences, numbers spelled | course rows tagged register + subject | `text_contract.lint`, front end no unknown phones |
| 5 | Raw file triage: strip chat residue in `01_grade1.md`, rewrite its 40 colloquial rows in MSA, drop English and the 1 exact dup, split > 160, rewrite stamped openers (max 1% per opener), DNA/RNA to Arabic terms, keep curriculum vocabulary | `written_r3/classroom.txt` | `check_written_r3.py` |
| 6 | Vocalize raw rows by hand (mark_ratio ≥ 0.5), then 3 voters on the bare line; review every disagreement word | vocalized file + disagreements list | all disagreements reviewed |
| 7 | Fill education gaps the report shows, seeded by OCR term lists (real textbook words, not LLM words): feminine and singular addressee, short feedback/praise, teacher-student dialogue turns, student answers, exam-style questions per subject, varied names | `written_r3/dialogue.txt`, `feedback.txt`, `questions_subject.txt` | same gates |
| 8 | Near-dup check vs round 2, `written_r3/*`, and between new files | clean set | 0 shared 8-word runs |
| 9 | Rebuild `corpus_v2_r3.jsonl` with the new education files (other blocks unchanged); rerun diversity report and pre-flight | build stats | pass rule above + pre-flight green |
| 10 | Listening-free proof: espeak yardstick rate ≤ 15% flagged; hardness quartiles recorded | report in E21 row | — |

Rendering (needs credit, not in this plan): stays checklist step 6 of `docs/dataset.md §1`.

### Gaps and unknown unknowns (audit 2026-11-24)

Each item has a default; it applies unless Abdullah decides otherwise.

#### Content gaps

| gap | evidence | default action |
|---|---|---|
| G1 is colloquial | 40/44 rows ECA | **Decided (Abdullah, 2026-11-24): rewrite all 44 in MSA**, same topics; no dialect set is kept |
| No feminine or singular addressee | 0 feminine rows, 4 singular | Step 7 writes ~10% feminine-addressee rows (يا طالبات، اكتبي، اكتبن) and ~10% singular (أحسنت، حاولْ مرة أخرى) |
| No short utterances | 2 rows of 40-70 chars | Step 7 writes short feedback, praise, checks (أحسنت يا مريم، هذه إجابة صحيحة تمامًا، فلنكمل الآن.) at ≥ 40 chars |
| Questions low, G10-12 none | 25/717 | Exam questions from MoE OCR + written questions per subject |
| One speech act | teacher to class only | Dialogue turns, student answers, educational story narration (step 7) |
| Religious education | 38 religion rows, all Islamic | **Decided (Abdullah, 2026-11-24): Islamic religious education only.** No Christian religious education rows. No Quran verse quoted (see risks) |
| Subject gaps by grade | Science absent G1-3; Social Studies absent G1-3; Music/Art absent G1-3, G10-12; Second Foreign Language rows are Arabic talk about another language | Accept (matches the stated curriculum); MoE OCR adds Biology/Chemistry/Math/Statistics depth for G10-12 |
| Few person names | 8 rows (محمد 4, أحمد 2, علي 2) | Step 7 adds varied names, both genders |

#### Unknown unknowns (risks nobody measured yet)

| risk | evidence | default action |
|---|---|---|
| Quran and hadith text | 38 religion rows mention سورة, حديث, صلى الله عليه وسلم; no verse is quoted | Never put a Quran verse in V2 text (exact text and tajweed rules; a wrong haraka here is the worst failure). Rows that only name a sura stay; ﷺ phrase vocalized by hand |
| Spelled numbers | 60 rows with number words; the front end has no case context | Vocalize by hand with gender and case agreement; list them in the disagreements review |
| Letter-spelled acronyms | DNA as دي إن إيه (2 rows), RNA آر إن إيه (1 row) | Rule "no acronym without alias" applies: rewrite as الحمض النووي |
| Loanwords and foreign names | 51 rows (إلكترون 14, جين 7, أكسجين 7, الإنترنت 6, كربون 5, خوارزمية 4); names نيوتن, ديكارت, أرسطو, أينشتاين | Teacher may mispronounce; tag the rows `loanword` so the score sheet can report their reject rate |
| LLM grammar | same source as `written_r3`, which needed 2 copyedit passes (commits bf86a1e, 126224e) | Same copyedit pass (grammar, i'rab, hamza) before vocalizing |
| Source facts | science and history claims are LLM text | Skim science, history, religion rows for wrong facts; an education avatar that states a wrong fact is a client risk |
| Provenance | rows are LLM output; which model and its output terms are not recorded | Record the model and terms in the dataset card before publishing |
| Inner-file style drift | `00_kg.md` "gentle" register, G10-12 academic | Keep; it is real register diversity. The report tracks it per grade band |
| MoE exam repeats | exam models reuse passages across years | 8-word dedupe across MoE rows before selection (step 3) |

### Rules kept

- Hard-case rule stands: ض/ظ dense and rare dense forms stay held (`written_r3_hold/`).
- Textbook marks are never overridden by a voter.
- No phonics drills, no acronyms without alias, no Latin, no digits (spelled numbers only).
- Text is never edited by a voter; every change is mine and reviewed.

### Risks

- MoE exam PDFs licence is "unclear" in the card. Personal/research use only until checked.
- OCR time on CPU unknown; pilot in step 2 sets the schedule.
- Raw rows are LLM text: grammar and i'rab need the same copyedit pass as `written_r3` (see commits 126224e, bf86a1e).

### Unresolved questions (default in brackets)

1. MoE licence: OK to publish OCR-derived rows in the public dataset? [private only until you decide]
2. Classroom block size: how many rows max? [≤ 15% of round 3, ~1,000]
3. Should the new education rows take slots from other domains, or add on top of the 6,800? [add on top; other
   domains keep their counts]
4. Keep English raw lines for a later bilingual model? [drop]
5. Math/stat: allow spelled formulas (س تربيع زائد ...)? [no, verbal sentences only]

Decided 2026-11-24: G1 rewritten in MSA; religious education is Islamic only.

---

## 6. Entity rows and front end v4 (E22)

> Merged from `docs/plan-entities-r3.md` on 2026-12-01 (original kept in `docs/archive/`).

2026-11-24. This adds rows to round 3 (`data/text/written_r3`) that the round-3 prose leaves out
on purpose ("no digits, no Latin letters"): symbols, acronyms, dates (Gregorian and Hijri), times, loanwords,
numbers, money, stress and prosody. There are 100 rows per category (900 in all). About 13% of them, the hard cases,
are held in a separate file.

### Files

| File | Rows | What |
|---|---|---|
| `data/text/written_r3/symbols.tsv` | 86 | %, currency signs, @ . * # + × = ° & /, Arabic unit abbreviations |
| `data/text/written_r3/acronyms.tsv` | 88 | Latin acronyms, Arabic abbreviations (د. ص.ب إلخ), flight codes, H2O |
| `data/text/written_r3/dates.tsv` | 85 | numeric, ISO, day-month-year, Hijri, ranges, century |
| `data/text/written_r3/times.tsv` | 87 | 12 and 24 hour, durations, ranges, AM, GMT |
| `data/text/written_r3/loanwords.tsv` | 88 | English words in Latin letters and in Arabic script |
| `data/text/written_r3/numbers.tsv` | 88 | gender and case agreement, ordinals, fractions, phone |
| `data/text/written_r3/money.tsv` | 87 | currency words, signs, ISO codes, abbreviations, subunits (a dinar has 1000 fils) |
| `data/text/written_r3/stress.tsv` | 88 | length and gemination pairs, sun letters, hamza, proclitics, pausal forms |
| `data/text/written_r3/prosody.tsv` | 88 | question types, exclamation, vocative, list, aside, quote, condition, contrast, steps, announcements |
| `data/text/written_r3_hold/entities_hard.tsv` | 115 | the hard rows of every category: email, USSD codes, 24/7, سنة + feminine count, Hijri numeric dates, card expiry, ص/م, £ with pence, decimals and subunits, long vowels before a wasl alif, quotes and dashes, echo questions |

Columns: `id, category, domain, raw, spoken, keywords, note`.

- `raw`: the text as a client types it. It tests the front end (`normalize_text(raw)` should say `spoken`).
- `spoken`: fully vocalized MSA with full case endings. This is what the teacher reads and what the student learns.
- `keywords`: the words a listener must hear. `;` separates keywords and `|` separates the written forms one keyword
  can take (spoken form first, then digit or Latin forms an ASR may write).

The `.tsv` files are not read by `build_corpus_v2_r3.py`, which globs `*.txt` only. They go into the corpus only once
the decision below is made.

### Keyword rule for eval and probes (Abdullah, 2026-11-24)

Every clip is transcribed by **Whisper and Cohere**. A keyword counts as **missed only when neither transcript contains
any of its forms**. One recogniser hearing it is enough. Matching happens after `scoring_text`, on whole words. A form
may be joined to a proclitic (و ف ب ل ك), and transcript numerals are also tried digit by digit, for phone numbers and
codes. Code: `scripts/entity_rows.py` (`missed_keywords`, `heard`). Tests: `tests/test_entity_rows.py`.

Not built yet: the Cohere ASR call itself, and the wiring into the score stage and the probe. The repo has no Cohere
client today.

### Checks run (all local)

- `python3 scripts/check_written_r3.py` on all 900 `spoken` lines: 0 issues (length, vocalization, text contract, dialect
  words, 8-word duplicates). Three skeleton-drift warnings remain; they are date phrases (من ديسمبر عام ألفين وستة
  وعشرين) that recur by design. The gate skips دي (the letter D) when a letter name is next to it.
- `python3 scripts/entity_rows.py data/text/written_r3/*.tsv data/text/written_r3_hold/entities_hard.tsv`: 0 row
  problems. Every keyword is heard in its own `spoken` text, and no `spoken` line has digits or Latin letters.
- Full suite: 235 tests OK (`PYTHONPATH=src python3 -m unittest discover -s tests`).

### Front end: gaps found, then fixed at the root (FRONTEND_VERSION 4, 2026-11-24)

On v3, only 13 of the first 140 entity rows gave the gold reading. On v4, all 900 rows give the gold phonemes
(`scripts/entity_rows.py`, test `test_entity_rows.FrontEnd`). Every spoken line was read by a person before it was
written. A sweep of the 17,233 texts in the repo (corpora, eval set, entity rows) found 0 crashes and 0 new unknown
words. 916 of them now read differently from v3; a sample of those was checked by hand.

| Root cause in v3 | What it broke | Fix in v4 |
|---|---|---|
| A number had no case. It was always pausal, or always genitive for years, days and feminine counts. | فِي 25 → عِشْرُون; دفعت 20 ريالا → عِشْرُون رِيَال | `cardinal` / `ordinal` / `counted` take a case. `_case_before` decides it once, for every rule, from the word before the number: a preposition, a construct noun, a glued بِـ / لِـ, a verb taking an object (a known verb, an imperative, a past verb with its subject suffix, or a verb or كان-sister earlier in the clause), a وَ joined to another number, or apposition to a weekday or to العدد |
| The counted-noun rule took any next word for the noun. | `1+1 على` → "وَاحِد + عَلَى وَاحِد" | A counted noun is indefinite and not a function word; operators are spelled first |
| The day ordinal kept the genitive on both parts of 11..19. | الْخَامِسِ عَشَرَ | 11..19 are fixed on fatha (الْخَامِسَ عَشَرَ); after a bare date the year is عَامَ (an adverb of time) |
| The date patterns ignored the era. | `10/12/1448هـ` → ديسمبر | `_ERA` (هـ / م) on every year pattern: Hijri months for هـ, مِيلَادِيًّا for م |
| The currency-word pattern did not allow tashkeel. | `1,250.75 رِيَالًا` → فاصلة | It matches any marks; amounts have subunits and an accusative tamyiz (رِيَالًا) |
| £ took Egyptian coins (قرش). | | £ = جُنَيْه إِسْتِرْلِينِيّ, with بِنْس; ج.م, ر.س, د.ك, د.إ and the codes SAR, USD, EUR, GBP, EGP, AED, KWD take their adjective |
| There were no rules for most symbols, abbreviations and Latin forms. | 39% of rows unread | email, USSD codes, + − × ÷ =, %, °C, units and per-unit (كم/س, /كغ), 24/7, fractions n/d, د. أ. م. ص.ب إلخ ق.م, ص/م, AM/PM, hour ranges, card expiry, codes (SV1024), formulas (H2O), 5G, الـ + Latin word, acronyms in capitals spelled with the letter names (inside Arabic text only, never "XD") |
| Gender came from a closed list. | 25 طالبة → خمسة | A singular in ة is feminine; plural nouns use a list (a plural in ات can be masculine: مطارات) |
| رقم + 4 digits was always an id. | الزبون رقم 1000 → digits | After a person who holds a rank (الزبون، المتسابق ...) it is a number; after a thing (الطلب رقم ...) it is still an id |
| The phonemizer read a wasl alif with its kasra as a long a after a proclitic. | وَاِثْنَا → waːθnaː | Silent after a proclitic (`_wasl_after_proclitic`) |
| The phonemizer had no helping vowel where two sukuns meet across words. | أَيْ الصِّفَاتِ, مِنْ الْبَيْتِ | `_helping_vowel`: kasra, fatha after مِنْ, damma after a plural pronoun م |
| The word-end checks ignored a following mark (the same fault in 6 patterns). | الخِدْمَةِ → إِلَى آخِرِهِ; صَبَاحًا → ص marker | Every word-end check includes the marks |
| The dialect gate flagged the letter D (دي) in بي دي إف. | 3 false failures | `build_corpus_v2.dialect_words` skips a letter name between letter names (used by both gates) |
| Scoring counted the case forms of a number as different words. | عشرين ≠ عشرون | `_NUMBER_FOLD` in `scoring_text` |
| Case words were matched on bare letters, so a verb or noun with the same letters counted. | حَوِّلْ 500 → حَوْلَ (GEN); آخَرَ (another) → آخِرِ (last) | `_is_reading`: when the word is vowelled, its marks must match the preposition or head (حَوْلَ, قَبْلَ, آخِرِ ...) |
| A verb with its subject in it was only seen right before the number, and nouns in تْ looked like verbs. | تَقْبَلُونَ 100 دِرْهَمٍ → مِئَةُ; وَقْتُ الْمُسَابَقَةِ 90 → تِسْعِينَ | `_verb_with_subject` (ْتُ ْتَ ْنَا, يـ...ُونَ) in the word before and in the clause scan; never a definite word or a three-letter noun (وَقْت, بَيْت) |
| Verbs that can also be a masdar right before a number (دَفْعُ, جَمْعُ) were missing from the clause scan. | دَفَعَ الْعَمِيلُ 35 دِينَارًا → nominative | Found further back in the clause (`_DURATION_VERBS`: دفع، جمع، أعطى، أعاد، تقاضى ...) |
| Subunits were always hundredths. | 1.5 دينار → خمسون فلسًا | A dinar has 1000 fils (`_subunits`); a 3-digit fraction of a 100-subunit currency is read as a decimal ($3.999) |

Known limit: in a verb-subject-object clause whose verb is not in the list (سَجَّلَ الْمَوْقِعُ 756 زِيَارَةً,
تَأَخَّرَتِ الرِّحْلَةُ 21 دَقِيقَةً) the number stays nominative. Nearby words cannot settle the case without a
parser. Each such row shows up as `sound` in `entity_rows.py`.

Reading choices made in v4 (for review by ear):

- After سَنَة, a year's units count a feminine noun (سَنَةَ ... وَخَمْسٍ وَأَرْبَعِينَ). After عَام they count a
  masculine one. This follows the classical rule; much broadcast MSA says خمسة for both.
- Decimals: X فَاصِلَةُ Y, where فاصلة takes the number's case and Y is genitive.
- + before a country code is بِلَس (the phone rule already said that).
- A Latin loanword with the article is said undeclined (الْكَارْتْ).
- A code to dial is read with a pause between its symbols (نَجْمَة، مِئَة، مُرَبَّع).
- A pausal ta marbuta is never written ةْ in gold: the front end reads ةْ as t.

Effect on data: `FRONTEND_VERSION` is now 4, so the front-end fingerprint changes. Annotations and checkpoints
made with v3 are refused until they are rebuilt. Only rows with digits, symbols or Latin letters change: 916
of the 17,233 texts.

### Unresolved (default in brackets)

1. Front-end fixes: done in v4 (above). Rebuild the corpus-v2 annotations with the v4 fingerprint before E17?
   [yes, local CPU, only after Abdullah's go for E17]
2. Grow each category from 20 to 100 rows: done (900 rows, 115 held).
3. How should the teacher read entity rows: from `spoken` (the vocalized gold) or from `normalize_text(raw)`?
   [`spoken`. `raw` stays only as a front-end test until the front end matches]
4. Prosody probe: keywords cannot measure intonation. [F0 slope over the last 500 ms; a yes/no question must rise.
   Register it under E22 when the probe is built]
5. Reading choices to confirm by ear:
   - PIN = بِنْ, IBAN = آيْبَانْ, 5G = فَايْفْ جِي, VAT = ضَرِيبَةُ الْقِيمَةِ الْمُضَافَةِ, # = مُرَبَّع, هـ = هِجْرِيًّا,
     +20 said بِلَس then its digits one by one [as written]

---

## 7. Teacher settings: the "quality recipe" phrase

> Merged from `docs/notes-tts-quality-recipe.md` on 2026-12-01 (original kept in `docs/archive/`).

Vendors publish quality presets like: "full-precision fp16 + 40-step CFM diffusion + dual
long-segment micro-emotion (emo_alpha 0.25–0.30) + afftdn noise reduction". Decoded
2026-11-28; sources: IndexTTS GitHub, zread voice-cloning docs, LocalAIMaster, RunComfy.

- **Full-precision fp16** — plain half-precision weights, no int8/4-bit quantization, so
  fine mel detail survives; quantized variants sound muffled.
- **40-step CFM diffusion** — the acoustic model generates the mel spectrogram by
  Conditional Flow Matching: an ODE from noise to mel, integrated in 40 sampling passes.
  More steps = smoother, less artifact-y audio; roughly 2–3× the cost of the ~16–20-step
  defaults.
- **Dual long-segment micro-emotion** — emotion copied from two long reference segments
  (not short clips), so subtle mood dynamics transfer across the sentence instead of one
  flattened emotion. "Micro" = a faint tint, not acted speech.
- **`emo_alpha` 0.25–0.30** — IndexTTS-2's emotion blend weight (0–1, default 1.0; works
  with an emotion reference clip or text). Full strength bleeds pitch from the emotion
  reference and sounds theatrical; the README suggests ≤0.6. 0.25–0.30 is deliberately
  faint.
- **afftdn** — FFmpeg's FFT-based adaptive denoiser, run on the prompt/reference audio (or
  the output). Hiss and room tone confuse voice cloning; denoise first.

Net effect: a quality-max preset. The cost is dominated by the 40-step setting — the same
tradeoff as our timesteps A/B in
[docs/reviews/voxcpm2-dataset-gen-best-practices-2026-11-28.md](reviews/voxcpm2-dataset-gen-best-practices-2026-11-28.md).

---

## 8. Reading a whole book (E25)

> Merged from `docs/plan-book-reading.md` on 2026-12-01 (original kept in `docs/archive/`).

**Goal.** The released model reads a book of 100 to 300 pages from start to end. A listener can follow it for
hours. Every word and number is correct.

**Books (chosen 2026-11-27).**

- **عالم المعرفة:** No. 340, **الصيف الطويل**, by Brian Fagan, translated by Dr. Mustafa Fahmy. It has 296 pages.
- **Grade 6:** **`Arabic_prim6_TR2.pdf`**. This is the Arabic-language student book for primary grade 6, term 2.
  It has 144 pages. Its path is `books/elearnningcontent/2026/Primary/Primary6/Term2/StudentBook/`.

**Status.** Planned. Text work is local and costs 0 USD. The model work waits for v2 (see Phase 3).

**Related files.**

- `docs/eval.md`: failure types F1 to F9, and the v2 baseline checklist.
- `docs/dataset.md §1`: the E23 long passages.
- `docs/archive/plan-corpus-v2.md`: the OCR route and the earlier use of both sources.

---

### What we know now (measured 2026-11-27)

#### Grade 6 book (chosen)

- **File:** `Arabic_prim6_TR2.pdf`, 144 pages, term 2 only. Term 1 is not on the disk.
- **Content:** reading texts (for example, a trip to the Grand Egyptian Museum), poems, grammar, exercises and
  tables.
- **Its text layer already has full vowel marks.** The classifier measures 0.54 marks a letter, and gives the
  verdict "presentation".
  - This is the big advantage of this book: the publisher wrote the marks, not a diacritizer.
  - The layer is broken in a different way. Marks are cut away from their letters, and words are split across
    lines (`ف الْ ِم ْصر ِِّي`).
  - **The repo's reader cannot replace these marks** (see "PDF reader" below). indra 1.2.0 reads 97% of the
    letters on a page, but it puts in wrong marks and wrong letters: رِحْلَّةِ, الْفَقرَبِ, الْجِيرَةِ and
    حَنَّى for رِحْلَةٍ, بِالْقُرْبِ, الْجِيزَةِ and حَتَّى.
  - So the route for grade 6 is **text-layer repair** (NFKC, re-attach the marks, join the split words). indra is
    only the check for the letters and the word order.
- **Training overlap:** no file in `data/`, `scripts/` or `work/corpus-v2/*.jsonl` comes from this folder. Run
  `leak_check.py` all the same.
- The other grade 6 books were not chosen:
  - DERASAT (128 pages, presentation forms, no marks),
  - Math and Science (scans),
  - ICT (65 pages),
  - English.

#### عالم المعرفة (chosen: 340 الصيف الطويل)

- **The PDF has only images, no text layer** (`Image2PDF`). OCR is the only route: the repo's reader (see below).
- **It is a translation of one author.** The prose is narrative climate history, with names, dates and places.
- **It gave no training rows.** The 9 books in `course_alam.jsonl` (270, 303, 311, 313, 317, 323, 325, 326, 444)
  are not used for testing.
- **Not chosen:**
  - 314 البحر والتاريخ is a collection of essays by many authors, with many Latin citations inside the Arabic
    text.
  - 336, 337, 341 and 342 are translations too.
  - 341 has two editors.
- **Where the copy comes from:** the pages of 314 and 340 carry a forum watermark (منتدى سور الأزبكية). This is
  not an NCCAL copy. Remove the watermark line in P1.2. It also adds to the rights question below.
- **Not chosen: the MoE exam books** (`books/moe_pdfs`). They are exam models of 3 to 36 pages. No file has 100
  to 300 pages.

#### Book text code (general: nothing names a book)

| Part | What it does |
|---|---|
| `src/tiny_voca/book.py` | Pure functions, tested in `tests/test_book.py` (17 tests, made-up text only) |
| `layer_line`, `repair_layer` | Text layer: order and marks, for a publisher layer with tashkeel |
| `repeated_lines` | Running headers, footers and watermarks: lines that come back at the top or bottom of the pages, matched fuzzily, so OCR spelling differences do not matter |
| `clean_page` | Drops page numbers, glyph fragments (`noise_line`) and config `drop_lines`; footnote bodies go to notes; footnote references are removed |
| `paragraphs` | Joins wrapped lines. A short line that ends a sentence ends the paragraph. A paragraph goes on across a page break |
| `units` | Sentences, using the split that `infer.py` reads with. Each has an ID, a hash and flags; with an OCR reference, a sentence that has words the OCR reading lacks gets the flag `ocr_mismatch` |
| `scripts/book_text.py` | CLI: `extract` (route `auto`/`layer`/`ocr`, cached for each page) and `split` |
| `data/books/<id>.json` | One config for each book: `id`, `pdf`, `route`, `read_pages`, `drop_lines`, `cross_check`, `note` |

- **Route `auto`:**
  - it samples 5 pages spread through the book;
  - it uses the text layer when the layer carries tashkeel (≥ 0.3 marks a letter);
  - otherwise it uses OCR.

  A plain Arabic text layer is never trusted, because of the lam-alef bug.
- **Cross check:** for a text-layer book, each page is also read by OCR. The OCR reading checks the order and
  the spacing of the words, not the vowel marks.
- **Split, 2026-11-27, with no book-specific rules** (`drop_lines` is empty for both books):

  | Book | Pages | Sentences | Paragraphs | Flagged | Dropped |
  |---|---|---|---|---|---|
  | alam-340 | 21–22 | 30 | 6 | 0 | running headers (with OCR spellings "الميف", "العمر"), watermark on both pages, footnote reference (٢); 1 paragraph joined across the page break |
  | g6 | 10–11 | 20 | 8 | 7 | glyph fragments of the title; flagged: 4 lines with glued or misplaced words, and 3 OCR false alarms |

- **Generality check:** a third book with no config tuning (عالم المعرفة 343 العقل, pages 31–32, scratch run,
  not kept): route `auto` chose OCR, and both running headers and the watermark were dropped. It gave 36
  sentences with 0 flags.
- **Known limits:**
  - Headers need about 6 or more extracted pages to be found.
  - A paragraph break needs a short last line. A paragraph whose last line is full width is joined to the next
    one.
  - Grade 6 vocabulary lists and exercises come out as fragments. Leave them out through `read_pages`
    (decision 9).

- **Read pilot, 2026-11-27** (`scripts/book_read.py`, general like `book_text.py`):
  - v1, voice M2, speed 1.3, the same pages as the split;
  - `--allow-frontend-mismatch`, because v1 was trained before front end v4.

  | Book | Sentences | Audio | Machine tashkeel (CATT, not reviewed) | Speed on the laptop CPU |
  |---|---|---|---|---|
  | g6 | 20 | 3 min 19 s | 1 (a heading) | 72× real time |
  | alam-340 | 30 | 6 min 9 s | 30 (1 where CATT changed letters, so the raw output was read without punctuation) | 82× real time |

  - CATT errors seen at a glance: الجُلَيْدِيِّ for الجَلِيدِيِّ, كَمُضْخَةٍ for كَمِضَخَّةٍ. This is why the vowel-mark
    review in P1.4 is needed.
  - Output: `work/book/<id>/read-v1/`, with `index.html` to listen, `score_sheet.csv` for F1–F9, and `book.wav`.
  - **Ear (Abdullah):** F7 (buzz) is the most common fault, with a robotic sound.
  - **Measured on the 50 clips:**
    - pace 13.0 to 13.5 phones/s (median), inside the 11 to 15 band;
    - pitch movement 1.57 to 1.64 semitones (human ASC 1.73);
    - lead silence 0.0 s on every clip, which fails the release gate of 0.05 s;
    - spectral flatness about 0.000, so the buzz gate did not fire.

    So the robotic sound is not mainly pace or pitch range. It points to the buzz in voiced sound (the waveform
    head, `docs/training.md` §9), which no gate measures yet (`docs/eval.md`, F7).
  - For a book, hours of buzz are the main obstacle. **Decision (Abdullah, 2026-11-27): the buzz fix comes
    before v2 training** (decision 7 below). A buzz detector was found (`docs/eval.md`, F7). **No Modal for this
    work without Abdullah's go.**
- **Cutting rebuilt and a second tashkeel check added, 2026-11-27.** This is book-text work, not training.
  - **Cutting** (`book.book_sentences`, which `units` now uses):
    - no cut inside «» or brackets, or after a lone letter or a number;
    - an ellipsis followed by a conjunction (و ف ثم أو لكن بل حتى) is a pause, not an end, and is spoken as a
      comma (`reading_text`);
    - a sentence longer than 200 letters is cut at the clause mark nearest its middle (؛ first, then ، or :).
  - **Root cause of the wrong vowel marks** (محددة, سلمون, سنخمن, and the place names): the reader used **one**
    diacritizer (CATT), with no check. Its habits reached the voice:
    - a shadda with no vowel (مُحَدّدَة),
    - Arabic morphology applied to foreign names: case endings, a verb prefix (فَيُزِيرُ), a spurious shadda,
    - a wrong word form (الجُلَيْدِيِّ).
  - **Fix: a second check** (`book.vote_marks`, `mark_issues`, `quoted_names`; `scripts/book_read.py`):
    - CATT, rawi-v3 and flan-t5 vote on each word, compared as phones;
    - a word with no majority keeps CATT's form and is flagged `marks_split`. It is not guessed;
    - a shadda with no vowel is replaced by a voter's clean form that sounds the same, or else flagged;
    - a name in «» loses its case ending and is flagged `name_check`;
    - a noun after digits is flagged `number_case`;
    - publisher text (grade 6) is spoken as written, and a word that two voters read differently from the book
      is flagged `marks_suspect` (never replaced).
  - **Result on 340, pages 21–22 (30 sentences):**
    - CATT was outvoted on 21 words. The vote fixed مُحَدَّدَةٍ, الجَلِيدِيِّ, فِيزِيرْ, الأُورُوبِيِّ, تَنْضُجُ and
      جَيِّدًا;
    - 23 words have no majority (14 sentences): سنخمن, دوردوني, مضخة, تكنولوجيتهم and others;
    - some majorities are still wrong, where two voters share one mistake: عَالِمُ for عَالَمُ (context), سَلْمُون
      for سَلَمُون.
  - The vote narrows the human review to the words listed in `tashkeel_report.jsonl` (P1.4). It does not
    replace the review.
  - **Grade 6:** 8 of 22 sentences are flagged `marks_suspect`. Most of them are voter errors against correct
    publisher marks (هَيَّا, الْمُتْحَفِ). One is a real layer error (بِأَنَ for بِأَنْ).

#### PDF reader

Use the reader that the repo already has: **`scripts/extract_course_text.py::ocr_file(pdf, first, last)`**.

- It runs **indra-ocr**, datalab's CPU ONNX model with an RTL recogniser, at 200 dpi, in logical order.
- If indra fails, it falls back to `pdftoppm` and `tesseract ara` by itself.
- Cache the raw page text as `scripts/ocr_moe_v2.py` does (one JSON line per page), so the cleaning can run again
  without the OCR.
- Do not add a second OCR tool.

**Version.** indra-ocr was upgraded from 1.1.2 to **1.2.0** on 2026-11-27 (`pip install -U indra-ocr`, the miniconda
base Python). No file in the repo pins the version. Record it with every OCR run.

**Retest, 1.1.2 against 1.2.0 (same pages, same code):**

| Page | 1.1.2 | 1.2.0 | Text layer |
|---|---|---|---|
| Grade 6, p. 10 | 93 letters (most of the page missed), marks broken | 622 letters, 0.74 marks a letter, many marks and some letters wrong | 643 letters, 532 marks, as the publisher wrote them |
| Grade 6, pp. 11 and 12 | not run | 836 and 591 letters (text layer: 838 and 627) | |
| 340, p. 20 | 1,543 letters, clean prose, 15.8 s | 1,544 letters, clean prose, 19.1 s; lost the hamza in المتأخر, and the dash in الكرو- مانيون | 16 letters (images only) |

These results come from 1 to 3 pages. P0.2 measures them on 10 pages.

- For grade 6, 1.2.0 is a large gain: it reads almost the whole page. Its marks still cannot be used.
- For 340, the two versions are about the same. 1.2.0 is slower: about 19 s a page on the laptop CPU, so about
  95 minutes for 296 pages.
- The E21 figure of 0.6 s a page does not hold for these pages.

#### Size (estimate)

- **الصيف الطويل:** 296 pages. At about 250 to 300 words a page, that is 75,000 to 90,000 words, or about
  **10 hours** of audio at 130 words a minute. That is about 5,500 sentences.
- **Grade 6 book:** 144 pages. Its pages have less text (exercises, pictures), so perhaps 20,000 words, or about
  **2.5 hours** of audio. Measure it in P0.2.

#### Rights

- The licence of both books is unclear: an NCCAL translation from a forum copy, and a ministry student book. Use
  them **for personal and research work only.**
  - **Do not upload** any book text or book audio to the Hub, public or private, until Abdullah clears it.
  - Keep everything in `work/book/`. Do not commit it.
- **Voice:** "Not cleared for client use" on the cards. The v2 narrators 7001 and 7003 are VoxCPM2 designed voices,
  not a cloned person. Whether that clears them for client use is Abdullah's call.
- **Quran verses:** a book can quote them.
  - Copy each verse from a trusted source that already has the marks.
  - Never let a diacritizer or a person write the marks.
  - Never generate a verse.

---

### Phase 0. Choose and check (local, 0 USD)

- [x] **P0.1 Choose the books.** 340 الصيف الطويل and `Arabic_prim6_TR2.pdf` (see above).
- [x] **P0.2 Text pilot, 10 pages from each book** (2026-11-27, `scripts/book_text.py extract`; output in
  `work/book/<id>/`: `pages.jsonl`, `report.json`, `check.md`).
  - **340, pages 20 to 29:** read with `ocr_file` (indra 1.2.0).
    - About 21 s a page (17 to 29 s), so about **1 h 45 min** for 296 pages.
    - 277 words a page, so about 80,000 words in the book.
    - Page 23 is a part title with almost no text.
    - Page 21, checked by eye against the page image: about 1 error in 330 words. The running header gave
      "الميف" for "الصيف". **The CER of the body text is well under 1%.**
    - Clean up in P1.2:
      - the forum watermark (on all 10 pages),
      - the running header,
      - the footnote marks `(*)`, `(٢)`: 9 in 10 pages,
      - Latin words: 3 (`Steppe/Tandra`),
      - numbers in Eastern digits (`١٨٠٠٠`): 13.
  - **Grade 6, pages 10 to 19:** the text layer, read with PyMuPDF and repaired by `repair_layer` and
    `layer_line`.
    - Page 10, checked by eye against the page image: the reading text matches the print, every vowel mark
      included, except for 1 line of 18. That line has 3 bad words: a missing space, and the mark of يَنْسَابَ
      and بِأَنْ moved by one letter.
    - **Fixed by rule:**
      - marks cut away from their letter,
      - marks wrapped to the start of a line,
      - the lam-alef ligature (األولى, الأَْدَوَاتُ, آلاَ فِ),
      - guillemets in visual order,
      - lines with a highlighted word, which come in visual order (1 to 24 lines a page are put back).
    - **Not fixed:** lines cut into one-glyph pieces. The script flags them as `fragmented`, 8 to 22 lines a
      page. Most are the decorated lesson titles and exercise tables. Some are lines of the reading text.
    - Bare-word agreement with indra is 0.31 to 0.70. That number mostly measures indra's letter errors
      (الجيرة, حنى, صحم), not errors in the layer. Do not use it as a gate.
    - The 99% mark gate is met on the lines that are not fragmented (page 10).
    - **Route: text layer.** In P1, each `fragmented` line of reading text is fixed by hand against the page,
      or the diacritizer is used for that line only.
    - Take the lesson titles from `StudentBook-toc/exports/toc_all_books.csv`. The layer gives nothing usable
      for them.
- [x] **P0.3 Overlap with training.**
  - 0 of 2,703 (340) and 0 of 1,736 (grade 6) 8-word runs are shared with `corpus_v2_r2`, `corpus_v2_r3` or
    `written_r3*`.
  - `leak_check.py` against the eval set: 0 hits in 510 lines.
  - Run both checks again on the whole book in P1.
- [x] **P0.4 Translation status.** 340 is a translation (Fagan, translated by Mustafa Fahmy). The grade 6 book is
  written in Arabic.

**Exit (met, 2026-11-27):** route chosen for each book (340: indra; grade 6: text layer and hand fixes of the
fragmented lines), CER ≤ 1% on the checked page, overlap 0. Checked by Claude on one page of each book. Abdullah's
20-line hand check (`check.md`) is still open.

### Phase 1. Make the book text (local, 0 USD)

Write every file to `work/book/<book-id>/`.

- [ ] **P1.1 Get the text of the whole book**, by the route chosen in P0.2. Save one file for each page, so you
  can check any page against the PDF.
- [ ] **P1.2 Clean the text.**
  - Remove page numbers, running headers and footers, the series front matter, the forum watermark (340), and the
    hyphens that split words across lines.
  - **Grade 6:** an exercise ("أكمل", "اختر", blanks, tables) is a decision (decision 9). Default: read the
    reading texts and poems, and skip the exercises.
  - Footnotes: decision 4. Default: move them to the end of the chapter.
  - Tables and figures: drop them, and write a one-line note for each one.
- [ ] **P1.3 Split the text** (`scripts/book_text.py split`). Split into paragraphs, then sentences. Each
  sentence gets:
  - an ID in the form `<book>-p<page>-g<paragraph>-s<sentence>` (for example `alam-340-p021-g02-s03`),
  - its text, a hash of the text, and any flags.

  Chapters come from the book's table of contents later. Done on 2 pages of each book on 2026-11-27 (see "Book
  text code" below).
- [ ] **P1.4 Add the vowel marks.**
  - **Grade 6:** keep the publisher's marks if P0.2 chose them. Run `scripts/diacritize.py` only as a check.
    Send each word where it disagrees with the publisher to a person. Do not change the publisher's marks
    automatically.
  - **340:** run `scripts/diacritize.py` (CATT and a second tool vote, and espeak checks the result).
  - Send every word where the tools disagree to a person for review.
  - Plan for this to be the slowest step. E21 found 1,363 disagreements in 676 rows, so expect thousands in a
    book.
  - For verses, use the rule in "Rights" above.
- [ ] **P1.5 Write out numbers and foreign words.**
  - Search for digits, `/`, `%`, Latin letters and dates.
  - Spell out by hand each case that falls in a known gap of the front end:
    - a Hijri date is read with a Gregorian month,
    - `24/7` is read as a date,
    - `1+1` is reordered,
    - numbers get no case endings.
- [ ] **P1.6 Run the text gates.** Run `scan_text_quality.py --strict` and `check_written_r3.py` on each chapter.
  Each must give 0 issues, or each issue must have a written reason.

**Exit:** the whole book has full vowel marks, has passed the gates, and is split into sentences with IDs.

### Phase 2. Make the book test set and the v1 baseline (local, 0 USD)

- [ ] **P2.1 Choose 3 chapters of about 10 minutes each:**
  - from 340: one narrative chapter,
  - from 340: one chapter with many names, dates and numbers,
  - from grade 6: one lesson (a reading text and its poem).
- [ ] **P2.2 Check every vowel mark in these 3 chapters by hand.** This text is the ground truth. In the grade 6
  lesson, check the publisher's marks against the printed page.
- [ ] **P2.3 Protect the test set.** Add these 3 chapters to the eval leak check, so that the corpus builder drops
  any training row that hits them.
- [ ] **P2.4 Score v1 on the 3 chapters.**
  1. Run the scripts (F1 to F9 in `docs/eval.md`).
  2. Listen to each chapter, all the way through.
  3. Label the faults.

  This is checklist item **B4** in `docs/eval.md`.
- [ ] **P2.5 Run the book checks on v1:**
  - the speaker similarity of the first minute against the last minute,
  - the pace over the whole chapter (plot it),
  - the WER of each sentence by its position in the chapter.

**Exit:** the v1 baseline numbers are recorded in the E25 row of `docs/experiments.md`.

### Phase 3. Make v2 able to read a book

These steps change the v2 data and the front end. Do them before v2 training.

- [x] **P3.1 Finish E23, the long passages.** Done: all 200 are written and are in the round-3 render input (2026-12-01). They teach the model how one sentence
  leads into the next.
- [ ] **P3.2 Give book prose a larger share** of the v2 text: modern prose, classical text, and dialogue in
  quotes. Do not take rows from the test books.
- [ ] **P3.3 Use more kinds of punctuation in the training text:** commas, colons, brackets, quotes and lists.
- [ ] **P3.4 Pausal forms (waqf) at commas** in the front end. At present they are only at a full stop.
- [ ] **P3.5 Choose the reading unit** (decision 5). Either one sentence at a time, as now, or chunks of up to
  32 s (`max_frames`). With chunks, the melody does not start again at each sentence.
- [ ] **P3.6 Choose the pause rule** between units (decision 6).
- [ ] **P3.7 Test that the same text gives the same audio.** Render one chapter twice with the same seed. The
  two results must be the same.
- [ ] **P3.8 Buzz** (`docs/training.md` §9). This is not scheduled. After hours of listening, even a
  little buzz is tiring. Decision 7.

### Phase 4. Train v2

- [ ] **P4.1** Start only when `docs/eval.md` checklist item G1 is ticked.
- [ ] **P4.2** Stop when the validation loss stops improving. With v1 it was flat after about 40k steps.

### Phase 5. Test v2 on the book test set

- [ ] **P5.1** Do P2.4 and P2.5 again with v2. Use the same commit, Whisper model and sheets.
- [ ] **P5.2** Listen for 30 minutes without stopping. Write down where you got tired, and why.
- [ ] **P5.3** Compare with the done rule below.

#### Done rule (write it down before you hear v2)

These are the defaults. Abdullah sets the final numbers (decision 1).

| Check | Pass |
|---|---|
| S1 faults (wrong number, missing word, different voice) | 0 in the 3 chapters |
| Digits | all correct |
| WER for each sentence | ≤ 0.15. The WER must not rise toward the end of a chapter |
| Pace | 11 to 15 phones/s (7003: 13 to 20.5), in the first minute and the last minute |
| Voice | the last minute sounds like the same person as the first minute (by ear, and by speaker cosine) |
| Loudness | the same from start to end, ±3 dB |
| Ear | 30 minutes without wanting to stop |
| Better than v1 | fewer faults than the v1 baseline for each type, and no type worse |

### Phase 6. Produce the whole book

- [ ] **P6.1** Render one file for each sentence or chunk. Skip any that are already rendered, so you can resume
  a stopped run.
- [ ] **P6.2** Run the gates on each clip. A flagged clip gets a text fix or a new seed. **Never edit the audio.**
- [ ] **P6.3** Listen to:
  - every flagged clip,
  - 1 clip in 50,
  - the first and last minute of each chapter.

  If more than 30% of a chapter is flagged, stop and find the cause.
- [ ] **P6.4** Join the clips into chapter files.
  - Match the loudness: −23 to −18 dB RMS, peaks under −3 dB.
  - Output one M4B file with chapter marks.
  - Put "synthetic voice" in the metadata.
- [ ] **P6.5** Keep the result private in `work/book/`. Abdullah decides what happens next.

**Exit:** the whole book exists as audio. Its fault counts are in the E25 row.

---

### Cost

- Phases 0 to 3 and 5: local, 0 USD.
- Phase 4 is the v2 training. Its budget is in its own E-number.
- Phase 6 renders on the CPU. Whisper checks on 7 to 8 hours of audio are slow on the CPU. Measure the time on one
  chapter in P2.4 before you choose the CPU or Modal.

### Decisions waiting on Abdullah

Each item has a default. If he does not answer, use the default.

1. **The done numbers** (Phase 5 table). Default: as written.
2. **The test books.** Chosen: 340 الصيف الطويل and `Arabic_prim6_TR2.pdf`.
3. **Training rows that overlap with the test books.** Default: remove them from v2 training, so that the books
   stay whole.
4. **Footnotes.** Default: move them to the end of the chapter.
5. **The reading unit.** Default: chunks of up to 32 s, after E23 is finished. Until then, one sentence at a time.
6. **Pauses between units.** Default: no added silence. This follows the audio rule. Change it only after an A/B
   by ear.
7. **Buzz fix before production.** Decided (Abdullah, 2026-11-27): **before v2 training**.
8. **Rights.** Default: everything stays private and in `work/book/`. Nothing goes to the Hub. No client use.
9. **Grade 6 exercises.** Default: read the reading texts and poems, and skip the exercises and tables.
10. **Grade 6 term 1.** It is not on the disk. Default: term 2 only.
