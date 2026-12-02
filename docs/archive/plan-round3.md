# Corpus v2 round 3: text plan

Abdullah, 2026-11-21: reach **15 final hours**. Round 3 adds hard sentences only, all of them correct. The core
keeps the round-2 block mix. About 15% are rare cases, and the set is chosen to fill measured gaps and blind spots.

## Status (2026-11-21, evening)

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

## Size

- Published so far: 1.97 h (1,297 clips).
- Hard sentences fail more often: about 38% vs 28% in round 2.
- **6,800 sentences × 2 voices × ~5.5 s × ~62% pass ≈ 13 h**, for about 15 h in total.
- Rendering needs about $48. That budget is Abdullah's decision; the text is free.

## Core: 5,780 sentences (85%), using the round-2 block mix without ClArTTS classical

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

## Rule for hard cases (Abdullah, 2026-11-21)

A sound the teacher gets wrong, taught as-is, gets learned wrong by the student. A hard case goes in only
when **both** of these hold:

1. **A gate can prove each clip is right.** A clip that fails is dropped or retried; it is never kept.
2. **The teacher can say it right**: an accepted share large enough to be worth rendering, either as it is
   now or after a fix proven by an A/B plus Abdullah's ears.

If either fails, the case is **held** (`data/text/written_r3_hold/`) until both hold.

## Rare cases: 1,020 sentences (15%), each with its status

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

## Speed: batched teacher (needs credit)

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
  `docs/lessons-round3-dataset.md`.

## "Correct" means all of these

1. I write the sentence fully marked (marks on at least half its letters, so `mark_ratio ≥ 0.5`). The builder keeps
   it verbatim.
2. Three diacritizers read the bare line. Every word where they read differently is listed in `disagreements`, and I
   review each one. They never change the text.
3. The text contract (`text_contract.lint`), the front end with no unknown phones, the eval-set drop, and the
   near-duplicate drop against all round-2 rows.
4. Textbook rows: if a voter contradicts the source's own marks, the row is dropped (`transfer_marks`).
5. Left out: phonics drills (100% fail; a text problem) and acronyms without an alias (50–100% fail).

## Next dataset run: checklist (run in order, only when credit is free)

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

## Lessons from the ABBL benchmark paper (2026-11-21)

Source: Ouda, "ABBL: An Advanced Benchmark and Leaderboard for Comprehensive Evaluation of Arabic Language
Models", SILMA AI, 2025. It is an LLM benchmark, so its tasks do not transfer to TTS, but three of its method
lessons do. Each one below says what exists already and what round 3 adds.

### L3. One judge rule per kind of row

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

### L4. The eval set must not leak into training (contamination)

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

### L5. No verdict from fewer than 10 items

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

## Measurement rules for round 3 (from `docs/lessons/metrics.md`, 2026-11-21)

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

## Audit results so far (round-2 audio, local CPU, `work/corpus-v2/audit-r2/`)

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

## Possible enhancement: voice-pack smoothing (not scheduled)

Abdullah, 2026-11-23 — a possible prosody upgrade from **voice-pack smoothing**. Reported effects to evaluate, not
current gates and not part of round 3:

- **Wider pitch contour**, without warble.
- **Longer comma pauses: 80 → 165 ms.**
- **Slightly slower pace.**
- **Cleaner short sentences.**

Default: record as a candidate only. No text, gate or budget change until an A/B plus Abdullah's ears prove it; the
round-3 pause targets and the "do not add comma-heavy rows" rule above still stand.

## Possible enhancement: less buzz in the model's voice (not scheduled)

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

## Possible enhancement: speaking styles (not scheduled)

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

## Long passages (E23, started 2026-11-27)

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
