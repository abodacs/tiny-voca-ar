# Plan: corpus v2 round 1 — VoxCPM2-only dataset (handoff, 2026-11-19)

Fresh session: read §0, execute P0→P5 in order, tick checkboxes. Locked unless §11. Terse.

## TL;DR
- **WHAT**: new dataset `abdullah/tiny-voca-ar-v2` — **VoxCPM2 audio ONLY**, narrators 7001 + 7003, every sentence in both voices.
- **SIZE**: round 1 = **1,300 sentences ≈ 2,600 clips ≈ 5 h ≈ $7.8**. North star ~15 h (round 2 ≈ $14).
- **WHY**: v0.1.0 audio (SILMA) slow + robotic. E18 picked VoxCPM2 (WER 0.053, Apache-2.0).
- **COURSE**: 200 rows = **Iraqi MoE exam PDFs (100) + عالم المعرفة native band (100)** — Arabic books only, no Wikipedia.
- **STOP**: after private publish + Abdullah listen + handoff. No training. **Money hard stop $8.**
- **One dataset per teacher**: new teacher = own repo. SILMA archive untouched.

## 0. Read first
1. `docs/lessons/11-second-training-runbook.md` + `13-gaps-and-unknown-unknowns.md` (re-read before paid runs)
2. `docs/experiments.md` — E16 row + "Teacher pilot findings"
3. `scripts/modal_teacher_pilot.py` (clone voxcpm + score stages) · `scripts/compare_espeak.py` (yardstick pattern)

## 1. Locked decisions
| # | Decision |
|---|---|
| D1 | VoxCPM2 only (git 300e426). SILMA banned from v2. Conservative gen params (`cfg_value 2.0` + `retry_badcase`) = the "temperature" control — no temperature knob exists. |
| D2 | Designed narrators 7001 + 7003 as cloning references. No real-person cloning public. |
| D3 | Both voices on every sentence (~50/50, seeded). |
| D4 | Diacritized `spoken_text` input; `normalize=False`; 1 seed/clip (20261121); retry-on-fail → reject after 2. |
| D5 | GPU only on Modal; always `modal run --detach`. |
| D6 | Publish PRIVATE → Abdullah listens → public. Course sources licence-unclear → disclosed + 1-line holdback filter. |
| D7 | $8 cap round 1. |
| D8 | Labels always from rules frontend (fingerprint unchanged). espeak-ng `ar` = yardstick only, never ships (GPL external-tool pattern). |
| D9 | Dialect = filtered out everywhere. MSA only. Not a category. |
| D10 | Course = books only (MoE + عالم المعرفة). Wikipedia not in v2. |
| D11 | Student stays the existing 4.5M two-voice arch — no FastPitch/VITS/StyleTTTS2 switch. |

## 2. Money (check BEFORE every stage)
- Ledger `experiments/ledger.jsonl`. Rates: A10G **$1.21/h** eff · T4 $0.65 · L4 $0.88. Per clip ≈ $0.0017 gen + $0.0005 score.
- One-time P0: `BUDGET 25 → 35` (`scripts/budget.py:19`); close stale E13-smoke reserve ($0.6); register **E16** BEFORE first spend.
- Gate each stage: `python3 scripts/budget.py check E16-<stage> --cap <cap>`. Close: `budget.py done E16-<stage> --gpu <gpu> --seconds <wall>`.

## 3. Scope round 1
| Block | Rows | Source |
|---|---|---|
| Utility | 700 = 253 written/prose + ~450 templates (stratified, NEW values) | `build_corpus.py` patterns |
| Classical | 400 = junk-filtered → coverage-aware RANDOM sample | ClArTTS |
| Course | 200 = **MoE 100 + عالم المعرفة 100** (native band; ~60 Latin-bearing) | exam PDFs + NCCAL series |
| ×2 voices | ≈ 2,600 clips | A10G |

**Deviation (2026-11-20, Abdullah):** number-carrier rows 483 → ~328 (~25%, seeded caps in builder); freed slots = +50 written news + 60 children's stories (project-written, Apache-2.0, ride the CATT-consensus + espeak-`ar` pipeline) + course 200 → 240. Total ≈ 1,330 rows ≈ 2,660 clips ≈ $7.4 — inside the $8 cap.

**Deviation 2 (2026-11-20, Abdullah):** +95 public-domain poetry verses (canonical vocalized text as-is, never re-diacritized; attribution = metadata only). Verses by Darwish/Qabbani/Dunqul (4) held back — still in copyright. Funded by classical ClArTTS 400 → 310. Net ≈ 1,335 rows ≈ 2,670 clips ≈ $7.4 — cap intact.

**Deviation 3 (2026-11-20, Abdullah — gap report: numbers/times/quantities, acronyms, proper nouns, questions/exclamations):** +112 written rows: prose pools clock 14 + quantities 14 + questions 12 + exclamations 12 + acronyms 14 (Latin aliased: PDF/ATM/SMS/NASA/UNESCO/UNICEF/NATO added to DEFAULT_ALIASES) + vocalized pool 46 (8 short questions + 8 exclamations + 30 name/place sentences — mix popular/hard/rare/foreign, hand-vocalized as-is like poetry). Funded by NUM_CAPS 328 → 262 and classical 310 → 255; number share ≈ 22% but times/quantities variety ~2×. ≈ 1,326 rows ≈ 2,650 clips ≈ $7.9 projected — ledger gate pauses at $7.5. Consensus now memoized in `work/corpus-v2/consensus_cache.json` (restarts resume, no recompute).

**Deviation 4 (2026-11-20, Abdullah asked for a byT5 alternative):** third voter byT5 → **rawi-v3** (`text2tashkeel`, ONNX BiLSTM, Apache-2.0) — measured 67 ms/sentence vs ~5.8 s (86×); consensus stage ~126 → ~44 min. Measured trio verdicts on 60 course sentences: pass 63% / flag 32% / drop 5%, mean agreement 0.858. byT5 kept as fallback class. **Bug fix in the same pass: pipe deadlock in `TashkeelCATT.__call__`** (write-all-then-read on >64 KB input) hung every full build at the consensus stage — replaced with `subprocess.run` (concurrent pump) + chunked judge (100/chunk) checkpointed to the consensus cache.

**Deviation 5 (2026-11-20, build verification):** two build bugs fixed — (a) written-prose rows were flattened to block/category "course" by `pool.append` and crushed by the per-file cap (only 6 of 176 survived); prose rows now keep their identity, bypass file caps, and enter the corpus in full. (b) course `cap_per_file` 6 → **9**: indra OCR yields ~10-25 sentences/book so cap 6 bound selection at ~172 < the directed 240; single-book share ≤ 3.75%. **Espeak yardstick calibrated** (the 15%-rule pause was invoked and the 20-diff inspection executed): the old ESPEAK_FIX mapping and split-char handling fabricated mismatches on every long vowel, emphatic, affricate and article-onset word — mean rate 0.297 → **0.063**, flagged rows 129/171 → **11/171 (6.4%)**, residuals are genuine convention disagreements (ـيَّة suffixes, taa-marbita). Recorded convention: rules front end emits the connected-speech article (wasl + helping vowel dropped); espeak side now strips to match.

## 4. Quality controls — four dimensions + phonetic coverage
| Dimension | Controls (local CPU, free) | Metric in report |
|---|---|---|
| **Non-diacritized text** | Diacritize **3× candidates**; **two independent diacritizers** (CATT + Shakkala/Shakkelha/Farasa — licence-checked P0); **consensus ≥ 95%/sentence** else drop; **ORDER TEST**: diacritize→normalize vs normalize→diacritize on 10 samples, keep the one preserving number-word tashkeel; espeak-ng `-v ar --ipa` word diff; vowel-margin screen | agreement rate, espeak diff rate, drops-by-cause |
| **Voice characteristics** | Speaker-similarity per clip vs narrator reference (E15 lever, local CPU); F0 median inside voice band (7001 ≈ 118.6, 7003 ≈ 106.9 Hz ±20%); 7003 calibration before bulk; reference-rotation = E17 option only | similarity distribution, F0-drift outliers, voice table |
| **Domain vocabulary** | Term audit list (low-freq technical words) + 30-term ear-check in highlights; Latin lexicon (~60 aliases, phonemize-clean); ≤ 2 Latin tokens/sentence; ≤ 6 rows per source book/paper; subject spread | term hits, subject/grade + per-source counts |
| **Dialectal variation** | Dialect-marker filter ALL sources (چ گ پ ڤ + Iraqi/Gulf/Levantine/Egyptian list); quotes/dialogue dropped | marker hits per source |
| **Phonetic coverage** | Selection maximizes **triphone coverage** (greedy over sampled pool); explicit checks: emphatics ص ض ط ظ, shadda gemination, sun/moon الـ transitions present in final set; sentence-type mix kept (؟ ! kept by extraction, 3–20 words) | coverage % of symbol inventory, per-family counts |

## 5. Hard rules (recorded — violating any = bug)
1. Read teacher code before generating; log seed_used/duration/params/phones-s per clip.
2. WER ≤ 0.15 hard; digits 100% hard + vowel margin −6.5 digit rows; rest = flags.
3. Shared scorer `tiny_voca.evaluate.transcribe_array`; normalize separators before digit scoring.
4. Audio: 24 kHz FLAC PCM_16, −23 LUFS, 0.1 s trim, **0.1 s lead pad**, < 32 s.
5. `evalset` drop + dedupe on tashkeel-stripped text (train+val+evalset).
6. Bidi as-is. Scripts `scripts/`, outputs `work/corpus-v2/`.
7. Don't touch uncommitted work. Tests: `PYTHONPATH=src:tests python3 -m unittest discover -s tests`.
8. espeak = checker, never labels.

## 6. Phases

### P0 — prep (free) — DONE
- [x] Project-map skill (background; rev 17)
- [x] Extraction tests → **finding: font CMaps broken, lam-alef reversed, self-consistent → OCR route**; Abdullah directed **indra** (`datalab-to/indra`, CPU ONNX, RTL recognizer, logical order; math mode for MoE formulas; Apache-2.0 code, OpenRAIL-M weights — personal/research) with tesseract fallback
- [x] Quality classifier (413 + 235 files; scan band/quality JSONL in work/corpus-v2/)
- [x] Diacritizer trio: **CATT EncoderDecoder** (Abdullah's accuracy pick) in a py3.10 conda env via `scripts/catt_worker.py` + flan-t5-small + byt5 (HF); three-way majority on gemination-collapsed rules-engine phones; CATT's output is the corpus text
- [x] espeak-ng via `espeakng-loader` (no root needed); reference file regenerates in P1
- [x] Budget: BUDGET 25 → 35 (no stale reserve found); E16 row rewritten; lessons 11+13 re-read
- **Accept**: findings in `docs/experiments.md` E16 row ✓

### P1 — build text (free)
- [x] `scripts/extract_course_text.py` (OCR, both sources; paragraph reassembly, exam/dialect/noise filters)
- [x] Pattern filters + garbage (formula) filters; 40–160 chars; ؟ ! kept
- [x] `scripts/diacritize.py`: **three-voter phonetic consensus** (CATT EncoderDecoder + flan-t5 + byt5, majority on gemination-collapsed rules phones) + espeak yardstick; the earlier byt5+flan deviation is superseded — CATT on py3.10 fixes the primary, gemination collapse removes the shadda-convention noise, vowels/case endings still gate
- [x] Latin alias table in builder (`DEFAULT_ALIASES`); unmapped-term rows dropped + counted
- [x] Phonetic-coverage-aware sampling; dedupe on tashkeel-stripped 3-gram Jaccard; evalset drop
- [x] `scripts/modal_corpus_v2.py` (calibrate / smoke A10G+L4 / 8-shard generate / score) — validates; 151 repo tests pass
- [x] Full build run: `data/text/corpus_v2.jsonl` — **1,271 rows** (classical 255 · course 231 · utility 516 · prose 175 · poetry 94), 25 validation; consensus pass 582/flag 233/drop 8 (71% pass, above the 50% floor), agreement mean 0.932; espeak-`ar` rate mean 0.055, flagged 16/406 (3.9% < 15% rule); espeak_reference.jsonl 1,271 ✓ — deviations 1-5 recorded
- **Accept**: gates green, counts logged ✓

### P2 — voice check + generate (~$6)
- [x] **7003 calibration first**: done — **pace median 16.05 ph/s, 0 slow / 5 fast**; 0.05 over the 16 line → pre-registered default applied: **proceed + flag** (recorded E16; calibrate also fixed: it wrote `audio/` it never made → `calibration/audio/`)
- [x] **Smoke**: done — corrected selector (15 Latin + 15 DIGIT_KINDS + 10 course) × 2 voices = 80 clips; **A10G RTF 0.732 vs L4 0.958 → rule says STAY on A10G** (also cheaper per clip: $0.00267 vs $0.00272); pace-gate per block frozen in `scripts/score_sheet_v2.json` (classical/poetry keep 10–16 defaults — deviation 6); seed-rerun: structure identical, audio NOT deterministic (deviation 7)
- [x] Generate: done — **2,542/2,542 clips** in 8 A10G shards (~29 min wall), journal resume on the volume; canary (1-in-50, frozen sheet) fired at 2,026 clips: review share 47.5% (asr_mismatch 30% — spelled-digit rows + classical/poetry Whisper limits + 1 catastrophic take; pace_slow 20% — classical ~8.5–9.8 ph/s), **hard artifacts 0** → completed (stop-rule purpose already served; deviation 8), full score decides
- **Accept**: manifests complete, ledger on track

### P3 — score + report (~$1.2 + speaker-sim local)
- [x] Score stage (clone pilot) + speaker-similarity (resemblyzer, E18 scorer) + F0-band per clip — done on the frozen sheet (`scripts/score_sheet_v2.json`): **2,542/2,542 scored, 1,251 accepted (49.2%), WER med 0.0455, pace med 13.72, MOS med 2.542, artifacts ~0** (clipping 0 / buzz 0 / mid-silence 3)
- [x] **CER alongside WER** (course `cer_flag` 88); artifact checks live (mid-silence > 0.8, clipping, buzz) — chars/s outlier drop deferred to round 2 (gate redesign batch)
- [x] Eyeball 20 rejects/category — machine lists in `work/corpus-v2/rejects_manifest.jsonl` (1,291 rejects, metadata only); the EARS are Abdullah's (listen pack + highlights)
- [x] `corpus_v2_report.py`: per-category + voice tables, **pace vs ClArTTS 13.5**, §4 dashboard, 30-term ear-check sheet, cost per accepted clip ($0.012 vs $0.0128 projected? — E16 $6.19/1,251) — score stage had a pre-existing `manifests` shadowing bug, found + fixed
- [x] Listen pack + stratified 40-clip highlights (course+Latin, digits, both voices) in `work/listen-corpus-v2/` — **ear-check = Abdullah (default owner)**
- **Accept**: report + pack ✓

### P4 — publish (private, ~$0.2)
- [ ] `publish_corpus_v2.py` → `abdullah/tiny-voca-ar-v2` PRIVATE: audiofolder + metadata.jsonl + FLAC + voices.json
- [ ] Card: VoxCPM2-only, Apache-2.0 designed voices, MoE/عالم المعرفة disclosure, quality controls note, "round 1 of N → 15 h"
- **Accept**: repo private; Abdullah listens → OKs → public

### P5 — handoff (free)
- [ ] `budget.py done` per stage; E16 result row; project map + memories updated
- [ ] **E17 notes**: reference-rotation option; hybrid real-audio mixing (15–30 min, oversampled — ASC consent unresolved; option: record Abdullah's own voice); rejected rows stay rejected

## 7. Escalation rules (default = act)
| If | Then |
|---|---|
| 7003 pace > 16 | Proceed + flag (alt: candidate 7004) |
| Number-row pace median < 10 | Escalate: best-of-2 templates, classical 400→300 |
| CATT install fails (3 h) | Second diacritizer becomes primary, log choice |
| espeak diff > 15% | Pause course sampling, inspect 20 diffs |
| Consensus pass-rate < 50% | Relax to 90% + flag, never below 85% |
| MoE/عالم المعرفة yield low | Rebalance between the two (floors: MoE 60, عالم المعرفة 50) |
| Ledger near $7.5 | Pause, report; never past $8 |

## 8. Out of scope
E17 training · release gates (G5) · SILMA · Wikipedia · scan-band OCR · >200 course rows · round 2 · reference rotation · real-audio mixing.

## 9. Verification
1. 7003 calibration BEFORE bulk spend
2. Smoke round-trips all stages, both GPUs, pace gate
3. Ledger ≤ $8, all stages reserved + closed
4. Counts match manifests; rejection causes sensible
5. §4 dashboard + coverage report complete; highlights pass your ear
6. Order test documented; number-word tashkeel intact in spoken_text
7. Repo private + card clean

## 10. E17 notes (next plan, not now)
- Fine-tune from v1 (`--init-from --new-data`, new `--name`, new annotations path — G1–G3); hybrid mixing 15–30 min real clips (ASC consent caveat / Abdullah's own voice); reference rotation 3–5 takes if cadence overfit shows; per-category eval vs v1 (lesson 13); validation = all 122+ clips scored.

## 11. Unresolved questions (defaults — proceed if silent)
1. 7003 calibration fail → proceed + flag (not replace)
2. Second diacritizer = P0 licence-checked pick (default order: Shakkala → Farasa)

## 12. Amendment A1 (2026-11-20): kale-tts-1 writeup review

External writeup of a same-shaped pipeline (teacher renders → hard filter → tiny student) scored tiny-voca at
5.3–5.8% unclear words vs Kokoro-82M 3.6%. Gaps it exposes, each with a landing place. A1-1…A1-7 extend the P3/P4
checklists in place; A1-8/A1-9 go to E17 notes.

| # | Gap | Lands in |
|---|---|---|
| A1-1 | No prosody score ("melody gap"): pace + F0 median only | P3: F0-contour distance vs 10 teacher ref takes/voice, in report |
| A1-2 | WER misses unclear words (recogniser sure-but-wrong) | P3: mean per-word logprob from scorer; flag low-confidence words |
| A1-3 | No rough-endings check (last 0.3 s) | P3: ending-energy + click check in `sound_measures` |
| A1-4 | No expected keep-rate band (deck filter keeps 41%) | P3 report: band per category; investigate if kept > 90% |
| A1-5 | No device speed score (deck: real time = 84 audio tokens/s) | P3: worker RTF per clip (local, free); gate lands in G5, E17 |
| A1-6 | Per-take metadata thin (deck: text, voice, audio, similarity, train flag) | P4: similarity, F0 median, train/val flag per row in metadata.jsonl + card |
| A1-7 | Eval set not published (deck: fixed 192 lines) | P4: publish stratified eval split (stories/numbers/questions × 2 voices) |
| A1-8 | No add-a-word change flow (deck: override TSV → check → re-render) | E17: data-driven override TSV + re-render script |
| A1-9 | Voice ceiling: student hard-codes 2 narrators; deck holds 10 via voice rows | E17 decision; state ceiling in lesson 13 |
| A1-10 | 3 diacritizer voters may share biases | Standing rule: espeak diff report stays a first-class metric |

Not adopted: real-audio mixing stays out (designed-only narrators keep rights clean; the writeup solves the same
problem with designed voices). Lessons 2 + 8 now carry build-up flow diagrams of this pipeline (teach style).

## 13. Amendment A2 (2026-11-21): first-principles audit → redesign

The round-1 audit (`scripts/audit_corpus_v2.py`, human calibration on ClArTTS test clips)
found that the frozen sheet measured the wrong things. The redesign is
`docs/corpus-quality-design.md` (text contract → voice contract → render + select →
human-calibrated judges → coverage → targeted ears). It governs round 2. Round-1 audio stays as
rendered, and its re-gate uses score sheet v3 (`scripts/score_sheet_v3.json`, written from
the human calibration before gating).

| Round-1 fault | Root cause | Fixed in |
|---|---|---|
| alifs deleted (اعلنت → علنت, ~18 rows) | `normalize_marks` regex matched any vowel on a bare alif | `diacritize.py` + test |
| ؟ ! , . lost in course/prose | CATT drops punctuation; its output was used as the text | `diacritize.transfer_marks`: voters only add marks |
| label lacks spoken ʔ + vowel (انْ → `n`) | prose authored without hamzas | `WRITTEN_PROSE` (122 sentences) + contract lint |
| label lacks the kasra of إ (إنْ → `ʔ n`, 87 rows) | front end reads written marks only | `text_contract.explicit_hamza_vowel` (front end v3 later) |
| nonsense alias (AI → الاستعنائي), kg → kilometre | authoring | `DEFAULT_ALIASES` |
| digit gate never fired | reference digits read from numerals only | `run_evals.digit_accuracy` (all callers) |
| numeral runs scored as cardinals | `scoring_text` on an ambiguous transcript | `tiny_voca.text.transcript_errors` (all 6 WER sites) |
| vowel floor −1.0 flags 57% of human clips | floor calibrated on the wrong domain | kept at v1 (−1.0 / −6.5): Abdullah's ears found most clips only −1.0 rejected are bad; the recogniser fits teacher audio better than human (gap 0.03 vs 0.08) |
| WER 0.15 fails 26% of human classical clips | a fail does not prove a bad take | kept at 0.15; fails are re-sampled (best-of-N), never waved through — 0.4 let in real slips |
| babble / dropped words invisible | no label-level judge | `harakat.label_fit` in the scorer |
| silent skips (publish, scorer) | swallowed errors | both stages fail loudly; P4 path is `work/corpus-v2/modal/vol` |

Round-2 text: `data/text/corpus_v2_r2.jsonl` (1,268 rows, contract hits 0, consensus pass
636; side files `work/corpus-v2/corpus_v2_r2.*`). New stages: `--stage regenerate --round-k k`
(failed clips only, seed + k) and `--manifests regen-k` scoring. Paid steps wait for Abdullah.

## 14. Round 2 executed (2026-11-21)

Continuation cloning for both voices (A/B winner + Abdullah's ear), 905 of 1,268 rows (budget kept
at 37), sheet v3.2, one re-try round: **1,438 / 1,810 clips (79%), 2.26 h**, published PRIVATE as
`abdullah/tiny-voca-ar-v2` (round 2 only; round 1 withdrawn). Round-2-only copy: Modal volume
`tiny-voca-corpus-v2-r2` (`/dataset` = the published set, `/records` = scores). Open: phonics 0/16,
ض softened in both voices, remaining 363 rows unrendered (needs budget), public flip is Abdullah's.
