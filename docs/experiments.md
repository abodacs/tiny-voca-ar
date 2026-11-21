# Plan and experiment register

Last updated 2026-11-17. Every run that costs money or produces a number we rely on gets a row here before it
starts and a result after it ends. The spend ledger is `experiments/ledger.jsonl`, written by `scripts/budget.py`.

## What we are optimising, in order

1. **Correct harakat.** A wrong vowel, a missed shadda or a wrong ending is a defect, not a blemish. It is measured
   separately from everything else (section "Harakat gates").
2. **Quality** of the voice: clean, natural, no artefacts.
3. **Generality**: news, conversation, questions, numbers, dates, names, long and short sentences.
4. Size and speed (CPU and browser) come last. They are why this model exists, but they do not excuse 1 to 3.

## What a 4.5M-parameter model can and cannot promise

This has to be said before any money is spent.

- The model can only be as good as its teacher's recordings, minus what a small model loses. Upstream describes its
  own English voice as usable, with one voice that "sounds younger than intended" and names often read wrong.
  Expect the same class of result: clear and correct, not indistinguishable from a studio voice.
- **Harakat are the part this design can do well.** The front end is rules, not a model: given correct tashkeel it
  produces the same phonemes every time, and it is tested against 1,812 reference sentences. The risk is elsewhere:
  1. **Text without tashkeel.** Any automatic diacritizer makes mistakes (published error rates run from about
     1.5% to 7% of marks, worse on names and dialect). For a client-facing avatar, the text must arrive
     diacritized, or be diacritized and then reviewed, or go through a per-client lexicon of names and terms.
     Automatic mode is a convenience, never the guarantee.
  2. **A teacher that misreads the marks.** If the teacher says كَتَبَ where the text says كُتِبَ, the model learns
     a wrong sound for a right spelling. Every clip is therefore checked at phoneme level before training (H2).
- If the avatar must sound like a premium studio voice, the right production voice is the large teacher model
  itself on a GPU, and this model is the offline and in-browser fallback. That is Abdullah's call (decision D1).

## Budget: 25 USD of Modal credit

Rates used (Modal list prices, November 2026, billed per second): T4 0.59, L4 0.80, A10G 1.10, L40S 1.95 USD per
hour. CPU and memory add a few cents per hour. All durations below are **estimates** until E0 measures them.

| Step | Where | GPU | Estimate | Cap |
|---|---|---|---:|---:|
| E0 rehearsal on 40 sentences, whole pipeline | Modal + laptop | T4 | 0.50 | 1.00 |
| E1 teacher bake-off, E2 voices | Modal | L4 | 0.50 | 1.00 |
| E3 corpus, about 12 hours of audio, with screening | Modal | L4 | 4.00 | 5.00 |
| E4 features and alignment | laptop (RTX 3060) | none | 0 | 0 |
| E5 training | Modal, then laptop if needed | A10G | 9.00 | 10.00 |
| E6 evaluation, export, browser test | laptop | none | 0 | 0 |
| Reserve for one retry | | | | 3.00 |
| **Total** | | | **14.54** | **25.00** |

Rules that keep this from failing on the first try:

- **Nothing runs on Modal at scale before E0 passes.** E0 pushes 40 sentences through every stage (teacher, screening,
  features, alignment, 300 training steps, synthesis, ONNX export, browser). It costs under a dollar and finds the
  bugs that would otherwise burn the budget.
- Every Modal function has a hard `timeout` equal to its cap. `scripts/budget.py check` refuses to launch a step if
  spend so far plus the step's cap would pass 25 USD.
- Training saves every 1,000 steps to a Modal Volume and resumes. It also takes `--max-seconds`, so it stops at a
  step boundary before the cap. If the credit runs low, the same checkpoint continues on the laptop for free.
- E5 starts with a 5-minute speed test. Steps per second decide how many steps 10 USD buys. Upstream needed 104,000
  steps (7.7 hours on an RTX 4090); the A10G is roughly half as fast, so the plan is about 60,000 steps on Modal and
  the rest locally if listening tests say more is needed.
- Also set a spending limit in the Modal dashboard (Settings, Usage and billing) as a second guard.

## Register

Status: planned, running, passed, failed, dropped.

| ID | Question | Pass when | Cap | Status | Result |
|---|---|---|---:|---|---|
| F1 | Does the front end read tashkeel correctly? | Unit tests pass; disagreements with the Arabic Speech Corpus reference phonemes are conventions, not errors | 0 | passed | 19 front-end tests. 97.35% phone agreement on 1,812 sentences (121,536 phones). The rest: reference writes ـِيّ as long i plus y, we write i plus doubled y (983 cases); we shorten a long vowel before a silent hamzat al-wasl, the reference does not; the reference misses the long a in بهذه. Eight real bugs were found this way and fixed. |
| E0 | Does the whole pipeline run end to end? | 40 sentences produce a checkpoint, a WAV on CPU, an ONNX file and sound in the browser | 1.00 | passed | Ran on the laptop, 0 USD. Teacher (SILMA): 78 of 80 clips accepted, about 3.5 s per 5 s clip. Alignment: 77 of 77 accepted, boundaries within 0.1 frame on average. Training: 300 steps through both phases, losses fall, 1.55 steps per second at a third of upstream's batch; upstream's batch runs out of memory on 6 GB in the adversarial phase. CPU: ONNX equals PyTorch, 43 times real time on 4 threads, 21.4 MB. Browser: plays, 7.3 times real time, phonemes equal Python's. The voice is a 300-step toy; this run proves the pipe, not the sound. Bugs it found and fixed: torn journal line, number spellings in scoring, asset script paths, torchcodec dependency. |
| E1 | Which teacher reads tashkeel most faithfully? | Best candidate passes H2 at 98% or better and sounds natural to a native listener | 1.00 | running | SILMA TTS, rehearsal voice: 89 of 92 minimal pairs (96.7%), below the 98% bar. All three misses replace a rarer word by its common twin: شِعْر read as شَعْر, عِقْد as عَقْد, يُعْلَمُ as يَعْلَمُ. So the teacher mostly obeys the marks and sometimes falls back on what it expects. Not yet tested: Habibi-TTS MSA, Arabic-F5-TTS-v2, Chatterbox Multilingual; a second voice; a native listener. |
| E1b | Can a misread haraka be caught in any sentence, with no rival spelling known? | A per-vowel check flags the known misreads and few good clips | 0 | passed | `harakat.vowel_margins`, threshold -1: caught 3 of 3 misreads and named the exact vowel; flagged 3 of 89 good clips. Small sample (three misreads, one voice). It becomes the per-clip filter of E3: a flagged clip is generated again with another seed, then dropped. |
| E8 | Structured numbers: are phone numbers, dates and order ids read as an Arabic speaker reads them? | Every rule in `tests/test_numbers.py` passes, each one written to fail on the previous behaviour | 0 | passed | 36 tests, all failing on the old behaviour first. Phone: digit by digit in groups, never a quantity (0501234567 was "خَمْسُمِئَة وَوَاحِد مِلْيُون..."), grouping as written, 3-3-4 for a bare local number, country code first for the rest, `+` said بِلَس, a comma between groups is a pause. Dates: day as an ordinal (1 is الأول), genitive year words after عام/شهر (2026 = أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ), month names of the يناير family, impossible dates (31/02) read as plain numbers, ranges with dash and إلى. Order ids: digits one by one, Latin letters named as Arabic speakers name them (AB = أَيْ بِي), no character skipped, `#` and "No." said رَقْم. Front-end version bumped to 2 (the readings changed, not the symbol table). Two eval-set tests changed with it: the day of "14 مارس" is now read as an ordinal. |
| E1c | The full eval set read by the teacher, all ten kinds | `work/evals/silma`, run over every kind with the new phone/date/order-id cases | 0 | passed | 43 clips, SILMA, rehearsal voice, 0 USD (local GPU). Per kind: WER / doubtful vowels / digit accuracy — short 0.0, 1/25; medium 0.051, 0/89; long 0.025, 2/306; numbers 0.0, 1/132; phone 0.0, 5/169, digits 57/57; date 0.087, 3/275; order_id 0.074 after fixes, 4/133, digits 18/18; question 0.083, 0/65; arabic 0.048, 1/116; code_switch 0.042, 0/65 (Xiaomi unread by design). **Every digit of every phone number and order id was said correctly** (75/75; the first pass showed 0.8/0.5, which were two measurement bugs, fixed: the phone regex lost digits of an over-long written group, and the scorer ignored numerals that Whisper writes back). The harakat signal: 17 doubtful vowels of 1375 (1.2%), all in 13 clips. |
| E9 | Teacher licensing: whose outputs may we train on? | The licence of the weights AND of the outputs, read from the licence files, for every candidate | 0 | passed | **Fish Audio Drama 3**: forbidden. Fish Audio Community License v1.0, section IV(b), read from `fishaudio/drama-3` on HF: "You will not use the Fish Audio Materials or Derivative Works, or any output or results of the Fish Audio Materials or Derivative Works, to create, train, distill, or improve any foundational generative AI model or any speech, audio, or voice generation model." Arabic is also unconfirmed for it. **Arabic-F5-TTS-v2** (IbrahimSalah): forbidden, tagged `fair-noncommercial-research-license` and its card says "Commercial use is strictly prohibited." **Chatterbox Multilingual** (ResembleAI): MIT, so legal, but every output carries Resemble's PerTh neural watermark — training on it would carry someone else's provenance signal into our public corpus — rejected as not clean. **Habibi-TTS MSA** (SWivid): the card grants Apache-2.0 for the MSA checkpoint, but the paper says it is fine-tuned from SWivid/F5-TTS base weights, which are cc-by-nc-4.0 — an author cannot grant more than the base allows, so it is treated as not clean. **SILMA** (silma-ai): weights Apache-2.0, code MIT, no restriction on outputs — the only licence-clean teacher. Caveat recorded: its pretraining data is "public and proprietary" (lineage undisclosed); the grant covers the weights. |
| E10 | An independent second judge of the harakat | A recogniser of a different architecture, run on the same clips, and where it agrees with the first | 0 | passed | Judge 2: `NightPrince/stt-arabic-whisper-finetuned-diactires` (Whisper-small seq2seq, Apache-2.0, transcribes with full tashkeel; trained on Quranic recitation, so its letters can differ — words that do not align are reported, not hidden). On the 43 SILMA clips: 698 of 705 compared vowels agree with the text (99.0%). The 7 disagreements are all single-mark spelling style (unmarked hamzat-wasl kasra, case endings, hamza seat), none a confirmed wrong sound. Judge 1 (wav2vec2 CTC) flagged 13 clips; the two judges agree on exactly two: long-1 and long-2 — where judge 2's transcript shows real SILMA errors of the emphatic class (أُلَخِّصْ said أُلَخْسِس, الإصدار said الإسدار, وَسَطِ said وَصَطِ, الْعَامَّةِ said الْعَمَّةِ) — consonant confusions, which the vowel-margin check cannot name but co-locates with. The other 11 judge-1 flags are its known false-alarm class (function words, digit words); needs a listener (H4) to close. |
| E11 | The human ceiling: what a real speaker scores on the same checks | Arabic Speech Corpus (CC BY 4.0, diacritized transcripts, voice consented in writing) and Common Voice ar (CC0, no tashkeel so only WER) | 0 | passed | ASC, 51 real-sentence clips (the corpus' train split holds only 65 usable real sentences; the other ~1250 are computationally generated diphone nonsense, which the first two runs hit and which is reported here rather than hidden): **harakat 98.49%** (17 doubtful of 1129 vowels, same CTC judge, same -1 threshold), **Whisper WER 0.029**. The teacher's numbers on the same judges: 98.76% harakat, WER 0.058 — the rehearsal voice is within 0.3 points of this human on the vowel check and at twice his word error rate. On the nonsense sentences the same talent reads with 99.93% of vowels as written (1/1462), so the check's ceiling is high. Common Voice ar could not be read with this account (the repo returns no data files — the dataset terms must be accepted in the browser; left to Abdullah), and its transcripts carry no tashkeel so the harakat ceiling could never come from it. |
| E7-pilot | The corpus pilot on Modal: ~300 clips with SILMA | Cap 1 USD reserved in the ledger before launch; report dollars per accepted hour and rejection reasons | 1.00 | passed | Text: `data/text/pilot.tsv`, 135 sentences (65 real Arabic Speech Corpus + 70 rehearsal + 30 written for the project), 22% with phone numbers, dates and order ids, none from the eval set. **270 clips (both voices), 219 accepted, 51 rejected (18.9%), 0.298 accepted hours; cost 0.54 USD (booked; the dashboard has the exact cent), ~1.81 USD per accepted hour all-in including the failed smoke attempts, ~0.75 at steady state.** Rejection causes, examined clip by clip: 22 flagged by the vowel judge — of these, 12 were the judge firing on digit-word sequences at margins to -5.9 on audio whose digits were all correct (a case its calibration never covered; phone clips with WER 0.0 were rejected), now fixed with a digit-specific margin floor of -6.5 plus a hard digit-accuracy gate; 9 rejected on Whisper WER where 11 more were spelling artifacts (Whisper writes letter names as Latin "QR"/"S.A." and foreign names like يَانْغْتسِي its own way — the same sentence scores 0.33 against a human recording); 1 sentence (رَقْمُ الْحَجْزِ عِنْدَ الْفُنْدُقِ هُوَ 583041) had three words between رقم and the digits, past the rule's two-word window, so SILMA read the number as a quantity — the sentence is rewritten and the convention recorded. Real teacher failures that stay rejected: about 25 clips (garbles like الدِّقَّةِ → "الدبكبكتي", foreign proper nouns, one wrong digit in 12). With the fixed gates the same run would have accepted roughly 35 of the 51. Sizing: at the measured steady rate the 20 hours wanted cost ~15 USD of generation alone, and E5 training is planned at 10 — at the old 20 USD budget the two did not fit. With the budget raised to 25 USD (2026-11-18) they now fit exactly (15 + 10 = 25) but with **no reserve for a retry**; a 15-hour corpus (~11 USD) plus training leaves ~4 USD of slack. Abdullah still sets the spending limit in the Modal dashboard to match. |
| E2 | Two reference voices, female and male | Abdullah approves both by ear | in E1 | planned | |
| E12 | Front-end gaps named by the unified curation plan, in priority order | Each rule with tests that fail today, then corpus sentences that use it | 0 | passed | (a) **Counted-noun gender**: a 34-entry feminine lexicon (scored with the same translate as the lookup, which is what catches دقائق → دقايق); 3..10 take the masculine numeral forms with a feminine noun (سَبْع دَقَائِقَ), 11..99 flip the unit (وَاحِدَة وَعِشْرِينَ), 1 follows its noun (رِسَالَةً وَاحِدَة), 2 is left to the dual, and unknown or masculine nouns keep the old reading. (b) **Hijri months**: a 12-month table behind the existing date patterns (day-month-year, month-year, day ranges all take it); the هـ marker adds هِجْرِيًّا after the year; ذو accepts the genitive ذي; a Hijri month caps at day 30, so an impossible day is read as plain digits (طُبِعَ وَاحِد وَثَلَاثُون رَمَضَانَ). (c) **IBANs**: 2 letters + 2 check digits + 15..32 more characters, letters named, digits read in their written groups of four with commas; the rule runs *before* the phone rule, whose space-separated digit groups were swallowing the IBAN. Fail-first recorded: 12 tests failed before the rules existed. 12 new tests, suite green (commit `a0de8e8`). |
| E13 | Smoke test of the release voice on Modal: 40 sentences of corpus v1, ASC studio voice, SILMA at 48 steps | Clips come back; measure the rate and the rejections before any money goes to the corpus | 0.60 | passed | 29/40 accepted (72.5%). The rate was 4.45 s of T4 per attempt, and accepted clips average 7.2 s. The first try failed because SILMA cuts references longer than 8.05 s and re-transcribes them with its own ASR, which needs ffmpeg (now in the image). The 14 s ASC reference goes through that path, on the laptop too, so the corpus matches what Abdullah heard. Rejects are a mix of Whisper artifacts (ذ/د spelling, Latin letter names) and real teacher slips (ونفاس, تنزلني, سترة). The gates stay strict. Cost 0.08 USD. |
| E3 | Corpus v1 (`data/text/corpus_v1.jsonl`, 7,729 sentences: 6,149 ClArTTS, 1,327 templates, the rest written and pilot) | 12 hours accepted; under 10% of clips rejected; every clip passes screening | 11.00 | passed with a note | **6,179 clips accepted, 12.12 h**, mean WER 0.027. 1,550 rejected (**20.1%**, over the 10% target): Whisper 1,015, vowel judge 467, digits 67, duration 1. The rejection rate is over target because Whisper misreads Classical vocabulary, and the strict WER gate was kept on purpose: quality comes first. Accepted share by kind: order ids 66%, IBANs 50%, the rest 75–90%. Accepted clips are 80% Classical and 17% structured. 8 T4 shards, one preempted and restarted from its journal. About 45,500 T4-seconds, 8.2 USD. |
| E4 | Features and alignment, on Modal (features on 8 CPU containers, CTC alignment on one T4) | Under 1% of clips rejected by the alignment checks | 1.50 | passed with a note | Features: all 6,179 clips admitted, 0.38 USD. Alignment: 5,968 train + 122 validation accepted (11.67 h); **89 rejected (1.4%)**: 84 had an overlong phone, 2 weak alignment, 3 low confidence. Timing probe: vowel-to-voiceless boundaries 72% within 2 frames, fricative-to-vowel 96%. The first run ended `complete: false` because annotate required a test split this corpus does not have. The rule is now "every requested split, no --limit"; a resume rewrote the metadata without realigning. 1.03 USD. |
| E5 | Training v1 from scratch on Modal A10G (`scripts/modal_train.py --name v1 --steps 100000`, batch-frames 9000, 5,968 train clips) | Validation losses fall; listening test on 16 unseen sentences | 12.50 + 5.60 (E5b) | passed, listening test open | 79,955 steps in two legs. E5: 05:49-10:37, 6.86 USD, stopped at step 49,110 when the laptop lost DNS and the non-detached client stopped the app (`last.pt` at 49,000 was safe). E5b: resumed detached 10:50-14:35, 5.36 USD, one preemption at 76,060 restarted from 76,000. Mid-run check at 30k already passed every release gate (WER 0.0645, H3 92/92). The 16-sentence listening test is Abdullah's (H4). |
| E6 | Evaluation of v1 at step 79,955 (`scripts/eval_student.sh`; `work/evals/student-v1`, `work/h3-v1`) | H3 and H4 pass; word error rate of synthesized speech within 2 points of the teacher recordings | 0 | passed (H4 open) | Student vs teacher (SILMA, same ASC voice, 48 steps): WER 0.0532 vs 0.070; judge 1 99.13% vs 98.98%; judge 2 98.87% vs 98.39%; digits 67/67 vs 65/67; H3 91/92 = 98.9% (fails عِقْدٌ, which the teacher also fails) vs H2 90/92. ONNX export matches PyTorch (identical durations, max error 1.6% of peak). H4, the native listening test, has not run. |
| E7 | Release v0.1.0, private | Weights, ONNX, dataset and model card on Hugging Face; demo runs in a browser | 0.30 | passed (private), browser demo open | Model `abdullah/tiny-voca-ar` (private, commit bcf6cf1, tag v0.1.0): checkpoint, ONNX, wheel, samples, card, NOTICE, evaluation.json. Dataset `abdullah/tiny-voca-ar` (private, commit cc02aba, tag v0.1.0): 6,056 train + 123 validation FLAC, 1.09 GB, 0.03 USD. `scripts/verify_release.sh` from a clean venv: wheel imports from site-packages, 3 smoke sentences at 24 kHz, WER 0 on all three, phone digits 10/10. Going public waits on Abdullah: ASC voice-cloning consent and H4. |
| E14 | Teacher pace. SILMA sets length from character counts, and tashkeel inflates them 1.68 times, so the corpus teacher reads at 9.3 phones/s against 13.5 for the human ClArTTS narrator (`scripts/teacher_pace_test.py`) | 11 to 14 phones/s, WER no worse than now, no swallowed first words; chosen by ear on 20 sentences | 0 | first pass done | 6 sentences, 48 steps: A (corpus) 9.35 phones/s, WER 0.079. B (speed 1.5) 14.25, 0.248, eats first words. C (short exact-transcript reference) 14.8, 0.210. D (speed 1.25) 11.7, 0.095. E (`fix_duration` from phonemes) 13.45, 0.144, but the long sentence broke: SILMA gives every chunk the whole length. Next: 20 sentences, D and 1.15, and E per chunk. Student v0.1.0 at `--speed 1.3`: 13.6 phones/s, WER 0 on 6 sentences. Details: `docs/retro-2026-11-18-release-v0.1.0.md`. |
| E15 | Sound gates: speaking rate, F0 spread, predicted MOS, speaker similarity, loudness, in `run_evals.py` and `release.py` | Numbers for v1, the teacher and human ASC; a rate gate of 11 to 15 phones/s | 0 | planned | Check the MOS model's licence first. |
| E16 | Corpus v2 round 1 (`docs/plan-corpus-v2.md`): VoxCPM2-only dataset `abdullah/tiny-voca-ar-v2` (private first), narrators 7001 + 7003 on every sentence, 700 utility + 400 classical + 200 course rows (Iraqi MoE exam PDFs 100 + عالم المعرفة native band 100, OCR-extracted) ≈ 1,300 sentences × 2 voices ≈ 2,600 clips ≈ 5 h accepted; quality controls: diacritizer consensus (2 tools + espeak-ng yardstick), dialect filter, speaker-similarity + F0 band, triphone-coverage-aware sampling | Accepted clips: WER ≤ 0.15, digits 100%, mid-silence/clipping clean; median pace 11 to 15 phones/s; ledger ≤ 8 USD (hard stop) | 8.00 | in progress (P0 done) | Budget raised 25 → 35 (`scripts/budget.py:19`; no stale reserve was open). **P0 findings:** both book sources carry a font CMap bug — lam-alef ligatures extract reversed (اإلعالمية for الإعلامية) and the corruption is self-consistent (the teacher would read the broken text, so WER cannot see it) → **OCR is the extraction route** (pdftoppm 200 dpi + tesseract ara, tessdata_best): clean logical order, sparse char errors (نجاعتها), both sources verified. poppler scan/quality classifier: MoE 149 clean + 15 presentation + 1 broken + 70 no-Arabic; عالم المعرفة 27 clean + 236 presentation + 9 broken + 141 scan (2,685 pages total; scan band ≈ 2006–2015 = round-2 OCR option). espeak-ng runs via `espeakng-loader` + `phonemizer` (no root install available; conda/apt paths failed). Diacritizer pair: CATT (+ CATT-ONNX `pytashkeel` fallback) + a second HF tashkeel model; second-tool licence recorded at pick. espeak reference file for `compare_espeak.py` regenerates in P1 once rows exist. **P1 findings (4th build, final):** `data/text/corpus_v2.jsonl` = **1,271 rows** (classical 255 · course 231 · utility 516 · prose 175 · poetry 96; 25 validation; deviations 1–5 in `docs/plan-corpus-v2.md`), espeak-`ar` rate mean 0.055 / flagged 3.9% (< 15% rule), consensus pass 71% (≥ 50% floor), `work/corpus-v2/espeak_reference.jsonl` 1,271; build committed (07ab604). **P2 pre-flight + smoke findings:** pre-flight asserts now code (`scripts/preflight_corpus_v2.py`, 11 asserts green before bulk); stage fixes: calibrate wrote `audio/` it never made → `calibration/audio/`, smoke CLI passed `limit=0`, `has_digits` is False on every kept row (digit contract spells numbers out) → smoke digits pool now `DIGIT_KINDS` categories, smoke manifest final write was missing. 7003 calibration **pace median 16.05 ph/s** (5/10 fast) — over the 16 line, pre-registered proceed+flag default applied. **RTF probe: A10G 0.732–0.744 vs L4 0.958 → rule "switch if L4 ≤ 0.85" says STAY on A10G** (cost/clip 0.00267 vs 0.00272 — A10G also cheaper). **Score sheet frozen pre-bulk** (`scripts/score_sheet_v2.json`): pace bands per block course [10.1, 16.5] / prose [11.5, 16.4] / utility [9.2, 16.9], classical + poetry keep the 10–16 defaults (smoke covers latin/digit/course rows only — **deviation 6**: bands per block, not per category: 40-row smoke is too thin for 26 categories); F0 refs 7001 119.3 Hz / 7003 103.6 Hz ± 20%; canary 1-in-50 on the frozen sheet, pause if review share > 0.3 or ≥ 3 hard-artifact clips. **Seed-rerun proof FAILS as stated (deviation 7): VoxCPM sampling is not run-deterministic on A10G** — same seed, structure identical (80/80 ids, order, voices), audio drifts (duration rel-drift median 3.6% / max 32.7%; pace drift median 0.45 ph/s). Bulk unaffected (journal resume is key-based). Round-2 option: torch deterministic mode + `CUBLAS_WORKSPACE_CONFIG`. **P3 findings (full score):** 2,542/2,542 clips scored on the frozen sheet; **accepted 1,251 (49.2%)** — inside the kale-deck keep band (~41%), not the >90% investigate zone. **WER median 0.0455** (pilot mean 0.053), pace median 13.72 phones/s (ClArTTS human 13.5 — on target), MOS median 2.542 (pilot 2.61). **Artifacts ~zero: clipping 0, buzz 0, mid-silence 3 of 2,542** — the `_finish` loudness/trim/pad pipeline held. Failure decomposition (pre-registered top bucket drives round 2): `asr_mismatch` 741 = 174 digit-kind rows (structural: Whisper writes numerals against the spelled digit contract — gate redesign item, not audio failures) + 107 real bad takes (non-digit WER > 0.4, 4.2% of corpus, worst: an acronym take WER 7.4) + the long tail; **`pace_fast` 471 = 100% voice 7003** — the calibration flag predicted exactly this: 7003 median 16.01 ph/s, accepts 442/1,271 (35%) vs 7001 809/1,271 (64%); `haraka_mismatch` 436 = floor design (course floor −6.5 → 1 flag; −1.0 floor elsewhere → 435); `cer_flag` 88 course; `latin_term_missed` 32; `f0_off` 18; `pace_slow` 137 (classical/poetry tail). Score-stage bug found + fixed: `manifests` parameter was shadowed to `[]` before the "shards" branch (pre-existing, score had never run) — it silently scored 0 records and wrote an empty manifest; `memory=8192` added to score/canary. **E16 spend ≈ $6.19 of the $8 line** (cal 0.109 + smokes 0.47 + gen 4.68 est + score 0.72); P4 publish ≈ $0.2 left. **Round-2 candidates:** 7003 pace (drop, keep-7001-only, or accept its band by intent), digit-row gate (numeral→word normalization before WER), haraka floor calibration, deterministic mode for provenance. |
| E17 | Fine-tune v1 on corpus v2 plus the real ASC recordings (the reference speaker), bf16, stop at the plateau | Gates pass, predicted MOS above v1, H4 | about 3.00 | planned, needs budget | Validation mel was flat from 40k to 80k on v1. |
| E18 | Teacher pilot (`docs/plan-teacher-pilot.md`): VoxCPM2 vs Supertonic 3 on the same 66 rows (31 draft course sentences, grades 1 to 12, 15 with Latin terms; the v1 utility and speech categories; 7 rows also read without tashkeel), 2 seeds each (`scripts/build_teacher_pilot.py`, `scripts/modal_teacher_pilot.py`) | Both batches scored (WER, digits, Latin terms, vowel judge, pace, F0 spread, LUFS, edge silence, predicted MOS) in `work/teacher-pilot/report.md`; Abdullah picks by ear | 1.50 | passed; Abdullah picked VoxCPM2 | 264 clips, 0.67 USD. Best of 2, rows read with tashkeel. **VoxCPM2:**<br>- WER 0.053 mean (median 0);<br>- 3 of 1,616 vowels doubtful;<br>- digits 113/114;<br>- pace median 12.0 phones/s, 29 of 40 rows within 11 to 15, with number-heavy rows slow (8.6 to 9.7);<br>- F0 spread 1.60 st;<br>- predicted MOS 2.61;<br>- no edge silence;<br>- real-time factor 0.72 on an A10G.<br>**Supertonic 3:**<br>- WER 0.097 (median 0.069);<br>- 26 of 1,616 vowels doubtful;<br>- digits 114/114;<br>- pace 12.3 phones/s, 32 of 40 within range;<br>- F0 spread 2.43 st;<br>- predicted MOS 3.57;<br>- 0.43 s of lead silence and 0.54 s of trail silence on every clip, so trimming is needed;<br>- about 3 s per clip on 4 CPU cores.<br>Latin terms are 13/18 for both. Most misses are Whisper spellings (حيدروجين, إيزاك نيوتن), so this number is a floor. Supertonic misread CO2 as CO3. Without tashkeel, VoxCPM2 kept WER and got up to 4 doubtful vowels per sentence. In short, VoxCPM2 reads more accurately and Supertonic sounds livelier, and Supertonic carries the OpenRAIL-M derivative condition. Report: `work/teacher-pilot/report.md`. Pack: `work/listen-teacher-pilot/`. Public: `abdullah/ar-teacher-pilot` (draft course rows held back).<br>**Pick (Abdullah, by ear):** VoxCPM2, read with tashkeel. Narrators kept: design seeds 7001 (pilot narrator) and 7003, in `data/voices/voxcpm2/` (committed) and on the Hub under `voices/voxcpm2-design/` (`narrator.wav`, `candidate-3.wav`). |
| E19 | Weight-space programming round 1 on the released student (`docs/wsp-round1.md`): transition-preserving SVD (Σ_joint = Cov(Z_t) + 2·Cov(Z_t − Z_{t−1}) per singular direction) vs plain SVD on the 44 linear weights of the 11 transformer stacks, τ sweep {0.8, 0.6, 0.45, 0.35}, calibration on 48 corpus-v1 train sentences, scoring on the fixed 43-case eval set; A10G forward passes only | Red lines R0–R8 of the pre-registration: WER +0.02 max, kinds +0.05 max, digits 100%, vowel judge, speaker cosine vs seed floor and vs narrator, transition-flux r, ONNX ≤ 0.7× bytes, RTF ≤ 1.1×; chosen variant re-scored at seed 12 | 2.00 | passed (negative result) | Pre-registration frozen and committed before any edit (718097b); budget 35 → 37, 2.00 reserved then closed at **1.14 USD** (prepare 780 s + score 2,400 s A10G over three journal-resumed attempts + finalize on CPU). **No variant passed R1 — results-only publish** per the frozen rule to `abdullah/tiny-voca-ar-wsp-r1` (private, commit 736c239, tag wsp-r1; card with full tables, base-vs-failing audio pairs, learnings; no weights shipped). **Base:** WER 0.0687, digits 67/67, doubtful 1.02%, narrator cosine 0.9017, RTF 200×, seed floor 0.9991. **τ = 0.8 (2.82×, mean kept rank 23%, rank-matched control):** TPSVD WER 0.1918, plain 0.1864 — R1 (WER +0.02) fails by 6×; narrator cosine 0.861/0.857 vs floor rule; transitions flux r 0.127 (TPSVD) vs 0.242 (plain) — the article's claim inverts here; RTF 414×/462× (the one claim that held), ONNX 21.4 → 9.7 MB in the CPU smoke. **τ ≤ 0.6 (≥ 5×): collapse** — WER ≈ 0.98, digits 0/67. **Learnings:** (1) no SVD headroom at 4.5M parameters / 11.7 h — every singular direction of the stacks carries intelligibility, unlike the article's 318M/32B models; (2) Σ_joint did not beat magnitude at matched ranks, and was worse on its own transition metric — the covariance criterion rewards steady-state variance, not burst timing; (3) doubtful vowels *improved* while WER tripled (0.15% vs 1.02%) — the single-metric inversion; (4) matched-rank controls + seed floor + frozen stop rule caught all of it without a gray-zone publish. Round 2, if wanted: a pre-registered τ = 0.95 probe (≈ 1.4×) and a per-block sensitivity map; GEVD and 90°-surgery blocks untested and now less promising. |

## Harakat gates

| Gate | What is checked | How | Threshold |
|---|---|---|---|
| H1 | Text to phonemes | `tests/test_frontend.py`; cross-check with the reference phonemes (F1) | all tests pass |
| H2 | The teacher says what the marks say (SILMA so far: 96.7%) | For each clip, the phoneme recogniser scores the expected phonemes against the audio. Clips with weak phones are regenerated once, then dropped. Plus a set of minimal pairs that differ only in harakat (كَتَبَ, كُتِبَ, كُتُب): the audio must match its own spelling better than its twin's. Since 2026-11-17 also: on phone-number and order-id clips, the digits Whisper hears back are compared with the digits written — a wrong digit is worse than a wrong word | 98% of pairs, per teacher; 100% digits |
| H3 | The model says what the marks say | The same minimal pairs and 200 unseen sentences, synthesized by the trained model | 98% of pairs; no systematic confusion |
| H4 | A native speaker hears no wrong haraka | Abdullah listens to 100 sentences across the domains in "Generality" | zero uncorrected errors; each one found becomes a test |
| H5 | Automatic tashkeel for raw text | Diacritic error rate of the chosen diacritizer on held-out diacritized text | reported, not gated: raw text is never the guarantee |

H2 and H3 use a recogniser that merges ظ with ذ and has no labels for doubled consonants, so shadda and that pair
are only covered by H4. That limit is real; do not read H2 or H3 as a proof for them.

## Generality

The corpus and the test set are built from fixed shares, so no domain is an accident: news and formal prose 25%,
conversation (assistant replies, backchannels, clause continuation) 20%, numbers and their structured kinds (dates,
clock times, money, phone numbers, order ids, OTPs, reference numbers) 15%, education (letter drills with their
vowels, grammar drills, classical verse — public-domain authors only) 10%, names of people and places 10%,
questions 10%, short replies 5%, long sentences over 25 words 5%. Text sources must be CC0 or CC BY, or written
for the project.

Adopted from the unified curation plan of 2026-11-18, at this project's scale and with correct harakat still the
first rule: backchannels, OTP and reference-number sentences, apology and support scripts, phonics drills,
classical verse and grammar drills, acronyms from the lexicon, and clause continuation. The first batch is in
`data/text/adopted_cases.tsv` (22 sentences, all passing the loader's checks). Rejected as out of scope for a
4.5M MSA avatar with a harakat guarantee: 70% regional dialects (no tashkeel ground truth to check against —
a different product), the 10-emotion matrix (the architecture has no emotion conditioning, and SILMA cannot
label or generate it), the 8 kHz telephony track, and "dirty input" audio (raw text stays behind the D3 rule:
diacritized and reviewed, or it never reaches the voice). The plan's claims of a 12-week, 80–150-hour golden-seed
pipeline are a different project than this one.

## Teacher pilot findings (E18, P0, 2026-11-19)

What each teacher's inference code does, read before any clip was made (retro section 4.7: the v1 pace bug lived in
the teacher's code).

**VoxCPM2** (`OpenBMB/VoxCPM` at commit 300e426, `src/voxcpm/core.py` and `src/voxcpm/model/voxcpm2.py`; weights
`openbmb/VoxCPM2`, Apache-2.0):

- **Length.** Nothing in the code sets the length from the text. The model generates audio patches until it predicts
  a stop. The cap is `text tokens x 6 + 10` patches. With `retry_badcase`, a clip that reaches the cap is made again
  with seed + 1, up to 3 times. The SILMA character-count bug cannot happen here. Tashkeel adds text tokens, which
  only raises the cap.
- **Voice design.** A description in parentheses at the start of the text designs a voice. It designs a **new**
  voice on every call, so one description gives a different narrator per sentence. For the pilot, the narrator is
  designed once:
  - four candidates of one calibration sentence;
  - the one nearest 120 Hz and 13 phones/s is kept (seed 7001: 116.6 Hz, 12.1 phones/s);
  - that synthetic clip is the cloning reference (`reference_wav_path`) for every sentence.

  No real person's voice is involved.
- **Other settings.**
  - It has no speed setting. `normalize=False` is set, so its own text normalizer stays off and our front end
    spells the numbers.
  - Output is 48 kHz and bf16 on an A10G.
  - The real-time factor on an A10G is about 0.8, about 5 s per clip.
- **Package.** PyPI `voxcpm==2.0.3` is older than GitHub and has no `seed` argument. The run installs from the
  commit above.

**Supertonic 3** (`supertone-inc/supertonic` at commit 1e9799e, `py/helper.py`; weights
`supertone-oss-archive/supertonic-3` at revision aafc6e3, since `Supertone/supertonic-3` moved there):

- **Text front end.** NFKD, a few symbol rewrites, a full stop added at the end, `<ar>...</ar>` tags, then one id
  per Unicode code point. `unicode_indexer.json` has its own id for every tashkeel mark (U+064B to U+0652 and
  U+0670), so diacritized input reaches the model.
- **Length.** A duration predictor sets one length per sentence from the text and the style. `speed` divides it.
  Text over 300 characters is cut at sentence ends.
- **Seed and voice.** The noise comes from `np.random`, so a seed is `np.random.seed`. There are 10 fixed styles.
  - M4 was taken as the male style nearest the narrator's pitch (117.9 Hz).
  - At its default speed of 1.05, the eight-row probe ran at 13 to 15 phones/s. A global speed of 0.96 puts the
    median on 13.
- **Steps and speed.** 16 denoising steps (the example's default is 8). CPU only, about 3 s per clip on 4 cores.
- **Licence (read in full, OpenRAIL-M).** Section 6: "Licensor claims no rights in the Output You generate". Our
  reading of that:
  - Publishing the clips is allowed if they are labelled machine-generated (Attachment A (e)).
  - **But** the definition of "Derivatives of the Model" explicitly includes "distillation methods ... based on the
    generation of synthetic data by the Model for training the other model".
  - A student trained on Supertonic audio would therefore be a Derivative. Its licence would have to carry the
    Attachment A use restrictions and ship the OpenRAIL-M text (section 4 a and b). It could not be plain
    Apache-2.0.

  VoxCPM2 (Apache-2.0) has no such condition. **This weighs on the pick.**

**Our front end.** `phonemize` drops Latin words without an error: "CPU" and "Hydrogen" are listed in
`Phonemized.unknown`. `normalize_text` also spells the 2 of "CO2" and "H2O" as a number. The pilot keeps Latin terms
as written in the teacher's input and records them in `phonemes_unknown`. Before corpus v2, the student needs an
Arabic-spelled lexicon for course terms.

**MOS model.** UTMOS22 strong (`tarepan/SpeechMOS` v1.0.0, MIT; UTMOS22 by sarulab, MIT). It was trained on English
listening tests, so on Arabic it ranks clips and does not give a calibrated score (H4).

## Publishing to Hugging Face

- Two repositories: a model repository (PyTorch checkpoint, `onnx/model.onnx`, `config.json`, model card) and a
  dataset repository (audio, text, annotations, generation settings, dataset card).
- Both start **private**. They become public only when H3 and H4 have passed and Abdullah says so.
- Needs once: `hf auth login` with a write token, and the account or organisation name to publish under.

## Decisions waiting on Abdullah

| ID | Decision | Default until answered |
|---|---|---|
| D1 | Is this small model the production avatar voice, or the offline fallback behind a large model? | Build it as the best small model possible; do not promise studio quality to clients on its behalf |
| D2 | Hugging Face account or organisation, and repository names | `<account>/tiny-voca-ar` for both, private |
| D3 | May raw text without tashkeel reach clients unreviewed? | No |
| D4 | Voices: synthetic only, or a recorded real speaker with a signed consent? | Synthetic only |
