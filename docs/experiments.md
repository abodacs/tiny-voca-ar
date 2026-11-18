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
| E16 | Corpus v2 at human pace: 3 to 5 short ASC references with exact transcripts, 50% conversational text | 12 h accepted, rate 11 to 15 phones/s | about 7.00 | planned, needs budget | 2.10 USD left of 25. Default: wait for Abdullah. |
| E17 | Fine-tune v1 on corpus v2 plus the real ASC recordings (the reference speaker), bf16, stop at the plateau | Gates pass, predicted MOS above v1, H4 | about 3.00 | planned, needs budget | Validation mel was flat from 40k to 80k on v1. |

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
