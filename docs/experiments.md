# Plan and experiment register

Last updated 2026-11-16. Every run that costs money or produces a number we rely on gets a row here before it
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

## Budget: 20 USD of Modal credit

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
| **Total** | | | **14.00** | **20.00** |

Rules that keep this from failing on the first try:

- **Nothing runs on Modal at scale before E0 passes.** E0 pushes 40 sentences through every stage (teacher, screening,
  features, alignment, 300 training steps, synthesis, ONNX export, browser). It costs under a dollar and finds the
  bugs that would otherwise burn the budget.
- Every Modal function has a hard `timeout` equal to its cap. `scripts/budget.py check` refuses to launch a step if
  spend so far plus the step's cap would pass 20 USD.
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
| E2 | Two reference voices, female and male | Abdullah approves both by ear | in E1 | planned | |
| E3 | Corpus | 12 hours accepted; under 10% of clips rejected; every clip passes screening and H2 | 5.00 | planned | |
| E4 | Alignment | Under 1% of clips rejected by the alignment checks | 0 | planned | |
| E5 | Training | Validation losses fall; listening test on 16 unseen sentences | 10.00 | planned | |
| E6 | Evaluation | H3 and H4 pass; word error rate of synthesized speech within 2 points of the teacher recordings | 0 | planned | |
| E7 | Release | Weights, ONNX, dataset and model card on Hugging Face; demo runs in a browser | 0 | planned | |

## Harakat gates

| Gate | What is checked | How | Threshold |
|---|---|---|---|
| H1 | Text to phonemes | `tests/test_frontend.py`; cross-check with the reference phonemes (F1) | all tests pass |
| H2 | The teacher says what the marks say (SILMA so far: 96.7%, fails) | For each clip, the phoneme recogniser scores the expected phonemes against the audio. Clips with weak phones are regenerated once, then dropped. Plus a set of minimal pairs that differ only in harakat (كَتَبَ, كُتِبَ, كُتُب): the audio must match its own spelling better than its twin's | 98% of pairs, per teacher |
| H3 | The model says what the marks say | The same minimal pairs and 200 unseen sentences, synthesized by the trained model | 98% of pairs; no systematic confusion |
| H4 | A native speaker hears no wrong haraka | Abdullah listens to 100 sentences across the domains in "Generality" | zero uncorrected errors; each one found becomes a test |
| H5 | Automatic tashkeel for raw text | Diacritic error rate of the chosen diacritizer on held-out diacritized text | reported, not gated: raw text is never the guarantee |

H2 and H3 use a recogniser that merges ظ with ذ and has no labels for doubled consonants, so shadda and that pair
are only covered by H4. That limit is real; do not read H2 or H3 as a proof for them.

## Generality

The corpus and the test set are built from fixed shares, so no domain is an accident: news and formal prose 30%,
conversation 25%, questions 15%, numbers, dates, money and times 10%, names of people and places 10%,
exclamations and short replies 5%, long sentences over 25 words 5%. Text sources must be CC0 or CC BY, or written
for the project.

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
