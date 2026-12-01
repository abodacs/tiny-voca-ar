# Corpus audio quality: design from first principles (2026-11-21)

Status: adopted for corpus v2 round 2 and later. Supersedes the "score once, gate on a
frozen sheet" shape of round 1 (docs/archive/plan-corpus-v2.md). Evidence: the round-1 audit
(`scripts/audit_corpus_v2.py`, `work/corpus-v2/audit/`, project memory 2026-11-21).

## 1. What a corpus clip is for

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

## 2. The pipeline, redesigned

```
text ─▶ [A text contract] ─▶ label + teacher input ─▶ [B voice contract] ─▶ [C render + select]
     ─▶ [D calibrated judges] ─▶ [E coverage check] ─▶ [F targeted ears] ─▶ publish
```

### A. Text contract: hard gate before any GPU second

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

### B. Voice contract: a narrator earns bulk spend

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

### C. Render + select: sampling is part of the design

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

### D. Judges: independent, calibrated on human speech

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

### E. Coverage check: a gate that empties a category is a finding

The report shows yield per category and voice. When a category's yield is under half of the
corpus median, the cause goes to A (text) or B (voice). It is fixed there, and the gate is
not loosened. Examples: phonics drills are unmeasurable by ASR and need label fit alone;
acronym rows need letter-name aliases the teacher can read.

### F. Ears go where machines disagree

The listening pack is drawn from judge disagreements (label fit passes but Whisper fails,
or the reverse) and from each category's worst accepted clips. Random highlights miss
these. Abdullah's verdicts become calibration data for the next sheet.

## 3. Delivery (incremental)

| Step | What | Cost | State |
|---|---|---|---|
| 1 | Root-cause fixes: text contract 1, 2, 4; shared scorers; label fit; fail-loud stages; generation sanity | free | done (tests/test_corpus_v2_text.py) |
| 2 | Human calibration + score sheet v3.1; re-gate round 1 from stored audio (1,251 → 1,234 accepted: 75 bad accepts out, 58 recovered; 82 accepted clips carry a verified relabel) | 0.29 USD | done |
| 3 | Lint as a hard gate inside `build_corpus_v2.py`; rebuild text (`corpus_v2_r2.jsonl`, 1,268 rows) | free | done |
| 4 | Smoke: 7001 vs 7003 × reference-only vs continuation, scored by D | ~0.5 USD | proposed, needs OK |
| 5 | Adaptive best-of-N `regenerate` stage for failed clips + fixed-text rows | ~1–2 USD | proposed, needs OK |
| 6 | DNSMOS + WavLM-ECAPA similarity in the scorer | ~0.1 USD | proposed |
| 7 | Front end v3 (sun/moon by letter class) with E17 | free, retrain | E17 prep |
