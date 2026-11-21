---
license: other
license_name: mixed-see-card
language:
- ar
tags:
- text-to-speech
- arabic
- tts-corpus
- synthetic-speech
- distillation
pretty_name: tiny-voca-ar corpus v2 (round 2)
task_categories:
- text-to-speech
---

# tiny-voca-ar — corpus v2, round 2

The training corpus for the second tiny-voca-ar student: a 4.5M-parameter
two-voice Arabic TTS. **All audio is synthetic**, generated with the teacher
[openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) (Apache-2.0) from
fully diacritized Arabic text. Round 2 of a growing corpus (target ≈ 15 hours
of accepted audio). Only round-2 takes are published: round 1 (reference-only
cloning, and text faults later found by an audit) is withdrawn, not mixed in.
Accepted clips and hours: see "How many make it".

## Voices

Two narrators, both **synthetic voice designs** — no real person was cloned:

| voice_id | design seed | F0 median | note |
|---|---|---|---|
| `designed-narrator-7001` | 7001 | 118.6 Hz | the pilot narrator |
| `designed-narrator-7003` | 7003 | 106.9 Hz | the second narrator, kept by Abdullah |

Every sentence is read by **both** narrators. Each narrator is cloned with
**continuation cloning**: its designed sample clip plus that clip's exact
transcript is the prompt, so the take copies the narrator's own rhythm, not
only its timbre (`condition: continuation` on every row). The samples are the
unedited originals (pinned by SHA-256; no splicing or inserted silence).
7003 reads faster than 7001 (median ≈ 17 vs ≈ 12 phones/s) and pauses at fewer
commas; that is its voice, kept by the dataset author's ear. Design text, seeds and
settings: `voices/voices.json`; the samples: `voices/*.wav`.

## Blocks

| block | rows | origin | licence |
|---|---|---|---|
| `utility` | ~740 | v1 written sentences + seeded templates (phone, otp, iban, dates, clock, amounts — capped) + written news, children's stories, times, quantities, questions, exclamations, acronyms, names/places | Apache-2.0 / CC-BY-4.0 (ASC prose) |
| `classical` | 255 | [ClArTTS](https://huggingface.co/datasets/MBZUAI/ClArTTS) (MBZUAI, Kulkarni et al. 2023) transcripts, coverage-aware sample | CC-BY-4.0 |
| `course` | 240 | Iraqi Ministry-of-Higher-Education "نماذج استرشادية" exam papers (OCR) + سلسلة عالم المعرفة (NCCAL book series, OCR) | **licence unclear — disclosed, not asserted** |
| `poetry` | 95 | 95 public-domain classical verses (المتنبي، امرؤ القيس، الشابي، شوقي، حافظ، المعري، الخنساء…) — canonical vocalization used as-is; poet in `attribution`; verses by Darwish, Qabbani and Dunqul are held back (still in copyright) | public domain |

The course sources are Arabic books/PDFs owned by the dataset author. Iraqi
government exam papers and the NCCAL series carry no clear redistribution
licence; the text is used as course-narration material and this card discloses
the provenance. A per-row `origin` (`moe-exam`, `alam-almarifa`) and
`source_id` (file + page) let you filter or drop these rows.

## Text pipeline

- Sources are PDFs with broken font maps (lam-alef ligatures extract
  reversed), so pages are rendered and **force-OCR'd**
  ([indra](https://github.com/datalab-to/indra), CPU ONNX, dedicated RTL
  recognizer; tesseract `ara` fallback; math mode for formulas), then
  filtered: exam prompts, dialogue/quotes, table fragments, colloquial-dialect
  markers (MSA only), near-duplicates.
- Diacritization: three neural diacritizers vote — CATT EncoderDecoder,
  [Abdou/arabic-tashkeel-flan-t5-small](https://huggingface.co/Abdou/arabic-tashkeel-flan-t5-small),
  [TigreGotico/rawi-v3](https://huggingface.co/TigreGotico/rawi-v3)
  — on gemination-collapsed phones. A diacritizer may only add marks: the text
  keeps the source's own letters and punctuation. Automatic tashkeel is never the guarantee;
  it is screened, reported and spot-checked by ear (gates below).
- Numbers are spelled out by the project front end (`spoken_text`); the
  phoneme labels come from the same deterministic rules front end the student
  uses (espeak is a yardstick, never the label source).
- Written pools (news, children's stories, times, quantities, questions,
  exclamations, acronyms, names/places) are project-written sentences that
  pass the same gates; canonical poetry is used as-is, never re-diacritized.

## Audio

24 kHz mono FLAC (PCM_16), loudness-normalized to −23 LUFS, edges trimmed to
0.1 s with a 0.1 s lead-silence pad; nothing inside the speech is edited.
One seed per clip (20261121); a take outside 6–24 phones/s is re-sampled once;
`retry_badcase` handles pathological lengths. Every sentence is read by both
narrators. Acceptance checks per clip: see "How we selected the takes".

## How we selected the takes

Two filters stand between a book page and a kept clip: text gates before any
audio is made, then per-clip audio checks.

### Text gates (before any audio)

| check | rule |
|---|---|
| source | books only (exam papers + سلسلة عالم المعرفة), public-domain poetry, project-written sentences; no Wikipedia; MSA only — dialect markers (چ گ پ ڤ + a word list) drop the row |
| extraction | pages are force-OCR'd — the PDFs' own text layers are poisoned (broken font CMaps, reversed lam-alef) |
| shape | 40–160 chars for course narration; figure/table references, formulas and garbage fragments dropped; ؟ ! kept |
| tashkeel | three neural diacritizers vote (CATT EncoderDecoder + flan-t5 + rawi-v3) on gemination-collapsed phones: agreement ≥ 0.9 keeps the row, ≥ 0.5 flags it, lower drops it; canonical poetry is never re-diacritized |
| letters kept | a diacritizer may only add marks: the text is the source's own letters and punctuation with the vote's marks copied on; only a restored hamza seat may change a letter |
| text contract | no mark without its letter, no hamza-less function word, ؟ on questions and ! on exclamations, the kasra of إ written out (the label must carry every vowel a reader says) |
| pronunciation | espeak-ng's Arabic voice reads the same text (`-l ar`); word-level diffs against the rules front end flag rows above 20% mismatched words (espeak never ships — GPL) |
| Latin terms | ≤ 2 Latin tokens per sentence, each mapped to an Arabic alias for the student's labels |
| duplicates | 3-gram Jaccard ≥ 0.8 on tashkeel-stripped text; eval-set sentences dropped |

### Take checks (per clip)

Every judge's line is set on human recordings first (ClArTTS test speaker with his own text):
a check that rejects correct human speech often is noise, and is not used at that line.
Score sheet: `scripts/score_sheet_v3.json`.

| check | rule |
|---|---|
| complete | the teacher finishes the sentence; pace outside 6–24 phones/s is re-sampled once at generation; over 32 s is a hard fail |
| says its label | a phoneme recogniser scores the audio against the label phones: the label must fit about as well as the best free reading (gap ≤ the human 99th percentile) and no more than 3 words may be mostly missing |
| harakat | every written vowel must beat the other vowels in the recogniser (floor −1.0; −6.5 on course and digit rows) — checked by ear: clips a looser floor would keep are mostly bad |
| read-back | Whisper large-v3-turbo hears the sentence back: WER ≤ 0.15, with spelled digits and letter names read both ways; every digit right on digit rows. Whisper fails 26% of human classical clips at this line, so a fail is re-rendered, never waved through |
| edges | 0.1 s trim + 0.1 s lead pad; mid-sentence silence ≤ 0.8 s; no clipping; no flat/buzz frames |
| pace | per-block bands from the pre-bulk smoke (`score_sheet_v3.json`) |
| pitch | median F0 within ±20% of the narrator's band (7001 ≈ 118.6 Hz, 7003 ≈ 106.9 Hz) |
| voice match | speaker-embedding similarity against the narrator's designed reference |
| audio | 24 kHz FLAC PCM_16, −23 LUFS; both narrators read every sentence |
| report only | predicted MOS (UTMOS22), Latin-term hear-back (Whisper writes Latin as Arabic variants) |

### How many make it

Most candidates never reach audio: pools are sampled and gated before a
single GPU second is spent. The exact counts land here at publish — from
`build_stats.json` (text gates) and the score report (take checks):

| gate | kept |
|---|---|
| text gates (candidates → rows) | 1,268 renderable rows after the text contract; 905 rendered this round (stratified by category, every validation row included) |
| take checks (rows → clips) | **{{accepted}} of {{clips}} clips ({{accepted_pct}}), {{hours}} h** — 7001: {{accepted_7001}}/{{clips_7001}}, 7003: {{accepted_7003}}/{{clips_7003}}. One re-try (seed + 1) on 280 failed takes recovered 103; the best take per row and voice is kept. Score sheet v3.2. A later text-contract pass removed 109 clips whose text left a vowel unwritten mid-sentence (يُمْكِنُك, جِسْمِك) or kept exam numbering (س, ج). A second pass removed 32 clips (39 textbook rows) whose diacritizer had overwritten the source's own marks (the textbook's vocative قاهرَ read as قَاهِرُ); the builder now refuses such rows. |

Thin categories this round: phonics 0/16 (isolated-letter drills: neither the teacher nor the checks
handle them yet), acronym 19/34, date 47/78, iban 10/16.

Rejected rows are not in this dataset.

## Fields

```python
from datasets import load_dataset
ds = load_dataset("abdullah/tiny-voca-ar-v2")          # Parquet: train {{train}} / validation {{validation}}
clip = ds["train"][0]; clip["audio"]["array"], clip["text"], clip["voice_id"]
```

`audio, text, spoken_text, category, block, subject, grade, origin,
source_id, source_license, source_url, attribution, voice_id, teacher_model,
reference_audio, generation_seed, duration_seconds, normalized_wer,
normalized_cer, phones_per_second, pace_flag, f0_median_hz,
f0_spread_semitones, pred_mos, input_form, has_latin, latin_term_hits,
latin_term_total, digits_correct, digits_total, agreement, espeak_rate, split,
condition` (`condition` is always `continuation` in this release)

## Limitations

- Round 2 of N: {{hours}} of ~15 target hours; 905 of 1,268 renderable rows were rendered (budget).
- The teacher softens ض toward د in both voices (measured against a human reader); 7003 also
  reads ق toward ك more often and pauses at fewer commas. Flagged, not yet gated.
- The checks cannot judge emphasis on ص or shadda length (the phoneme recogniser is blind to
  both even on human speech); listening covers them.
- Single-speaking-style narration; no dialects (MSA only, by design).
- Predicted MOS is English-trained; it ranks clips, it does not certify Arabic
  naturalness.
- Speaker-similarity and F0-band checks run per clip; see the report for
  outliers.

## Provenance & consent

Teacher: VoxCPM2 (Apache-2.0) — distillation of its outputs is permitted.
Voice: synthetic designs (Apache-2.0), no real-person cloning, no Common Voice,
no unresolved ASC-consent material. Course text: licence-unclear sources,
disclosed above — use your own judgement before redistributing.
