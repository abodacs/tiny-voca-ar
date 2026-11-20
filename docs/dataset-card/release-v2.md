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
pretty_name: tiny-voca-ar corpus v2 (round 1)
task_categories:
- text-to-speech
---

# tiny-voca-ar — corpus v2, round 1

The training corpus for the second tiny-voca-ar student: a 4.5M-parameter
two-voice Arabic TTS. **All audio is synthetic**, generated with the teacher
[openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) (Apache-2.0) from
fully diacritized Arabic text. Round 1 of a growing corpus (target ≈ 15 hours
of accepted audio; this round ≈ 5 hours, ~2,650 clips).

## Voices

Two narrators, both **synthetic voice designs** — no real person was cloned:

| voice_id | design seed | F0 median | note |
|---|---|---|---|
| `designed-narrator-7001` | 7001 | 118.6 Hz | the pilot narrator |
| `designed-narrator-7003` | 7003 | 106.9 Hz | the second narrator, kept by Abdullah |

Every sentence is read by **both** narrators (~50/50). Design text, seeds and
generation settings: `voices/voices.json`; the reference clips:
`voices/*.wav`.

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
  [glonor/byt5-arabic-diacritization](https://huggingface.co/gloronor/byt5-arabic-diacritization)
  — on gemination-collapsed phones. Automatic tashkeel is never the guarantee;
  it is screened, reported and spot-checked by ear (gates below).
- Numbers are spelled out by the project front end (`spoken_text`); the
  phoneme labels come from the same deterministic rules front end the student
  uses (espeak is a yardstick, never the label source).
- Written pools (news, children's stories, times, quantities, questions,
  exclamations, acronyms, names/places) are project-written sentences that
  pass the same gates; canonical poetry is used as-is, never re-diacritized.

## Audio

24 kHz mono FLAC (PCM_16), loudness-normalized to −23 LUFS, edges trimmed to
0.1 s with a 0.1 s lead-silence pad. One seed per clip (20261121);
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
| tashkeel | three neural diacritizers vote (CATT EncoderDecoder + flan-t5 + byt5) on gemination-collapsed phones: agreement ≥ 0.9 keeps the row, ≥ 0.5 flags it, lower drops it; canonical poetry is never re-diacritized |
| pronunciation | espeak-ng's Arabic voice reads the same text (`-l ar`); word-level diffs against the rules front end flag rows above 20% mismatched words (espeak never ships — GPL) |
| Latin terms | ≤ 2 Latin tokens per sentence, each mapped to an Arabic alias for the student's labels |
| duplicates | 3-gram Jaccard ≥ 0.8 on tashkeel-stripped text; eval-set sentences dropped |

### Take checks (per clip)

| check | rule |
|---|---|
| complete | the teacher finishes the sentence; one retry for pathological cases, reject after two; over 32 s is a hard fail |
| read-back | Whisper large-v3-turbo hears the sentence back: WER ≤ 0.15 (hard) and CER reported; 100% digit hear-back on digit rows (separators normalised) |
| edges | 0.1 s trim + 0.1 s lead pad; mid-sentence silence ≤ 0.8 s; no clipping; no flat/buzz frames |
| pace | median 11–15 phones/s band; per-category characters/s outliers dropped (number rows pace-gated separately) |
| pitch | median F0 within ±20% of the narrator's band (7001 ≈ 118.6 Hz, 7003 ≈ 106.9 Hz) |
| voice match | speaker-embedding similarity against the narrator's designed reference |
| audio | 24 kHz FLAC PCM_16, −23 LUFS; both narrators read every sentence |
| report only | predicted MOS (UTMOS22) ranks clips; it does not certify Arabic naturalness |

### How many make it

Most candidates never reach audio: pools are sampled and gated before a
single GPU second is spent. The exact counts land here at publish — from
`build_stats.json` (text gates) and the score report (take checks):

| gate | kept |
|---|---|
| text gates (candidates → rows) | filled at publish |
| take checks (rows → clips) | filled at publish |

Rejected rows are not in this dataset.

## Fields

`file_name, text, spoken_text, category, block, subject, grade, origin,
source_id, source_license, source_url, attribution, voice_id, teacher_model,
reference_audio, generation_seed, duration_seconds, normalized_wer,
normalized_cer, phones_per_second, pace_flag, f0_median_hz,
f0_spread_semitones, pred_mos, input_form, has_latin, latin_term_hits,
latin_term_total, digits_correct, digits_total, agreement, espeak_rate, split`

## Limitations

- Round 1 of N: ~5 of ~15 target hours; classical is sampled (255 of ~6,100).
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
