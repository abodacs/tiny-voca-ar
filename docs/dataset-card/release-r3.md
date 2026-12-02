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
pretty_name: tiny-voca-ar corpus v2 round 3
task_categories:
- text-to-speech
---

# tiny-voca-ar — corpus v2, round 3

The training corpus for the second tiny-voca-ar student: a 4.5M-parameter
two-voice Arabic TTS. All audio is synthetic. The teacher is
[openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) (Apache-2.0). The input
is fully diacritized Modern Standard Arabic.

Round 3 adds new rows to round 2. The text build has 7,672 rows. Each row is read
by both narrators, so the render has 15,344 candidates. Accepted clips and hours
come from the scored manifest at publish time.

This dataset is private. It is not cleared for client use. The voice-rights
question is open.

## Voices

Both narrators are synthetic voice designs. No real person was cloned.

| voice_id | design seed | note |
|---|---|---|
| `designed-narrator-7001` | 7001 | the pilot narrator |
| `designed-narrator-7003` | 7003 | the second narrator, kept by Abdullah |

Each narrator is cloned with continuation cloning. The prompt is the designed
sample clip plus its exact transcript. The take follows the narrator's own
rhythm. Every row has `condition: continuation`. The samples are the unedited
originals. Their SHA-256 hashes are pinned in `modal_corpus_v2.VOICE_SHA256`.
The design text and seeds are in `voices/voices.json`.

## Text sources

The build uses three blocks. Counts are from
`work/corpus-v2/corpus_v2_r3.build_stats.json`.

| block | rows | source |
|---|---:|---|
| `prose` | 5,411 | project-written MSA sentences, 41 named subject tags, and 200 long passages |
| `utility` | 1,918 | templated phone numbers, order ids, OTPs, IBANs, dates, times, amounts, and names |
| `course` | 343 | Arabic-medium exam papers and NCCAL book pages, force-OCR'd |

The course text comes from books owned by the dataset author. Iraqi government
exam papers and the NCCAL series carry no clear redistribution licence. Each row
has an `origin` value and a `source_id` for the file and page. Use
`--exclude-origin moe-exam --exclude-origin alam-almarifa` when staging to drop
those rows.

ClArTTS classical text is not used in this round. Public-domain poetry from
round 2 is not added again.

## Text checks

The text pipeline is deterministic and offline. It runs before any GPU second.

- Three diacritizers vote on unvocalized text: CATT EncoderDecoder, flan-t5,
  and rawi-v3. A voter may add marks. It may not change the source's letters.
- The front end reads every row. It produces the phoneme labels that the student
  uses. espeak-ng is a yardstick, not the label source.
- Numbers are spelled out in `spoken_text`.
- Rows with dialect markers, Latin letters, or an eval-set near-duplicate are
  dropped.
- `check_written_r3.py` reports 0 issues on the written pools and long passages.
- `scan_text_quality.py --strict` reports 0 hard hits.
- `audit_r3_quality.py text` finds 0 character-3gram near-duplicates inside
  round 3 and 0 against the round-2 prior.
- `preflight_corpus_v2.py launch` passes 8 of 8 asserts on this build.

The validation split has 147 rows. The training split has 7,525 rows.

## Audio

The render uses `nanovllm-voxcpm@b839543` with 10 inference timesteps and CFG
2.0. It runs 64 concurrent requests per A10G shard. Every request has a step
bound from its phone count. A take outside 6–24 phones/s gets one retry at seed
+ 1. A take that fails again is dropped, never journaled.

Each clip is written as 24 kHz mono FLAC (PCM_16) at −23 LUFS. Edges are trimmed
to 0.1 s and a 0.1 s lead pad is added. Nothing inside the speech is edited.

## Take checks

Score sheet `scripts/score_sheet_v3.json` holds the frozen v3.2 gates. No gate
was relaxed for this round. The scorer checks the phoneme label, the written
vowels, the Whisper read-back, digits, pace, pitch, edge silence, clipping, and
buzz. Predicted MOS is reported only. It does not certify Arabic naturalness.

Accepted clips: **{{accepted}} of {{clips}} ({{accepted_pct}}), {{hours}} h** —
7001: {{accepted_7001}}/{{clips_7001}}, 7003: {{accepted_7003}}/{{clips_7003}}.
Rejected clips are not in this dataset.

The batch engine and the PyTorch Way 2 teacher were compared on 80 blind pairs.
All 80 pairs tied by ear.

## Fields

```python
from datasets import load_dataset
ds = load_dataset("abdullah/tiny-voca-ar-v2-r3")
clip = ds["train"][0]
clip["audio"]["array"], clip["text"], clip["voice_id"]
```

Splits: train {{train}} clips, validation {{validation}} clips. Audio ships as
Parquet shards. `voices/` holds the two samples and `voices.json`.

## Limitations

- The phoneme recogniser cannot judge emphasis on ص or shadda length.
- 7003 reads faster than 7001 and pauses at fewer commas. This is its voice.
- The course rows have no clear redistribution licence. Filter them by origin.
- The teacher output is synthetic. It is not a studio voice.
- A native speaker has not signed off on the full round-3 render.
