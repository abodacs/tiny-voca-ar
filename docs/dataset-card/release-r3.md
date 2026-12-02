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
- tashkeel
pretty_name: tiny-voca-ar corpus v2 round 3
task_categories:
- text-to-speech
---

# tiny-voca-ar corpus v2, round 3

{{hours}} hours of synthetic Modern Standard Arabic speech in two voices. Every sentence is fully diacritized, and
every clip passed a phoneme-level check on its vowels. It is the training data for the
[tiny-voca-ar v0.2.0](https://huggingface.co/abdullah/tiny-voca-ar-v2) text-to-speech model.

> [!WARNING]
> All audio is synthetic, from two designed voices. The data is not cleared for client use: the voice-rights
> question is open, and no native speaker has listened through the full set.

| | |
|---|---|
| Accepted clips | **{{accepted}}** of {{clips}} rendered ({{accepted_pct}}): `7001` {{accepted_7001}}, `7003` {{accepted_7003}} |
| Audio | {{hours}} h, 24 kHz mono FLAC, −23 LUFS |
| Splits | train {{train}}, validation {{validation}} |
| Text | 7,672 fully diacritized rows, each read by both voices |
| Teacher | [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2), continuation cloning |

## Load it

```python
from datasets import load_dataset

ds = load_dataset("abdullah/tiny-voca-ar-v2-r3")
clip = ds["train"][0]
clip["audio"]["array"], clip["text"], clip["voice_id"]
```

`text` is the diacritized sentence. `spoken_text` is the same sentence with numbers spelled out, as the teacher read
it. `voice_id` is `designed-narrator-7001` or `designed-narrator-7003`. Each row also carries its screening scores
(`normalized_wer`, `phones_per_second`, `pred_mos`, and more) and its source (`origin`, `source_id`).

## Voices

Both voices are synthetic designs made with VoxCPM2 from a text description and a seed. No real person was cloned.

| Voice | Seed | Sound |
|---|---|---|
| `designed-narrator-7001` | 7001 | A slow, even narrator, about 13 phones per second |
| `designed-narrator-7003` | 7003 | A fast narrator, about 17 phones per second, with fewer pauses at commas |

The design samples are unedited and pinned by SHA-256. They are in `voices/` with `voices.json`.

## How it was made

1. **Write the text.** 5,411 project-written sentences across 41 subjects, with 200 long passages. 1,918 templated
   rows: phone numbers, order ids, one-time codes, IBANs, dates, times, amounts, and names. 343 rows from exam
   papers and school books.
2. **Diacritize.** Three diacritizers vote on bare text. A voter may add marks but never change the source's letters.
   The project's rule-based front end then reads every row. Rows with dialect words, Latin letters, or a near-copy
   of an eval sentence are dropped.
3. **Render.** VoxCPM2 reads each row in both voices: 10 inference timesteps, CFG 2.0, batched on A10G GPUs. A take
   outside 6–24 phones per second gets one retry with a new seed. Nothing inside the speech is edited. Edges are
   trimmed to 0.1 s and a 0.1 s lead silence is added.
4. **Screen.** A frozen score sheet (v3.2) checks each take: the phoneme label, every written vowel, the Whisper
   read-back, every digit, pace, pitch, edge silence, clipping, and buzz. A take that fails is not in this dataset.

> [!NOTE]
> The 343 exam-paper and school-book rows (`origin` `moe-exam` and `alam-almarifa`) have no clear redistribution
> licence. Drop them with `ds.filter(lambda row: row["origin"] not in ("moe-exam", "alam-almarifa"))`.

## Limitations

- The phoneme recogniser cannot hear emphasis on ص, doubled consonants, or ظ against ذ. A listener must check those.
- The teacher misreads some rare words for their common twins (شِعْرٌ as شَعْرٌ). On the project's 92-word harakat
  set it scores 90 of 92 in voice `7001` and 84 of 92 in `7003`.
- Predicted MOS (`pred_mos`) is reported only. It does not certify Arabic naturalness.

## Built with

| Project | Role | Licence |
|---|---|---|
| [tiny-voca](https://github.com/n4ze3m/tiny-voca) by Muhammed Nazeem | Model, training recipe, and data format this corpus feeds | Apache-2.0 |
| [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) ([OpenBMB/VoxCPM](https://github.com/OpenBMB/VoxCPM)) | Teacher: voice design and every clip | Apache-2.0 |
| [nanovllm-voxcpm](https://github.com/a710128/nanovllm-voxcpm) at `b839543` | Batched VoxCPM2 inference for the render | MIT |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) with Whisper large-v3-turbo | Read-back word error rate and digits | MIT |
| [wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft) | Phoneme recogniser: vowel checks and alignment | Apache-2.0 |
| [SpeechMOS](https://github.com/tarepan/SpeechMOS) (UTMOS22 strong) | Predicted MOS | MIT |
| [CATT](https://github.com/abjadai/catt), [arabic-tashkeel-flan-t5-small](https://huggingface.co/Abdou/arabic-tashkeel-flan-t5-small), rawi-v3 | Diacritizer vote | See each project |
| [eSpeak NG](https://github.com/espeak-ng/espeak-ng) | Yardstick for the front end's phonemes | GPL-3.0, not shipped |
| [librosa](https://librosa.org), [pyloudnorm](https://github.com/csteinmetz1/pyloudnorm), [jiwer](https://github.com/jitsi/jiwer) | Pitch (pYIN), loudness, and error rates | ISC, MIT, Apache-2.0 |
| [Modal](https://modal.com) | GPU render and scoring | Service |

The code that built this corpus is at [abodacs/tiny-voca-ar](https://github.com/abodacs/tiny-voca-ar)
(`docs/dataset.md`).

## Cite

```bibtex
@misc{tinyvocaar_corpus_v2_r3,
  title  = {tiny-voca-ar corpus v2, round 3: synthetic Modern Standard Arabic speech in two voices},
  author = {Abdullah},
  year   = {2026},
  url    = {https://huggingface.co/datasets/abdullah/tiny-voca-ar-v2-r3}
}

@software{nazeem_tinyvoca_2026,
  title  = {tiny-voca: a 4.5M-parameter two-voice English text-to-speech model},
  author = {Nazeem, Muhammed},
  year   = {2026},
  url    = {https://huggingface.co/n4ze3m/tiny-voca}
}
```
