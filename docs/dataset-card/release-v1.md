---
license: cc-by-4.0
language:
- ar
task_categories:
- text-to-speech
pretty_name: tiny-voca-ar corpus v1
configs:
- config_name: default
  data_files:
  - split: train
    path: train/*
  - split: validation
    path: validation/*
---
# tiny-voca-ar corpus v1

This is synthetic Modern Standard Arabic speech, one male voice, 24 kHz mono FLAC. Every sentence is fully
diacritized. It is the training corpus of the [tiny-voca-ar](https://huggingface.co/abdullah/tiny-voca-ar) model.
**Private. It has not been cleared for public release** (see Reference voice).

Each clip has one row in `<split>/metadata.jsonl`. The row holds the written text (what the model reads, digits
included), the category, the text's origin and licence, the teacher, the seed, the duration, and the Whisper
transcript with its word error rate. Load it with `datasets.load_dataset("abdullah/tiny-voca-ar")`, which uses the
audiofolder layout.

## How it was made

- Text: `data/text/corpus_v1.jsonl` from `scripts/build_corpus.py --clartts-limit 6200`, 7,729 sentences.
  - 6,149 are human-diacritized ClArTTS transcripts (CC BY 4.0, Classical Arabic, text only).
  - 1,327 are template sentences written for this project: phone numbers, dates (Gregorian and Hijri), order ids,
    one-time codes, IBANs, clock times and amounts.
  - The rest are written conversation, questions, support phrases, names, drills and long sentences, plus 65
    Arabic Speech Corpus sentences (CC BY 4.0).
  - None of the sentences are in the model's eval set.
- Teacher: SILMA TTS (`silma-ai/silma-tts`, Apache-2.0 weights, no restriction on outputs), 48 sampling steps.
  Its own normalizer and diacritizer were off. It read the text after the project's front end had spelled out the
  numbers.
- Screening, per clip:
  - duration, speaking rate and silence;
  - Whisper large-v3-turbo word error rate 0.15 or less;
  - a phoneme recogniser must hear every written vowel as written;
  - on phone, order-id, one-time-code and IBAN clips, every digit must be heard back right.
  - A clip that failed was made once more with a new seed. Only accepted clips are here.
- Split: about 2% of the sentences of every category are in `validation`.

## Reference voice

The teacher cloned the studio talent of the Arabic Speech Corpus (Nawar Halabi, 2016, CC BY 4.0, recorded with
consent for a speech corpus). CC BY 4.0 does not license personality or publicity rights. It has not been confirmed
that the corpus consent extends to voice cloning, so this dataset stays private until that is settled.

## Licence

CC BY 4.0, because the text and the reference voice are CC BY 4.0 works. The sentences written for this project are
also offered under Apache-2.0. NOTICE.md lists the attributions.
