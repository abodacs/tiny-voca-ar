# tiny-voca-ar

An Arabic port of [tiny-voca](https://github.com/n4ze3m/tiny-voca), the
4.5M-parameter text-to-speech model by Muhammed Nazeem (Apache-2.0). Same
model, same training recipe; the language-specific parts are replaced.

Status: **v1 (v0.1.0) is published. v2 (v0.2.0) is released privately** as `abdullah/tiny-voca-ar-v2`: trained
from scratch on the round-3 corpus (two VoxCPM2 narrator voices, 20 h), checkpoint 35k. Voice 7003 passes every
release gate; voice 7001 misses H3 by one word (90/92, the same as its teacher), accepted on record. Making it
public is Abdullah's call (`docs/training.md` §0 and §6).

## What changes for Arabic

| Part | tiny-voca (English) | tiny-voca-ar |
|---|---|---|
| Text to phonemes | eSpeak NG, then dizione (CMUdict) | Rules over fully diacritized text (`tiny_voca.text`) |
| Missing tashkeel | not applicable | Detected (`needs_tashkeel`); a diacritizer is planned for M4, not built yet |
| Phoneme inventory | 76 symbols | Modern Standard Arabic consonants, their geminates, 6 vowels |
| Stress | From the dictionary | From syllable weight |
| Teacher TTS | Qwen3-TTS 1.7B (no Arabic) | An Apache-2.0 Arabic model, chosen by a bake-off |
| Screening ASR | Whisper small.en | Multilingual Whisper, diacritics stripped before scoring |
| Forced alignment | `wav2vec2-lv-60-espeak-cv-ft` | The same model; its labels cover Arabic |

Arabic spelling leaves out short vowels, doubling and case endings unless the
text carries tashkeel. The model is trained only on fully diacritized text, so
what it reads is what is written. Text without tashkeel has to be diacritized
before it reaches the model; that step is not built yet.

## Priorities

Correct harakat first, then voice quality, then generality, then size. A wrong haraka is a defect.
[docs/experiments.md](docs/experiments.md) holds the experiment register and the harakat gates;
[docs/training.md](docs/training.md) holds the training plan and its budget, and [docs/dataset.md](docs/dataset.md) how the data is made. [docs/eval.md](docs/eval.md#testing-for-free-cpu-and-browser) ("Testing for free") shows how to test for free on a CPU and in a browser.

## Roadmap

- **M0, front end. Done.** Tashkeel to phonemes, stress, numbers, sentence splitting, scoring normalizer, aligner
  labels. Checked against the reference phonemes of 1,812 Arabic Speech Corpus sentences.
- **M1, teacher. Done.** v0.1.0 used SILMA TTS; v2 uses VoxCPM2 with two designed narrators, 7001 and 7003
  (E18, picked by ear). (OmniVoice is out: its weights are CC BY-NC.)
- **M2, corpus. Done for round 3.** 11,066 accepted clips, 20.06 h, private on Hugging Face
  (`abdullah/tiny-voca-ar-v2-r3`), screened by ASR and at phoneme level (`docs/dataset.md`).
- **M3, model. v0.1.0 released; v2 training from scratch (2026-12-01).** Alignment, training, evaluation against the
  harakat gates (`docs/training.md`, `docs/eval.md`).
- **M4, release.** v0.1.0: ONNX export, web demo, private Hugging Face model. Still open: a diacritizer for raw text.

## Decisions and their defaults

| Decision | Default until changed |
|---|---|
| Role of this model | Best small model possible; not promised to clients as a studio voice (D1 in the plan) |
| Variety | Modern Standard Arabic only |
| Compute | Modal within the ledger cap in `scripts/budget.py`; the laptop CPU for tests and evals (never the laptop GPU: it froze the system on 2026-11-29) |
| Licence | Apache-2.0 code and weights, so only Apache/MIT/CC0/CC BY inputs |
| Voices | Two synthetic designed narrators, 7001 and 7003, no real speaker |
| Text without tashkeel | Never reaches a client unreviewed |
| Sentence endings | Pausal reading: the final short vowel is dropped before a pause |

## Run the tests

The tests run on a CPU and need no network.

```bash
PYTHONPATH=src:tests python -m unittest discover -s tests
```

[docs/eval.md](docs/eval.md#testing-for-free-cpu-and-browser) ("Testing for free") covers the free CPU and browser checks in full.

## Credits

All model and training code is from tiny-voca by Muhammed Nazeem, Apache-2.0.
See [docs/training.md](docs/training.md#15-the-model) §15 for the original design notes.
