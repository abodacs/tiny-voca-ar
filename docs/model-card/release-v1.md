---
license: apache-2.0
language:
- ar
pipeline_tag: text-to-speech
tags:
- text-to-speech
- arabic
- onnx
- tashkeel
datasets:
- {{DATASET}}
---
# tiny-voca-ar {{TAG}}

tiny-voca-ar is a small Modern Standard Arabic text-to-speech model with {{PARAMETERS}} parameters. It is an Arabic
port of [tiny-voca](https://github.com/n4ze3m/tiny-voca) by Muhammed Nazeem (Apache-2.0). It uses the same model and
the same training recipe. The language-specific parts are new: a rule-based front end that turns fully diacritized
text into phonemes, an Arabic teacher, and Arabic screening.

The model was trained from scratch, with no pre-trained weights, for {{STEP}} steps. The teacher made
{{CORPUS_CLIPS}} clips (about {{CORPUS_HOURS}} hours of synthetic speech) that passed every screening check. The
model trained on {{TRAIN_CLIPS}} of them; the rest failed phoneme alignment or were held out for validation.

**This version is private and has not been cleared for clients.** A native speaker has not yet listened through
gate H4 (see Limitations).

| | |
|---|---|
| Parameters | {{PARAMETERS}} |
| Voice | `M2`, one male voice (see Reference voice) |
| Output | 24 kHz mono |
| Input | Fully diacritized Modern Standard Arabic. Digits, phone numbers, dates, order ids and IBANs are spelled out by the front end |
| Pretrained weights in the model | None |
| Licence | Apache-2.0 (see NOTICE.md for the CC BY 4.0 attributions) |
| Dataset | [{{DATASET}}](https://huggingface.co/datasets/{{DATASET}}) |

## Files

| File | Contents |
|---|---|
| `tiny-voca-ar.pt` | PyTorch inference checkpoint, float32 |
| `onnx/model.onnx` | ONNX export, checked against the PyTorch model |
| `config.json` | Model settings, phoneme inventory, voices |
| `code/{{WHEEL}}` | The `tiny_voca` Python package (front end, model, inference) at the commit that trained this model |
| `samples/` | The audio on this page |
| `evaluation.json` | Every number in this card, with the per-kind breakdown |
| `NOTICE.md` | Attributions for the CC BY 4.0 material |

SHA256:

- `tiny-voca-ar.pt`: `{{SHA_PT}}`
- `onnx/model.onnx`: `{{SHA_ONNX}}`

## Samples

| Text | M2 |
|---|---|
{{SAMPLE_ROWS}}

## Usage

```bash
python -m venv tva && . tva/bin/activate
pip install "huggingface-hub>=0.34" torch soundfile numpy
hf download {{REPO}} --revision {{TAG}} --local-dir tiny-voca-ar
pip install tiny-voca-ar/code/{{WHEEL}}
tiny-voca-speak --checkpoint tiny-voca-ar/tiny-voca-ar.pt --voice M2 \
    --text "مَرْحَبًا، أَنَا جَاهِزٌ مَتَى شِئْتَ." --output hello.wav
```

From Python:

```python
import soundfile as sf
from tiny_voca.infer import load_model, speak_text

model = load_model("tiny-voca-ar/tiny-voca-ar.pt")
wave, _ = speak_text(model, "اِتَّصِلْ بِي عَلَى هَاتِفِي 0501234567 فِي أَيِّ وَقْتٍ.", voice="M2")
sf.write("phone.wav", wave.numpy(), 24000)
```

Always pass `--voice M2`. The checkpoint keeps the upstream two-voice layout, but this version was trained on `M2`
only, so the `F2` slot is untrained and makes noise.

The model reads the marks as written. Text without tashkeel is refused (`needs_tashkeel`): this version has no
diacritizer. Diacritize the text and have it reviewed before it reaches the model.

## Evaluation

The two models read the same {{CASES}} sentences of the fixed eval set (`tiny_voca.evalset`: short, medium, long,
numbers, phone numbers, dates, order ids and more). No eval sentence is in the training corpus.

| Check | Student (this model) | Teacher (SILMA, same voice) |
|---|---|---|
| Whisper large-v3-turbo word error rate, diacritics stripped | {{S_WER}} | {{T_WER}} |
| Judge 1: written vowels the phoneme recogniser hears as written | {{S_J1}} | {{T_J1}} |
| Judge 2: vowels that agree with a diacritizing Arabic ASR | {{S_J2}} | {{T_J2}} |
| Digits heard back right (phone numbers and order ids) | {{S_DIGITS}} | {{T_DIGITS}} |
| Harakat minimal pairs (H3 for the student, H2 for the teacher) | {{S_H}} | {{T_H}} |

The release gates, all checked by `scripts/release.py` before upload:

| Gate | Result | Measured |
|---|---|---|
{{GATE_ROWS}}

How to read these numbers:

- Judge 1 is `facebook/wav2vec2-lv-60-espeak-cv-ft` (CTC). A vowel counts as doubtful when another vowel scores
  better than the written one by more than 1 log unit. It has known false alarms: 3 in 89 clean clips when it was
  calibrated.
- Judge 2 is `NightPrince/stt-arabic-whisper-finetuned-diactires`, a Whisper-small that writes tashkeel. Some of
  its disagreements are spelling conventions, not wrong vowels.
- Whisper writes no tashkeel, so a low word error rate shows the words are clear. It does not show the marks are right.
- Neither judge can hear shadda or tell ظ from ذ. Those are left to the listening gate H4.

## Training data

- Text: {{CORPUS_CLASSICAL}} of the accepted clips read sentences from the human-diacritized
  transcripts of [ClArTTS](https://huggingface.co/datasets/MBZUAI/ClArTTS) (CC BY 4.0, Classical Arabic book text).
  Only the text was used, not the ClArTTS recordings. Structured text (phone numbers, dates, order ids, one-time
  codes, IBANs, clock times, amounts) makes up {{CORPUS_STRUCTURED}} of the clips; it was written for this project
  from templates. The rest is conversation, questions, support phrases, names, drills, and 65 real sentences of the
  Arabic Speech Corpus (CC BY 4.0).
- Audio: [SILMA TTS](https://huggingface.co/silma-ai/silma-tts) (`silma-ai/silma-tts`, Apache-2.0 weights, MIT code,
  no restriction on its outputs) read every sentence at 48 sampling steps. SILMA's own number normalizer and
  diacritizer were turned off, so the teacher read exactly what the front end reads. SILMA says its pretraining data
  is "public and proprietary"; that lineage is not disclosed. The licence covers the weights.
- Screening, per clip: duration, speaking rate and silence; Whisper word error rate 0.15 or less; judge 1 on every
  vowel; every digit heard back right on phone, order-id, one-time-code and IBAN clips. A clip that failed got one
  more try with a new seed. Rejected: {{CORPUS_REJECTED}} clips.
- Teacher bake-off: Fish Audio, Arabic-F5-TTS-v2, Chatterbox Multilingual and Habibi-TTS were rejected on their
  licences or output terms. The project's `docs/experiments.md`, row E9, gives the details.

## Reference voice

The voice is the studio talent of the [Arabic Speech Corpus](http://en.arabicspeechcorpus.com/) (Nawar Halabi,
2016, CC BY 4.0). That corpus was recorded with the speaker's consent, for use as a speech corpus. A 14-second
studio clip from it was the teacher's reference. SILMA cuts references longer than 8 seconds and transcribes the
cut itself, and that is what happened here. The student imitates the teacher's rendering of that voice.

CC BY 4.0 covers copyright. It does not license publicity or personality rights (section 2(b)(1) of the licence).
The corpus consent covers recording for a speech corpus. It has not been confirmed that it also covers cloning the
voice for an avatar. This has to be settled before the model becomes public or serves clients.

## Limitations

- Modern Standard Arabic only, and only fully diacritized input. No dialects. No diacritizer.
- One voice. The `F2` slot is untrained.
- The corpus leans on Classical book text. Conversational and customer-service prosody is thin.
- The harakat checks are automatic and imperfect (see Evaluation). The listening gate H4 has not run: a native speaker
  must listen to 100 sentences across the domains before any client use.
- The numbers rules cover the forms listed under Input. Other forms (currencies beyond plain amounts, ordinals in
  running text, mixed scripts) are read plainly or digit by digit.
- A 4.5M-parameter model is not a studio voice. It is built as the best small offline and in-browser model possible.

## Credits

- Model and training code: tiny-voca by Muhammed Nazeem, Apache-2.0.
- Teacher: SILMA TTS by SILMA AI, Apache-2.0 weights.
- Text: ClArTTS (Kulkarni et al., Interspeech 2023, arXiv:2303.00069), CC BY 4.0. Arabic Speech Corpus (Halabi,
  2016), CC BY 4.0.
- Reference voice: the Arabic Speech Corpus talent, CC BY 4.0.
