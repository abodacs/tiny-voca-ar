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

tiny-voca-ar is a small Modern Standard Arabic text-to-speech model with {{PARAMETERS}} parameters and two voices,
{{VOICES}}. It is an Arabic port of [tiny-voca](https://github.com/n4ze3m/tiny-voca) by Muhammed Nazeem
(Apache-2.0). It uses the same model and the same training recipe. The language-specific parts are new: a rule-based
front end that turns fully diacritized text into phonemes, an Arabic teacher, and Arabic screening.

The model was trained from scratch, with no pre-trained weights, for {{STEP}} steps. The teacher,
[VoxCPM2](https://huggingface.co/openbmb/VoxCPM2), made {{CORPUS_CLIPS}} clips (about {{CORPUS_HOURS}} hours of
synthetic speech) that passed every screening check. The model trained on {{TRAIN_CLIPS}} of them; the rest failed
phoneme alignment or were held out for validation.

> [!WARNING]
> Not cleared for client use. The voice-rights question is open, and no native speaker has listened through
> gate H4 (see [Limitations](#limitations)).

| | |
|---|---|
| Parameters | {{PARAMETERS}} |
| Voices | `7001` and `7003`, two synthetic voice designs (see [Voices](#voices)) |
| Output | 24 kHz mono |
| Input | Fully diacritized Modern Standard Arabic. Digits, phone numbers, dates, order ids and IBANs are spelled out by the front end |
| Pretrained weights in the model | None |
| Licence | Apache-2.0 (see NOTICE.md) |
| Dataset | [{{DATASET}}](https://huggingface.co/datasets/{{DATASET}}) |

## Files

| File | Contents |
|---|---|
| `tiny-voca-ar.pt` | PyTorch inference checkpoint, float32 |
| `onnx/model.onnx` | ONNX export, checked against the PyTorch model |
| `config.json` | Model settings, phoneme inventory, voices |
| `code/{{WHEEL}}` | The `tiny_voca` Python package (front end, model, inference) at the commit that trained this model |
| `samples/` | The audio on this page |
| `evaluation.json` | Every number in this card, per voice, with the per-kind breakdown |
| `NOTICE.md` | Upstream and teacher notices |

SHA256:

- `tiny-voca-ar.pt`: `{{SHA_PT}}`
- `onnx/model.onnx`: `{{SHA_ONNX}}`

## Samples

| Voice | Text | Audio |
|---|---|---|
{{SAMPLE_ROWS}}

The samples were generated at release time from the released checkpoint, at the default speed of 1.0.

## Usage

```bash
python -m venv tva && . tva/bin/activate
pip install "huggingface-hub>=0.34" torch soundfile numpy
hf download {{REPO}} --revision {{TAG}} --local-dir tiny-voca-ar
pip install tiny-voca-ar/code/{{WHEEL}}
tiny-voca-speak --checkpoint tiny-voca-ar/tiny-voca-ar.pt --voice 7003 \
    --text "مَرْحَبًا، أَنَا جَاهِزٌ مَتَى شِئْتَ." --output hello.wav
```

From Python:

```python
import soundfile as sf
from tiny_voca.infer import load_model, speak_text

model = load_model("tiny-voca-ar/tiny-voca-ar.pt")
wave, _ = speak_text(model, "اِتَّصِلْ بِي عَلَى هَاتِفِي 0501234567 فِي أَيِّ وَقْتٍ.", voice="7003")
sf.write("phone.wav", wave.numpy(), 24000)
```

Name the voice with `--voice 7001` or `--voice 7003`. Without it, the model uses `7001`. A voice the checkpoint does
not carry is rejected. The default speed of 1.0 follows each teacher voice's own pace: `7001` is a slow narrator
(about 13 phones per second), `7003` a fast one (about 17).

The model reads the diacritics as written. Text without tashkeel is refused (`needs_tashkeel`). This version has
no diacritizer. Diacritize the text and review it before the model reads it.

## Evaluation

The student and its teacher read the same {{CASES}} sentences of the fixed eval set (`tiny_voca.evalset`: short,
medium, long, numbers, phone numbers, dates, order ids, and other kinds), in each voice. No eval sentence is in the
training corpus. The teacher is VoxCPM2 in the same voice, with the same engine and settings as the training data.

{{EVAL_HEADER}}
{{EVAL_RULE}}
{{EVAL_ROWS}}

`scripts/release.py` checks every release gate (`scripts/release_gates.json` v1, frozen) for every voice:

| Voice | Gate | Result | Measured |
|---|---|---|---|
{{VOICE_GATE_ROWS}}

{{ACCEPTED_MISSES}}

How to read these numbers:

- Judge 1 is `facebook/wav2vec2-lv-60-espeak-cv-ft` (CTC). A vowel counts as doubtful when another vowel scores
  better than the written one by more than 1 log unit. It has known false alarms: 3 in 89 clean clips when it was
  calibrated.
- Judge 2 is `NightPrince/stt-arabic-whisper-finetuned-diactires`, a Whisper-small that writes tashkeel. Some of
  its disagreements are spelling conventions, not wrong vowels.
- Whisper writes no tashkeel, so a low word error rate shows the words are clear. It does not show the diacritics are right.
- The harakat set has 92 words in a carrier sentence. Each word must sound closer to its own marks than to the
  other words with the same letters (كَتَبَ, كُتِبَ, كُتُبٌ). The teacher itself does not reach the 98% line in either
  voice. The words it misreads (for example شِعْرٌ read as شَعْرٌ) are in its training data, so the student learns them.
  Between nearby checkpoints the student's count moves by 1 to 3 words.
- Neither judge can hear shadda or tell ظ from ذ. Both checks are left to the listening gate H4.

## Training data

- Text: {{CORPUS_TEXT_ROWS}} rows, each read by both voices. Project-written Modern Standard Arabic sentences on many
  subjects, with long passages; templated phone numbers, order ids, one-time codes, IBANs, dates, times, amounts and
  names; and 343 rows of Arabic-medium exam papers and school book pages. The exam papers and book pages carry no
  clear redistribution licence. The dataset card lists each row's origin.
- Diacritics: three diacritizers vote on unvocalized text. A voter may add marks, never change the source's letters.
  The rule-based front end reads every row and makes the phoneme labels the student learns.
- Audio: [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) (`openbmb/VoxCPM2`, Apache-2.0) read every row with
  continuation cloning, 10 inference timesteps and CFG 2.0. Clips are 24 kHz mono, level-matched; nothing inside
  the speech is edited.
- Screening, per clip (score sheet v3.2, frozen): phoneme label fit, written vowels, Whisper read-back, every digit
  heard back right, pace, pitch, edge silence, clipping, and buzz. Accepted: {{CORPUS_CLIPS}} of
  {{CORPUS_SCORED}} clips (`7001`: {{CORPUS_ACCEPTED_7001}}, `7003`: {{CORPUS_ACCEPTED_7003}}). Rejected clips are
  not in the dataset.

## Voices

Both voices are synthetic voice designs made with VoxCPM2 from a text description and a seed (7001 and 7003). No real
person was cloned. Each design's sample clip and exact transcript are the teacher's prompt for every clip of that
voice. The samples are the unedited originals; their hashes are pinned in the training code.

No real person's voice is in this model. The question of what rights attach to a designed voice, and to the teacher
that designed it, has not been settled for this project. Do not use the model for client work before it is settled.

## Limitations

- Modern Standard Arabic only, and only fully diacritized input. No dialects. No diacritizer.
- The harakat checks are automatic and imperfect (see [Evaluation](#evaluation)). The listening gate H4 has not run.
  A native speaker must listen to 100 sentences across the domains before any client use.
- `7003` reads fast and pauses at fewer commas than `7001`. This is the teacher voice's own pace.
- Predicted naturalness (UTMOS) is about 2 on a 1 to 5 scale for both voices; the teacher scores about 2.6 on the
  same sentences. A 4.5M-parameter model is not a studio voice. It targets offline and in-browser use.
- The number rules cover the forms listed in Input. The front end reads other forms plainly or digit by digit.
  These include currencies beyond plain amounts, ordinals in running text, and mixed scripts.

## Built with

| Project | Role | Licence |
|---|---|---|
| [tiny-voca](https://github.com/n4ze3m/tiny-voca) by Muhammed Nazeem | Model architecture, training recipe, and inference code | Apache-2.0 |
| [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) ([OpenBMB/VoxCPM](https://github.com/OpenBMB/VoxCPM)) | Teacher: both voice designs and all training audio | Apache-2.0 |
| [nanovllm-voxcpm](https://github.com/a710128/nanovllm-voxcpm) | Batched teacher inference | MIT |
| [PyTorch](https://pytorch.org) and [ONNX Runtime](https://onnxruntime.ai) | Training, inference, and the ONNX export | BSD-3-Clause, MIT |
| [wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft) | Forced alignment for training, and judge 1 | Apache-2.0 |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) with Whisper large-v3-turbo | Word error rate and digit checks | MIT |
| [stt-arabic-whisper-finetuned-diactires](https://huggingface.co/NightPrince/stt-arabic-whisper-finetuned-diactires) | Judge 2: vowels heard by a diacritizing ASR | See the model card |
| [SpeechMOS](https://github.com/tarepan/SpeechMOS) (UTMOS22 strong) | Predicted naturalness | MIT |
| [librosa](https://librosa.org) | Pitch (pYIN) for training targets and the sound gates | ISC |
| [Modal](https://modal.com) and [trackio](https://github.com/gradio-app/trackio) | GPU training and run tracking | Service, MIT |

The training data is [{{DATASET}}](https://huggingface.co/datasets/{{DATASET}}); its card cites the text and
diacritization tools. The code is at [abodacs/tiny-voca-ar](https://github.com/abodacs/tiny-voca-ar).

## Cite

```bibtex
@misc{tinyvocaar_{{TAG_ID}},
  title  = {tiny-voca-ar {{TAG}}: a small two-voice Modern Standard Arabic text-to-speech model},
  author = {Abdullah},
  year   = {2026},
  url    = {https://huggingface.co/{{REPO}}}
}

@software{nazeem_tinyvoca_2026,
  title  = {tiny-voca: a 4.5M-parameter two-voice English text-to-speech model},
  author = {Nazeem, Muhammed},
  year   = {2026},
  url    = {https://huggingface.co/n4ze3m/tiny-voca}
}
```
