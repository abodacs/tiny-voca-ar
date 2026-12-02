# tiny-voca-ar

A 4.5M-parameter Arabic text-to-speech model that runs on a CPU or in the browser.

[Demo (v0.1.0)](https://tiny-voca-ar-site.pages.dev) · [Weights](https://huggingface.co/abdullah/tiny-voca-ar-v2) ·
[Dataset](https://huggingface.co/datasets/abdullah/tiny-voca-ar-v2-r3)

tiny-voca-ar reads fully diacritized Modern Standard Arabic and says every haraka as written. It is an Arabic port of
[tiny-voca](https://github.com/n4ze3m/tiny-voca) by Muhammed Nazeem. The model and training recipe are the same. The
front end, the teacher, and the screening are new.

> [!WARNING]
> The model is not cleared for client use yet. The voice-rights question is open, and no native speaker has
> completed the listening test (gate H4).

## Releases

| Version | Voices | Hugging Face repo | Access |
|---|---|---|---|
| v0.2.1 | `7001`, `7003`, plus the optional Vocos post-filter | [`abdullah/tiny-voca-ar-v2`](https://huggingface.co/abdullah/tiny-voca-ar-v2/tree/v0.2.1) | Public |
| v0.2.0 | `7001`, `7003` (two synthetic voice designs) | [`abdullah/tiny-voca-ar-v2`](https://huggingface.co/abdullah/tiny-voca-ar-v2) | Public |
| v0.1.0 | `M2` (one male voice) | [`abdullah/tiny-voca-ar`](https://huggingface.co/abdullah/tiny-voca-ar) | Public |

v0.2.1 keeps the v0.2.0 weights and adds `onnx/vocos.onnx`, a Vocos waveform post-filter. The weights, the inputs,
and the outputs of the TTS model do not change.

v0.2.0 was trained from scratch on 20 hours of VoxCPM2 speech. Voice `7003` passes every release gate. Voice `7001`
misses the harakat gate by one word (90 of 92), the same score as its teacher. That miss is accepted on record. The
model card lists every number.

## Make it speak

To run v0.2.1, install the package from the release, then read a sentence:

```bash
pip install "huggingface-hub>=0.34" torch soundfile numpy
hf download abdullah/tiny-voca-ar-v2 --revision v0.2.1 --local-dir tiny-voca-ar
pip install tiny-voca-ar/code/tiny_voca_ar-0.2.1-py3-none-any.whl
tiny-voca-speak --checkpoint tiny-voca-ar/tiny-voca-ar.pt --voice 7003 \
	--text "مَرْحَبًا، أَنَا جَاهِزٌ مَتَى شِئْتَ." --output hello.wav
```

Pass `--voice 7001` for the slower narrator. For v0.1.0, download `abdullah/tiny-voca-ar` at `--revision v0.1.0`
and pass `--voice M2 --speed 1.3`.

From Python:

```python
import soundfile as sf
from tiny_voca.infer import load_model, speak_text

model = load_model("tiny-voca-ar/tiny-voca-ar.pt")
wave, _ = speak_text(model, "اِتَّصِلْ بِي عَلَى هَاتِفِي 0501234567.", voice="7003")
sf.write("phone.wav", wave.numpy(), 24000)
```

The input must carry full tashkeel. The model refuses bare text with `needs_tashkeel`, because a guessed vowel is a
wrong word. Digits, phone numbers, dates, order ids, and IBANs are spelled out for you.

## Run it faster with ONNX

To run the model in ONNX Runtime, download the optimized graph:

```bash
hf download abdullah/tiny-voca-ar-v2 onnx/model-optimized.onnx onnx/model.json --local-dir tiny-voca-ar
```

`model-optimized.onnx` replaces `model.onnx` with no code change. The inputs, the outputs, and the audio are the same,
up to float rounding. It saves more time on longer clips:

| Time saved on a clip of | Browser (WASM, 1 thread) | CPU, 1 thread | CPU, 4 threads |
|---|---:|---:|---:|
| 5 s | 7% | 16% | 30% |
| 10 s | 10% | 25% | 40% |
| 21 s | 14% | 34% | 51% |

To export your own checkpoint, pass `--optimized` in a clone of this repository:

```bash
pip install -e . onnx
python -m tiny_voca.export --checkpoint tiny-voca-ar/tiny-voca-ar.pt --output model-optimized.onnx --optimized
```

The test method and the full results are in [docs/eval.md](docs/eval.md#optimized-onnx-graph).

## Remove the buzz with the post-filter

The waveform head leaves a buzzy tone on voiced sounds. `onnx/vocos.onnx` is an optional second stage that rebuilds
the waveform from its own spectrogram. It needs one more ONNX session, not new TTS weights.

Download the file and filter the audio from the previous step:

```bash
hf download abdullah/tiny-voca-ar-v2 onnx/vocos.onnx --revision v0.2.1 --local-dir tiny-voca-ar
pip install onnxruntime
```

```python
import onnxruntime as ort
import soundfile as sf
from tiny_voca.vocos_filter import filter_wave, stft_kernels

session = ort.InferenceSession("tiny-voca-ar/onnx/vocos.onnx", providers=["CPUExecutionProvider"])
audio, rate = sf.read("hello.wav", dtype="float32")
sf.write("hello-filtered.wav", filter_wave(session, audio), rate)
```

In a clone of this repository, `scripts/filter_audio.py` does the same for one file or a whole folder:

```bash
PYTHONPATH=src python3 scripts/filter_audio.py tiny-voca-ar/onnx/vocos.onnx hello.wav hello-filtered.wav
```

The stage takes the TTS output and returns the same number of samples. On 20 clips per voice it moves both voices
toward their teacher recordings:

| Voice | High-band HNR, TTS only | with the filter | UTMOS, TTS only | with the filter |
|---|---:|---:|---:|---:|
| 7001 | 3.19 dB | 1.20 dB | 2.12 | 3.15 |
| 7003 | 8.21 dB | 5.99 dB | 2.81 | 3.43 |

It costs 25 to 50% more synthesis time. In Chrome on four threads, a 3.1 s clause renders at 10.5x real time with
the filter and 22.6x without it. The file is 16.7 MB, int8.

The filter is apptor's German fine-tune of `charactr/vocos-mel-24khz`, under the MIT licence. It is not
Arabic-trained. An Arabic fine-tune was trained on 10,828 pairs from this model and rejected by ear; it ships as
`onnx/vocos-phase1-experimental.onnx` for reference only. Both files carry a JSON sidecar with their hash and inputs.

The browser runtime in `site/public/runtime/worker.js` chains the two models and reads `assets/vocos.json` to find
the file. Add `?novocos` to the page URL to compare with the filter off.

## What changed for Arabic

| Part | tiny-voca (English) | tiny-voca-ar |
|---|---|---|
| Text to phonemes | eSpeak NG and CMUdict | Rules over diacritized text (`tiny_voca.text`) |
| Stress | From the dictionary | From syllable weight |
| Teacher | Qwen3-TTS 1.7B | VoxCPM2 (v0.2.0), SILMA TTS (v0.1.0), both Apache-2.0 |
| Screening | Whisper small.en | Multilingual Whisper, plus a phoneme check on every vowel |

The priority order is correct harakat, then voice quality, then generality, then size. A wrong haraka counts as a
defect, not as a style choice.

## Learn more

| Read | To |
|---|---|
| [docs/training.md](docs/training.md) | Train, evaluate, and release a model. Includes the budget and every run's cost |
| [docs/dataset.md](docs/dataset.md) | Build and screen the speech corpus |
| [docs/eval.md](docs/eval.md) | Test a model, including [free checks on a CPU and in a browser](docs/eval.md#testing-for-free-cpu-and-browser) |
| [docs/experiments.md](docs/experiments.md) | Look up any experiment: its question, rule, cost, and result |

## Run the tests

The unit tests run on a CPU and need no network:

```bash
pip install -e .
PYTHONPATH=src:tests python -m unittest discover -s tests
```

Training and corpus rendering run on [Modal](https://modal.com) under the cap in `scripts/budget.py`.

## Limits

- Fully diacritized Modern Standard Arabic only. No dialects.
- Two fixed voices. No voice cloning.
- Predicted naturalness (UTMOS) is about 2 on a scale of 1 to 5. The teacher scores about 2.6.

## Cost

Both releases together cost 43.43 USD of Modal compute. The experiments around them cost another 16.05 USD.

| Step | v0.1.0 | v0.2.0 |
|---|---:|---:|
| Speech corpus: render, screen, and publish | 8.85 | 9.26 |
| Features and alignment | 1.42 | 2.28 |
| Training | 12.63 | 8.92 |
| Teacher evaluation | 0 | 0.07 |
| **Total (USD)** | **22.90** | **20.53** |
| Accepted speech | 12.1 hours | 20.1 hours |
| Voices | 1 | 2 |

v0.2.0 cost 10% less and has 66% more speech. Failed runs are included. The
[cost analysis](docs/training.md#what-v010-and-v020-cost) explains each difference.

Thank you to [Modal](https://modal.com) for the free monthly credits that helped pay for this project.

## Next

- A diacritizer, so bare text can reach the model after review.
- The native listening test (gate H4) on both v0.2.0 voices.

## Credits and licence

The model and training code come from tiny-voca by Muhammed Nazeem. Code and weights are Apache-2.0 (see
[LICENSE](LICENSE)). The design notes from the original are in [docs/training.md §15](docs/training.md#15-the-model).
The optimized ONNX export was written by [yoch](https://github.com/n4ze3m/tiny-voca/pull/9) for tiny-voca.
