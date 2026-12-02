# tiny-voca-ar

A 4.5M-parameter Arabic text-to-speech model that runs on a CPU or in the browser.

tiny-voca-ar reads fully diacritized Modern Standard Arabic and says every haraka as written. It is an Arabic port of
[tiny-voca](https://github.com/n4ze3m/tiny-voca) by Muhammed Nazeem. The model and training recipe are the same. The
front end, the teacher, and the screening are new.

> [!WARNING]
> The model is not cleared for client use yet. The voice-rights question is open, and no native speaker has
> completed the listening test (gate H4).

## Releases

| Version | Voices | Hugging Face repo | Access |
|---|---|---|---|
| v0.2.0 | `7001`, `7003` (two synthetic voice designs) | `abdullah/tiny-voca-ar-v2` | Private |
| v0.1.0 | `M2` (one male voice) | [`abdullah/tiny-voca-ar`](https://huggingface.co/abdullah/tiny-voca-ar) | Public |

v0.2.0 was trained from scratch on 20 hours of VoxCPM2 speech. Voice `7003` passes every release gate. Voice `7001`
misses the harakat gate by one word (90 of 92), the same score as its teacher. That miss is accepted on record. The
model card lists every number.

## Make it speak

To run the public v0.1.0 model, install the package from the release, then read a sentence:

```bash
pip install "huggingface-hub>=0.34" torch soundfile numpy
hf download abdullah/tiny-voca-ar --revision v0.1.0 --local-dir tiny-voca-ar
pip install tiny-voca-ar/code/*.whl
tiny-voca-speak --checkpoint tiny-voca-ar/tiny-voca-ar.pt --voice M2 --speed 1.3 \
	--text "مَرْحَبًا، أَنَا جَاهِزٌ مَتَى شِئْتَ." --output hello.wav
```

For v0.2.0, download `abdullah/tiny-voca-ar-v2` at `--revision v0.2.0` instead and pass `--voice 7003` or
`--voice 7001`. It reads at the teacher's pace, so `--speed` is not needed.

From Python:

```python
import soundfile as sf
from tiny_voca.infer import load_model, speak_text

model = load_model("tiny-voca-ar/tiny-voca-ar.pt")
wave, _ = speak_text(model, "اِتَّصِلْ بِي عَلَى هَاتِفِي 0501234567.", voice="M2", speed=1.3)
sf.write("phone.wav", wave.numpy(), 24000)
```

The input must carry full tashkeel. The model refuses bare text with `needs_tashkeel`, because a guessed vowel is a
wrong word. Digits, phone numbers, dates, order ids, and IBANs are spelled out for you.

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

## Next

- A diacritizer, so bare text can reach the model after review.
- The native listening test (gate H4) on both v0.2.0 voices.
- A public v0.2.0 after that test.

## Credits and licence

The model and training code come from tiny-voca by Muhammed Nazeem. Code and weights are Apache-2.0 (see
[LICENSE](LICENSE)). The design notes from the original are in [docs/training.md §15](docs/training.md#15-the-model).
