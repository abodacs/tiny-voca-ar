# Testing for free: CPU and browser

Everything here runs on a laptop with no GPU and costs nothing. Sections 1 and 2 work today. Sections 3 to 5 need
a trained checkpoint (v0.1.0 is released, see [experiments.md](experiments.md)).

## 1. The code

```bash
pip install -e . scipy jiwer librosa
PYTHONPATH=src:tests python -m unittest discover -s tests
```

About 200 tests, under a minute. The tests of the browser worker need `node` and are skipped without it. The suite
includes the known-bad gate fixtures (`tests/known_bad/gate_cases.json`) and the release-gate file check.

## 1b. Quality gates on every push

`.github/workflows/quality.yml` runs the suite plus both text gates on the 13 vocalized round-3 files. Run the same
gates locally before pushing (the two bare utility files `question.txt` and `service.txt` predate them):

```bash
mapfile -t FILES < <(find data/text/written_r3 -maxdepth 1 -name '*.txt' \
  ! -name 'question.txt' ! -name 'service.txt' | sort)
python scripts/check_written_r3.py "${FILES[@]}"
python scripts/scan_text_quality.py --strict "${FILES[@]}"
```

`scan_text_quality.py` without `--strict` is a report and always exits 0; `--strict` fails on typo/haraka hits.
Release thresholds live in `scripts/release_gates.json`, not in `scripts/release.py`; corpus thresholds live in
`scripts/score_sheet_v3.json`. A gate change must add or update a known-bad fixture in `tests/known_bad/`.

## 2. Harakat, without any model

The front end turns diacritized text into phonemes. Check a sentence by eye before blaming the voice:

```bash
PYTHONPATH=src python -c "
from tiny_voca.text import phonemize, needs_tashkeel
text = 'كَتَبَ الطَّالِبُ الدَّرْسَ. كُتِبَ الدَّرْسُ.'
print('needs tashkeel:', needs_tashkeel(text))
print(' '.join(phonemize(text).symbols))"
```

Expected:

```
needs tashkeel: False
<bos> k a t a b a <sp> tˤː aː l i b u <sp> dː a r s . k u t i b a <sp> dː a r s . <eos>
```

How to read it: `ː` after a consonant is a shadda, after a vowel a long vowel. `<sp>` is a word boundary. The last
word before a pause is in its pausal form (no final short vowel). A hamzat al-wasl inside a phrase is silent.

If a word is read wrong here, the fault is in the text or in the rules, and no amount of training fixes it. Add
the word to `tests/test_frontend.py` first, then fix `src/tiny_voca/text.py`.

## 3. The model on the CPU (PyTorch)

```bash
python -m tiny_voca.infer --checkpoint runs/NAME/inference.pt \
  --text "مَرْحَبًا! هَذَا نَمُوذَجٌ صَغِيرٌ." --output hello.wav
```

`--voice` is optional and defaults to the checkpoint's first trained voice. Naming a voice the checkpoint does
not have is an error, so `--voice F2` fails on a corpus-v2 checkpoint and `--voice 7001` fails on v0.1.0.
`--device` defaults to `cpu`. Use `--text-file` for long text. Upstream measured about 70 times real time on four
CPU threads for the same network; measure ours with step 4.

## 4. The model on the CPU (ONNX Runtime)

```bash
pip install onnx onnxruntime
python -m tiny_voca.export --checkpoint runs/NAME/inference.pt --output build/test.onnx --external-noise
python -m tiny_voca.export --checkpoint runs/NAME/inference.pt --output build/model.onnx
PYTHONPATH=src python scripts/check_onnx.py --checkpoint runs/NAME/inference.pt --onnx build/test.onnx --release build/model.onnx
```

The script compares the ONNX audio with PyTorch sample by sample, times the release file on the CPU and writes
audio to listen to. `build/model.json` is written next to the model; the browser needs it in step 5.

## 5. The model in the browser

```bash
bash web/fetch_assets.sh --local build/model.onnx build/model.json
cd web/public && python3 -m http.server 8000
```

Open http://localhost:8000. No account, no server-side code: the page downloads Pyodide and ONNX Runtime Web from
a CDN (first visit only, then cached), runs `src/tiny_voca/text.py` as the phonemizer and the ONNX file as the
voice. Nothing typed leaves the machine.

Check, in this order:

1. The status line reaches "ready" and the browser console shows no error.
2. Each example button speaks. "Harakat" reads كَتَبَ, كُتِبَ and كُتُب: three different words must be heard.
3. Text with no tashkeel comes out as bare consonants and sounds broken. That is the current behaviour, on
   purpose: there is no diacritizer in the demo yet, and a broken sound is safer than a confident wrong reading.
4. A Latin-only text gives the message "tiny-voca-ar only reads Arabic for now."

After the weights are on Hugging Face, `bash web/fetch_assets.sh <account>/tiny-voca-ar` fetches them instead of
`--local`.

## What these tests do not tell you

They show that the pipeline runs and that the phonemes are right. Whether the voice is good enough for a client is
decided by the harakat gates H3 and H4 in [experiments.md](experiments.md): measured minimal pairs and a native
listener.
