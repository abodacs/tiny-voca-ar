# Making a 4.5M TTS speak Arabic: the model was the easy part

A 4.5M-parameter model is small enough to run in a browser tab. [tiny-voca](https://github.com/n4ze3m/tiny-voca) proves that for English. I wanted the same for Arabic.

tiny-voca-ar is that port. It reads fully diacritized Modern Standard Arabic and says every haraka as written. It runs on a CPU or in the browser. Two voices, Apache-2.0, about 43 USD of compute for both releases.

The surprise: the model and the training recipe did not change. The text front end, the teacher, and the screening did. This post covers those three parts, the numbers behind each, and the cost.

## The constraint that shaped everything

Arabic script omits short vowels. Fully diacritized text adds them back.

I made full tashkeel an input requirement. The model must not guess a vowel. A guessed vowel is a wrong word. On bare text the model returns `needs_tashkeel`.

That choice set the release priority: correct harakat first, then voice quality, then generality, then size.

## Part 1: the text front end

tiny-voca uses eSpeak NG and CMUdict. English spelling does not show the vowels, so a dictionary supplies them.

Diacritized Arabic already contains the vowels in the text. I replaced the dictionary with rules over the written harakat. Stress comes from syllable weight. Digits, phone numbers, dates, order ids, and IBANs are spelled out before phonemization.

The rule is simple: never guess. If the text lacks a vowel, stop and ask for it.

## Part 2: the teacher

The student copies the teacher. The teacher sets the quality ceiling.

tiny-voca used Qwen3-TTS 1.7B. I used VoxCPM2 for v0.2.0 and SILMA TTS for v0.1.0. Both are Apache-2.0.

v0.2.0 trained from scratch on 20 hours of accepted VoxCPM2 speech. It has two voice designs, `7001` and `7003`.

Voice `7003` passes every release gate. Voice `7001` misses the harakat gate by one word, 90 of 92. Its teacher scores the same. I accepted that miss on record. The model card lists every number.

## Part 3: the screening

English used Whisper small.en. I used multilingual Whisper, plus a phoneme check on every vowel.

WER alone can hide a wrong vowel inside a correct word. The phoneme check compares each produced vowel with the expected one. This step enforces the priority order from Part 1: a wrong haraka is a defect, not a style choice.

## The result, in numbers

- 20.1 hours of accepted speech for v0.2.0, two voices.
- Predicted naturalness (UTMOS) is about 2.0 of 5. The teacher scores about 2.6.
- The optimized ONNX graph saves 7 to 51 percent of synthesis time, depending on clip length and thread count:

| Time saved on a clip of | Browser (WASM, 1 thread) | CPU, 1 thread | CPU, 4 threads |
|---|---:|---:|---:|
| 5 s | 7% | 16% | 30% |
| 10 s | 10% | 25% | 40% |
| 21 s | 14% | 34% | 51% |

## One more stage: the buzz

The waveform head leaves a buzzy tone on voiced sounds. An optional second stage, a Vocos filter, rebuilds the waveform from its own spectrogram. It needs one more ONNX session, not new TTS weights.

On 20 clips per voice it moves both voices toward their teacher recordings:

| Voice | High-band HNR, TTS only | with the filter | UTMOS, TTS only | with the filter |
|---|---:|---:|---:|---:|
| 7001 | 3.19 dB | 1.20 dB | 2.12 | 3.15 |
| 7003 | 8.21 dB | 5.99 dB | 2.81 | 3.43 |

It costs 25 to 50 percent more synthesis time. The file is 16.7 MB, int8. The filter is apptor's German fine-tune of `charactr/vocos-mel-24khz`, under the MIT licence. It is not Arabic-trained.

I also trained an Arabic fine-tune on 10,828 pairs from this model. My ear rejected it. It ships as `vocos-phase1-experimental.onnx`, for reference only. That was a 3.81 USD lesson in "measure first, then trust the numbers".

## What it costs

Both releases cost 43.43 USD of Modal compute. The experiments around them cost another 16.05 USD.

| Step | v0.1.0 | v0.2.0 |
|---|---:|---:|
| Speech corpus: render, screen, and publish | 8.85 | 9.26 |
| Features and alignment | 1.42 | 2.28 |
| Training | 12.63 | 8.92 |
| **Total (USD)** | **22.90** | **20.53** |
| Accepted speech | 12.1 hours | 20.1 hours |
| Voices | 1 | 2 |

v0.2.0 cost 10 percent less and has 66 percent more speech. Failed runs are included.

## Limits

- Fully diacritized Modern Standard Arabic only. No dialects.
- Two fixed voices. No voice cloning.
- UTMOS about 2.0 of 5, against 2.6 for the teacher.
- The voice-rights question is open. No native speaker has completed the listening test (gate H4).

## What I would do first on a port

1. Write the refusal rule before training. Make the model stop on input it cannot read.
2. Choose the teacher first. It sets the ceiling, not the recipe.
3. Screen per phoneme, not only per word. WER hides wrong vowels.
4. Track cost per accepted hour, not cost per run.
5. Publish the misses. A miss accepted on record is worth more than a hidden one.

## Try it

```bash
pip install "huggingface-hub>=0.34" torch soundfile numpy
hf download abdullah/tiny-voca-ar-v2 --revision v0.2.1 --local-dir tiny-voca-ar
pip install tiny-voca-ar/code/tiny_voca_ar-0.2.1-py3-none-any.whl
tiny-voca-speak --checkpoint tiny-voca-ar/tiny-voca-ar.pt --voice 7003 \
  --text "مَرْحَبًا، أَنَا جَاهِزٌ مَتَى شِئْتَ." --output hello.wav
```

Weights, dataset, and docs: [github.com/abdullah/tiny-voca-ar](https://github.com/abdullah/tiny-voca-ar).

## What's next

A diacritizer, so bare text can reach the model after review. Then the native listening test (gate H4) on both voices.

The model was the easy part. The Arabic was in the text.
