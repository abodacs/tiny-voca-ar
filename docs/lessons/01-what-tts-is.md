# Lesson 1: What text-to-speech is

**Level:** beginner. **Time:** 20 minutes.

After this lesson, you can:

- Say what a sample, a frame and a spectrogram are.
- Say what pitch, voicing and energy are.
- Say what the teacher and the student are in this project.

## Sound is a list of numbers

A microphone measures air pressure many times each second. Each measurement is a **sample**. A list of samples is
a **waveform**.

This project uses 24,000 samples each second. This number is the **sample rate** (`sample_rate: 24000` in
`src/tiny_voca/config.py`). One second of audio is 24,000 numbers. Each number is between -1 and 1.

## A frame is a short slice of the waveform

A waveform changes too fast to describe sample by sample. So the model works on short slices. Each slice is a
**frame**.

The step from one frame to the next is the **hop**. In this project, the hop is 256 samples (`hop: 256`).

- 256 samples at 24,000 samples per second = 10.7 milliseconds.
- So there are about 94 frames in one second of audio.

The model makes one set of predictions for each frame. When you read "frames" in a log, think "units of 10.7 ms".

## A spectrogram is a picture of sound

A **spectrogram** shows which frequencies are loud at each moment.

- The horizontal axis is time (frames).
- The vertical axis is frequency (low at the bottom, high at the top).
- The colour is loudness. Bright means loud.

The tool that makes a spectrogram is the **STFT** (short-time Fourier transform). It cuts the waveform into frames
and measures the frequencies in each frame. This project uses a window of 1,024 samples (`n_fft: 1024`).

### The mel scale

People hear the difference between 100 Hz and 200 Hz clearly. They hear the difference between 8,000 Hz and
8,100 Hz badly. The **mel scale** spaces the frequency bands like the ear does: many narrow bands at low
frequencies, few wide bands at high frequencies.

A **mel spectrogram** has 80 bands in this project (`n_mels: 80`). Each band is a **mel bin**. The model compares
its output with the recording in log-mel form. "Log" means the loudness is on a log scale, like decibels.

![A real mel spectrogram from this repo, with phoneme boundaries](img/09-alignment.png)

This is one clip from the E0 rehearsal (`work/e0`). The top panel is the mel spectrogram. The bright horizontal
stripes in vowels are the **harmonics**: multiples of the pitch. The bottom panel shows loudness (grey) and pitch
(red). Lesson 8 explains the white lines and the labels.

## Three things that describe a voice at each frame

| Name | What it is | Unit in this project |
|---|---|---|
| **Pitch** (F0) | How high the voice is. It is the frequency of the vocal folds. | log(F0 / 200 Hz). 200 Hz is `pitch_reference_hz`. |
| **Voicing** | Whether the vocal folds vibrate. Vowels and م ن ل are voiced. س ف ت are voiceless. | yes or no for each frame |
| **Energy** | How loud the frame is. | log energy |

A **semitone** is one step on a piano. 12 semitones double the frequency. The logs report pitch errors in
semitones, because the ear hears pitch in ratios.

Together, the pitch, the durations and the energy of a sentence are its **prosody**. Prosody is the melody and the
rhythm of speech. Most of "this sounds robotic" is prosody.

## Letters are not sounds

The model does not read letters. It reads **phonemes**: the sounds of the language.

- كَتَبَ has 3 letters and 6 phonemes: k a t a b a.
- The **tashkeel** (harakat) decide the vowels. كُتِبَ is k u t i b a. The letters are the same. The sound is
  different.

The **front end** (`src/tiny_voca/text.py`) turns diacritized Arabic into phonemes. It is a set of rules, not a
model. It also marks **stress** (the strong syllable) and turns numbers and dates into words. The phoneme
inventory has 79 symbols (`vocab_size: 79`).

This is why tashkeel matters so much here. The model can only say the vowels that the front end gives it.

## Pace: phones per second

The **pace** of speech is measured in **phones per second**: phonemes spoken, divided by the seconds of speech.
Silence at the start and the end does not count.

| Reader | Phones per second |
|---|---:|
| Human ClArTTS narrator | 13.5 |
| Human ASC talent (eval set) | 11.6 |
| v1 teacher (SILMA) | 9.3 to 9.6 |
| v1 student | 10.0 |
| Target for the next release | 11 to 15 |

You will see this unit in every lesson about quality. It is the number that showed what was wrong with v1.

## Loudness units

- **dBFS** (decibels relative to full scale): 0 dBFS is the loudest possible sample. Speech near -14 dBFS is a normal
  level for these clips.
- **LUFS** (loudness units relative to full scale): loudness as the ear hears it, over a whole clip. Broadcast speech
  is often set to -23 LUFS. The next release plans this as a target.

## What a TTS model does

A TTS model takes phonemes and makes a waveform. It must decide four things:

1. How long each phoneme lasts (the **duration**).
2. The pitch, voicing and energy of each frame.
3. The spectrum of each frame (the colour of the voice).
4. The waveform samples that have that spectrum.

Many systems split step 4 into a separate model, the **vocoder**. This project does not use a neural vocoder.
Lesson 3 explains what it uses instead.

## Teacher and student

This project does not record a person reading 12 hours of text. It uses a large TTS program to make the audio.

- The **teacher** is the large program. In v0.1.0 it was SILMA TTS (150 million parameters). It reads the corpus
  text and makes the training clips. It never trains.
- The **student** is this project's model. It has 4,537,867 parameters. It learns from the teacher's clips.

This method is **distillation**: a big model makes data, and a small model learns to copy it. The student is small
enough to run in a web browser, as an ONNX file of 21.4 MB.

Distillation has one hard rule. **The student can only be as good as the teacher's clips.** If the teacher is slow,
the student is slow. If the teacher misreads a vowel, the student learns the wrong vowel. Lesson 9 shows that v1
copied the teacher's pace exactly (0.97 times the teacher's duration).

## Where to go next

- Lesson 2 shows the full pipeline, stage by stage.
- The [glossary](glossary.md) has every term with one meaning.
