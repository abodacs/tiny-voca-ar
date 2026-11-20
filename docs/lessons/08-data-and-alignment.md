# Lesson 8: Data, screening and alignment

**Level:** intermediate. **Time:** 40 minutes.

After this lesson, you can:

- Say what the teacher decides for each clip, and why you must log it.
- Read the screening and alignment rejection reports.
- Read an alignment plot and find a bad boundary.
- Say why the data decides the quality more than any flag.

## The data decides the ceiling

A 4.5M model trained on 12 hours copies its data closely. v1 proves it: the student's duration was 0.97 times the
teacher's. The student's WER was even a little lower than the teacher's (0.053 against 0.070), because it averages
away some teacher errors. But it cannot become faster, livelier or more correct than the data on average.

So the order of work for a better voice is: data first, then the recipe, then the model.

## Stage 1: the teacher

Frame 1 of 3: from sources to clips. The yellow pills name the teacher. A pill is provenance: the tool or licence
behind a stage.

```mermaid
flowchart LR
    SRC(["Text sources<br/>6,149 ClArTTS + 1,327 templates<br/>+ written sentences"]) --> T["Teacher renders<br/>each sentence"]
    T --> C["Clips<br/>7,729 judged"]
    P1["SILMA (v1)<br/>clones voice M2"] -. "decision: length from<br/>character count" .-> T
    P2["VoxCPM2 (pilot)<br/>designed 7001 + 7003"] -.-> T
    classDef io fill:#e7f4ec,stroke:#177a45,stroke-width:1.5px,color:#1c3a28;
    classDef box fill:#fffdf8,stroke:#5a4a33,color:#241c12;
    classDef pill fill:#ffe9b0,stroke:#9a7d1c,color:#3d2f08;
    class SRC io
    class T,C box
    class P1,P2 pill
```

### What the teacher decides

For each sentence, the teacher decides many things that you do not see:

| Decision | v1 (SILMA) | Pilot (VoxCPM2, Supertonic 3) |
|---|---|---|
| The voice | Cloned from a reference clip (ASC talent, voice `M2`) | Designed narrator (VoxCPM2) or a fixed style (Supertonic) |
| The length of the clip | From **character** counts (the pace bug) | Read the code before you trust it |
| The text it really reads | Its own ASR transcript of the cut reference | Log it |
| How it handles tashkeel | Reads diacritized text | Unknown for Supertonic: test bare against diacritized |
| Sampling steps and seed | 48 steps, a seed per attempt | Logged per clip |

### The pace bug, as an example of a hidden decision

SILMA sets the clip length from `len(text)`. Python's `len()` counts every haraka. Diacritized text has a median of
1.68 times the characters of bare text. SILMA also cut the 14 s reference to 8 s and re-transcribed it **without**
tashkeel. So the reference rate was in bare characters and the target length in diacritized characters.

Result: the corpus read at 9.3 phones/s. The human narrator of the same sentences reads at 13.5. Every gate passed.
The bug was found only by reading `silma_tts/infer/utils_infer.py` after release.

Rule from the retro (section 4.7): **read the teacher's inference code before you generate, and log every decision
for every clip.** The pilot plan (section 4) makes this a rule: log the duration chosen, the speed, the seed, the
design parameters and phones/s per clip.

### Licence of the teacher's output

The teacher's licence must allow you to train on its output. Read the licence file, not the model card.

- Fish Audio and Higgs TTS 3 forbid distillation. They are banned (E9, pilot D1).
- OmniVoice weights are CC-BY-NC. Out.
- VoxCPM2 is Apache-2.0.
- Supertonic 3 is OpenRAIL-M. A reading of its LICENSE (section 1(e)) counts a model trained on its synthetic output
  as a "Derivative of the Model". A derivative carries the licence's use restrictions. So a student distilled from it
  would not be plain Apache-2.0. This is a reading, not legal advice. It is in the project map as an open decision.

## Stage 2: screening

`scripts/generate_audio.py` checks each clip with three judges:

1. **Whisper** (`large-v3-turbo`, language `ar`) writes what it hears. The **word error rate** (WER) compares it with
   the text. Reject above 0.15.
2. **The vowel judge** (`harakat.vowel_margins`): a phoneme recogniser scores each written vowel against the other
   vowels. Reject when a written vowel scores 1.0 below another one (`--min-vowel-margin -1`).
3. **Digit hear-back**: on phone numbers and order ids, every written digit must come back from Whisper.

A failed clip gets a second attempt with a new seed. Two fails = rejected.

Frame 2 adds the three judges and what they kept in v1:

```mermaid
flowchart LR
    C["Clips<br/>7,729 judged"] --> S{"Screening<br/>3 judges"}
    S -->|"pass 6,179 (79.9%)"| M["manifest.jsonl<br/>mean WER 0.027"]
    S -->|"fail twice 1,550 (20.1%)"| R["review.jsonl"]
    J1["Whisper large-v3-turbo<br/>WER ≤ 0.15"] -.-> S
    J2["Vowel judge<br/>margin ≥ -1"] -.-> S
    J3["Digit hear-back<br/>100% required"] -.-> S
    NB["Most Whisper rejects were<br/>misreadings, not teacher errors.<br/>The gate shapes the corpus."] -.-> S
    classDef box fill:#fffdf8,stroke:#5a4a33,color:#241c12;
    classDef pill fill:#ffe9b0,stroke:#9a7d1c,color:#3d2f08;
    classDef note fill:#fbf7ec,stroke:#8a8a8a,color:#3d3a33;
    class C,M,R box
    class J1,J2,J3 pill
    class NB note
```

### v1 screening result (E3)

| | Count |
|---|---:|
| Accepted | 6,179 clips, 12.12 h, mean WER 0.027 |
| Rejected | 1,550 (20.1%, over the 10% target) |
| Rejected by Whisper | 1,015 |
| Rejected by the vowel judge | 467 |
| Rejected by digits | 67 |
| Rejected by duration | 1 |

Read this table with care. Most Whisper rejections were Whisper misreading Classical vocabulary, not teacher errors.
So the strict WER gate removed some good clips. That costs data. It also shifts the corpus towards words Whisper
knows. This is a **selection bias**: the gate shapes the data, not only cleans it.

### What screening does not check

The v1 screening measured words and vowels. It did not measure:

- Pace (phones per second). The pilot adds this, with a flag below 10 or above 16.
- Loudness (LUFS) and edge silence.
- Naturalness (predicted MOS). The pilot uses UTMOS22 through SpeechMOS (MIT licence).
- Speaker similarity to the reference.
- Shadda, emphatic consonants, and ظ against ذ. The recogniser has no labels for these (lesson 9).

## Stage 3a: features (`tiny_voca.prepare`)

`prepare` turns each accepted clip into one `.pt` file: the waveform, the log-mel spectrogram, pitch, voicing and
energy. It does not read the text. So a front-end change never forces it to run again.

Clips shorter than 32 frames (0.34 s) are refused (`MIN_FRAMES`).

## Stage 3b: alignment (`tiny_voca.annotate`)

The trainer needs the duration of every phoneme in frames. Nobody wrote these down. The **aligner** finds them.

### How the aligner works

The aligner is `facebook/wav2vec2-lv-60-espeak-cv-ft`, a speech recogniser trained to output eSpeak phoneme labels.
It is used only to label data. None of it enters the TTS model.

1. The front end gives the phoneme sequence. A **label map** turns each phoneme into the recogniser's label (for
   example, geminate to single, sˤ to its eSpeak name).
2. **CTC Viterbi alignment** finds the best path of those labels through the recogniser's 20 ms frames. The order is
   fixed by the text. Only the timing is searched.
3. The recogniser fires at the **start** of a phone. Measured: a phone starts about 19 ms before its first frame
   (`onset_offset_seconds = -0.019`, `scripts/calibrate_aligner_timing.py`).
4. Silence comes from signal energy. It goes to the nearest pause-capable token (`<bos>`, `<sp>`, punctuation,
   `<eos>`). Silence under 7 frames (75 ms) stays with the phones. A stop consonant has a short silence inside it.
5. The durations are counted on the 10.7 ms frame grid. They sum to the clip's frame count exactly. Every phoneme
   gets at least one frame.

`train.py` checks the sum. If the durations do not sum to the frame count, it stops with "durations do not sum to
the acoustic frame count".

### Geminates and the aligner

A **geminate** (shadda, like تّ) is one token in this front end: `tː`. The CTC aligner cannot take two equal labels
next to each other without a blank between them, so a doubled token would fail. One long token avoids that. The
recogniser has no geminate label, so it aligns `tː` as a single `t`. The length difference is learned by the model
from the duration, not checked by the aligner.

### Alignment gates (v1, E4)

| Reason | Rejected |
|---|---:|
| `overlong_phone` (one phone over 70 frames) | 84 |
| `weak_alignment` (over 25% of phones weak) | 2 |
| `low_confidence` (mean probability under 0.5) | 3 |
| **Total** | **89 of 6,179 (1.4%)** |

Timing probe: 72% of vowel-to-voiceless boundaries within 2 frames, 96% of fricative-to-vowel boundaries within 2
frames. So boundaries next to a voiceless consonant are the least exact.

`--refine N` can sharpen boundaries with a small classifier trained on these labels (`refine.py`). It moves a
boundary by at most 4 frames. v1 used the CTC durations (`--stage ctc`).

Frame 3 adds features, alignment and the split. This completes the data flow:

```mermaid
flowchart LR
    M["6,179 accepted<br/>clips"] --> F["prepare<br/>features/*.pt"]
    F --> A["annotate<br/>durations per phone"]
    A -->|"89 rejected (1.4%)"| X["overlong 84<br/>weak 2<br/>low conf 3"]
    A -->|"6,090 clean"| S(["5,968 train<br/>+ 122 validation"])
    WP["wav2vec2<br/>eSpeak-label CTC"] -.-> A
    classDef io fill:#e7f4ec,stroke:#177a45,stroke-width:1.5px,color:#1c3a28;
    classDef box fill:#fffdf8,stroke:#5a4a33,color:#241c12;
    classDef pill fill:#ffe9b0,stroke:#9a7d1c,color:#3d2f08;
    class S io
    class M,F,A,X box
    class WP pill
```

## Reading an alignment plot

```bash
PYTHONPATH=src .venvs/teacher/bin/python scripts/plot_alignments.py --annotations <annotations dir> \
  --split validation --per-voice 3 --output work/align-plots
```

![Alignment of لِمَاذَا تَأَخَّرَتِ الطَّائِرَةُ عَنْ مَوْعِدِهَا؟](img/09-alignment.png)

How to read it:

- **Top panel:** the log-mel spectrogram. Each white vertical line is the start of a token. The label above is the
  token. Shaded cyan areas are pause tokens (`sp`, `EOS`).
- **Bottom panel:** grey is the loudness in dB. Red is the pitch the oscillator is trained on. A solid red line is
  measured pitch. A dotted red line is **interpolated** (the tracker said "unvoiced" there, and the curve is filled).

What is right in this example:

- The `sp` after `arati` sits on a dark gap. The loudness dips there. That is a real pause.
- The `EOS` shading starts where the harmonics stop.
- Vowels sit on the bright harmonic stripes. Consonants sit on gaps or noise.

What to look at more closely:

- Between about 0.57 s and 0.83 s the pitch is dotted. That stretch covers `a ʔ a xː`. The `xː` (خّ) is voiceless, so a
  gap is right. But the vowels next to the glottal stop `ʔ` should be voiced. The tracker probably missed **creaky
  voice** there: a rough, low voice that pitch trackers often miss near a glottal stop. This is the effect behind the
  "voiced vowels" fix (lessons 3 and 10).

### Red flags in an alignment plot

| You see | It means |
|---|---|
| A boundary in the middle of a steady vowel | The boundary is off. The model learns a wrong length. |
| A pause shading over bright harmonics | Speech labelled as silence. |
| One phone much wider than its neighbours | `overlong_phone`. Often a teacher stretch or a hesitation. |
| Dotted pitch over a long vowel | The tracker lost the voice. If common, vowels can come out whispered. |
| Many one-frame phones in a row | The aligner gave up and squeezed tokens together (weak alignment). |
| The labels do not match the sound at all | The text and the audio do not match. A teacher error the screening missed. |

## The corpus mix

The corpus is built from fixed shares (`docs/experiments.md`, "Generality"). v1 text: 6,149 ClArTTS sentences, 1,327
templates (numbers, dates, phones), and written sentences. About 80% was Classical book text. The retro asks for
about 50% conversational text for the avatar. The pilot adds course narration (grades 1 to 12) with Latin terms.

A text known limit for the new domain: `phonemize()` drops Latin characters **without an error**. "H2O" or "CPU" in a
sentence is silently lost. The pilot gives each Latin term a bare-Arabic alias. The front-end rule is planned for the
next milestone. Until then, check every Latin term by ear.

## Leakage

`check_leakage()` in `train.py` refuses a validation sentence that is also in training, in any voice. It uses
`text_hash`. Two sentences that differ by one haraka have different hashes. So a near-duplicate can still leak. Keep
the validation sentences far from the training sentences, not only different.

## Where to go next

- Lesson 9 explains the evaluation numbers.
- Lesson 10 is the glitch catalogue.
