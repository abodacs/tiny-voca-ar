# Lesson 2: The pipeline, stage by stage

**Level:** beginner. **Time:** 25 minutes.

After this lesson, you can:

- Name the six stages from text to a released model.
- Name the file that each stage writes.
- Say which change forces which stage to run again.

## The stages, one at a time

### Step 1: text becomes clips

The teacher reads each sentence and writes a clip.

```mermaid
flowchart LR
    T[Corpus text<br/>data/text/*.jsonl] --> G[Teacher<br/>scripts/generate_audio.py]
    G --> C[Clips<br/>audio/*.flac]
```

### Step 2: add screening

Each clip is checked before it is kept. Whisper writes down what it hears. A phoneme recogniser checks each vowel.
On phone numbers and order ids, the digits Whisper hears must match the text. A clip that fails is made again with
a new seed. A clip that fails twice is rejected.

```mermaid
flowchart LR
    T[Corpus text] --> G[Teacher]
    G --> C[Clips]
    C --> S{Screening<br/>WER, vowels, digits}
    S -->|pass| M[manifest.jsonl]
    S -->|fail twice| R[review.jsonl]
```

### Step 3: add features and alignment

The trainer cannot read FLAC files fast. So two steps prepare the data first.

- `tiny_voca.prepare` stores each clip as **features**: the waveform, the log-mel spectrogram, the pitch, the
  voicing and the energy.
- `tiny_voca.annotate` adds **annotations**: the phonemes of each clip and the duration of each phoneme in frames.
  An **aligner** (a speech recogniser) finds where each phoneme starts. Lesson 8 explains it.

```mermaid
flowchart LR
    T[Corpus text] --> G[Teacher]
    G --> C[Clips]
    C --> S{Screening}
    S -->|pass| M[manifest.jsonl]
    M --> P[prepare<br/>features/*.pt]
    P --> A[annotate<br/>annotations/train.jsonl]
```

### Step 4: add training and export

The trainer reads the annotations and the features. It writes checkpoints. The export step turns the last
checkpoint into an ONNX file for the browser.

```mermaid
flowchart LR
    T[Corpus text] --> G[Teacher]
    G --> C[Clips]
    C --> S{Screening}
    S -->|pass| M[manifest]
    M --> P[prepare]
    P --> A[annotate]
    A --> TR[train<br/>last.pt, inference.pt]
    TR --> X[export<br/>model.onnx]
```

### Step 5: add evaluation and the release gate

The evaluation step makes audio from the student and scores it. The release script refuses to publish if a gate
fails.

```mermaid
flowchart LR
    T[Corpus text] --> G[Teacher]
    G --> C[Clips]
    C --> S{Screening}
    S -->|pass| M[manifest]
    M --> P[prepare]
    P --> A[annotate]
    A --> TR[train]
    TR --> X[export]
    TR --> E[evaluate<br/>scripts/eval_student.sh]
    E --> RG{release gates<br/>scripts/release.py}
    X --> RG
    RG -->|pass| HF[Hugging Face]
```

## What each stage cost in v0.1.0

| Stage | Where | Cost | Result |
|---|---|---:|---|
| Teacher and screening (E3) | Modal, T4 and L4 | 8.20 USD | 6,179 clips accepted, 12.12 h. 1,550 rejected (20.1%). |
| Features and alignment (E4) | Modal, CPU and T4 | 1.40 USD | 5,968 train + 122 validation clips. 89 rejected (1.4%). |
| Training (E5, E5b) | Modal, A10G | 12.20 USD | 79,955 steps in two legs. |
| Evaluation (E6) | Laptop | 0 USD | WER 0.0532, H3 91 of 92. |
| Release (E7) | Hugging Face | 0.03 USD | `abdullah/tiny-voca-ar` v0.1.0 |

Training was the biggest cost. The teacher was the second biggest. Lesson 11 shows how to make both cheaper.

## Where things live

| Thing | Where | Note |
|---|---|---|
| Corpus text | `data/text/` (git) | `corpus_v1.jsonl`, `teacher_pilot.jsonl` |
| Teacher clips, features, annotations (v1) | Modal Volume `tiny-voca-corpus` | Made on Modal, never uploaded from the laptop |
| Training runs | Modal Volume `tiny-voca-runs`, one folder per `--name` | `last.pt`, `inference.pt`, `step-*.pt`, `metrics.jsonl` |
| Small run files on the laptop | `work/release/runs/<name>/` | Copied with `modal_train.py --fetch` |
| Spend ledger | `experiments/ledger.jsonl` (git) | Written by `scripts/budget.py` |
| Experiment register | `docs/experiments.md` (git) | A row before every paid run, a result after |
| Released model and data | Hugging Face `abdullah/tiny-voca-ar` | Model and dataset repos |
| Browser runtime | `site/public/runtime/` and `web/public/` | Must hold the same `text.py` as the model |

`work/` is git-ignored scratch space. Anything you need to keep goes in git, on Hugging Face, or in the register.

The same places, drawn as containers:

```mermaid
flowchart TB
    subgraph LT["Laptop"]
        TX["Corpus text<br/>data/text/ (git)"]
        WK["Small run files<br/>work/release/runs/"]
        LG["Ledger + register<br/>experiments/, docs/"]
    end
    subgraph MO["Modal volumes"]
        CV["tiny-voca-corpus<br/>clips, features, annotations"]
        RU["tiny-voca-runs<br/>checkpoints, metrics"]
    end
    subgraph HF["Hugging Face"]
        RL["Released model + dataset<br/>abdullah/tiny-voca-ar"]
    end
    subgraph BR["Browser"]
        RT["runtime/<br/>text.py, worker.js, model.onnx"]
    end
    TX -->|"step 1 on Modal"| CV
    CV -->|"step 3"| RU
    RU -->|"--fetch"| WK
    RU -->|"export"| RL
    RL -->|"download"| RT
    classDef box fill:#fffdf8,stroke:#5a4a33,color:#241c12;
    class TX,WK,LG,CV,RU,RL,RT box
    style LT fill:none,stroke:#8a8a8a,stroke-dasharray: 4 4
    style MO fill:none,stroke:#8a8a8a,stroke-dasharray: 4 4
    style HF fill:none,stroke:#8a8a8a,stroke-dasharray: 4 4
    style BR fill:none,stroke:#8a8a8a,stroke-dasharray: 4 4
```

## What corpus v2 changes

Corpus v2 is round 1 of a better dataset: new course text, two designed narrators, and checks that v1 did not run.
The dashed part is in flight, not finished. Round 1 stops at the dataset. Training is E17.

```mermaid
flowchart LR
    OCR["indra force-OCR<br/>MoE + عالم المعرفة PDFs"] --> DI["Diacritise<br/>CATT + flan-t5 + byt5<br/>majority vote"]
    DI --> GN["Render<br/>narrators 7001 + 7003"]
    GN --> NC["New checks<br/>pace, similarity, F0 band,<br/>CER, artifacts"]
    NC --> PB["Publish (private first)<br/>per-take scores in metadata"]
    classDef later fill:#fffdf8,stroke:#5a4a33,color:#241c12,stroke-dasharray: 5 5;
    class OCR,DI,GN,NC,PB later
```

The new checks close three v1 holes. Speaker similarity and the F0 band catch narrator drift. CER catches course
words that Whisper misreads. Artifact checks catch rough endings. Each published row carries its scores, so a
reader can re-filter the data without re-rendering it.

## Where to go next

Each stage writes a **fingerprint**. A fingerprint is a hash (a long hex string) of the settings that made the
output. If a setting changes, the fingerprint changes. The next stage then refuses the old output.

| Fingerprint | Made from | Checked by |
|---|---|---|
| Acoustic fingerprint | Sample rate, hop, FFT size, mel bins, pitch range | `annotate`, `train` |
| Front-end fingerprint | The rules in `text.py` (`frontend_fingerprint()`) | `train`, `infer`, the browser worker |
| Annotation identity | Front end, aligner, settings, source manifests | `train` (`--resume` refuses a different one) |
| Config fingerprint | Every field of `Config` | `train --resume`, `train --init-from` |

This design has one big benefit. **A front-end change does not force you to remake the audio or the features.**
You only run `annotate` again. That step is cheap (E4 cost 1.40 USD in total, and most of that was features).

This design also caught a real bug. In session 13, the browser used front end version 1. The model was trained on
version 2. Plain words sounded fine. Dates and order ids came out as confident wrong words. The fix added a
fingerprint check to `web/public/worker.js` and `site/public/runtime/worker.js`. Lesson 10 has the full story.

## What forces what to run again

| You change | Run again from | Why |
|---|---|---|
| The teacher, the voice or the corpus text | Step 1 (teacher) | The audio is different. |
| A screening threshold | Step 2 | Only the accept list changes. |
| `sample_rate`, `hop`, `n_fft`, `n_mels`, `f0_min`, `f0_max` | Step 3 (prepare) | The features are different. |
| A front-end rule in `text.py` | `annotate` | The phonemes are different. The audio is the same. |
| An aligner setting or gate | `annotate` | The durations are different. |
| A model size field in `Config` | Train from scratch | Old weights do not fit the new shapes. |
| A recipe flag (learning rate, weights, GAN settings) | Train, with `--init-from` | Branch from a checkpoint. Lesson 4 explains branching. |

## Journals: every stage can stop and continue

The teacher and `annotate` write a **journal**: one line for each finished item. If a run stops, you run the same
command again. The stage reads its journal and skips the finished items. This is why a preemption on Modal costs
minutes, not hours.

The trainer does the same thing with checkpoints. Lesson 4 explains `--resume`.

## Where to go next

- Lesson 3 opens the model itself.
- Lesson 8 goes deep into stage 1 to stage 3 (data and alignment).
