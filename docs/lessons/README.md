# TTS training course for tiny-voca-ar

This course takes you from beginner to intermediate in TTS training, with this repo as the only example. Every
number comes from a recorded run, the retro, or the code. The aim is the second training run:
you can plan it, watch it, read its charts, find its glitches and explain it.

The lessons use Simplified Technical English (ASD-STE100 style) and the Google developer documentation style: short
sentences, one idea per paragraph, one name for each concept. Each lesson starts with what you can do after it.

## How to use this course

- Read the lessons in order the first time. Each one builds on the one before.
- Keep the [glossary](glossary.md) open. Each term has one meaning.
- Keep the [metrics reference](metrics.md) open during a run. It explains how every training and evaluation number is
  computed, which direction is good, and what can fool it.
- Open the code next to the lesson. File paths are given for every claim.
- Read the concepts section at the end of each lesson for the ideas to keep.
- Use the full Modern Standard Arabic translation at the end of each lesson. It follows the English text, including
  tables and diagram labels, and keeps code, flags and metric names in Latin script. The Arabic concepts appear as
  cards with English headings and short Arabic explanations.
- Lessons 6, 7 and 10 are also references. Come back to them during a run.
- Read lessons 11 and 13 again before every paid run.
- Lessons 14 to 16 cover voice agents, the field around TTS. Read them before you build or judge an agent.

## The lessons

### Beginner: the parts and the words

| # | Lesson | You can then |
|---|---|---|
| 1 | [What text-to-speech is](01-what-tts-is.md) | Name samples, frames, spectrograms, pitch, phonemes, pace, teacher and student |
| 2 | [The pipeline, stage by stage](02-the-pipeline.md) | Name each stage, its files, and what forces a stage to run again |
| 3 | [Inside the model](03-the-model.md) | Follow a sentence through the model, part by part |

### Intermediate: how training works

| # | Lesson | You can then |
|---|---|---|
| 4 | [How training changes the numbers](04-how-learning-works.md) | Explain steps, batches, LR, clipping, teacher forcing, checkpoints, resume and branch |
| 5 | [Every loss, and the adversarial phase](05-losses-and-the-gan.md) | Name each loss and read the GAN's health |
| 6 | [Every option, in one place](06-every-option.md) | Find any flag, its default and its risk |
| 7 | [Reading the training charts](07-reading-charts.md) | Read every v1 chart and spot warnings |
| 8 | [Data, screening and alignment](08-data-and-alignment.md) | Read rejection reports and alignment plots |
| 9 | [Evaluation](09-evaluation.md) | Say what each score can and cannot tell you |

### Towards mastery: debug, run, explain

| # | Lesson | You can then |
|---|---|---|
| 10 | [Debugging and the glitch catalogue](10-debugging-and-glitches.md) | Map any symptom to a stage, a cause and a fix |
| 11 | [Runbook for the second training run](11-second-training-runbook.md) | Make the four decisions, close the code gaps, run and stop |
| 12 | [Explaining your training](12-explaining-your-training.md) | Explain the project, a chart and a run to others |
| 13 | [Gaps, blind spots and unknown unknowns](13-gaps-and-unknown-unknowns.md) | Name the open risks and find new ones |

### The wider field: voice agents

| # | Lesson | You can then |
|---|---|---|
| 14 | [Voice agents and where TTS sits](14-voice-agents.md) | Draw both agent architectures and place this repo on the map |
| 15 | [The conversation loop](15-the-conversation-loop.md) | Name every stage of one spoken turn, and how each breaks |
| 16 | [Evaluating a voice agent](16-evaluating-a-voice-agent.md) | Read an agent eval report and design a small Arabic one |

## The charts

All charts in `img/` are drawn from the real v1 log:

```bash
.venvs/teacher/bin/python scripts/plot_metrics.py --metrics work/release/runs/v1/metrics.jsonl \
  --output docs/lessons/img --gan-start 8000
```

`img/09-alignment.png` comes from `scripts/plot_alignments.py` on the E0 rehearsal annotations.

## What this course does not cover

- The mathematics of attention, the STFT and backpropagation. You do not need them to run and debug this repo.
- Other TTS designs (diffusion, flow matching, codec language models) except where the teachers use them.
- Legal advice. The licence notes are readings of licence files, not legal opinions.

## Sources

`docs/training.md` (training guide and v2 plan), `docs/experiments.md` (register and gates),
`docs/archive/retro-2026-11-18-release-v0.1.0.md` (retro), `docs/archive/plan-teacher-pilot.md` (pilot plan), `docs/eval.md ("Listening guide")`
(H4), and the code in `src/tiny_voca/` and `scripts/`.
