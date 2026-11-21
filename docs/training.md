# How training works in this repo

This guide uses Simplified Technical English (ASD-STE100 style). Each sentence
gives one instruction or one fact. Read it top to bottom once. Then run the
commands in the order given.

## The idea in five sentences

The model is a program with 4,500,000 adjustable numbers inside it.
Training changes these numbers until audio made from them sounds like a real
voice.
The model starts with random numbers. Nothing is pre-trained. You train it
from scratch.
The teacher does not teach the model. The teacher makes the audio that the
model learns from.
You do not need to understand the mathematics. You need to run five commands
and watch one number.

## The four stages

Stage 1 makes the data. A teacher program reads text and makes audio clips.
Stage 2 checks each clip. Bad clips are dropped. Only clean clips go on.
Stage 3 trains the model. The model listens to the clips many times.
Stage 4 exports the model. The model becomes a file that runs in a browser.

## Stage 1: make the audio (the teacher)

The teacher is VoxCPM2 (`openbmb/VoxCPM2`). It reads every sentence in two male voices, 7001 and 7003. It runs
on Modal. (The teacher of v0.1.0 was SILMA TTS, with `scripts/generate_audio.py`. Do not use that script for new
data.)

Commands, in this order (`docs/plan-round3.md` gives the full checklist):

```
python3 scripts/preflight_corpus_v2.py launch      # reads data/text/corpus_v2_r3.jsonl; refuses on any failed check
modal run --detach scripts/modal_corpus_v2.py --stage smoke
modal run --detach scripts/modal_corpus_v2.py --stage generate --shards 8
modal run --detach scripts/modal_corpus_v2.py --stage score
```

What it does:
1. It reads one sentence of the corpus text. The text is fully diacritized before this stage.
2. The text contract spells out numbers and dates. Phone numbers become digit groups.
3. The teacher speaks the sentence in each voice. A 0.1 s silence is added before the speech.
4. Whisper listens to the WAV and writes down what it hears.
5. A phoneme recogniser checks each vowel against the written tashkeel.
6. A clip that fails a check is made again with a new seed. A clip that fails
   twice is rejected.
7. The journal file `work/pilot/journal.jsonl` stores one line per clip.

If the run stops, run the same command again. The journal tells the script
where to stop last time. Finished clips are not made again.

Output you keep: `work/pilot/audio/*.flac` and `work/pilot/manifest.jsonl`.

## Stage 2: check the numbers you get

Open `work/pilot/progress.json`. Read these fields:

- `accepted`: clips that passed all checks.
- `rejected`: clips that failed twice.
- `accepted_hours`: total hours of clean audio.
- `mean_wer_accepted`: mean word error rate of accepted clips. A value under
  0.15 is normal.

If more than 10 percent of clips are rejected, stop. Read
`work/pilot/review.jsonl`. Each line names the reason. Fix the text or the
teacher. Do not train on rejected clips.

## Stage 3: train the model

Training runs on Modal, not on the laptop. The laptop has a 6 GB GPU. The
training phase needs more memory than that.

Before training, the audio needs features and phoneme alignments. The laptop
does this for free. Two commands do it:

```
PYTHONPATH=src python3 -m tiny_voca.prepare --inputs work/pilot/manifest.jsonl \
  --output work/pilot/features --split train
PYTHONPATH=src python3 -m tiny_voca.annotate --features work/pilot/features \
  --output work/pilot/annotations --dataset-revision <hash from the annotate log>
```

What they do:
1. The first command converts each WAV into spectrogram frames. A
   spectrogram is a picture of sound.
2. The second command marks the time of each phoneme in each clip. The front
   end supplies the phonemes. The aligner supplies the times.
3. The result is `work/pilot/annotations/train.jsonl`. This file pairs audio
   frames with phonemes.

The features and annotations for Modal go to Volume `tiny-voca-corpus`. Corpus v1 is in the folder
`annotations`. Put corpus v2 in a new folder, for example `annotations-v2`. Do not write over `annotations`.
Note: `scripts/modal_corpus.py` writes only to `annotations`. A corpus-v2 stage that writes to a new folder does
not exist yet.

Then train. Training runs in three phases: warmup, main, adversarial. The
adversarial phase needs the most memory. On Modal, one command does all of it.
The next run (E17) is a fine-tune from v0.1.0:

```
PATH=/home/abdullah/miniconda3/bin:$PATH modal run --detach scripts/modal_train.py \
  --name v2 --annotations annotations-v2 --init-from v1/last.pt --new-data \
  --steps 100000 --cap 3 --budget-id E17
```

- `--name` must be new. The command refuses a name that already has `last.pt`, unless you give `--resume`.
- `--init-from` is a path on Volume `tiny-voca-runs`. The container cannot read the laptop.
- `--new-data` lets the run use new annotations. It also renames the voice slots in order: `F2` becomes 7001,
  `M2` becomes 7003.
- Validation scores 122 clips by default. A v0.1.0 resume needs `--validation-size 32`, because the recipe
  must not change.
- `--learning-rate`, `--weights` and `--gan-start` go to the trainer when you give them.

The command reserves `--cap` USD in the budget ledger before it launches. It
refuses to launch if the total spend would pass the ledger limit (`scripts/budget.py`).

Training writes a checkpoint every 1,000 steps to Modal Volume
`tiny-voca-runs`. A checkpoint is a full copy of the model numbers.

If training stops, continue it:

```
PATH=/home/abdullah/miniconda3/bin:$PATH modal run --detach scripts/modal_train.py --name v2 --resume \
  --annotations annotations-v2 --cap 1 --budget-id E17b
```

Watch the log:
- `loss` must go down over hundreds of steps. A loss that stays flat means
  the model stopped learning.
- `steps/s` tells you the speed. Expect several steps per second on an A10G.
- A loss that shows `nan` means the model broke. Stop. Start from the last
  good checkpoint.

Close the ledger with the real cost after the run:

```
python3 scripts/budget.py done E5 --gpu A10G --seconds <measured> --note "..."
```

For a smoke test on the laptop only, the same trainer runs locally:

```
PYTHONPATH=src python3 -m tiny_voca.train --train work/pilot/annotations/train.jsonl \
  --validation work/pilot/annotations/validation.jsonl --output runs/pilot \
  --steps 300 --batch-frames 3000
```

The laptop runs out of GPU memory in the adversarial phase. Use
`--batch-frames 3000` on the laptop. Modal takes the default 9000.

## Stage 4: export and listen

```
PYTHONPATH=src python3 scripts/export_checkpoint.py --checkpoint runs/pilot/inference.pt \
  --output build/model.onnx
PYTHONPATH=src python3 scripts/check_onnx.py --checkpoint runs/pilot/inference.pt \
  --onnx build/test.onnx --release build/model.onnx
```

Then open the browser demo:

```
cd web/public && python3 -m http.server 8000
```

Open `http://localhost:8000`. Type diacritized Arabic. Press play. The model
speaks. The page serves the v0.1.0 model. A new model needs new assets and a new `VERSION` in
`web/public/worker.js`.

## Stage 5: check the release gates

Measure each voice. Then run the gates:

```
scripts/eval_student.sh work/release/runs/v2/inference.pt v2-7001 7001
PYTHONPATH=src python3 scripts/sound_report.py --eval student=work/evals/student-v2-7001 \
  --eval teacher=<teacher eval folder, same voice> --output work/release/sound_report.json
PYTHONPATH=src python3 scripts/release.py stage --run work/release/runs/v2 --evals work/evals/student-v2-7001 \
  --teacher-evals <teacher eval folder> --h3 work/h3-v2-7001 --h2 <teacher h2 folder> \
  --corpus <corpus stats> --sound work/release/sound_report.json
```

The release stops when a gate fails. The gates are: digits, H3, word error rate, pace, pitch movement, level,
lead silence, and skipped Latin terms. Voice 7003 has its own pace band (13 to 20.5 phones/s).

## What can go wrong

- The laptop runs out of GPU memory in the adversarial phase. Use
  `--batch-frames 3000`. Or train on Modal.
- A loss that jumps to `nan` means the model broke. Stop. Lower the learning
  rate. Start from the last good checkpoint.
- A checkpoint that fails to load has a different front-end fingerprint. The
  front-end version changed. Retrain or use the matching code.
- Audio that sounds robotic after 60,000 steps means too few steps or bad
  data. Check the rejection rate first. Then train longer.

## Words with one meaning each

- **Model**: the 4.5M-parameter program you train.
- **Teacher**: VoxCPM2 for corpus v2 (SILMA TTS for v0.1.0). It makes audio. It never trains.
- **Voice**: a slot in the model. The next model has two male voices, 7001 and 7003.
- **Front end**: the rules that turn Arabic text into phonemes.
- **Checkpoint**: a saved copy of the model numbers.
- **Journal**: the file that records each finished clip.
- **Manifest**: the list of accepted clips for training.
- **Feature**: a spectrogram frame paired with its phonemes.

## Facts about this repo

- v0.1.0 trained from scratch. It does not load any pre-trained weights. The next model starts from v0.1.0.
- A teacher cannot be "continued" into this model. The programs have
  different designs. The teacher makes data. This repo's model learns from that
  data.
- Training uses only Apache-licence-clean audio. `docs/experiments.md`
  records why (row E9).
- v0.1.0 is on Hugging Face, private (`abdullah/tiny-voca-ar`). The corpus-v2 dataset is private too
  (`abdullah/tiny-voca-ar-v2`). Only Abdullah makes a repository public.
