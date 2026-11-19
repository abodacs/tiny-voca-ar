# Lesson 6: Every option, in one place

**Level:** intermediate. **Time:** reference. Read the part you need.

After this lesson, you can:

- Find any flag of the trainer, the annotator, the teacher script and inference.
- Say its default, its v1 value, and when to change it.
- Say which changes are safe in a branch and which need a new run from scratch.

Risk levels in the tables:

- **Safe**: changes speed, logging or safety only.
- **Recipe**: changes what the model learns. Branch with `--init-from`. Test at a few thousand steps first.
- **Breaking**: the old checkpoint cannot be resumed or branched. Train from scratch.

## Trainer: `python3 -m tiny_voca.train`

### Data and output

| Flag | Default | v1 | What it does | When to change | Risk |
|---|---|---|---|---|---|
| `--train` | required | `/corpus/annotations/train.jsonl` | Annotation manifest for training | New corpus | Recipe |
| `--validation` | required | `.../validation.jsonl` | Annotation manifest for validation | New corpus | Recipe |
| `--output` | required | `/root/runs/v1` | Run folder. Must be empty unless `--resume`. | Each new run | Safe |
| `--config` | none (built-in `Config`) | none | JSON `Config` file | Only to change the model shape | Breaking |
| `--device` | `cuda` | `cuda` | Where to train | `cpu` only for tiny tests | Safe |
| `--subset N` | none | none | Train on the first N clips, balanced by voice | Memorisation check (lesson 10) | Safe |
| `--validation-size` | 32 | 32 | Validation clips scored at each save | Raise to 122 for a smoother curve. Costs a few seconds per save. | Safe |
| `--no-preload` | off | off | Read feature files on demand, not all at start | When RAM is short | Safe |
| `--recorded-voicing` | off | off | Use the pitch tracker's voicing as it is | Almost never. Off fixes whispered vowels. | Recipe |

### Length and batch

| Flag | Default | v1 | What it does | When to change | Risk |
|---|---|---|---|---|---|
| `--steps` | 100,000 | 100,000 (stopped at 79,955) | Total step count. With `--init-from`, it counts from the old step. | Set from the plateau rule (lesson 11) | Safe |
| `--batch-frames` | 9,000 | 9,000 | Padded frames per batch | 3,000 on the 6 GB laptop | Recipe (small effect) |
| `--max-batch` | 32 | 32 | Most clips per batch | Rarely | Recipe (small effect) |

### Optimizer and schedule

| Flag | Default | v1 | What it does | When to change | Risk |
|---|---|---|---|---|---|
| `--learning-rate` | 3e-4 | 3e-4 | Peak step size | Lower (1e-4) for a fine-tune or after a `nan` | Recipe |
| `--warmup` | 1,000 | 1,000 | Steps of linear LR rise. In a branch, it counts from the branch step. | Keep | Recipe |
| `--lr-half-life` | 100,000 | 100,000 | LR halves every this many steps. It uses the **absolute** step. | Shorter for a short fine-tune | Recipe |
| `--grad-clip` | 10 | 10 | Gradient norm limit | See lesson 7: v1 clipped almost every step | Recipe |
| `--seed` | 20261113 | 20261113 | Random numbers | For a repeat of a run, keep. For a second sample, change. | Safe |

### Loss weights

| Flag | Default | What it does | Risk |
|---|---|---|---|
| `--weights '{"pitch_spread": 4}'` | the `WEIGHTS` table in lesson 5 | Overrides one or more loss weights. Unknown names are refused. | Recipe |

The retro suggests a higher `pitch_spread` weight to move the ratio from 0.90 towards 1.0. Test it as one A/B.

### Teacher forcing

| Flag | Default | v1 | What it does | Risk |
|---|---|---|---|---|
| `--teacher-hold` | 3,000 | 3,000 | Steps with 100% recorded prosody | Recipe |
| `--teacher-ramp` | 7,000 | 7,000 | Steps from 100% down to the final share | Recipe |
| `--teacher-final` | 0.0 | 0.0 | Share of clips with recorded prosody after the ramp | Recipe |

In a fine-tune from step 79,955, the schedule is already past the ramp. The decoder sees only its own prosody from
the first step. That is what you want.

### Adversarial phase

| Flag | Default | v1 | What it does | When to change | Risk |
|---|---|---|---|---|---|
| `--gan-start` | 8,000 | 8,000 | First step with critics | Keep | Recipe |
| `--gan-ratio` | 0.7 | 0.7 | Adversarial gradient as a share of the spectral gradient | Lower (0.5) if artefacts appear. Higher for more texture. | Recipe |
| `--gan-ramp` | 3,000 | 3,000 | Steps for the ratio to rise from 0 | Keep | Recipe |
| `--feature-matching` | 30 | 30 | Feature matching weight inside the adversarial term | Rarely | Recipe |
| `--gan-scale-max` | 2,000 | 2,000 | Upper limit of `gan_scale` | Rarely. v1 peaked near 30. | Recipe |
| `--crop-samples` | 8,192 | 8,192 | Samples per critic window (0.34 s) | Smaller for speed | Recipe |
| `--crops` | 2 | 2 | Windows per clip | 1 for speed (retro section 5, item 4) | Recipe |

### Saving, logging and stopping

| Flag | Default | v1 | What it does | Risk |
|---|---|---|---|---|
| `--save-every` | 1,000 | 1,000 | Write `last.pt`, `inference.pt` and run validation | Safe |
| `--keep-every` | 10,000 | 10,000 | Keep a numbered full checkpoint | Safe |
| `--log-every` | 10 | 10 | Write one `metrics.jsonl` row (mean of these steps) | Safe |
| `--max-seconds` | **3,600** | about 20,000 | Stop after this wall time | Safe. **Set it on the laptop**, or a long local run stops after one hour. |
| `--deadline-file` | none | set by Modal | JSON with an absolute deadline. Re-read every 30 s. | Safe |
| `--deadline-margin` | 300 | 300 | Stop this many seconds before the deadline | Safe |
| `--stop-file` | none | none | Stop cleanly when this file appears | Safe |
| `--trackio-space` | empty | empty | Also log to a trackio Space | Safe |

### Continue or branch

| Flag | What it does |
|---|---|
| `--resume last.pt` | Continue the same run. Recipe, data, config and front end must match. |
| `--init-from X.pt` | New run from old weights, with a changed recipe. Output folder must be new. |
| `--new-data` | With `--init-from`: allow a different annotation run or front end. Same 79 symbols and same `Config`. |

You cannot use `--resume` and `--init-from` together.

## Modal wrapper: `scripts/modal_train.py`

| Flag | Default | What it does |
|---|---|---|
| `--name` | `v1` | Run folder on Volume `tiny-voca-runs`. **If `<name>/last.pt` exists, it resumes automatically.** |
| `--steps` | 60,000 | Passed to `--steps` |
| `--batch-frames` | 9,000 | Passed through |
| `--max-seconds` | 20,000 | Lowered to fit `--cap` |
| `--cap` | 10.00 | USD reserved in the ledger. The run refuses past 25 USD total. |
| `--budget-id` | `E5` | Ledger row id |
| `--resume` | off | Force resume |
| `--fetch DIR` | none | Copy `metrics.jsonl`, `config.json`, `recipe.json`, `inference.pt` down |

Gaps you must know before the second run:

- The wrapper does **not** pass `--init-from`, `--new-data`, `--weights`, `--learning-rate` or any GAN flag. A
  fine-tune needs a code change first (lesson 11).
- The annotation paths are fixed to `/corpus/annotations/`. A new corpus overwrites or needs a new path.
- Always run it with `modal run --detach`. Without `--detach`, a network drop on the laptop stops the remote run. It
  did on 2026-11-18.

## Annotator: `python3 -m tiny_voca.annotate`

These gates decide which clips enter training. v1 rejected 89 of 6,179 clips (1.4%).

| Flag | Default | Rejects a clip when | v1 rejections |
|---|---|---|---:|
| `--max-weak-phone-fraction` | 0.25 | More than 25% of phones have aligner probability under 0.1 | 2 |
| `--min-token-probability` | 0.5 | The mean aligner probability is under 0.5 | 3 |
| `--max-phone-frames` | 70 | One phone lasts more than 70 frames (0.75 s) | 84 |
| `--min-vowel-voiced` | 0.5 | Under half of vowel frames are voiced | |
| `--min-phones-per-second` | 4 | The clip is slower than 4 phones per second | |
| `--max-phones-per-second` | 30 | The clip is faster than 30 phones per second | |
| `--min-pause-frames` | 7 | Silence shorter than 7 frames (75 ms) stays with the next phone | (not a gate) |

Other flags: `--features`, `--output`, `--dataset-revision` (required, records the data version), `--splits`,
`--limit N` (smoke test, never marked complete), `--resume`, `--refine N` (boundary refinement passes),
`--refine-band 4`, `--stage ctc` or `refined-<n>`.

The rate gate (4 to 30) is very wide. It only catches broken clips. It did not catch the slow teacher (9.3 phones/s).
The pilot plan flags clips outside 10 to 16.

## Teacher script: `scripts/generate_audio.py`

| Flag | Default | What it does |
|---|---|---|
| `--max-wer` | 0.15 | Reject when Whisper's word error rate is above 15% |
| `--min-vowel-margin` | -1.0 | Reject when a written vowel scores this far below another vowel. Caught 3 of 3 misreads, flagged 3 of 89 good clips. |
| `--digit-vowel-margin` | -6.5 | The same floor for phone and order-id clips. Digit words make the judge fire to -5.9 on good audio. |
| `--digit-accuracy-floor` | 1.0 | Reject a digit clip unless Whisper hears every digit |
| `--no-harakat-check` | off | Skip the vowel judge |
| `--steps` | 32 | Teacher sampling steps (SILMA's default is 16). v1 corpus used 48. |
| `--asr-model` | `large-v3-turbo` | Whisper model for screening |
| `--seed` | 20261115 | First seed; a retry uses another |
| `--limit`, `--split`, `--max-seconds` | | Smoke test, split for a TSV, clean stop |

This script is written for SILMA. The pilot teachers (VoxCPM2, Supertonic 3) use
`scripts/modal_teacher_pilot.py`.

## Features: `python3 -m tiny_voca.prepare`

| Flag | Default | What it does |
|---|---|---|
| `--inputs` | required | One or more clip manifests (JSONL) or Parquet shards |
| `--output` | required | Feature folder |
| `--split` | required | `train`, `validation` or `test` |
| `--text-column` | `text` | Which field holds the text |
| `--speaker-column` | `voice_id` | Which field holds the voice name. **Its values must be `F2` or `M2`** (lesson 11). |
| `--config` | none | A `Config` file. The audio fields must match the trainer's. |
| `--resume` | off | Skip clips already done |

## Export: `scripts/export_checkpoint.py` and `python3 -m tiny_voca.export`

| Flag | Default | What it does |
|---|---|---|
| `--checkpoint` | required | An `inference.pt` |
| `--output` | required | The ONNX file |
| `--opset` | 17 | ONNX operator set version (`tiny_voca.export` only) |
| `--external-noise` | off | Noise as an input, for exact comparisons with PyTorch |

Then always run `scripts/check_onnx.py --checkpoint <pt> --onnx <onnx>`. It compares the ONNX audio with the PyTorch
audio (bar: error at most 0.05).

## Inference: `python3 -m tiny_voca.infer`

| Flag | Default | What it does |
|---|---|---|
| `--checkpoint` | required | An `inference.pt` |
| `--text` or `--text-file` | required | Diacritized text. It is split into sentences. |
| `--voice` | **`F2`** | `F2` or `M2`. **Only `M2` is trained in v1. `F2` makes noise.** (retro 4.3) |
| `--speed` | 1 | Divides durations. 1.3 = human pace for v1. Range 0.25 to 4. |
| `--pitch-shift` | 0 | Added to log pitch (0.058 is about 1 semitone) |
| `--pitch-range` | 1 | Scales pitch movement. Range 0 to 3. |
| `--frontend` | from checkpoint | Which phonemizer to use |
| `--allow-frontend-mismatch` | off | Speak although the fingerprint differs. **Do not use for a release.** |

## Model shape: `Config` in `src/tiny_voca/config.py`

Every field here is **Breaking**. A change means a new model from scratch. The feature fields also mean new
features.

| Group | Fields | v1 |
|---|---|---|
| Audio features | `sample_rate`, `hop`, `n_fft`, `n_mels`, `f0_min`, `f0_max` | 24,000, 256, 1,024, 80, 50, 600 |
| Voices | `speakers` | `("F2", "M2")`. Changing names changes the config. |
| Text | `vocab_size` | 79. Must equal the front end's symbol count. |
| Transformer | `channels`, `heads`, `feedforward`, `kernel`, `encoder_layers`, `prosody_layers`, `acoustic_layers`, `dropout`, `predictor_channels` | 192, 4, 640, 7, 4, 2, 5, 0.1, 128 |
| Source-filter head | `synth_fft`, `synth_hop`, `noise_fft`, `noise_hop`, `cep_causal`, `cep_anti`, `noise_cep`, `harmonic_limit` | 512, 128, 256, 64, 80, 16, 32, 0.47 |
| Limits | `max_tokens`, `max_frames` | 512 tokens, 3,000 frames (32 s) |
| Normalisation | `mel_mean`, `mel_scale`, `energy_mean`, `energy_scale`, `pitch_reference_hz` | -5, 5, -4, 2, 200 |

`Config.__post_init__` refuses some bad values (for example, `channels` not divisible by `heads`).

## Where to go next

- Lesson 7 reads the charts that these flags produce.
- Lesson 11 picks the values for the second run.
