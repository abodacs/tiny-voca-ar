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

Risk describes compatibility, not guaranteed quality. A Safe flag can still be part of the saved recipe, so a resume
must repeat the recipe exactly.

## Trainer: `python3 -m tiny_voca.train`

### Data and output

| Flag | Default | v1 | What it does | When to change | Risk |
|---|---|---|---|---|---|
| `--train` | required | `/corpus/annotations/train.jsonl` | Annotation manifest for training | New corpus | Recipe |
| `--validation` | required | `.../validation.jsonl` | Annotation manifest for validation | New corpus | Recipe |
| `--output` | required | `/root/runs/v1` | Run folder. Must be empty unless `--resume`. | Each new run | Safe |
| `--config` | none (built-in `Config`) | none | JSON `Config` file | Only to change the model shape. A v1 resume needs v1's saved voice names. | Breaking |
| `--device` | `cuda` | `cuda` | Where to train | `cpu` only for tiny tests | Safe |
| `--subset N` | none | none | Train on N clips, balanced by voice | Memorisation check (lesson 10) | Recipe |
| `--validation-size` | 122 | 32 | Validation clips scored at each save | v1 used 32. Keep 122 unless you deliberately change the validation sample. Costs a few seconds per save. | Safe |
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
| `--gan-scale-max` | 2,000 | 2,000 | Upper limit of `gan_scale` | Rarely. v1 peaked near 30 on the smoothed chart. | Recipe |
| `--crop-samples` | 8,192 | 8,192 | Samples per critic window (0.34 s) | Smaller for speed | Recipe |
| `--crops` | 2 | 2 | Windows per clip | 1 for speed (retro section 5, item 4) | Recipe |

### Saving, logging and stopping

| Flag | Default | v1 | What it does | Risk |
|---|---|---|---|---|
| `--save-every` | 1,000 | 1,000 | Write `last.pt`, `inference.pt` and run validation | Safe |
| `--keep-every` | 10,000 | 10,000 | Keep a numbered full checkpoint, including at the GAN boundary | Safe |
| `--log-every` | 10 | 10 | Write one `metrics.jsonl` row (mean of these steps) | Safe |
| `--max-seconds` | **3,600** | about 20,000 | Stop after this wall time | Safe. **Set it on the laptop**, or a long local run stops after one hour. |
| `--deadline-file` | none | set by Modal | JSON with an absolute deadline. Re-read every 30 s. | Safe |
| `--deadline-margin` | 300 | 300 | Stop this many seconds before the deadline | Safe |
| `--stop-file` | none | none | Stop cleanly when this file appears | Safe |
| `--trackio-space` | empty | empty | Also log to a trackio Space | Safe |

### Continue or branch

| Flag | What it does |
|---|---|
| `--resume last.pt` | Continue the same run. Recipe, data, config and front end must match. For v1, the config must keep `("F2", "M2")`. |
| `--init-from X.pt` | New run from old weights, with a changed recipe. The step counter carries over, and the output folder must be new. |
| `--new-data` | With `--init-from`: allow a different annotation run or front end with the same 79 symbols and same model shape. Voice slots may be renamed only when the count and order stay the same, such as `F2`/`M2` to `7001`/`7003`. Every other `Config` field must match. |

You cannot use `--resume` and `--init-from` together. A resume restores the optimizer, critics, sampler and random
state. A branch starts a new run and records where it came from in `recipe.json`.

## Modal wrapper: `scripts/modal_train.py`

| Flag | Default | What it does |
|---|---|---|
| `--name` | `v1` | Run folder on Volume `tiny-voca-runs`. A training launch refuses a reused name if `<name>/last.pt` exists, unless `--resume` is set. |
| `--steps` | 60,000 | Passed to `--steps` |
| `--batch-frames` | 9,000 | Passed through |
| `--max-seconds` | 20,000 | Lowered to fit `--cap` |
| `--cap` | 10.00 | USD reserved in the ledger. The run refuses when spent + reserved + cap would exceed 37 USD. |
| `--budget-id` | `E5` | Ledger row id |
| `--resume` | off | Continue `<name>/last.pt` |
| `--fetch DIR` | none | Copy `metrics.jsonl`, `config.json`, `recipe.json`, `inference.pt` down |
| `--annotations` | `annotations` | Folder on the corpus volume, under `/corpus/` |
| `--init-from` | empty | Path on the runs volume, relative to it, such as `v1/last.pt` |
| `--new-data` | off | With `--init-from`, allow new annotations and the voice-slot rename described above |
| `--learning-rate` | unset (trainer: 3e-4) | Passed to the trainer when given |
| `--weights` | unset | JSON loss-weight overrides. Invalid JSON is refused before the GPU starts. |
| `--gan-start` | unset (trainer: 8,000) | Passed to the trainer when given |
| `--validation-size` | unset (trainer: 122) | Passed to the trainer when given |

The wrapper now passes `--init-from`, `--new-data`, `--annotations`, `--learning-rate`, `--weights`, `--gan-start`
and `--validation-size`. A fine-tune can therefore use a new run name, the corpus-v2 annotations and the v1
checkpoint without editing the wrapper.

Two limits remain. For a run whose Config matches the current defaults, reuse `--name` with `--resume`. The current
wrapper cannot resume v0.1.0 unchanged because it does not pass `--config`; add that pass-through or use another
launcher supplying v1's saved config. Other trainer flags still need a wrapper change. Inside a container, a preemption
restart still resumes from that run's `last.pt` automatically.

Always run it with `modal run --detach`. Without `--detach`, a network drop on the laptop stops the remote run. It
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
| `--min-pause-frames` | 7 | Silence shorter than 7 frames (75 ms) stays with the adjacent phones | (not a gate) |

Other flags: `--features`, `--output` and `--dataset-revision` are required. `--dataset-revision` records the data
version. `--config` is optional, `--device` defaults to `cuda`, and `--splits` defaults to train, validation and test.
`--limit N` is a smoke test and is never marked complete. `--resume` continues an existing compatible annotation
directory. `--refine N` sets boundary-refinement passes, `--refine-band 4` sets their width, and `--stage ctc` or
`refined-<n>` selects the durations used in the final manifests.

The rate gate, 4 to 30, is very wide. It only catches broken clips. It did not catch the slow teacher at 9.3 phones/s.
The pilot plan flags clips outside 10 to 16.

## Teacher script: `scripts/generate_audio.py`

| Flag | Default | What it does |
|---|---|---|
| `--scripts`, `--root`, `--references` | required | Sentence input, output folder and reference-voice folder |
| `--split` | `train` | Split assigned to a TSV input |
| `--max-wer` | 0.15 | Reject when Whisper's word error rate is above 15% |
| `--min-vowel-margin` | -1.0 | Reject when a written vowel scores this far below another vowel. Caught 3 of 3 misreads, flagged 3 of 89 good clips. |
| `--digit-vowel-margin` | -6.5 | The same floor for phone, order-id, OTP and IBAN clips. Digit words make the judge fire to -5.9 on good audio. |
| `--digit-accuracy-floor` | 1.0 | Reject a digit clip unless Whisper hears every digit |
| `--no-harakat-check` | off | Skip the vowel judge |
| `--steps` | 32 | Teacher sampling steps (SILMA's default is 16). v1 corpus used 48. |
| `--asr-model` | `large-v3-turbo` | Whisper model for screening |
| `--seed` | 20261115 | First seed; a retry uses another |
| `--device` | `cuda` | Where generation and screening run |
| `--limit` | none | Only the first N sentences |
| `--max-seconds` | no limit | Stop cleanly; rerun to continue |

This script is written for SILMA. The pilot teachers, VoxCPM2 and Supertonic 3, use
`scripts/modal_teacher_pilot.py`.

## Features: `python3 -m tiny_voca.prepare`

| Flag | Default | What it does |
|---|---|---|
| `--inputs` | required | One or more clip manifests (JSONL) or Parquet shards |
| `--output` | required | Feature folder |
| `--split` | required | `train`, `validation` or `test` |
| `--text-column` | `text` | Which field holds the text |
| `--speaker-column` | `voice_id` | Which field holds the voice name. Current values are `7001` and `7003`; v1 used `F2` and `M2` with its saved config. |
| `--config` | none | A `Config` file. The audio fields must match the trainer's. |
| `--resume` | off | Skip clips already done |

## Export: `scripts/export_checkpoint.py` and `python3 -m tiny_voca.export`

These are two steps. `scripts/export_checkpoint.py` turns a full training checkpoint, such as `last.pt`, into an
`inference.pt`. Then `python3 -m tiny_voca.export` turns that inference checkpoint into ONNX.

| Flag | Default | What it does |
|---|---|---|
| `--checkpoint` | required | A full training checkpoint for `export_checkpoint.py`, or an `inference.pt` for `tiny_voca.export` |
| `--output` | required | The inference checkpoint or ONNX file |
| `--opset` | 17 | ONNX operator set version (`tiny_voca.export` only) |
| `--external-noise` | off | Noise as an input, for exact comparisons with PyTorch (`tiny_voca.export` only) |
| `--optimized` | off | A faster graph with the same audio, inputs, and outputs. Needs opset 16 or later (`tiny_voca.export` only) |

Then always run `scripts/check_onnx.py --checkpoint <pt> --onnx <onnx>`. It compares the ONNX audio with the PyTorch
audio, with a maximum error of 0.05.

## Inference: `python3 -m tiny_voca.infer`

| Flag | Default | What it does |
|---|---|---|
| `--checkpoint` | required | An `inference.pt` |
| `--text` or `--text-file` | required | Diacritized text. It is split into sentences. |
| `--output` | required | Where to write the audio |
| `--voice` | `M2` for v0.1.0; otherwise the first configured speaker (`7001` for the current Config) | One of the checkpoint's voices. The current Config uses `7001` and `7003`. In v1, only `M2` is trained; `F2` makes noise. |
| `--speed` | 1 | Divides durations. 1.3 = human pace for v1. Range 0.25 to 4. |
| `--pitch-shift` | 0 | Added to log pitch (0.058 is about 1 semitone) |
| `--pitch-range` | 1 | Scales pitch movement. Range 0 to 3. |
| `--frontend` | from checkpoint | Which phonemizer to use, unless `TINY_VOCA_FRONTEND` overrides it |
| `--allow-frontend-mismatch` | off | Speak although the fingerprint differs. **Do not use for a release.** |
| `--device` | `cpu` | Where inference runs |

## Model shape: `Config` in `src/tiny_voca/config.py`

Every field below is **Breaking**, except voice-slot names. A name-only change is allowed in a `--new-data` branch
when the number and order of slots stay the same. Every other field must match the checkpoint exactly. Feature fields
also require new features.

| Group | Fields | Current default | v1 |
|---|---|---|---|
| Audio features | `sample_rate`, `hop`, `n_fft`, `n_mels`, `f0_min`, `f0_max` | 24,000, 256, 1,024, 80, 50, 600 | 24,000, 256, 1,024, 80, 50, 600 |
| Voices | `speakers` | `("7001", "7003")` | `("F2", "M2")` |
| Text | `vocab_size` | 79. Must equal the front end's symbol count. | 79 |
| Transformer | `channels`, `heads`, `feedforward`, `kernel`, `encoder_layers`, `prosody_layers`, `acoustic_layers`, `dropout`, `predictor_channels` | 192, 4, 640, 7, 4, 2, 5, 0.1, 128 | 192, 4, 640, 7, 4, 2, 5, 0.1, 128 |
| Source-filter head | `synth_fft`, `synth_hop`, `noise_fft`, `noise_hop`, `cep_causal`, `cep_anti`, `noise_cep`, `harmonic_limit` | 512, 128, 256, 64, 80, 16, 32, 0.47 | 512, 128, 256, 64, 80, 16, 32, 0.47 |
| Limits | `max_tokens`, `max_frames` | 512 tokens, 3,000 frames (32 s) | 512 tokens, 3,000 frames (32 s) |
| Normalisation | `mel_mean`, `mel_scale`, `energy_mean`, `energy_scale`, `pitch_reference_hz` | -5, 5, -4, 2, 200 | -5, 5, -4, 2, 200 |

`Config.__post_init__` refuses some bad values, for example `channels` not divisible by `heads`.

## Where to go next

- Lesson 7 reads the charts that these flags produce.
- Lesson 11 picks the values for the second run.

## Concepts to keep

- **Risk classes.** Safe flags change operational settings, Recipe flags change learning and belong in a branch, and Breaking flags invalidate the checkpoint. The label describes compatibility, not a promise of better audio.
- **Defaults are part of the experiment.** Current defaults include `--validation-size 122` and `Config.speakers = ("7001", "7003")`, while v1 used 32 and `("F2", "M2")`. Record the defaults with the run.
- **Breaking changes.** A different model shape, feature schema or symbol count needs training from scratch. The only config exception in `--new-data` is a same-count, same-order voice-slot rename.
- **Resume versus branch.** Resume restores one run exactly, including optimizer and random state. Branch starts a new run from old weights, carries over the absolute step and records its source.
- **Wrapper guards.** `scripts/modal_train.py` refuses a reused run name unless `--resume` is set and passes the documented fine-tuning options. A container restart may still resume the same launch after preemption.
- **Flags interact.** GAN ratio, ramp, feature matching and scale cap form one balance, while learning rate, warmup and half-life form one schedule. Changing one flag without checking the others is not an independent quality fix.

## الترجمة العربية

### الدرس السادس: كل خيار في مكان واحد

**المستوى:** متوسط. **الوقت:** مرجع. اقرأ القسم الذي تحتاجه.

بعد هذا الدرس، يمكنك:

- العثور على أي خيار في المدرّب أو أداة الوسم الصوتي أو شيفرة النموذج المعلّم أو الاستدلال.
- تحديد قيمته الافتراضية وقيمته في v1 وموعد تغييرها.
- تحديد التغييرات الآمنة في تفريع، والتغييرات التي تتطلب تشغيلًا جديدًا من الصفر.

مستويات المخاطرة في الجداول:

- **آمن**: يغيّر السرعة أو التسجيل أو السلامة فقط.
- **وصفة**: يغيّر ما يتعلمه النموذج. استخدم تفريعًا مع `--init-from`، واختبره لبضع آلاف من الخطوات أولًا.
- **غير متوافق**: لا يمكن استئناف نقطة الحفظ القديمة أو التفريع منها. درّب من الصفر.

تصف المخاطرة مدى التوافق، ولا تضمن جودة الصوت. قد يكون الخيار الآمن جزءًا من الوصفة المحفوظة، لذلك يجب أن
يعيد الاستئناف الوصفة نفسها بدقة.

#### المدرّب: `python3 -m tiny_voca.train`

##### البيانات والمخرجات

| الخيار | الافتراضي | v1 | ما يفعله | موعد التغيير | المخاطرة |
|---|---|---|---|---|---|
| `--train` | مطلوب | `/corpus/annotations/train.jsonl` | ملف الوسوم الصوتية للتدريب | مجموعة بيانات جديدة | وصفة |
| `--validation` | مطلوب | `.../validation.jsonl` | ملف الوسوم الصوتية للتحقق | مجموعة بيانات جديدة | وصفة |
| `--output` | مطلوب | `/root/runs/v1` | مجلد التشغيل. يجب أن يكون فارغًا إلا مع `--resume`. | كل تشغيل جديد | آمن |
| `--config` | لا شيء، أي `Config` المدمج | لا شيء | ملف JSON لإعدادات `Config` | فقط لتغيير شكل النموذج. استئناف v1 يحتاج أسماء الخانات الصوتية المحفوظة فيه. | غير متوافق |
| `--device` | `cuda` | `cuda` | مكان التدريب | `cpu` للاختبارات الصغيرة فقط | آمن |
| `--subset N` | لا شيء | لا شيء | التدريب على N مقطع، موزعة بالتساوي بين الأصوات | اختبار الاستظهار، الدرس العاشر | وصفة |
| `--validation-size` | 122 | 32 | عدد مقاطع التحقق التي تُقيّم عند كل حفظ | استخدمت v1 العدد 32. أبقِ 122 إلا إذا غيّرت عينة التحقق عمدًا. يكلّف بضع ثوانٍ عند كل حفظ. | آمن |
| `--no-preload` | متوقف | متوقف | قراءة ملفات السمات عند الحاجة، لا تحميلها كلها في البداية | عند قصر الذاكرة | آمن |
| `--recorded-voicing` | متوقف | متوقف | استخدام حالة التصويت التي قدّرها متتبّع حدّة الصوت كما هي | نادرًا. إيقافه يعالج نطق حروف العلة بصوت همسي. | وصفة |

##### الطول والدفعة

| الخيار | الافتراضي | v1 | ما يفعله | موعد التغيير | المخاطرة |
|---|---|---|---|---|---|
| `--steps` | 100,000 | 100,000، وتوقف عند 79,955 | العدد الإجمالي للخطوات. مع `--init-from` يُحسب من خطوة التشغيل القديم. | بحسب قاعدة توقف التحسن في الدرس الحادي عشر | آمن |
| `--batch-frames` | 9,000 | 9,000 | الإطارات المحشوة في الدفعة | 3,000 على الحاسوب المحمول ذي الذاكرة 6 GB | وصفة، تأثير صغير |
| `--max-batch` | 32 | 32 | أقصى عدد مقاطع في الدفعة | نادرًا | وصفة، تأثير صغير |

##### المحسّن والجدول الزمني

| الخيار | الافتراضي | v1 | ما يفعله | موعد التغيير | المخاطرة |
|---|---|---|---|---|---|
| `--learning-rate` | 3e-4 | 3e-4 | أقصى حجم خطوة | اخفضه إلى 1e-4 للضبط الدقيق أو بعد ظهور `nan` | وصفة |
| `--warmup` | 1,000 | 1,000 | خطوات الارتفاع الخطي لمعدل التعلّم. في التفريع تُحسب من خطوة التفريع. | اتركه | وصفة |
| `--lr-half-life` | 100,000 | 100,000 | ينخفض معدل التعلّم إلى النصف كل هذا العدد من الخطوات، باستخدام الخطوة **المطلقة**. | اجعله أقصر لضبط دقيق قصير | وصفة |
| `--grad-clip` | 10 | 10 | حد معيار التدرج | راجع الدرس السابع: كانت v1 تقصّ التدرج في كل خطوة تقريبًا | وصفة |
| `--seed` | 20261113 | 20261113 | الأعداد العشوائية | اتركه لتكرار التشغيل، وغيّره لعينة ثانية | آمن |

##### أوزان دوال الخسارة

| الخيار | الافتراضي | ما يفعله | المخاطرة |
|---|---|---|---|
| `--weights '{"pitch_spread": 4}'` | جدول `WEIGHTS` في الدرس الخامس | يستبدل وزن دالة خسارة واحدة أو أكثر. الأسماء المجهولة مرفوضة. | وصفة |

تقترح المراجعة رفع وزن `pitch_spread` لتحريك النسبة من 0.90 نحو 1.0. اختبر ذلك كتجربة A/B واحدة.

##### فرض المعلّم

| الخيار | الافتراضي | v1 | ما يفعله | المخاطرة |
|---|---|---|---|---|
| `--teacher-hold` | 3,000 | 3,000 | خطوات تستخدم النبرة والإيقاع المسجلين بنسبة 100% | وصفة |
| `--teacher-ramp` | 7,000 | 7,000 | خطوات الانتقال من 100% إلى النسبة النهائية | وصفة |
| `--teacher-final` | 0.0 | 0.0 | نسبة المقاطع التي تستخدم النبرة والإيقاع المسجلين بعد الانتقال | وصفة |

في الضبط الدقيق من الخطوة 79,955 يكون الجدول قد تجاوز مرحلة الانتقال بالفعل. يرى فكّ الترميز نبرته وإيقاعه
الخاصين من الخطوة الأولى، وهذا هو المطلوب.

##### المرحلة الخصومية

| الخيار | الافتراضي | v1 | ما يفعله | موعد التغيير | المخاطرة |
|---|---|---|---|---|---|
| `--gan-start` | 8,000 | 8,000 | أول خطوة تستخدم النقاد | اتركه | وصفة |
| `--gan-ratio` | 0.7 | 0.7 | نسبة التدرج الخصومي إلى التدرج الطيفي | اخفضه إلى 0.5 إذا ظهرت تشوهات، وارفعه لملمس أكثر | وصفة |
| `--gan-ramp` | 3,000 | 3,000 | خطوات ارتفاع النسبة من 0 | اتركه | وصفة |
| `--feature-matching` | 30 | 30 | وزن مطابقة الخصائص داخل المصطلح الخصومي | نادرًا | وصفة |
| `--gan-scale-max` | 2,000 | 2,000 | الحد الأعلى لـ`gan_scale` | نادرًا. بلغت v1 نحو 30 في المخطط المُنعَّم. | وصفة |
| `--crop-samples` | 8,192 | 8,192 | عدد العينات في نافذة الناقد، 0.34 ثانية | صغّرها للسرعة | وصفة |
| `--crops` | 2 | 2 | عدد النوافذ لكل مقطع | اجعلها 1 للسرعة، المراجعة القسم 5 البند 4 | وصفة |

##### الحفظ والتسجيل والتوقف

| الخيار | الافتراضي | v1 | ما يفعله | المخاطرة |
|---|---|---|---|---|
| `--save-every` | 1,000 | 1,000 | كتابة `last.pt` و`inference.pt` وتشغيل التحقق | آمن |
| `--keep-every` | 10,000 | 10,000 | الاحتفاظ بنقطة حفظ كاملة مرقمة، بما فيها عند بدء GAN | آمن |
| `--log-every` | 10 | 10 | كتابة صف واحد في `metrics.jsonl`، وهو متوسط هذه الخطوات | آمن |
| `--max-seconds` | **3,600** | نحو 20,000 | التوقف بعد هذا الزمن الفعلي | آمن. **حدده على الحاسوب المحمول**، وإلا توقف التشغيل المحلي الطويل بعد ساعة. |
| `--deadline-file` | لا شيء | يضبطه Modal | ملف JSON يحتوي موعدًا نهائيًا مطلقًا، ويُقرأ كل 30 ثانية | آمن |
| `--deadline-margin` | 300 | 300 | التوقف قبل الموعد النهائي بهذا العدد من الثواني | آمن |
| `--stop-file` | لا شيء | لا شيء | التوقف النظيف عند ظهور هذا الملف | آمن |
| `--trackio-space` | فارغ | فارغ | التسجيل أيضًا في Space على trackio | آمن |

##### الاستئناف أو التفريع

| الخيار | ما يفعله |
|---|---|
| `--resume last.pt` | متابعة التشغيل نفسه. يجب أن تتطابق الوصفة والبيانات والإعدادات والواجهة الأمامية. في v1 يجب أن تبقى الإعدادات على `("F2", "M2")`. |
| `--init-from X.pt` | تشغيل جديد من أوزان قديمة مع وصفة مغيرة. ينتقل عداد الخطوات، ويجب أن يكون مجلد المخرجات جديدًا. |
| `--new-data` | مع `--init-from`: يسمح بتشغيل وسم صوتي آخر أو واجهة أمامية أخرى بالعدد نفسه من الرموز، 79، وشكل النموذج نفسه. يمكن إعادة تسمية الخانات الصوتية فقط إذا بقي عددها وترتيبها كما هما، مثل `F2`/`M2` إلى `7001`/`7003`. ويجب أن يتطابق كل حقل آخر في `Config`. |

لا يمكن استخدام `--resume` و`--init-from` معًا. يستعيد الاستئناف حالة المحسّن والنقاد ومعيّن العينات والحالة
العشوائية. أما التفريع فيبدأ تشغيلًا جديدًا ويسجل مصدره في `recipe.json`.

#### غلاف Modal: `scripts/modal_train.py`

| الخيار | الافتراضي | ما يفعله |
|---|---|---|
| `--name` | `v1` | مجلد التشغيل على Volume باسم `tiny-voca-runs`. يرفض تشغيل التدريب اسمًا مستخدمًا إذا وُجد `<name>/last.pt`، إلا مع `--resume`. |
| `--steps` | 60,000 | يُمرّر إلى `--steps` |
| `--batch-frames` | 9,000 | يُمرّر كما هو |
| `--max-seconds` | 20,000 | يُخفض ليتناسب مع `--cap` |
| `--cap` | 10.00 | مبلغ USD المحجوز في سجل الميزانية. يرفض التشغيل عندما يتجاوز مجموع المنفق والمحجوز و`cap` ميزانية 37 USD. |
| `--budget-id` | `E5` | معرّف صف سجل الميزانية |
| `--resume` | متوقف | متابعة `<name>/last.pt` |
| `--fetch DIR` | لا شيء | تنزيل `metrics.jsonl` و`config.json` و`recipe.json` و`inference.pt` |
| `--annotations` | `annotations` | مجلد الوسوم الصوتية على Volume الخاص بالمجموعة، تحت `/corpus/` |
| `--init-from` | فارغ | مسار على Volume الخاص بالتشغيلات، نسبي إليه، مثل `v1/last.pt` |
| `--new-data` | متوقف | مع `--init-from`، يسمح بوسوم صوتية جديدة وإعادة تسمية الخانات الصوتية الموصوفة أعلاه |
| `--learning-rate` | غير محدد، والمدرّب 3e-4 | يُمرّر إلى المدرّب عند تحديده |
| `--weights` | غير محدد | تجاوزات JSON لأوزان دوال الخسارة. تُرفض صيغة JSON غير الصالحة قبل بدء تشغيل GPU. |
| `--gan-start` | غير محدد، والمدرّب 8,000 | يُمرّر إلى المدرّب عند تحديده |
| `--validation-size` | غير محدد، والمدرّب 122 | يُمرّر إلى المدرّب عند تحديده |

يمرّر الغلاف الآن `--init-from` و`--new-data` و`--annotations` و`--learning-rate` و`--weights` و`--gan-start`
و`--validation-size`. لذلك يمكن تنفيذ ضبط دقيق باسم تشغيل جديد، مع الوسوم الصوتية لـcorpus-v2 ونقطة حفظ v1، دون
تعديل الغلاف.

بقي حدان. عندما تطابق إعدادات التشغيل القيم الافتراضية الحالية، أعد استخدام `--name` مع `--resume`. لا يستطيع الغلاف
الحالي استئناف v0.1.0 دون تعديل لأنه لا يمرّر `--config`؛ أضف تمرير هذا الخيار أو استخدم مشغّلًا آخر يمرّر إعدادات
v1 المحفوظة. وتظل بقية خيارات المدرّب بحاجة إلى تغيير في الغلاف. داخل الحاوية، ما زال إعادة التشغيل بعد الاستباق
تستأنف من `last.pt` للتشغيل نفسه تلقائيًا.

شغّله دائمًا باستخدام `modal run --detach`. بدون `--detach` يؤدي انقطاع الشبكة على الحاسوب المحمول إلى إيقاف
التشغيل البعيد، وقد حدث ذلك في 2026-11-18.

#### أداة الوسم الصوتي: `python3 -m tiny_voca.annotate`

تحدد هذه البوابات المقاطع التي تدخل التدريب. رفضت v1 عددًا 89 من 6,179 مقطعًا، أي 1.4%.

| الخيار | الافتراضي | يرفض المقطع عندما | عدد المرفوضات في v1 |
|---|---|---|---:|
| `--max-weak-phone-fraction` | 0.25 | يكون أكثر من 25% من الأصوات اللغوية باحتمال أقل من 0.1 في أداة المواءمة | 2 |
| `--min-token-probability` | 0.5 | يكون متوسط احتمال أداة المواءمة أقل من 0.5 | 3 |
| `--max-phone-frames` | 70 | يستمر صوت لغوي واحد أكثر من 70 إطارًا، أي 0.75 ثانية | 84 |
| `--min-vowel-voiced` | 0.5 | يكون عدد الإطارات المصوّتة من حروف العلة أقل من النصف | |
| `--min-phones-per-second` | 4 | تكون وتيرة المقطع أبطأ من 4 أصوات لغوية في الثانية | |
| `--max-phones-per-second` | 30 | تكون وتيرة المقطع أسرع من 30 صوتًا لغويًا في الثانية | |
| `--min-pause-frames` | 7 | يبقى السكون الأقصر من 7 إطارات، أي 75 مللي ثانية، مع الأصوات المجاورة | ليست بوابة |

خيارات أخرى: `--features` و`--output` و`--dataset-revision` مطلوبة. يسجّل `--dataset-revision` إصدار البيانات.
أما `--config` فاختياري، و`--device` افتراضيًا `cuda`، و`--splits` افتراضيًا التدريب والتحقق والاختبار. يمثل
`--limit N` اختبارًا صغيرًا ولا يُعلَّم مكتملًا. يستأنف `--resume` مجلد وسم صوتي موجودًا ومتوافقًا. يحدد
`--refine N` عدد مرات تحسين الحدود، ويحدد `--refine-band 4` عرض نطاقها، ويختار `--stage ctc` أو
`refined-<n>` المدد المستخدمة في ملفات الوسوم الصوتية النهائية.

نطاق معدل الكلام من 4 إلى 30 واسع جدًا. لا يكتشف إلا المقاطع المعطوبة، ولم يكتشف النموذج المعلّم البطيء عند 9.3 صوتًا
لغويًا في الثانية. تعلّم خطة التجربة المقاطع خارج النطاق من 10 إلى 16.

#### شيفرة النموذج المعلّم: `scripts/generate_audio.py`

| الخيار | الافتراضي | ما يفعله |
|---|---|---|
| `--scripts` و`--root` و`--references` | مطلوبة | مدخل الجمل ومجلد المخرجات ومجلد الأصوات المرجعية |
| `--split` | `train` | التقسيم المسند إلى مدخل TSV |
| `--max-wer` | 0.15 | الرفض عندما يتجاوز معدل خطأ الكلمات الذي يقيسه Whisper 15% |
| `--min-vowel-margin` | -1.0 | الرفض عندما تكون درجة حرف متحرك مكتوب أقل من حرف آخر بهذه المسافة. اكتشف 3 من 3 أخطاء قراءة، وأشار إلى 3 من 89 مقطعًا جيدًا. |
| `--digit-vowel-margin` | -6.5 | الحد نفسه لمقاطع الهاتف ومعرّف الطلب وOTP وIBAN. تجعل كلمات الأرقام درجة فاحص حروف العلة تصل إلى -5.9 على صوت جيد. |
| `--digit-accuracy-floor` | 1.0 | رفض مقطع الأرقام إلا إذا سمع Whisper كل رقم |
| `--no-harakat-check` | متوقف | تخطي فحص حروف العلة |
| `--steps` | 32 | خطوات أخذ عينات النموذج المعلّم. افتراضي SILMA هو 16، واستخدمت مجموعة v1 العدد 48. |
| `--asr-model` | `large-v3-turbo` | نموذج Whisper المستخدم في الفرز |
| `--seed` | 20261115 | البذرة الأولى، وتستخدم المحاولة التالية بذرة أخرى |
| `--device` | `cuda` | مكان التوليد والفرز |
| `--limit` | لا شيء | الجمل الأولى فقط بعدد N |
| `--max-seconds` | بلا حد | توقف نظيف، ثم أعد التشغيل للمتابعة |

هذه الشيفرة مكتوبة لـSILMA. أما النموذجان المعلّمان في التجربة، VoxCPM2 وSupertonic 3، فيستخدمان
`scripts/modal_teacher_pilot.py`.

#### السمات: `python3 -m tiny_voca.prepare`

| الخيار | الافتراضي | ما يفعله |
|---|---|---|
| `--inputs` | مطلوب | بيان مقاطع واحد أو أكثر، بصيغة JSONL، أو أجزاء Parquet |
| `--output` | مطلوب | مجلد السمات |
| `--split` | مطلوب | `train` أو `validation` أو `test` |
| `--text-column` | `text` | الحقل الذي يحتوي النص |
| `--speaker-column` | `voice_id` | الحقل الذي يحتوي اسم الصوت. القيم الحالية هي `7001` و`7003`، واستخدمت v1 القيمتين `F2` و`M2` مع إعداداتها المحفوظة. |
| `--config` | لا شيء | ملف `Config`. يجب أن تتطابق حقول الصوت مع إعدادات المدرّب. |
| `--resume` | متوقف | تخطي المقاطع المنجزة |

#### التصدير: `scripts/export_checkpoint.py` و`python3 -m tiny_voca.export`

هذه خطوتان. يحوّل `scripts/export_checkpoint.py` نقطة حفظ تدريب كاملة، مثل `last.pt`، إلى `inference.pt`. ثم
يحوّل `python3 -m tiny_voca.export` نقطة حفظ الاستنتاج هذه إلى ONNX.

| الخيار | الافتراضي | ما يفعله |
|---|---|---|
| `--checkpoint` | مطلوب | نقطة حفظ تدريب كاملة لـ`export_checkpoint.py`، أو `inference.pt` لـ`tiny_voca.export` |
| `--output` | مطلوب | نقطة حفظ الاستنتاج أو ملف ONNX |
| `--opset` | 17 | إصدار عمليات ONNX، في `tiny_voca.export` فقط |
| `--external-noise` | متوقف | إدخال الضوضاء كمدخل لمقارنة دقيقة مع PyTorch، في `tiny_voca.export` فقط |
| `--optimized` | متوقف | رسم بياني أسرع بالصوت والمدخلات والمخرجات نفسها. يحتاج إلى opset 16 أو أحدث، في `tiny_voca.export` فقط |

بعد ذلك شغّل دائمًا `scripts/check_onnx.py --checkpoint <pt> --onnx <onnx>`. يقارن صوت ONNX بصوت PyTorch،
بحد أقصى للخطأ قدره 0.05.

#### الاستدلال: `python3 -m tiny_voca.infer`

| الخيار | الافتراضي | ما يفعله |
|---|---|---|
| `--checkpoint` | مطلوب | ملف `inference.pt` |
| `--text` أو `--text-file` | مطلوب | نص مشكول، ويُقسّم إلى جمل |
| `--output` | مطلوب | مكان كتابة الصوت |
| `--voice` | `M2` في v0.1.0، وإلا فأول صوت محدّد في الإعدادات، أي `7001` مع `Config` الحالي | أحد أصوات نقطة الحفظ. تستخدم الإعدادات الحالية `7001` و`7003`. في v1 لا يوجد إلا `M2` مدربًا، أما `F2` فينتج ضوضاء. |
| `--speed` | 1 | يقسم المدد. القيمة 1.3 تعطي وتيرة بشرية في v1. النطاق من 0.25 إلى 4. |
| `--pitch-shift` | 0 | يضاف إلى لوغاريتم حدّة الصوت، و0.058 يساوي نحو نصف نغمة |
| `--pitch-range` | 1 | يضبط مقياس حركة حدّة الصوت. النطاق من 0 إلى 3. |
| `--frontend` | من نقطة الحفظ | أداة تحويل النص إلى أصوات لغوية، إلا إذا تجاوزها المتغير `TINY_VOCA_FRONTEND` |
| `--allow-frontend-mismatch` | متوقف | النطق رغم اختلاف البصمة. **لا تستخدمه في إصدار.** |
| `--device` | `cpu` | مكان تشغيل الاستدلال |

#### شكل النموذج: `Config` في `src/tiny_voca/config.py`

كل حقل أدناه **غير متوافق**، باستثناء أسماء الخانات الصوتية. يُسمح بتغيير الاسم فقط في تفريع مع `--new-data` إذا
بقي عدد الخانات وترتيبها كما هما. ويجب أن يتطابق كل حقل آخر مع نقطة الحفظ بدقة. وتتطلب حقول السمات أيضًا
سمات جديدة.

| المجموعة | الحقول | الافتراضي الحالي | v1 |
|---|---|---|---|
| سمات الصوت | `sample_rate` و`hop` و`n_fft` و`n_mels` و`f0_min` و`f0_max` | 24,000 و256 و1,024 و80 و50 و600 | 24,000 و256 و1,024 و80 و50 و600 |
| الأصوات | `speakers` | `("7001", "7003")` | `("F2", "M2")` |
| النص | `vocab_size` | 79. يجب أن يساوي عدد رموز الواجهة الأمامية. | 79 |
| المحوّل | `channels` و`heads` و`feedforward` و`kernel` و`encoder_layers` و`prosody_layers` و`acoustic_layers` و`dropout` و`predictor_channels` | 192 و4 و640 و7 و4 و2 و5 و0.1 و128 | 192 و4 و640 و7 و4 و2 و5 و0.1 و128 |
| رأس المصدر والمرشّح | `synth_fft` و`synth_hop` و`noise_fft` و`noise_hop` و`cep_causal` و`cep_anti` و`noise_cep` و`harmonic_limit` | 512 و128 و256 و64 و80 و16 و32 و0.47 | 512 و128 و256 و64 و80 و16 و32 و0.47 |
| الحدود | `max_tokens` و`max_frames` | 512 رمزًا و3,000 إطار، أي 32 ثانية | 512 رمزًا و3,000 إطار، أي 32 ثانية |
| التطبيع | `mel_mean` و`mel_scale` و`energy_mean` و`energy_scale` و`pitch_reference_hz` | -5 و5 و-4 و2 و200 | -5 و5 و-4 و2 و200 |

يرفض `Config.__post_init__` بعض القيم غير الصالحة، مثل قيمة `channels` التي لا تقبل القسمة على `heads`.

#### إلى أين تذهب بعد ذلك

- يقرأ الدرس السابع المخططات التي تنتجها هذه الخيارات.
- يختار الدرس الحادي عشر قيم التشغيل الثاني.

#### المفاهيم التي يجب تذكرها

##### Risk classes

> **فئات المخاطرة.** تغيّر الخيارات الآمنة الإعدادات التشغيلية، وتتطلب خيارات الوصفة تفريعًا لأنها تغيّر التعلّم، وتُبطل الخيارات غير المتوافقة نقطة الحفظ. تصف الفئة التوافق، ولا تعد بتحسين الصوت.

*المفهوم كما تستخدمه الدرس 6*

##### Defaults are part of the experiment

> **القيم الافتراضية جزء من التجربة.** تشمل الافتراضيات الحالية `--validation-size 122` و`Config.speakers = ("7001", "7003")`، بينما استخدمت v1 العدد 32 والقيمتين `("F2", "M2")`. سجّل الافتراضيات مع التشغيل.

*المفهوم كما تستخدمه الدرس 6*

##### Breaking changes

> **التغييرات غير المتوافقة.** يحتاج شكل نموذج مختلف أو مخطط سمات مختلف أو عدد رموز مختلف إلى التدريب من الصفر. الاستثناء الوحيد للإعدادات في `--new-data` هو إعادة تسمية الخانات الصوتية بالعدد نفسه والترتيب نفسه.

*المفهوم كما تستخدمه الدرس 6*

##### Resume versus branch

> **الاستئناف مقابل التفريع.** يستعيد الاستئناف تشغيلًا واحدًا بدقة، بما فيه حالة المحسّن والحالة العشوائية. يبدأ التفريع تشغيلًا جديدًا من أوزان قديمة، وينقل الخطوة المطلقة ويسجل مصدره.

*المفهوم كما تستخدمه الدرس 6*

##### Wrapper guards

> **ضوابط الغلاف.** يرفض `scripts/modal_train.py` اسم تشغيل مستخدم إلا مع `--resume`، ويمرّر خيارات الضبط الدقيق الموثقة. قد يستأنف إعادة تشغيل الحاوية الإطلاق نفسه بعد الاستباق.

*المفهوم كما تستخدمه الدرس 6*

##### Flags interact

> **الخيارات تتفاعل.** تشكّل نسبة GAN ومرحلة الارتفاع ومطابقة الخصائص وحد العامل موازنة واحدة، كما يشكّل معدل التعلّم والإحماء ونصف العمر جدولًا واحدًا. تغيير خيار واحد دون فحص البقية ليس إصلاحًا مستقلًا للجودة.

*المفهوم كما تستخدمه الدرس 6*
