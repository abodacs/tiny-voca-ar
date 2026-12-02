# Lesson 11: Runbook for the second training run

**Level:** intermediate to advanced. **Time:** 30 minutes to read. Use it as a checklist on the day.

After this lesson, you can:

- Make the four decisions of the second run, each with a default.
- Name the code gaps that must be closed before the run.
- Run the pre-flight checks, watch the run, and stop it at the right time.

This lesson uses E16 for corpus v2 and E17 for training in the register. It is a plan and checklist, not a record that the second run has happened.

> **Live status and the current plan are in `docs/training.md`.** The status, budget and blockers below are dated 2026-11-25. Several are out of date: round-3 audio exists, the budget changed, and the 47 adjudicated errors are not in the rendered corpus.

## Current status

Status checked on 2026-11-25. The budget snapshot is from 2026-11-24.

- The teacher pilot is finished. Abdullah picked VoxCPM2 with narrators `7001` and `7003`.
- Corpus v2 round 2 exists as private audio: 1,438 accepted clips, 2.26 hours, in `abdullah/tiny-voca-ar-v2`.
- Round-3 text has 5,820 committed rows in `data/text/corpus_v2_r3.jsonl`. It has not been rendered.
- E17 training has not started. H4 native listening has not run.
- The budget cap is 37 USD. Spent is 36.8483 USD, reserved is 0 USD, and free is 0.1517 USD.
- CI exists in `.github/workflows/quality.yml`, but the latest `main` run for `43a138e` is red. The workflow still fails before the text gates; known clean-checkout blockers include missing `pyarrow` and `web/public/assets/config.json`.

## What changes from v1

| | v1 | Second run |
|---|---|---|
| Teacher | SILMA, cloned ASC voice | VoxCPM2, designed narrators `7001` and `7003` |
| Pace | 9.3 phones/s for the teacher | Target 11 to 15 phones/s by default, or 13 to 20.5 phones/s for `7003` |
| Text | 80% Classical | Course narration, Latin terms and conversation, plus the v1 utility kinds |
| Start | From scratch | Fine-tune from v1 by default |
| Gates | Words and vowels | Current support adds pace, pitch spread, RMS speech level, lead silence and skipped-Latin checks. The proposed -23 LUFS and predicted-MOS gates are not implemented. |

## Decision 1: fine-tune or from scratch

**Default: fine-tune from v1** with `--init-from` and `--new-data`.

Why: v1 already knows the Arabic front end, durations and the source-filter head. The retro estimates 15,000 to 25,000 steps for a fine-tune, against about 40,000 steps to the plateau from scratch.

From scratch is the right choice if you change a `Config` field that cannot be carried over, such as model size. Same-count, same-order voice-slot renaming is allowed with `--new-data` (lesson 6, "Breaking").

Risk of a fine-tune: v1's slow pace and ASC timbre are the starting point. The new data must pull them away. Watch `duration_length_ratio` and listen at the first evaluation. The restarted warm-up also makes the first 1,000 steps use a much lower LR than the steady decay value suggests.

Second risk: **forgetting**. The available corpus v2 round-2 audio has 1,438 accepted clips. Round-3 text is not audio yet. Fine-tuning 20,000 steps over a small corpus can overwrite what v1 knows. Default from 2026-11-20: no v1 replay in the mix. Rely on the stop rule and the gates. If `validation_pause_accuracy` falls for two saves in a row, stop early. Mixing v1 clips into the annotations is the fallback.

## Decision 2: which voice slot

`Config.speakers` is now `("7001", "7003")`. The v0.1.0 checkpoint keeps its own `("F2", "M2")` configuration. A fine-tune with `--new-data` maps the slots in order: `F2` becomes `7001`, and `M2` becomes `7003`.

| Option | Start point | Default |
|---|---|---|
| Narrator `7001` | The v1 `F2` embedding, which was untrained for Arabic | **Yes, first slot** |
| Narrator `7003` | The v1 `M2` embedding, which carries the ASC timbre | **Yes, second slot** |

Write the choice in the register. `infer.py` now reads the voices from the checkpoint: it uses `M2` for v0.1.0 and the first voice for other checkpoints. Do not hard-code `F2` in tests or in the site.

## Decision 3: how many steps

With `--init-from`, the step counter continues from the old step. v1 ended at 79,955.

- For 20,000 new steps: `--steps 99955`.
- Warm-up and half-life decay overlap. In a branch from step 79,955, warm-up restarts. At step 80,000 LR is about 2.6% of base, ≈7.9e-6 at base 3e-4. It approaches 57%, ≈1.7e-4, only after the 1,000-step warm-up.
- `--warmup 1000` counts from the branch step. Keep it. The GAN is already on, and the warm-up protects the first steps.
- Teacher forcing is already at 0. The critics are loaded because the old run was past step 8,000.

**Stop rule** from the retro: evaluate every 5,000 steps for a fine-tune. Stop when validation predicted mel improves less than 0.5% over 10,000 steps **and** the gates pass. Do not run to `--steps` by habit.

Cost estimate: 20,000 steps at about 2.4 steps per second is about 2.3 hours on an A10G. At 1.10 USD per hour, times 1.3 for CPU and memory, that is about 3.3 USD. This is an estimate, not a reservation or a completed run.

## The batch on A10G

Decided on 2026-11-20: train on the Modal A10G with the recipe defaults, `--batch-frames 9000 --max-batch 32`. v1 ran the same defaults on the A10G, so the memory comfort is proven. The laptop rehearsal keeps `--batch-frames 3000`.

Do not replace the frame budget with a clip-count batch of 16 or 32 clips. Memory follows the longest clip in the batch, so a batch size that fit once can run out of memory later. Lesson 4 has the argument.

Speed levers, in order:

1. The frame budget already fills the A10G. A bigger batch buys nothing.
2. G8, mixed precision with bf16 autocast and STFT in float32, is the only code lever left. Estimate: it may cut the run from about 2.3 hours to about 1.5, saving about 1.5 USD. Test 300 steps first because a fine-tune changes the numerics.
3. Batch size is not a speed lever on the already-full A10G, and it is not a quality target. At the same step count it does not change the update count. At the same number of training clips or audio budget, it changes updates, epochs and generalization (lesson 4).

## Decision 4: the budget

v0.1.0 spent 22.90 USD. That is historical. The earlier plan used a 35 USD cap and projected about 34.1 USD for the remaining corpus build and training. That plan no longer describes the ledger.

`BUDGET` in `scripts/budget.py` is now 37 USD. As of 2026-11-24:

| Item | USD |
|---|---:|
| Spent | 36.8483 |
| Reserved | 0.0000 |
| Free | 0.1517 |

The planned 0.25 USD batched-engine smoke is refused. Any E17 cap above 0.1517 USD is also refused. Paid rendering and training are blocked until Abdullah raises the budget or funds are released. Do not start E17 under the current ledger.

## Code gaps and their current status

The G numbers are kept from the original runbook so earlier notes still point to the same item.

| # | Original gap | Where | Status now | What remains |
|---|---|---|---|---|
| G1 | The Modal wrapper did not pass fine-tune flags. | `scripts/modal_train.py` | **Closed.** | `--init-from`, `--new-data`, `--annotations`, `--learning-rate`, `--weights`, `--gan-start` and `--validation-size` reach the trainer. |
| G2 | Reusing a name continued an old run. | `scripts/modal_train.py` | **Closed by refusal.** | A used name is refused without `--resume`. A later continuation must pass `--resume` deliberately. |
| G3 | Annotation paths were fixed. | `scripts/modal_train.py` | **Partly closed.** | `--annotations` selects a folder. No Modal stage writes corpus-v2 features and annotations to a new folder yet. |
| G4 | `--init-from` had to be on the Modal volume. | Volume `tiny-voca-runs` | **Closed as a constraint.** | Use a path such as `v1/last.pt` on the runs volume. The container cannot read the laptop. |
| G5 | There were no sound gates in `release.py`. | `scripts/release.py` | **Partly closed.** | Pace, pitch spread, RMS speech level, lead silence and skipped Latin terms are gated. The proposed -23 LUFS and predicted-MOS gates are not implemented. |
| G6 | `phonemize()` dropped Latin without an error. | `src/tiny_voca/text.py` | **Partly closed.** | Many terms and capitalised acronyms are read. Unknown words enter `Phonemized.unknown`; `infer.py` warns, and the release gate blocks unexpected skips. New terms still need a lexicon entry or a tested rule. |
| G7 | `--voice` defaulted to the untrained `F2`. | `src/tiny_voca/infer.py` | **Closed.** | The default is inferred safely from the checkpoint. |
| G8 | There was no mixed precision. | `src/tiny_voca/train.py` | **Open.** | Optional bf16 autocast with STFT in float32. Test at 300 steps. |

G1, G2 and G4 no longer block a Modal fine-tune launch. G3 still blocks preparation of corpus-v2 annotations on Modal. G5 and G6 cover the named release and inference risks only within the scope above. G8 only saves money.

## What is blocked now

1. **Paid work is blocked by the budget.** The free balance is 0.1517 USD.
2. **Round-3 audio does not exist.** Its 5,820 text rows have not been rendered. Round-2 audio is private and remains the only published corpus-v2 audio.
3. **The corpus score sheet is not final.** `score sheet v3.3` still needs to be written and frozen. Its gates must be pre-failed against the existing fixtures in `tests/known_bad/gate_cases.json` after the ق and ص/ط calibration and listening decisions are resolved.
4. **Training annotations are not ready.** No Modal stage writes them to a new folder. Front end v4 also means v3 annotations need a rebuild before E17.
5. **CI is red.** Fix the missing `pyarrow` dependency and the missing browser asset in the CI checkout before treating the pipeline as ready.
6. **H4 is still open.** It must run before a public release. It is not a prerequisite for starting a private training run.
7. **Deferred text adjudication remains open.** The 2026-11-25 review committed 17 corrections and left 47 definite MSA, case and tashkeel errors and 171 policy questions unresolved. Resolve them before the final text is frozen.
8. **E22 ingestion is incomplete.** Entity-row ingestion and keyword evaluation still need to be completed before the corpus is declared ready.
9. **The final text needs a rebuild.** Rebuild `data/text/corpus_v2_r3.jsonl` after the adjudication and E22 work, then rerun the text and leak gates before rendering.

## Pre-flight checklist

Do every item. Write the result next to it. This checklist cannot pass in full today.

1. **Tests pass.** Run `PYTHONPATH=src:tests python3 -m unittest discover -s tests`. Confirm the test count in the output. Do not trust the exit code alone. The last recorded local suite had 235 passing tests, but CI is red for the environment reasons listed above.
2. **The chosen corpus is checked.** Round-2 audio is private and has 1,438 accepted clips. Round-3 text has no audio yet. Before training, confirm the accepted set has median pace inside each voice's band, rejection under 10% or understood reasons, lead silence above 0, and loudness near -23 LUFS. The release script gates RMS speech level, not -23 LUFS. Predicted MOS is report-only. Log the teacher's decisions for every clip.
3. **Annotations are checked.** Rejection should be under about 2%. Look at 6 alignment plots (lesson 8) from different kinds.
4. **The front end is the same everywhere.** The `frontend_fingerprint()` of `src/`, the site's `text.py` and the annotation identity must match. The current front end is v4, so v3 annotations need a rebuild.
5. **Rehearse on the laptop for free.** Run a 300-step branch before you pay for the real one.

   This needs a full checkpoint, either `last.pt` or `step-*.pt`, not `inference.pt`. The laptop has only `inference.pt`, and `--fetch` copies only small files. Copy a full checkpoint from the volume first:

   ```bash
   modal volume ls tiny-voca-runs v1
   modal volume get tiny-voca-runs v1/last.pt work/release/runs/v1/last.pt
   ```

   Then branch for 300 steps. `last.pt` is at step 79,955, so use `--steps 80255`:

   ```bash
   PYTHONPATH=src python3 -m tiny_voca.train --train <v2>/train.jsonl --validation <v2>/validation.jsonl \
     --output runs/v2-rehearsal --init-from work/release/runs/v1/last.pt --new-data \
     --steps 80255 --batch-frames 3000 --max-seconds 1800
   ```

   Confirm that it starts, the first printed line has `"branched": true`, losses are finite, and validation runs at the first save. The laptop needs `--batch-frames 3000` because the GAN is on from the first step.
6. **Budget reserved.** Run `python3 scripts/budget.py check <id> --cap <usd>`. It will refuse any cap above the current free balance.
7. **Detached.** The command starts with `modal run --detach`.

## Watching the run

| When | Look at | Healthy | Action if not |
|---|---|---|---|
| First 100 steps | `loss`, `grad_norm` | Finite. No 10 times jump that stays. | Stop. Lower LR. |
| First save, at 1,000 steps | `validation_*` fields | Present and finite. | Check the validation manifest. |
| Each save | `validation_predicted_mel` | Falls, then flattens. | |
| Each save | `validation_duration_length_ratio` | Near 1.0. | Check the alignment. |
| Each save | `validation_pause_accuracy` | Does not fall for long. | Overfitting: plan to stop earlier. |
| Each save | `gan_scale`, `discriminator` | No spike. Not stuck at 2,000. | Use chart 4 rules. |
| Every 5,000 steps | Fetch and evaluate, as below. | Gates pass; better than v1 by ear. | |

To evaluate a run in the middle, fetch its current `inference.pt`. It is rewritten every 1,000 steps:

```bash
modal run scripts/modal_train.py --name v2 --fetch work/release/runs/v2-at-90k
scripts/eval_student.sh work/release/runs/v2-at-90k/inference.pt v2-90k-7001 7001
scripts/eval_student.sh work/release/runs/v2-at-90k/inference.pt v2-90k-7003 7003
.venvs/teacher/bin/python scripts/plot_metrics.py --metrics work/release/runs/v2-at-90k/metrics.jsonl \
  --output work/release/runs/v2-at-90k/charts
```

To stop early on purpose, the trainer watches `--stop-file`. There is no flag for it in the Modal wrapper today, so the simple way is to set `--max-seconds` to your plan.

## After the run

1. Close the ledger with the scaled seconds printed by the wrapper: `python3 scripts/budget.py done <id> --gpu A10G --seconds <printed-scaled-seconds>`.
2. Run the full evaluation and `scripts/sound_report.py`. Compare with v1, the teacher and the human ASC numbers.
3. Build a listening pack with `scripts/make_listening_pack.py`. Put 10 clips where Abdullah can find them in the morning.
4. Run H4. Abdullah listens before anything is public.
5. Write the register row: question, pass rule, cost and result.
6. Update the project memory and the project map.

## Where to go next

- Lesson 12 explains how to describe the run and its charts to others.
- Lesson 13 covers the gaps and the unknown unknowns.

## Concepts to keep

- **Fine-tune branch.** `--init-from` starts from saved weights, and `--new-data` allows new annotations and voice-slot names. The step counter continues, so plan the absolute target step.
- **Run identity.** A new experiment needs a new `--name`. The launcher refuses a reused name unless you explicitly pass `--resume`.
- **Voice slots.** Slot names come from the checkpoint. A v1 fine-tune maps `F2` to `7001` and `M2` to `7003`, while inference chooses a safe default from the checkpoint.
- **Stop rule.** Evaluate on a schedule and stop when validation improvement flattens and the gates pass. More steps can overfit a small corpus.
- **Budget reservation.** `budget.py check` holds the cap before a paid launch. A reservation is not spend, and the run must be closed later with measured time.
- **Pre-flight.** Free tests, text checks, corpus checks and a laptop rehearsal catch failures before GPU time is spent. A red CI run is a failed pre-flight signal.
- **Checkpoint type.** `inference.pt` is enough to render and evaluate. A full checkpoint such as `last.pt` is required to resume or branch training.
- **Release evidence.** Automatic gates cover only their implemented checks. Predicted MOS, -23 LUFS gating and H4 listening remain separate work, and H4 has not run.

## الترجمة العربية

### الدرس 11: دليل تشغيل التدريب الثاني

**المستوى:** متوسط إلى متقدم. **الوقت:** 30 دقيقة للقراءة. استخدمه كقائمة تحقق في يوم التشغيل.

بعد هذا الدرس، تستطيع:

- اتخاذ القرارات الأربعة للتشغيل الثاني، لكل منها قيمة افتراضية.
- تسمية ثغرات الشفرة التي يجب إغلاقها قبل التشغيل.
- تنفيذ فحص ما قبل التشغيل، ومراقبة التشغيل، وإيقافه في الوقت المناسب.

يستخدم هذا الدرس E16 لمجموعة البيانات الصوتية v2 وE17 للتدريب في السجل. وهو خطة وقائمة تحقق، وليس سجلًا يثبت أن التشغيل الثاني قد حدث.

> **الحالة الحالية والخطة الحالية موجودتان في `docs/training.md`.** الحالة والميزانية والعوائق أدناه بتاريخ 2026-11-25، وبعضها لم يعد صحيحًا.

#### الحالة الحالية

فُحصت الحالة في 2026-11-25. أما صورة الميزانية فتعود إلى 2026-11-24.

- انتهى الاختبار التجريبي للنموذج المعلّم. اختار عبد الله VoxCPM2 بالمؤدّيين الصوتيين `7001` و`7003`.
- توجد مجموعة البيانات الصوتية v2 للجولة الثانية، وهي خاصة: 1,438 مقطعًا مقبولًا، 2.26 ساعة، في `abdullah/tiny-voca-ar-v2`.
- يحتوي نص الجولة الثالثة على 5,820 صفًا مثبتًا في `data/text/corpus_v2_r3.jsonl`. لم يُولَّد له صوت بعد.
- لم يبدأ تدريب E17. ولم تُنفَّذ بوابة الاستماع البشري H4.
- سقف الميزانية 37 USD. المصروف 36.8483 USD، والمحجوز 0 USD، والمتاح 0.1517 USD.
- يوجد CI في `.github/workflows/quality.yml`، لكن آخر تشغيل للفرع `main` عند `43a138e` فاشل. وما زال سير العمل يتوقف قبل بوابات النص؛ ومن العوائق المعروفة لنسخة CI النظيفة اعتماد `pyarrow` المفقود وملف `web/public/assets/config.json` المفقود.

#### ما الذي يتغير عن v1

| | v1 | التشغيل الثاني |
|---|---|---|
| النموذج المعلّم | SILMA، بصوت مستنسخ من ASC | VoxCPM2، بالمؤدّيين الصوتيين المصممين `7001` و`7003` |
| الإيقاع | 9.3 فونيم/ثانية للنموذج المعلّم | الهدف من 11 إلى 15 فونيم/ثانية افتراضيًا، أو من 13 إلى 20.5 فونيم/ثانية للصوت `7003` |
| النص | 80% كلاسيكي | سرد دراسي ومصطلحات لاتينية ومحادثة، بالإضافة إلى أنواع النصوص الوظيفية في v1 |
| البداية | من الصفر | ضبط دقيق من v1 افتراضيًا |
| البوابات | الكلمات والحركات | الدعم الحالي يضيف الإيقاع واتساع ارتفاع الصوت ومستوى RMS للكلام والصمت قبل الكلام وفحص المصطلحات اللاتينية المتخطاة. لم تُنفَّذ بوابة -23 LUFS المقترحة ولا بوابة MOS المتوقعة. |

#### القرار 1: ضبط دقيق أم من الصفر

**الافتراضي: ضبط دقيق من v1** باستخدام `--init-from` و`--new-data`.

السبب: يعرف v1 بالفعل الواجهة الأمامية العربية والمدد ورأس مرشح المصدر. تقدر المراجعة بأثر رجعي أن الضبط الدقيق يحتاج من 15,000 إلى 25,000 خطوة، مقابل نحو 40,000 خطوة للوصول إلى الاستقرار من الصفر.

من الصفر هو الخيار الصحيح إذا غيّرت حقلًا في `Config` لا يمكن نقله، مثل حجم النموذج. ويُسمح بإعادة تسمية الخانات الصوتية بالعدد نفسه والترتيب نفسه باستخدام `--new-data` (الدرس 6، قسم «Breaking»).

خطر الضبط الدقيق: الإيقاع البطيء ولون صوت ASC في v1 هما نقطة البداية. يجب أن تبعدهما البيانات الجديدة. راقب `duration_length_ratio` واستمع عند أول تقييم. كما أن الإحماء الذي يعود إلى البداية يجعل أول 1,000 خطوة تستخدم LR أقل بكثير مما يوحي به مقدار التخفيض المستقر.

الخطر الثاني: **النسيان**. مجموعة البيانات الصوتية المتاحة للجولة الثانية من v2 تحتوي على 1,438 مقطعًا مقبولًا. أما نص الجولة الثالثة فليس صوتًا بعد. قد يمحو الضبط الدقيق لمدة 20,000 خطوة ما يعرفه v1 عندما تكون مجموعة البيانات الصوتية صغيرة. الافتراضي من 2026-11-20: عدم إعادة إدخال عينات v1. اعتمد على قاعدة التوقف والبوابات. إذا انخفضت `validation_pause_accuracy` في نقطتي حفظ متتاليتين، توقف مبكرًا. وإضافة مقاطع v1 إلى ملفات annotations هي الحل البديل.

#### القرار 2: أي خانة صوتية

أصبح `Config.speakers` الآن `("7001", "7003")`. أما نقطة حفظ v0.1.0 فتحتفظ بإعداداتها `("F2", "M2")`. وعند الضبط الدقيق باستخدام `--new-data` تُنقل أسماء الخانات بالترتيب: تصبح `F2` هي `7001`، وتصبح `M2` هي `7003`.

| الخيار | نقطة البداية | الافتراضي |
|---|---|---|
| المؤدّي الصوتي `7001` | تضمين `F2` في v1، الذي لم يدرب على العربية | **نعم، الخانة الأولى** |
| المؤدّي الصوتي `7003` | تضمين `M2` في v1، الذي يحمل لون صوت ASC | **نعم، الخانة الثانية** |

اكتب الاختيار في السجل. يقرأ `infer.py` الأصوات من نقطة الحفظ: يستخدم `M2` للنموذج v0.1.0، وأول صوت لنقاط الحفظ الأخرى. لا تثبّت `F2` في الاختبارات أو في الموقع.

#### القرار 3: كم خطوة

مع `--init-from`، يستمر عدّاد الخطوات من الخطوة القديمة. انتهى v1 عند 79,955.

- لإضافة 20,000 خطوة جديدة: `--steps 99955`.
- يتداخل الإحماء مع تخفيض معدل التعلّم بمعدل نصف العمر. في التفريع من الخطوة 79,955، يعود الإحماء إلى البداية. عند الخطوة 80,000 تكون LR نحو 2.6% من القاعدة، أي ≈7.9e-6 عند قاعدة 3e-4. ولا تقترب من 57%، أي ≈1.7e-4، إلا بعد الإحماء لمدة 1,000 خطوة.
- يحسب `--warmup 1000` من خطوة التفريع. أبقِه. فGAN مفعّل بالفعل، والإحماء يحمي الخطوات الأولى.
- فرض المعلّم مضبوط على 0 بالفعل. والنقاد محملة لأن التشغيل القديم تجاوز الخطوة 8,000.

**قاعدة التوقف** من المراجعة بأثر رجعي: قيّم كل 5,000 خطوة في الضبط الدقيق. توقف عندما يتحسن Mel المتوقع في التحقق بأقل من 0.5% خلال 10,000 خطوة **وتنجح البوابات**. لا تستمر إلى `--steps` لمجرد العادة.

تقدير التكلفة: 20,000 خطوة بسرعة نحو 2.4 خطوة/ثانية تعني نحو 2.3 ساعة على A10G. بسعر 1.10 USD للساعة، مضروبًا في 1.3 لوحدة المعالجة المركزية والذاكرة، تكون التكلفة نحو 3.3 USD. هذا تقدير، وليس حجزًا أو تشغيلًا مكتملًا.

#### الدفعة التدريبية على A10G

قرار 2026-11-20: درب على Modal A10G بالقيم الافتراضية للوصفة، `--batch-frames 9000 --max-batch 32`. استخدم النموذج v1 القيم نفسها على A10G، لذلك مثبت أن الذاكرة تكفي. يحتفظ التدريب التجريبي على الحاسوب المحمول بـ`--batch-frames 3000`.

لا تستبدل ميزانية الإطارات بدفعة بعدد المقاطع، مثل 16 أو 32 مقطعًا. تعتمد الذاكرة على أطول مقطع في الدفعة، لذلك قد تنفد الذاكرة في حجم دفعة نجح سابقًا. يشرح الدرس 4 السبب.

روافع السرعة بالترتيب:

1. ميزانية الإطارات تملأ A10G بالفعل. الدفعة الأكبر لا تضيف شيئًا.
2. G8، الدقة المختلطة باستخدام bf16 autocast وSTFT بدقة float32، هي الرافعة البرمجية الوحيدة المتبقية. قد يخفض الزمن من نحو 2.3 ساعة إلى نحو 1.5 ساعة، ويوفر نحو 1.5 USD. اختبر 300 خطوة أولًا لأن الضبط الدقيق يغير الحسابات.
3. حجم الدفعة ليس رافعة سرعة على A10G الممتلئ بالفعل، وليس هدفًا للجودة. عند العدد نفسه من الخطوات لا يغير عدد التحديثات. وعند العدد نفسه من مقاطع التدريب أو الميزانية الصوتية، يغير التحديثات والدورات والتعميم (الدرس 4).

#### القرار 4: الميزانية

أنفق v0.1.0 مبلغ 22.90 USD. هذه حقيقة تاريخية. استخدمت الخطة السابقة سقف 35 USD وتوقعت نحو 34.1 USD لبقية بناء مجموعة البيانات الصوتية والتدريب. لم تعد هذه الخطة تصف سجل الميزانية.

أصبح `BUDGET` في `scripts/budget.py` الآن 37 USD. وفي 2026-11-24:

| البند | USD |
|---|---:|
| المصروف | 36.8483 |
| المحجوز | 0.0000 |
| المتاح | 0.1517 |

سيُرفض اختبار المحرك المجمّع المخطط له بمبلغ 0.25 USD. كما سيُرفض أي سقف لـE17 أكبر من 0.1517 USD. التوليد المدفوع والتدريب محجوبان إلى أن يرفع عبد الله الميزانية أو تُحرر أموال. لا تبدأ E17 بالسجل الحالي.

#### ثغرات الشفرة وحالتها الحالية

أُبقيت أرقام G من دليل التشغيل الأصلي حتى تشير الملاحظات السابقة إلى البند نفسه.

| # | الثغرة الأصلية | المكان | الحالة الآن | ما تبقى |
|---|---|---|---|---|
| G1 | لم يكن غلاف Modal يمرر خصائص الضبط الدقيق. | `scripts/modal_train.py` | **مغلقة.** | تصل `--init-from` و`--new-data` و`--annotations` و`--learning-rate` و`--weights` و`--gan-start` و`--validation-size` إلى المدرب. |
| G2 | إعادة استخدام الاسم كانت تواصل تشغيلًا قديمًا. | `scripts/modal_train.py` | **مغلقة بالرفض.** | يُرفض الاسم المستخدم من دون `--resume`. ويجب تمرير `--resume` عمدًا لمتابعة تشغيل لاحق. |
| G3 | كانت مسارات annotations ثابتة. | `scripts/modal_train.py` | **مغلقة جزئيًا.** | يختار `--annotations` المجلد. لكن لا توجد مرحلة Modal تكتب خصائص v2 وملفات annotations في مجلد جديد بعد. |
| G4 | كان لا بد أن تكون `--init-from` على وحدة تخزين Modal. | Volume `tiny-voca-runs` | **مغلقة كقيد.** | استخدم مسارًا مثل `v1/last.pt` على وحدة تخزين التشغيلات. لا تستطيع الحاوية قراءة الحاسوب المحمول. |
| G5 | لم تكن هناك بوابات صوتية في `release.py`. | `scripts/release.py` | **مغلقة جزئيًا.** | البوابات هي الإيقاع واتساع ارتفاع الصوت ومستوى RMS للكلام والصمت قبل الكلام والمصطلحات اللاتينية المتخطاة. لم تُنفَّذ بوابة -23 LUFS المقترحة ولا بوابة MOS المتوقعة. |
| G6 | كان `phonemize()` يتجاوز اللاتينية من دون خطأ. | `src/tiny_voca/text.py` | **مغلقة جزئيًا.** | تُقرأ مصطلحات كثيرة واختصارات تبدأ بحروف كبيرة. تدخل الكلمات المجهولة في `Phonemized.unknown`، ويحذر `infer.py`، وتمنع بوابة الإصدار التخطيات غير المتوقعة. المصطلحات الجديدة تحتاج إلى مدخل معجم أو قاعدة مختبرة. |
| G7 | كانت `--voice` تستخدم `F2` غير المدرّبة افتراضيًا. | `src/tiny_voca/infer.py` | **مغلقة.** | يُستنتج الافتراضي بأمان من نقطة الحفظ. |
| G8 | لم تكن هناك دقة مختلطة. | `src/tiny_voca/train.py` | **مفتوحة.** | bf16 autocast اختياري مع STFT بدقة float32. اختبر عند 300 خطوة. |

لم تعد G1 وG2 وG4 تمنع إطلاق ضبط دقيق على Modal. وما زالت G3 تمنع إعداد ملفات annotations الخاصة بـv2 على Modal. وتغطي G5 وG6 مخاطر الإصدار والاستدلال المذكورة ضمن النطاق أعلاه فقط. أما G8 فتوفير المال فقط.

#### ما الذي هو محجوب الآن

1. **العمل المدفوع محجوب بالميزانية.** الرصيد المتاح 0.1517 USD.
2. **صوت الجولة الثالثة غير موجود.** لم يُولَّد صوت لصفوفها النصية البالغة 5,820. وتبقى مجموعة البيانات الصوتية الخاصة بالجولة الثانية هي المنشورة الوحيدة لـv2.
3. **ورقة تقييم مجموعة البيانات ليست نهائية.** لا يزال `score sheet v3.3` يحتاج إلى الكتابة والتجميد. ويجب التأكد مسبقًا من أن بواباتها ترفض مقابل الأمثلة السيئة الموجودة في `tests/known_bad/gate_cases.json` بعد حسم معايرة ق وص/ط وقرارات الاستماع.
4. **ملفات annotations الخاصة بالتدريب ليست جاهزة.** لا توجد مرحلة Modal تكتبها في مجلد جديد. كما أن الواجهة الأمامية v4 تعني أن ملفات annotations v3 تحتاج إلى إعادة بناء قبل E17.
5. **CI فاشل.** أصلح اعتماد `pyarrow` المفقود وأصلح أصول المتصفح المفقودة في نسخة CI قبل اعتبار خط الأنابيب جاهزًا.
6. **البوابة H4 ما زالت مفتوحة.** يجب أن تُنفَّذ قبل إصدار عام. وليست شرطًا مسبقًا لبدء تشغيل تدريب خاص.
7. **عمل التحكيم النصي المؤجل ما زال مفتوحًا.** ثبتت مراجعة 2026-11-25 سبعة عشر تصحيحًا، وتركت 47 خطأً مؤكدًا في الفصحى والإعراب والتشكيل و171 سؤالًا يتعلق بالسياسات دون حسم. احسمها قبل تجميد النص النهائي.
8. **استيعاب E22 غير مكتمل.** لا يزال استيعاب صفوف الكيانات وتقييم الكلمات المفتاحية بحاجة إلى الإكمال قبل اعتبار المجموعة جاهزة.
9. **النص النهائي يحتاج إلى إعادة بناء.** أعد بناء `data/text/corpus_v2_r3.jsonl` بعد عمل التحكيم النصي المؤجل وE22، ثم أعد تشغيل بوابات النص والتسرب قبل التوليد.

#### قائمة فحص ما قبل التشغيل

نفّذ كل بند. اكتب النتيجة بجانبه. لا يمكن أن تجتاز هذه القائمة بالكامل اليوم.

1. **الاختبارات ناجحة.** شغّل `PYTHONPATH=src:tests python3 -m unittest discover -s tests`. تأكد من عدد الاختبارات في المخرجات. لا تعتمد على رمز الخروج وحده. كان آخر تشغيل محلي مسجل قد نجح في 235 اختبارًا، لكن CI فاشل لأسباب البيئة المذكورة أعلاه.
2. **مجموعة البيانات الصوتية المختارة مفحوصة.** صوت الجولة الثانية خاص وفيه 1,438 مقطعًا مقبولًا. أما نص الجولة الثالثة فلا صوت له بعد. قبل التدريب، تأكد من أن المجموعة المقبولة لها إيقاع وسيط داخل نطاق كل صوت، ونسبة رفض أقل من 10% أو أسباب مفهومة، وصمت قبل الكلام أكبر من 0، ومستوى صوت قريب من -23 LUFS. يفحص برنامج الإصدار مستوى RMS للكلام، لا -23 LUFS. أما MOS المتوقع فللعرض فقط. سجّل قرارات النموذج المعلّم لكل مقطع.
3. **ملفات annotations مفحوصة.** يجب أن تكون نسبة الرفض أقل من نحو 2%. انظر إلى 6 مخططات محاذاة (الدرس 8) من أنواع مختلفة.
4. **الواجهة الأمامية نفسها في كل مكان.** يجب أن تتطابق `frontend_fingerprint()` في `src/` و`text.py` في الموقع وهوية annotations. الواجهة الأمامية الحالية هي v4، لذلك تحتاج ملفات annotations v3 إلى إعادة بناء.
5. **تدرّب على الحاسوب المحمول مجانًا.** نفّذ تفريعًا لمدة 300 خطوة قبل الدفع للتشغيل الحقيقي.

   يحتاج هذا إلى نقطة حفظ كاملة، إما `last.pt` أو `step-*.pt`، وليس `inference.pt`. الحاسوب المحمول لديه `inference.pt` فقط، وينسخ `--fetch` الملفات الصغيرة فقط. انسخ نقطة حفظ كاملة من وحدة التخزين أولًا:

   ```bash
   modal volume ls tiny-voca-runs v1
   modal volume get tiny-voca-runs v1/last.pt work/release/runs/v1/last.pt
   ```

   ثم فرّع لمدة 300 خطوة. `last.pt` عند الخطوة 79,955، لذلك استخدم `--steps 80255`:

   ```bash
   PYTHONPATH=src python3 -m tiny_voca.train --train <v2>/train.jsonl --validation <v2>/validation.jsonl \
     --output runs/v2-rehearsal --init-from work/release/runs/v1/last.pt --new-data \
     --steps 80255 --batch-frames 3000 --max-seconds 1800
   ```

   تأكد من أنه يبدأ، وأن السطر المطبوع الأول يحتوي على `"branched": true`، وأن قيم الخسائر منتهية، وأن التحقق يعمل عند أول حفظ. يحتاج الحاسوب المحمول إلى `--batch-frames 3000` لأن GAN مفعّل من الخطوة الأولى.
6. **الميزانية محجوزة.** شغّل `python3 scripts/budget.py check <id> --cap <usd>`. سيرفض أي سقف أكبر من الرصيد المتاح الحالي.
7. **التشغيل منفصل.** يبدأ الأمر بـ`modal run --detach`.

#### مراقبة التشغيل

| متى | ما تراقبه | الحالة السليمة | الإجراء إذا لم تكن سليمة |
|---|---|---|---|
| أول 100 خطوة | `loss` و`grad_norm` | قيم منتهية. لا قفزة تستمر عند 10 أضعاف. | توقف. خفّض LR. |
| أول حفظ، عند 1,000 خطوة | حقول `validation_*` | موجودة ومنتهية. | افحص سجل التحقق. |
| كل حفظ | `validation_predicted_mel` | ينخفض ثم يستقر. | |
| كل حفظ | `validation_duration_length_ratio` | قريب من 1.0. | افحص المحاذاة. |
| كل حفظ | `validation_pause_accuracy` | لا ينخفض مدة طويلة. | فرط ملاءمة: خطط للتوقف مبكرًا. |
| كل حفظ | `gan_scale` و`discriminator` | لا قفزة. ليس عالقًا عند 2,000. | استخدم قواعد المخطط 4. |
| كل 5,000 خطوة | انسخ وقيّم كما هو موضح أدناه. | البوابات ناجحة؛ أفضل من v1 بالسمع. | |

لتقييم تشغيل في منتصفه، انسخ ملف `inference.pt` الحالي. يُعاد كتابته كل 1,000 خطوة:

```bash
modal run scripts/modal_train.py --name v2 --fetch work/release/runs/v2-at-90k
scripts/eval_student.sh work/release/runs/v2-at-90k/inference.pt v2-90k-7001 7001
scripts/eval_student.sh work/release/runs/v2-at-90k/inference.pt v2-90k-7003 7003
.venvs/teacher/bin/python scripts/plot_metrics.py --metrics work/release/runs/v2-at-90k/metrics.jsonl \
  --output work/release/runs/v2-at-90k/charts
```

للتوقف المبكر عمدًا، يراقب المدرب `--stop-file`. لا يوجد خيار له في غلاف Modal اليوم، لذلك الطريقة البسيطة هي ضبط `--max-seconds` على خطتك.

#### بعد التشغيل

1. أغلق سجل الميزانية بالثواني المضروبة التي يطبعها الغلاف: `python3 scripts/budget.py done <id> --gpu A10G --seconds <printed-scaled-seconds>`.
2. شغّل التقييم الكامل و`scripts/sound_report.py`. قارن مع v1 والنموذج المعلّم وأرقام الإنسان في ASC.
3. ابنِ حزمة استماع باستخدام `scripts/make_listening_pack.py`. ضع 10 مقاطع حيث يجدها عبد الله في الصباح.
4. نفّذ H4. يستمع عبد الله قبل نشر أي شيء.
5. اكتب صف السجل: السؤال وقاعدة النجاح والتكلفة والنتيجة.
6. حدّث ذاكرة المشروع وخريطة المشروع.

#### إلى أين تذهب بعد ذلك

- يشرح الدرس 12 كيفية وصف التشغيل ومخططاته للآخرين.
- يعالج الدرس 13 الثغرات والمشكلات غير المتوقعة.

#### المفاهيم التي يجب تذكرها

##### Fine-tune branch

> **تفريع الضبط الدقيق.** تبدأ `--init-from` من أوزان محفوظة، وتسمح `--new-data` بملفات annotations وأسماء خانات جديدة. يستمر عدّاد الخطوات، لذلك خطط للخطوة الهدف المطلقة.

*المفهوم كما تستخدمه الدرس 11*

##### Run identity

> **هوية التشغيل.** يحتاج التجربة الجديدة إلى `--name` جديد. يرفض المُشغّل الاسم المستخدم إلا إذا مررت `--resume` صراحة.

*المفهوم كما تستخدمه الدرس 11*

##### Voice slots

> **الخانات الصوتية.** تأتي أسماء الخانات من نقطة الحفظ. ينقل الضبط الدقيق من v1 `F2` إلى `7001` و`M2` إلى `7003`، بينما يختار الاستدلال افتراضيًا آمنًا من نقطة الحفظ.

*المفهوم كما تستخدمه الدرس 11*

##### Stop rule

> **قاعدة التوقف.** قيّم وفق جدول وتوقف عندما يستقر تحسن التحقق وتنجح البوابات. قد تؤدي خطوات أكثر إلى فرط ملاءمة على ملف صغير.

*المفهوم كما تستخدمه الدرس 11*

##### Budget reservation

> **حجز الميزانية.** يحتفظ `budget.py check` بالسقف قبل الإطلاق المدفوع. الحجز ليس مصروفًا، ويجب إغلاق التشغيل لاحقًا بالزمن المقاس.

*المفهوم كما تستخدمه الدرس 11*

##### Pre-flight

> **فحص ما قبل التشغيل.** تكتشف الاختبارات المجانية وفحوص النص ومجموعة البيانات الصوتية والتدريب التجريبي على الحاسوب المحمول الأعطال قبل صرف وقت على وحدة معالجة الرسومات. وتشغيل CI الفاشل إشارة فشل في فحص ما قبل التشغيل.

*المفهوم كما تستخدمه الدرس 11*

##### Checkpoint type

> **نوع نقطة الحفظ.** تكفي `inference.pt` للتوليد والتقييم. أما نقطة حفظ كاملة مثل `last.pt` فهي مطلوبة لاستئناف التدريب أو تفريعه.

*المفهوم كما تستخدمه الدرس 11*

##### Release evidence

> **دليل الإصدار.** تغطي البوابات التلقائية الفحوص المنفذة فقط. ويبقى العمل على MOS المتوقع وبوابة -23 LUFS والاستماع البشري H4 أعمالًا منفصلة، ولم تُنفَّذ H4 بعد.

*المفهوم كما تستخدمه الدرس 11*
