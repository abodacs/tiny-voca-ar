# Lesson 4: How training changes the numbers

**Level:** beginner to intermediate. **Time:** 35 minutes.

After this lesson, you can:

- Say what one training step does.
- Say what the learning rate, the batch, warm-up and gradient clipping do in this repo.
- Say the difference between `--resume` and `--init-from`.
- Say what overfitting is and how to see it.

The code is `src/tiny_voca/train.py`. The v1 recipe is `work/release/runs/v1/recipe.json`.

## One training step

A **step** is one optimizer update of the training system: the inference model plus the auxiliary mel head. From
`--gan-start` onward, it also performs one critic update. The inference model has 4,537,867 parameters. Each step
does five things:

1. Take a **batch**: a group of clips.
2. Run the model on the batch. This is the **forward pass**. The model predicts durations, prosody and a waveform.
3. Compare each prediction with its target. Each comparison gives a number, a **loss**. Lower is better. The
   **total loss** is the weighted sum of all losses (lesson 5).
4. Compute the **gradient**: for each parameter, which direction makes the total loss smaller, and how strongly.
   This is the **backward pass** (backpropagation).
5. Move each parameter a small distance in that direction. The **optimizer** does this.

Then the next step starts with a new batch. v1 did 79,955 steps.

## The batch: a frame budget, not a clip count

Clips have different lengths. To fill the GPU well, this repo does not use a fixed number of clips per batch. It
uses a **frame budget**: `--batch-frames 9000` padded frames, and at most `--max-batch 32` clips.

**Padding** is the empty space added so that all clips in a batch have the same length. The **bucket sampler**
(`BucketSampler` in `data.py`) groups clips of similar length, so there is little padding.

Measured on v1: a median batch had 12 clips and 8,144 real frames. That is 87 seconds of audio for each step.

The batch size is also the main lever for GPU memory. The laptop (6 GB) runs out of memory in the adversarial
phase at 9,000. Use `--batch-frames 3000` on the laptop.

### Why batch size is mainly a speed and memory control

Batch size is primarily a speed and memory control, but it is not quality-neutral in every experiment. At the
same step count, the number of updates is the same. At the same number of training clips or the same audio
budget, a smaller batch gives more updates and more epochs. It also changes gradient noise and overfitting risk.
State the training budget when comparing runs.

Two limits decide the batch size here:

- **Memory follows the longest clip in the batch, not the clip count.** A fixed batch of 32 clips can fit on a
  batch of short clips and run out of memory on the next batch of long clips. The frame budget makes memory
  predictable: 9,000 padded frames on the A10G, 3,000 on the laptop.
- **More epochs raise the overfit risk** that charts 2 and 6 show for v1. v1 heard each clip about 165 times;
  a half-size batch would make that 330 at the same audio budget.

Choose `--batch-frames` first for the GPU you have. If you compare quality, hold the training budget fixed and
report the update count and epochs as well.

### What an epoch is here

An **epoch** is one pass over all the training data. The sampler in this repo draws clips **with replacement**, so
the epoch is not exact. It is an estimate:

- v1 had 11.67 h of training audio. That is about 3.94 million frames.
- One step used about 8,144 frames. So one epoch is about 480 steps.
- 79,955 steps is about **165 epochs**. The model heard each clip about 165 times.

## The optimizer: AdamW

The optimizer is **AdamW** (`torch.optim.AdamW`). It keeps a running average of each parameter's gradient
(momentum) and of its size. So each parameter gets its own step size.

| Setting | v1 value | Meaning |
|---|---|---|
| `betas` | (0.8, 0.99) | How long the running averages remember. These are the usual values for GAN vocoders. |
| `weight_decay` | 0.01 | Pulls every weight a little towards zero. A mild guard against overfitting. |

These are set in code, not by a flag.

## The learning rate

The **learning rate** (LR) is the size of each step. Too high: the loss jumps or becomes `nan`. Too low: the model
learns slowly.

The schedule (`learning_rate()` in `train.py`) has two parts:

1. **Warm-up.** The LR rises in a straight line from 0 towards `--learning-rate 3e-4` over `--warmup 1000` steps.
   A new model has random weights and large gradients. Small first steps keep it stable.
2. **Decay.** The half-life decay also applies during warm-up. After warm-up it dominates, and the LR halves
   every `--lr-half-life 100000` steps.

In v1, at step 79,955, the LR was 0.000172. That is 57% of the start value.

Warm-up and half-life decay overlap. In a branch from step 79,955, warm-up restarts. At step 80,000 LR is about
2.6% of base, ≈7.9e-6 at base 3e-4. It approaches 57%, ≈1.7e-4, only after the 1,000-step warm-up.

![Learning rate and teacher forcing over the v1 run](img/03-schedules.png)

The top panel is the LR schedule of v1. The rise at the start is the warm-up. The slow fall is the decay.

## Gradient clipping

Some batches give a very large gradient. One large step can break the model. **Gradient clipping** scales the
gradient down when its size (its **norm**) is above `--grad-clip 10`.

`train.py` also uses `error_if_nonfinite=True`. If a gradient becomes `nan` or infinite, training stops with an
error. It does not write a broken checkpoint.

v1 shows a surprise here. Lesson 7 has the chart: the gradient norm was above 10 in 99% to 100% of steps. So the
clip was active almost all the time. With AdamW this is mostly harmless, because AdamW divides by the gradient size
anyway. But it means the clip is not a "spike guard" in this recipe. It is part of every step.

## Teacher forcing for prosody

Frame transformer B reads pitch, voicing and energy (lesson 3). There are two sources for these:

- The **recorded** prosody from the clip (the truth).
- The model's own **predicted** prosody (what it gets at inference).

At the start, the predictions are bad. If B reads bad prosody, it learns nothing useful. So B first reads the
recorded prosody. This is **teacher forcing**. Note: "teacher" here is a training term. It is not the teacher TTS.

The schedule (`teacher_probability()`):

| Steps | Share of clips with recorded prosody |
|---|---|
| 0 to 3,000 (`--teacher-hold`) | 100% |
| 3,000 to 10,000 (`--teacher-ramp 7000`) | Falls in a straight line from 100% to `--teacher-final` |
| After 10,000 | `--teacher-final 0.0`: 0%. B reads only its own predictions. |

The bottom panel of the chart above shows `teacher_fraction`. It is noisy because each clip is a random draw.

Why go to 0%? At inference, B never sees recorded prosody. If B only trained on the truth, it would not cope with
its own small errors. This gap is called **exposure bias**.

The oscillator always uses the recorded pitch during training. The waveform target was made with that pitch, so
the two must match.

## Validation: the honest number

The model can learn the training clips by heart. That is **overfitting**. To catch it, the trainer keeps some clips
out of training: the **validation** set.

- At each save (every 1,000 steps), `validate()` runs the model on a fixed group of validation clips.
- `--validation-size` defaults to 122. v0.1.0 used 32 because that value is part of its saved recipe, although its
  validation split had 122 clips.
- It reports `validation_predicted_mel`: the mel distance when B reads its own predicted prosody. This is the
  closest number to real inference.

`check_leakage()` refuses to start if a validation sentence is also in the training set, in any voice. Without
this check, the validation number would be too good.

If the training loss falls and the validation loss stops falling, the model is learning the training clips, not
the language. Lesson 7 shows this on the v1 pause predictor.

## Checkpoints

The trainer writes three kinds of files into `--output`:

| File | When | Content | Use |
|---|---|---|---|
| `last.pt` | Every `--save-every 1000` steps, and at the stop | Everything: model, critics, both optimizers, sampler state, random number state | `--resume` |
| `inference.pt` | Same time | Only the model weights, config and front-end fingerprint | Evaluation, export, release |
| `step-XXXXXXXX.pt` | Every `--keep-every 10000` steps, and at `--gan-start` | Same as `last.pt` | Go back to an earlier point |

Files are written to a temporary name first, then renamed (`atomic_save`). A crash during a save cannot leave a
half-written `last.pt`.

## Resume or branch

These two flags look alike. They do different things.

| | `--resume last.pt` | `--init-from step-X.pt` |
|---|---|---|
| Purpose | Continue the **same** run after a stop | Start a **new** run from an old one's weights |
| Recipe | Must be identical. Else it refuses. | May change (LR, weights, GAN settings) |
| Data | Must be identical | Same, or new with `--new-data` |
| Step counter | Continues | Continues from the old step |
| Optimizer state | Restored | Restored only if no tensor changed shape |
| Critics | Restored | Restored if the old run was past `--gan-start` |
| Output folder | The same folder | Must be a new, empty folder |

Use `--resume` after a preemption or a time cap. Use `--init-from` for a fine-tune (lesson 11).

`--new-data` lets you branch onto a new annotation run or a new front end. It also permits same-count,
same-order voice-slot renaming, such as `F2` and `M2` to `7001` and `7003`. Every other `Config` field must match,
including the 79-symbol inventory.

## Stopping safely

The trainer stops at a step boundary and saves when any of these happen:

- `--steps` is reached.
- `--max-seconds` is reached. **The default is 3,600 (one hour).** On the laptop, set it higher for a long run.
- The time in `--deadline-file` is near (Modal uses this for the budget).
- The file named by `--stop-file` appears. Create it to stop a run cleanly.

## Number precision

`train.py` turns on **TF32** for matrix maths on the GPU (`allow_tf32 = True`). TF32 is a faster, slightly less exact
form of 32-bit floats on Ampere GPUs like the A10G. The STFT itself runs on 32-bit floats.

There is no **mixed precision** (bf16 autocast) yet. The retro estimates 1.3 to 2 times faster training with it. It
must be tested before use, because the STFT and the filters need full precision.

## Seeds

`--seed 20261113` fixes the random numbers: weight start values, batch order, teacher forcing draws. With the same
seed and data, two runs start the same way. GPU arithmetic is not fully exact, so long runs can still drift a
little.

## Where to go next

- Lesson 5 explains each loss in the total.
- Lesson 6 lists every flag in one table.

## Concepts to keep

- **A step is an update.** A batch goes through a forward pass, a loss calculation, a backward pass and an optimizer update. Repeating this loop changes the model's parameters.
- **The batch is a frame budget.** Similar-length clips are grouped under a padded-frame cap and a clip-count cap. Memory follows the longest padded clip, so this is more predictable than a fixed clip count.
- **Batch size depends on the budget comparison.** At the same step count, update count is unchanged. At the same clip or audio budget, a smaller batch means more updates, more epochs, different gradient noise and a different overfitting risk.
- **The learning rate controls step size.** Warm-up protects a random model from large early updates while half-life decay also reduces the step size.
- **Gradient clipping bounds the update.** It rescales gradients above the norm limit and stops on non-finite values. In v1 it was active almost every step, so it acted as a standing part of the optimizer path.
- **Teacher forcing manages exposure bias.** B starts on recorded prosody, then moves to its own predictions so inference errors do not surprise it. The oscillator still follows recorded pitch while the waveform target is being learned.
- **Validation and checkpoints protect the run.** Held-out clips reveal overfitting, full checkpoints support exact resume, and inference checkpoints support evaluation and export. Branching starts a new run with controlled changes instead of pretending to resume the old one.

## الترجمة العربية

### الدرس 4: كيف يغيّر التدريب الأعداد

**المستوى:** مبتدئ إلى متوسط. **الوقت:** 35 دقيقة.

بعد هذا الدرس، يمكنك:

- أن توضح ما تفعله خطوة تدريب واحدة.
- أن توضح ما يفعل معدل التعلّم والدفعة والإحماء وقص التدرجات في هذا المستودع.
- أن توضح الفرق بين `--resume` و`--init-from`.
- أن توضح ما هو فرط الملاءمة وكيفية اكتشافه.

الكود في `src/tiny_voca/train.py`، ووصفة v1 في `work/release/runs/v1/recipe.json`.

#### خطوة تدريب واحدة

**الخطوة** هي تحديث واحد من المُحسِّن لنظام التدريب: النموذج المستخدم في الاستنتاج ورأس الميل المساعد.
وعند `--gan-start` وما بعده، تنفّذ الخطوة أيضا تحديثا واحدا للنقاد. ويحتوي نموذج الاستنتاج على
4,537,867 معاملا. تفعل كل خطوة خمسة أشياء:

1. تأخذ **دفعة**: مجموعة من المقاطع الصوتية.
2. تشغّل النموذج على الدفعة. هذا **التمرير الأمامي**. يتنبأ النموذج بالمدد والنبرة والإيقاع والموجة
   الصوتية.
3. تقارن كل تنبؤ بهدفه. وتعطي كل مقارنة عددا هو **قيمة الخسارة**. والأقل أفضل. أما **الخسارة الإجمالية**
   فهي المجموع الموزون لقيم الخسائر.
4. تحسب **التدرج**: لكل معامل، الاتجاه الذي يقلل الخسارة الإجمالية وقوة هذا الاتجاه. هذا **التمرير
   الخلفي**، أي الانتشار العكسي.
5. تحرّك كل معامل مسافة صغيرة في هذا الاتجاه. ويقوم بذلك **المحسّن**.

ثم تبدأ الخطوة التالية بدفعة جديدة. نفّذت v1 ما مجموعه 79,955 خطوة.

#### الدفعة: ميزانية إطارات، لا عدد مقاطع

تختلف المقاطع في طولها. لملء وحدة معالجة الرسوميات جيدا، لا يستخدم هذا المستودع عددا ثابتا من المقاطع
في الدفعة. بل يستخدم **ميزانية إطارات**: `--batch-frames 9000` إطارا بعد الحشو، وبحد أقصى
`--max-batch 32` مقطعا.

**الحشو** هو المساحة الفارغة التي تضاف حتى تصبح جميع المقاطع في الدفعة بالطول نفسه. وتجمع **أداة تشكيل
الدفعات بالمجموعات** (`BucketSampler` في `data.py`) المقاطع المتقاربة في الطول، فيقل الحشو.

بالقياس على v1، كان وسيط الدفعة 12 مقطعا و8,144 إطارا حقيقيا. أي نحو 87 ثانية من الصوت في كل خطوة.

كما أن حجم الدفعة هو الرافعة الرئيسية لذاكرة وحدة معالجة الرسوميات. فإن ذاكرة الحاسوب المحمول، البالغة
6 GB، تنفد في المرحلة الخصومية عند القيمة 9,000. استخدم `--batch-frames 3000` على الحاسوب المحمول.

##### لماذا يعد حجم الدفعة أساسا أداة للسرعة والذاكرة

حجم الدفعة أداة أساسية للسرعة والذاكرة، لكنه ليس محايدا للجودة في كل تجربة. عند تساوي عدد الخطوات، يبقى
عدد التحديثات نفسه. أما عند تساوي عدد مقاطع التدريب أو ميزانية الصوت، فالدفعة الأصغر تعطي تحديثات أكثر
ودورات تدريب أكثر. كما تغير ضجيج التدرج وخطر فرط الملاءمة. لذلك حدّد ميزانية التدريب عند مقارنة
التشغيلات.

يحدد حدان حجم الدفعة هنا:

- **تتبع الذاكرة أطول مقطع في الدفعة، لا عدد المقاطع.** قد تتسع دفعة ثابتة من 32 مقطعا قصيرا، ثم تنفد
  الذاكرة في الدفعة التالية إذا طالت المقاطع. وتجعل ميزانية الإطارات استهلاك الذاكرة متوقعا: 9,000 إطار
  بعد الحشو على A10G، و3,000 على الحاسوب المحمول.
- **كلما زادت الدورات التدريبية ارتفع خطر فرط الملاءمة** الذي تظهره المخططات 2 و6 في v1. سمعت v1 كل
  مقطع نحو 165 مرة، وتصبح 330 مرة إذا نصفت حجم الدفعة عند ميزانية الصوت نفسها.

اختر `--batch-frames` أولا بما يناسب وحدة معالجة الرسوميات لديك. وإذا قارنت الجودة، فثبّت ميزانية التدريب
وأبلغ عن عدد التحديثات والدورات أيضا.

##### ما الذي تعنيه الدورة التدريبية هنا

**الدورة التدريبية** هي مرور واحد على جميع بيانات التدريب. تسحب أداة تشكيل الدفعات في هذا المستودع المقاطع
**مع الإحلال**، لذلك لا تكون الدورة دقيقة، بل تقديرا:

- كان في v1 ما مجموعه 11.67 ساعة من صوت التدريب، أي نحو 3.94 مليون إطار.
- استخدمت الخطوة نحو 8,144 إطارا. لذلك تستغرق الدورة نحو 480 خطوة.
- تعادل 79,955 خطوة نحو **165 دورة تدريبية**. سمع النموذج كل مقطع نحو 165 مرة.

#### المحسّن: AdamW

المحسّن هو **AdamW** (`torch.optim.AdamW`). يحتفظ بمتوسط متحرك لتدرج كل معامل، أي الزخم، وبمتوسط متحرك لمربعه.
لذلك يحصل كل معامل على حجم خطوة خاص به.

| الإعداد | قيمة v1 | المعنى |
|---|---|---|
| `betas` | (0.8, 0.99) | مدة احتفاظ المتوسطات المتحركة بالذاكرة. وهذه القيمتان معتادتان في مرمّزات الشبكة الخصومية المولّدة (GAN) الصوتية. |
| `weight_decay` | 0.01 | يسحب كل وزن قليلا نحو الصفر، وهو حاجز خفيف ضد فرط الملاءمة. |

هذه القيم محددة في الكود، ولا تضبط بخيار.

#### معدل التعلّم

**معدل التعلّم** (LR) هو حجم كل خطوة. إذا كان مرتفعا جدا، تقفز قيمة الخسارة أو تصبح `nan`. وإذا كان
منخفضا جدا، يتعلم النموذج ببطء.

لجدول المعدل (`learning_rate()` في `train.py`) جزءان:

1. **الإحماء.** يرتفع LR في خط مستقيم من 0 نحو `--learning-rate 3e-4` خلال `--warmup 1000` خطوة. فالنموذج
   الجديد ذو أوزان عشوائية وتدرجات كبيرة، والخطوات الصغيرة الأولى تحافظ على استقراره.
2. **التلاشي.** يعمل التلاشي بنصف العمر أيضا أثناء الإحماء. وبعد الإحماء يصبح هو المؤثر، وينصف LR كل
   `--lr-half-life 100000` خطوة.

في v1، عند الخطوة 79,955، كان LR يساوي 0.000172، أي 57% من القيمة الابتدائية.

يتداخل الإحماء مع التلاشي بنصف العمر. وفي تفريع يبدأ من الخطوة 79,955، يعود الإحماء إلى البداية. عند
الخطوة 80,000 يكون LR نحو 2.6% من القيمة الأساسية، أي ≈7.9e-6 عندما تكون القيمة الأساسية 3e-4. ولا يقترب
من 57%، أي ≈1.7e-4، إلا بعد إحماء مدته 1,000 خطوة.

![معدل التعلّم وفرض المعلّم خلال تشغيل v1](img/03-schedules.png)

تعرض اللوحة العلوية جدول LR في v1. الارتفاع في البداية هو الإحماء، والانخفاض البطيء هو التلاشي.

#### قص التدرجات

تعطي بعض الدفعات تدرجا كبيرا جدا. وقد تكسر خطوة كبيرة النموذج. يعيد **قص التدرجات** تحجيم التدرج إذا
تجاوز حجمه، أي **معياره**، القيمة `--grad-clip 10`.

يستخدم `train.py` أيضا `error_if_nonfinite=True`. إذا أصبح التدرج `nan` أو غير محدود، توقف التدريب بخطأ، ولا
تكتب نقطة حفظ تالفة.

يكشف v1 مفاجأة هنا. يعرض الدرس 7 المخطط: كان معيار التدرج أعلى من 10 في 99% إلى 100% من الخطوات. لذلك
كان القص نشطا في كل وقت تقريبا. ومع AdamW لا يضر ذلك كثيرا، لأن AdamW يقسم على حجم التدرج أصلا. لكن
معنى ذلك أن القص ليس «حارسا من القفزات» في هذه الوصفة، بل جزء من كل خطوة.

#### فرض المعلّم

يقرأ محول الإطار B حدّة الصوت والصوتية والطاقة، كما في الدرس 3. ولها مصدران:

- **النبرة والإيقاع المسجلة** من المقطع الصوتي، وهي الحقيقة.
- **النبرة والإيقاع المتوقعة** من النموذج، وهي ما يحصل عليه أثناء الاستنتاج.

في البداية تكون التنبؤات سيئة. وإذا قرأ B نبرة وإيقاعا سيئين، فلن يتعلم شيئا مفيدا. لذلك يقرأ B النبرة
والإيقاع المسجلين أولا. ويسمّى هذا فرض المعلّم. لاحظ أن «المعلّم» هنا مصدر النبرة والإيقاع المسجلة أثناء
التدريب، وليس نموذج TTS المعلّم.

هذا هو الجدول، عبر `teacher_probability()`:

| الخطوات | حصة المقاطع ذات النبرة والإيقاع المسجلين |
|---|---|
| 0 إلى 3,000، `--teacher-hold` | 100% |
| 3,000 إلى 10,000، `--teacher-ramp 7000` | تنخفض في خط مستقيم من 100% إلى `--teacher-final` |
| بعد 10,000 | `--teacher-final 0.0`: 0%. لا يقرأ B إلا تنبؤاته. |

تعرض اللوحة السفلية من المخطط السابق الحقل `teacher_fraction`. وهو متذبذب لأن كل مقطع اختيار عشوائي.

لماذا نصل إلى 0%؟ أثناء الاستنتاج، لا يرى B نبرة وإيقاعا مسجلين أبدا. ولو درّب B على الحقيقة فقط، لما تعامل
مع أخطائه الصغيرة. وتسمّى هذه الفجوة **انحياز التعرض**.

يستخدم المذبذب دائما حدّة الصوت المسجلة أثناء التدريب. فقد أنشئ هدف الموجة بهذه الحدّة، لذلك يجب أن
يتطابقا.

#### التحقق: الرقم الصادق

يستطيع النموذج حفظ مقاطع التدريب في ذاكرته. هذا هو **فرط الملاءمة**. لاكتشافه، يبقي المدرب بعض
المقاطع خارج التدريب، وهي **مجموعة التحقق**.

- عند كل حفظ، أي كل 1,000 خطوة، تشغّل `validate()` النموذج على مجموعة ثابتة من مقاطع التحقق.
- القيمة الافتراضية لـ`--validation-size` هي 122. استخدمت v0.1.0 القيمة 32 لأنها جزء من وصفتها المحفوظة،
  مع أن مجموعة التحقق فيها كانت تحتوي على 122 مقطعا.
- تعرض `validation_predicted_mel`: مسافة ميل عندما يقرأ B نبرته وإيقاعه المتوقعين. وهذا أقرب رقم إلى الاستنتاج
  الحقيقي.

ترفض `check_leakage()` البدء إذا كانت جملة في التحقق موجودة أيضا في التدريب، بأي صوت. وبدون هذا الفحص
يصبح رقم التحقق أفضل من الحقيقة أكثر مما ينبغي.

إذا انخفضت قيمة الخسارة في التدريب وتوقفت قيمة الخسارة في التحقق عن الانخفاض، فإن النموذج يتعلم مقاطع
التدريب لا اللغة. ويعرض الدرس 7 ذلك في متنبئ الوقفات في v1.

#### نقاط الحفظ

يكتب المدرب ثلاثة أنواع من الملفات في `--output`:

| الملف | متى | المحتوى | الاستخدام |
|---|---|---|---|
| `last.pt` | كل `--save-every 1000` خطوة، وعند التوقف | كل شيء: النموذج والنقاد والمحسّنان وحالة أداة تشكيل الدفعات وحالة الأعداد العشوائية | `--resume` |
| `inference.pt` | في الوقت نفسه | أوزان النموذج والإعدادات وبصمة الواجهة الأمامية فقط | التقييم والتصدير والإصدار |
| `step-XXXXXXXX.pt` | كل `--keep-every 10000` خطوة، وعند `--gan-start` | نفس محتوى `last.pt` | العودة إلى نقطة سابقة |

تكتب الملفات باسم مؤقت أولا، ثم تعاد تسميتها عبر `atomic_save`. لذلك لا يستطيع انهيار أثناء الحفظ أن يترك
ملف `last.pt` نصف مكتوب.

#### الاستئناف أو التفريع

يبدو الخياران متشابهين، لكنهما يفعلان شيئين مختلفين.

| | `--resume last.pt` | `--init-from step-X.pt` |
|---|---|---|
| الغرض | متابعة **التشغيل نفسه** بعد توقف | بدء تشغيل **جديد** من أوزان تشغيل قديم |
| الوصفة | يجب أن تكون مطابقة، وإلا يرفض | يمكن أن تتغير، مثل LR والأوزان وإعدادات GAN |
| البيانات | يجب أن تكون مطابقة | البيانات نفسها، أو بيانات جديدة باستخدام `--new-data` |
| عداد الخطوات | يستمر | يستمر من الخطوة القديمة |
| حالة المحسّن | تستعاد | تستعاد فقط إذا لم يتغير شكل أي موتر |
| النقاد | تستعاد | تستعاد إذا كان التشغيل القديم قد تجاوز `--gan-start` |
| مجلد الإخراج | المجلد نفسه | يجب أن يكون مجلدا جديدا فارغا |

استخدم `--resume` بعد المقاطعة أو حد الوقت. واستخدم `--init-from` للضبط الدقيق، كما في الدرس 11.

يتيح `--new-data` التفريع إلى تشغيل وسم صوتي جديد أو واجهة أمامية جديدة. كما يسمح بإعادة تسمية فتحات الصوت
بالعدد والترتيب نفسيهما، مثل تحويل `F2` و`M2` إلى `7001` و`7003`. ويجب أن يطابق كل حقل آخر في `Config`،
بما في ذلك قائمة الرموز البالغ عددها 79.

#### التوقف الآمن

يتوقف المدرب عند حد خطوة ويحفظ عند حدوث أي من هذه الحالات:

- الوصول إلى `--steps`.
- الوصول إلى `--max-seconds`. **القيمة الافتراضية 3,600، أي ساعة واحدة.** على الحاسوب المحمول، ارفعها
  لتشغيل طويل.
- اقتراب الوقت الموجود في `--deadline-file`، ويستخدمه Modal للميزانية.
- ظهور الملف المحدد في `--stop-file`. أنشئه لإيقاف التشغيل بأمان.

#### دقة الأعداد

يفعّل `train.py` خاصية **TF32** لعمليات المصفوفات على وحدة معالجة الرسوميات (`allow_tf32 = True`). وهي
صورة أسرع وأقل دقة قليلا من الأعداد العشرية العائمة ذات 32 بت على وحدات Ampere مثل A10G. أما STFT نفسها
فتعمل بأعداد ذات 32 بت.

لا توجد **دقة مختلطة**، أي bf16 autocast، حتى الآن. قدّر تقرير المراجعة أن التدريب يصبح أسرع بمقدار 1.3 إلى
مرتين معها. ويجب اختبارها قبل الاستخدام، لأن STFT والمرشحات يحتاجان إلى الدقة الكاملة.

#### البذور العشوائية

يحدد `--seed 20261113` الأعداد العشوائية: قيم بداية الأوزان وترتيب الدفعات واختيارات فرض المعلّم. مع
البذرة والبيانات نفسيهما، يبدأ تشغيلان بالطريقة نفسها. لكن حساب وحدة معالجة الرسوميات ليس دقيقا تماما،
لذلك قد تنحرف التشغيلات الطويلة قليلا.

#### إلى أين نذهب بعد ذلك

- يشرح الدرس 5 كل دالة خسارة تدخل في حساب الخسارة الإجمالية.
- يعرض الدرس 6 كل خيار في جدول واحد.

#### المفاهيم التي ينبغي تثبيتها

##### A step is an update

> **الخطوة تحديث.** تمر الدفعة بتمرير أمامي، ثم حساب قيمة الخسارة، ثم تمرير خلفي، ثم تحديث من المحسّن. ويغيّر تكرار هذه الحلقة معاملات النموذج.

*المفهوم كما تستخدمه الدرس 4*

##### The batch is a frame budget

> **الدفعة ميزانية إطارات.** تجمع المقاطع المتقاربة في الطول تحت حد للإطارات بعد الحشو وحد لعدد المقاطع. وتتبع الذاكرة أطول مقطع بعد الحشو، لذلك يصبح الاستهلاك أكثر قابلية للتوقع من عدد المقاطع الثابت.

*المفهوم كما تستخدمه الدرس 4*

##### Batch size depends on the budget comparison

> **حجم الدفعة يعتمد على أساس المقارنة.** عند تساوي عدد الخطوات، لا يتغير عدد التحديثات. وعند تساوي عدد المقاطع أو ميزانية الصوت، فالدفعة الأصغر تعني تحديثات ودورات أكثر، وضجيج تدرج مختلفًا، وخطر فرط ملاءمة مختلفًا.

*المفهوم كما تستخدمه الدرس 4*

##### The learning rate controls step size

> **معدل التعلّم يتحكم في حجم الخطوة.** يحمي الإحماء النموذج العشوائي من تحديثات كبيرة مبكرة، ويخفّض التلاشي بنصف العمر حجم الخطوة أيضًا.

*المفهوم كما تستخدمه الدرس 4*

##### Gradient clipping bounds the update

> **قص التدرجات يحد من التحديث.** يعيد تحجيم التدرجات التي تتجاوز حد المعيار ويتوقف عند القيم غير المحدودة. وفي v1 كان نشطًا في كل خطوة تقريبًا، فأصبح جزءًا ثابتًا من خطوات المحسّن.

*المفهوم كما تستخدمه الدرس 4*

##### Teacher forcing manages exposure bias

> **فرض المعلّم يدير انحياز التعرض.** يبدأ B بالنبرة والإيقاع المسجلين ثم ينتقل إلى نبرته وإيقاعه المتوقعين حتى يتعامل مع أخطاء الاستنتاج. ويستخدم المذبذب حدّة الصوت المسجلة أثناء تعلّم هدف الموجة.

*المفهوم كما تستخدمه الدرس 4*

##### Validation and checkpoints protect the run

> **التحقق ونقاط الحفظ يحميان التشغيل.** تكشف المقاطع المحجوزة للتحقق فرط الملاءمة، وتدعم نقاط الحفظ الكاملة الاستئناف الدقيق، وتدعم نقاط حفظ الاستنتاج التقييم والتصدير. أما التفريع فيبدأ تشغيلًا جديدًا بتغييرات مضبوطة بدلًا من الادعاء بأنه استئناف للتشغيل القديم.

*المفهوم كما تستخدمه الدرس 4*
