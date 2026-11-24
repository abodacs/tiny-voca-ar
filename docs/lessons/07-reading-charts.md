# Lesson 7: Reading the training charts

**Level:** intermediate. **Time:** 45 minutes.

After this lesson, you can:

- Read any training chart in five checks.
- Read each v1 chart and say what is healthy and what is a warning.
- Find three real findings in the v1 run that the gates did not report.
- Look up any field of `metrics.jsonl`.

All charts here come from the real v1 log, `work/release/runs/v1/metrics.jsonl` (8,050 rows, steps 10 to 79,955).
To draw the same charts for any run:

```bash
.venvs/teacher/bin/python scripts/plot_metrics.py --metrics <run>/metrics.jsonl --output <folder> --gan-start 8000
```

The base miniconda environment has no matplotlib. The teacher virtualenv has it.

## Five checks for any chart

Do these in order, every time.

1. **Read the axes.** What is on the vertical axis? Is it a **log scale**? On a log scale, equal distances are equal
   ratios. A fall from 100 to 10 looks the same as 10 to 1.
2. **Find the phase lines.** In this repo, step 8,000, when the critics start, changes almost every curve. The charts
   mark it with a dashed line.
3. **Separate the noise from the trend.** Each logged row is the mean of 10 steps on random batches, so it is noisy.
   The charts draw the raw values light and a **smoothed** line dark, using a rolling median of 51 rows. Judge the dark
   line.
4. **Compare train with validation.** Train lines are noisy curves, with the smoothed line drawn dark. Validation is dots,
   one at each save, normally every 1,000 steps. v1 used 32 fixed clips; the current default is 122. The gap tells you
   about overfitting, but the two measurements also use different conditions.
5. **Ask what the number means for the ear.** A loss is not a sound. After each chart, say what you expect to hear.

## Chart 1: total loss

![Total loss](img/01-total-loss.png)

- **What you see:** a fast fall in the first 1,000 steps. A jump at step 8,000. A slow fall after.
- **What it means:** the fast fall is the model learning the basics: rough durations, loudness and spectrum. The jump is
  the adversarial term entering the total, as in lesson 5. It is expected.
- **Healthy:** falls fast, jumps once at 8,000, then falls again.
- **Red flag:** a `nan`. A rise that continues for thousands of steps outside the GAN start. A flat line from the
  start, which often means the model is not learning because of a data bug.

Do not compare the total loss before and after step 8,000. They are sums of different terms.

## Chart 2: mel distance, train against validation

![Mel distance](img/02-mel-train-vs-validation.png)

Three lines:

- `mel` (blue): on training batches.
- `validation_teacher_forced_mel` (green): validation, with B reading recorded prosody.
- `validation_predicted_mel` (red): validation, with B reading its own prosody. **This is the closest number to real
  use.**

Both validation lines still use recorded durations and pitch for the oscillator. That keeps their spectra aligned with
the recording, but it does not make them full free-running evaluations.

What v1 shows:

| Step | Train `mel` | Validation, predicted | Validation, teacher-forced |
|---:|---:|---:|---:|
| 8,000 | 0.427 | 0.488 | 0.368 |
| 10,000 | | 0.578 | 0.494 |
| 20,000 | 0.446 | 0.479 | 0.443 |
| 40,000 | 0.375 | 0.470 | 0.439 |
| 79,955 | 0.328 | 0.470 | 0.437 |

Three things to read:

1. **The plateau.** Validation predicted mel was 0.470 at step 40,000 and 0.470 at step 79,955. The best value was
   0.465 at step 47,000. The last 40,000 steps, about 4.5 hours and 5 USD, did not improve this number.
2. **The gap.** At the end, train is 0.328 and validation is 0.470. The training number keeps falling while the
   validation number does not. This is consistent with mild overfitting, though the measurements use different
   conditions.
3. **The GAN step.** All curves rise after step 8,000 and fall again by step 20,000. The teacher-forced line never
   returns to its pre-GAN value of 0.368. After the GAN starts, mel distance is no longer a pure quality score. The
   critics push the audio towards texture that the mel distance does not reward.

Lesson for the second run: stop at the plateau, and judge "better" by listening and by the sound measures, not by the
mel number alone.

## Chart 3: the schedules

![Learning rate and teacher forcing](img/03-schedules.png)

These curves are set by the recipe, not learned. Check them to confirm that the run did what you asked.

- `learning_rate`: warm-up toward 3e-4 while half-life decay already applies; v1 ends at 0.000172.
- `teacher_fraction`: 1.0 to step 3,000, then down to 0 at step 10,000. The noise is the random draw per clip.

**Red flag:** a schedule that does not match the recipe. Warm-up and half-life decay overlap. In a branch from step
79,955, warm-up restarts. At step 80,000 LR is about 2.6% of base, ≈7.9e-6 at base 3e-4. It approaches 57%, ≈1.7e-4,
only after the 1,000-step warm-up.

## Chart 4: adversarial phase health

![GAN health](img/04-gan-health.png)

Lesson 5 explains this chart in detail. In short:

- Critic loss fell from 0.75 to 0.15. Adversarial loss rose from about 0.4 to 0.77. The critics win more and more clearly.
- `gan_scale` peaked near 30 at step 10,000 on the smoothed chart, then settled near 0.7 to 0.9. Individual rows were
  noisier and reached about 48.

**Healthy:** both losses settle to a level. `gan_scale` settles. No sudden spikes.

**Red flags:**

- Critic loss goes to almost 0 and stays: the critics win completely. The student gets no useful signal. Listen
  for metallic noise.
- Adversarial loss goes to almost 0: the student fools the critics. Often the critics broke. Listen for artefacts.
- `gan_scale` hits `--gan-scale-max` (2,000) and stays there: the adversarial gradient vanished.

v1 is in the "critics win clearly, but stable" state. It is a finding, not a failure.

## Chart 5: gradient norm

![Gradient norm](img/05-grad-norm.png)

- **What you see:** about 200 at the start. About 40 before step 8,000. A peak of about 190 near step 10,000. A slow
  fall to about 14.
- **What it means:** the gradient norm measures how hard the loss pushes the weights. It is high when the task changes,
  at the start and at the GAN start, and falls as the model settles.

**Finding:** the median gradient norm was above the clip limit of 10 in every phase. The share of steps above 10 was
100% before step 40,000 and 98.9% after. So clipping was active on almost every step. With AdamW this mostly does not
hurt. But a real spike would not look different from a normal step. A higher clip, for example 50 or 100, would make
the clip a true spike guard. Test it as an A/B before you trust it.

**Red flags:** a sudden jump of 10 times or more that does not come back, then a `nan`. A norm that rises steadily for
thousands of steps.

## Chart 6: pauses

![Pause loss and accuracy](img/06-pause-overfit.png)

This is the clearest overfitting signal in v1.

- **Top panel:** the train `pause` loss fell from 0.16 to 0.004, on a log scale. That is 40 times smaller.
- **Bottom panel:** train `pause_accuracy` rose to almost 100%. Validation pause accuracy peaked at 0.963 near step
  5,000, then fell slowly to 0.930 at step 79,955.

The pause predictor learned where the pauses are **in the training clips**, not where an Arabic speaker pauses. On new
text, it gets about 1 in 14 pause decisions wrong. For the ear: missing breaths between phrases, or a pause in the
wrong place.

Possible causes include inconsistent pauses in the teacher's clips and 165 epochs of repetition for a small yes-or-no
task. Fixes to test: stop earlier, add more data, or add more dropout on the duration predictor.

## Chart 7: pitch

![Pitch spread and error](img/07-pitch.png)

- `pitch_spread_ratio`: train about 0.98. Validation about 0.88 to 0.91. The predicted melody on new text moves about
  10% less than the teacher's.
- `pitch_error_semitones`: train about 0.8. Validation about 1.0. The error is under one semitone on average.

The train and validation lines separate after about step 20,000. That is the same overfitting pattern as chart 2, in
a smaller form.

For the ear: a flatter melody. The free fix at inference is `--pitch-range 1.1` (lesson 3).

## Chart 8: training speed

![Steps per second](img/08-speed.png)

- About 7.75 steps per second before step 8,000. About 2.6 after. The critics cost 3 times the time.
- A drop from about 2.6 to about 2.3 at step 49,000. That is the resume after the network failure in E5b. The second
  leg ran on a new container and was about 10% slower. A small blip near step 76,000 is the preemption.

**Red flag:** speed falls slowly over time in one leg, which can mean a memory leak or a slow disk. Speed far below
these numbers on the same GPU also needs a check with `nvidia-smi`, as in retro section 5, item 5.

## Chart 9: an alignment plot

![Alignment](img/09-alignment.png)

This chart is not from training. It is from `scripts/plot_alignments.py`. It shows one clip with the aligner's phoneme
boundaries. Lesson 8 explains how to read it.

## Comparing two runs

`scripts/plot_metrics.py` draws one run. To compare two runs, do not overlay their validation numbers blindly.
First check that both use the **same validation clips**. A new corpus has a new validation set, so its mel numbers
are on a different scale. Compare runs on the fixed eval set with real audio, as in lesson 9, instead.

The trackio dashboard, fed by `scripts/trackio_feed.py` on Space `abdullah/tiny-voca-ar-tracker`, can show several runs
on one chart. It replays `metrics.jsonl` after a run. It is not live.

## Every field in `metrics.jsonl`

Each row is the mean of `--log-every 10` steps. Rows at a save also have the `validation_*` fields.

### Losses (lower is better)

`duration`, `pause`, `pitch`, `pitch_spread`, `voicing`, `energy`, `mel_head`, `stft`, `mel`: lesson 5.
`base_loss`: the weighted sum without the adversarial term. `loss`: the total.

### Adversarial (from step 8,000)

| Field | Meaning |
|---|---|
| `discriminator` | Critic loss. 0.5 = cannot tell. Near 0 = always right. |
| `adversarial` | Student's adversarial loss. 0.25 is the equilibrium value when the critic scores both classes at 0.5. |
| `feature_matching` | Distance of the critics' inner layers, real against fake |
| `gan_scale` | The automatic factor on the adversarial term |

### Monitors (read these; they are not losses)

| Field | Meaning | v1 end, validation | Good direction |
|---|---|---:|---|
| `pitch_error_semitones` | Mean pitch error on voiced frames | 1.00 | lower |
| `pitch_spread_ratio` | Predicted pitch spread / recorded | 0.91 | 1.0 |
| `voicing_accuracy` | Share of frames with the right voicing | 0.961 | higher |
| `pause_accuracy` | Share of pause decisions right | 0.930 | higher |
| `pause_length_ratio` | Predicted pause frames / aligned pause frames | | 1.0 |
| `duration_length_ratio` | Predicted clip length / real length | 0.984 | 1.0 |
| `duration_length_error` | Mean absolute length error, as a share | | lower |
| `teacher_fraction` | Share of clips with recorded prosody | 0 | (schedule) |

### Run state

| Field | Meaning |
|---|---|
| `step`, `elapsed_seconds` | Where the run is |
| `steps_per_second` | Speed |
| `audio_seconds_per_second` | Seconds of audio trained on, per second of wall time |
| `learning_rate` | Current LR |
| `grad_norm` | Gradient norm before clipping |
| `frames`, `utterances` | Sum over the 10 steps in the row |

## Where to go next

- Lesson 8 explains the data and the alignment plot.
- Lesson 10 maps each red flag to a cause and a fix.
- The [metrics reference](metrics.md) explains how each field is computed, and what can fool it.

## Concepts to keep

- **Axes and phases.** Read the unit and scale before the shape, then mark recipe boundaries such as the GAN start. A log scale makes equal vertical distances represent equal ratios.
- **Trend versus noise.** Raw rows average only 10 noisy steps, while the dark line is a rolling median. Fixed validation points show generalisation, but their conditions differ from training.
- **Plateau and overfitting.** A flat validation curve while training keeps improving is a stop signal. v1's predicted mel plateaued after step 40,000, and its pause accuracy fell as training accuracy approached 100%.
- **Loss versus monitor.** A weighted loss guides optimisation, while a monitor translates the result into a share, ratio or musical unit. Read both, because one can improve while the other reveals a problem.
- **GAN health.** Stable critic and adversarial losses with a settled `gan_scale` are healthier than either extreme. LSGAN values are score targets, not probabilities.
- **Gradient clipping.** A clip limit that fires on almost every step no longer separates normal updates from spikes. v1's limit of 10 was active in 100% of steps before 40,000 and 98.9% after.

## الترجمة العربية

### الدرس السابع: قراءة مخططات التدريب

**المستوى:** متوسط. **الوقت:** 45 دقيقة.

بعد هذا الدرس، يمكنك:

- قراءة أي مخطط تدريب من خلال خمسة فحوص.
- قراءة كل مخطط من مخططات v1 وتحديد ما هو سليم وما هو تحذير.
- العثور على ثلاثة نتائج حقيقية في تشغيل v1 لم تُبلغ عنها البوابات.
- البحث عن معنى أي حقل في `metrics.jsonl`.

تأتي كل المخططات هنا من سجل v1 الحقيقي، `work/release/runs/v1/metrics.jsonl`، الذي يحتوي 8,050 صفًا من الخطوة
10 إلى 79,955. لرسم المخططات نفسها لأي تشغيل:

```bash
.venvs/teacher/bin/python scripts/plot_metrics.py --metrics <run>/metrics.jsonl --output <folder> --gan-start 8000
```

البيئة الأساسية miniconda لا تحتوي matplotlib. أما البيئة الافتراضية للنموذج المعلّم فتحتويه.

#### خمسة فحوص لأي مخطط

نفّذها بالترتيب في كل مرة.

1. **اقرأ المحاور.** ما الموجود على المحور الرأسي؟ هل هو **مقياس لوغاريتمي**؟ في المقياس اللوغاريتمي تمثل
   المسافات المتساوية نسبًا متساوية، لذلك يبدو الهبوط من 100 إلى 10 مثل الهبوط من 10 إلى 1.
2. **ابحث عن خطوط المراحل.** في هذا المستودع تغيّر الخطوة 8,000، عند بدء النقاد، كل منحنى تقريبًا. ترسم
   المخططاتها بخط متقطع.
3. **افصل الضوضاء عن الاتجاه.** كل صف مسجل هو متوسط 10 خطوات على دفعات عشوائية، لذلك يتذبذب. ترسم المخططات
   القيم الخام بلون فاتح وخطًا **مُنعَّمًا** بلون داكن، باستخدام وسيط متحرك من 51 صفًا. احكم على الخط الداكن.
4. **قارن التدريب بالتحقق.** خطوط التدريب منحنيات متذبذبة، ويُرسم الخط المُنعَّم بلون داكن. أما التحقق فنقاط، واحدة
   عند كل حفظ، وعادة كل 1,000 خطوة. استخدمت v1 عددًا 32 مقطعًا ثابتًا، والافتراضي الحالي 122. تكشف الفجوة فرط
   الملاءمة، لكن القياسين يستخدمان أيضًا ظروفًا مختلفة.
5. **اسأل عما يعنيه الرقم للأذن.** دالة الخسارة ليست صوتًا. بعد كل مخطط، صف ما تتوقع سماعه.

#### المخطط الأول: مجموع الخسارة

![مجموع الخسارة](img/01-total-loss.png)

- **ما تراه:** هبوط سريع في أول 1,000 خطوة، وقفزة عند الخطوة 8,000، ثم هبوط بطيء.
- **ما يعنيه:** يتعلّم النموذج في الهبوط السريع الأساسيات، أي المدد التقريبية والجهارة والطيف. القفزة هي دخول
  المصطلح الخصومي إلى المجموع، كما في الدرس الخامس، وهي متوقعة.
- **الشكل السليم:** هبوط سريع، وقفزة واحدة عند 8,000، ثم هبوط مجددًا.
- **إشارة التحذير:** ظهور `nan`، أو استمرار الارتفاع آلاف الخطوات خارج بدء GAN، أو خط مستقيم من البداية، وهو
  ما يعني غالبًا أن النموذج لا يتعلّم بسبب خطأ في البيانات.

لا تقارن مجموع الخسارة قبل الخطوة 8,000 بما بعدها. كل منهما مجموع مصطلحات مختلفة.

#### المخطط الثاني: مسافة mel، التدريب مقابل التحقق

![مسافة mel](img/02-mel-train-vs-validation.png)

ثلاثة خطوط:

- `mel` بالأزرق: على دفعات التدريب.
- `validation_teacher_forced_mel` بالأخضر: التحقق مع قراءة B للنبرة والإيقاع المسجلين.
- `validation_predicted_mel` بالأحمر: التحقق مع قراءة B لنبرته وإيقاعه الخاصين. **هذا أقرب رقم إلى الاستخدام
  الحقيقي.**

لا يزال خطا التحقق يستخدمان المدد وحدّة الصوت المسجلين للمذبذب. هذا يبقي الطيفين متوافقين زمنيًا مع التسجيل،
لكنه لا يجعلهما تقييمين كاملين للتشغيل الحر.

ما تظهره v1:

| الخطوة | `mel` في التدريب | التحقق، المتوقع | التحقق، بفرض المعلّم |
|---:|---:|---:|---:|
| 8,000 | 0.427 | 0.488 | 0.368 |
| 10,000 | | 0.578 | 0.494 |
| 20,000 | 0.446 | 0.479 | 0.443 |
| 40,000 | 0.375 | 0.470 | 0.439 |
| 79,955 | 0.328 | 0.470 | 0.437 |

ثلاثة أشياء يجب قراءتها:

1. **توقف التحسن.** كانت `mel` المتوقعة في التحقق 0.470 عند الخطوة 40,000 و0.470 عند الخطوة 79,955. أفضل قيمة
   كانت 0.465 عند الخطوة 47,000. لم تحسّن آخر 40,000 خطوة، أي نحو 4.5 ساعة و5 USD، هذا الرقم.
2. **الفجوة.** في النهاية، التدريب 0.328 والتحقق 0.470. يستمر رقم التدريب في الهبوط بينما لا يفعل رقم التحقق
   ذلك. هذا متوافق مع فرط ملاءمة خفيف، رغم أن القياسين يستخدمان ظروفًا مختلفة.
3. **خطوة GAN.** ترتفع جميع المنحنيات بعد الخطوة 8,000 وتهبط مجددًا بحلول الخطوة 20,000. لا يعود خط فرض المعلّم أبدًا
   إلى قيمته السابقة لبدء GAN، وهي 0.368. بعد بدء GAN لم تعد مسافة mel مقياسًا خالصًا للجودة، لأن النقاد تدفع
   الصوت نحو ملمس لا تكافئه مسافة mel.

درس التشغيل الثاني: توقف عند توقف التحسن، واحكم على «الأفضل» بالاستماع وبمقاييس الصوت، لا برقم mel وحده.

#### المخطط الثالث: الجداول الزمنية

![معدل التعلّم وفرض المعلّم](img/03-schedules.png)

هذه المنحنيات تحددها الوصفة، وليست متعلّمة. افحصها لتتأكد أن التشغيل فعل ما طلبت.

- `learning_rate`: إحماء نحو 3e-4 بينما يطبّق التلاشي بنصف العمر بالفعل؛ وتنتهي v1 عند 0.000172.
- `teacher_fraction`: 1.0 حتى الخطوة 3,000، ثم هبوط إلى 0 عند الخطوة 10,000. التذبذب ناتج عن السحب العشوائي
  لكل مقطع.

**إشارة التحذير:** جدول زمني لا يطابق الوصفة. يتداخل الإحماء مع الانحدار بنصف العمر. في تفريع من الخطوة 79,955
يبدأ الإحماء من جديد. عند الخطوة 80,000 يكون معدل التعلّم نحو 2.6% من القيمة الأساسية، أي ≈7.9e-6 عند قيمة
أساسية 3e-4. ولا يقترب من 57%، أي ≈1.7e-4، إلا بعد الإحماء البالغ 1,000 خطوة.

#### المخطط الرابع: سلامة المرحلة الخصومية

![سلامة GAN](img/04-gan-health.png)

يشرح الدرس الخامس هذا المخطط بالتفصيل. باختصار:

- هبطت خسارة الناقد من 0.75 إلى 0.15، وارتفعت الخسارة الخصومية من نحو 0.4 إلى 0.77. يفوز النقاد بوضوح أكبر
  مع الوقت.
- بلغ `gan_scale` نحو 30 عند الخطوة 10,000 في المخطط المُنعَّم، ثم استقر قرب 0.7 إلى 0.9. كانت الصفوف الفردية
  أكثر تقلبًا ووصلت إلى نحو 48.

**الشكل السليم:** تستقر الخسارتان عند مستوى، ويستقر `gan_scale`، ولا توجد قفزات مفاجئة.

**إشارات التحذير:**

- تقترب خسارة الناقد من الصفر وتبقى: يفوز النقاد تمامًا، ولا يحصل النموذج المتعلّم على إشارة مفيدة. استمع بحثًا عن
  ضوضاء معدنية.
- تقترب الخسارة الخصومية من الصفر: يخدع النموذج المتعلّم النقاد، وقد تكون النقاد تعطلت. استمع بحثًا عن تشوهات.
- يستقر `gan_scale` عند `--gan-scale-max`، أي 2,000: اختفى التدرج الخصومي.

تقع v1 في حالة «النقاد يفوزون بوضوح، لكن الوضع مستقر». هذه نتيجة تستحق الانتباه، وليست فشلًا.

#### المخطط الخامس: معيار التدرج

![معيار التدرج](img/05-grad-norm.png)

- **ما تراه:** نحو 200 في البداية، ونحو 40 قبل الخطوة 8,000، وقمة نحو 190 قرب الخطوة 10,000، ثم هبوط بطيء
  إلى نحو 14.
- **ما يعنيه:** يقيس معيار التدرج قوة دفع دالة الخسارة للأوزان. يكون مرتفعًا عند تغيّر المهمة، في البداية وعند
  بدء GAN، ثم ينخفض مع استقرار النموذج.

**النتيجة:** كان وسيط معيار التدرج أعلى من حد القص، 10، في كل مرحلة. كانت نسبة الخطوات التي تجاوزت 10 تساوي
100% قبل الخطوة 40,000 و98.9% بعدها. لذلك كان القص نشطًا في كل خطوة تقريبًا. مع AdamW لا يضر ذلك غالبًا، لكن
القفزة الحقيقية لن تبدو مختلفة عن الخطوة العادية. رفع الحد إلى 50 أو 100، مثلًا، يجعله حارسًا حقيقيًا للقفزات.
اختبر ذلك كتجربة A/B قبل الاعتماد عليه.

**إشارات التحذير:** قفزة مفاجئة بمقدار عشر مرات أو أكثر لا تعود، تليها `nan`، أو معيار يرتفع باطراد آلاف
الخطوات.

#### المخطط السادس: الوقفات

![خسارة الوقفات ودقتها](img/06-pause-overfit.png)

هذا أوضح مؤشر على فرط الملاءمة في v1.

- **اللوحة العليا:** هبطت خسارة `pause` في التدريب من 0.16 إلى 0.004 على مقياس لوغاريتمي، أي صارت أصغر 40 مرة.
- **اللوحة السفلى:** ارتفعت `pause_accuracy` في التدريب إلى نحو 100%. بلغت دقة الوقفات في التحقق 0.963 قرب
  الخطوة 5,000، ثم هبطت ببطء إلى 0.930 عند الخطوة 79,955.

تعلّم متنبئ الوقفات أماكن الوقفات **في مقاطع التدريب**، لا أماكن توقف المتحدث العربي. على نص جديد يخطئ في نحو
قرار واحد من كل 14 قرار وقفة. بالنسبة للأذن، قد يفقد التنفس بين العبارات أو يضع وقفة في موضع خاطئ.

من الأسباب المحتملة عدم اتساق وقفات النموذج المعلّم، وتكرار التدريب 165 دورة تدريبية على مهمة صغيرة بنعم أو لا. الحلول التي
تستحق الاختبار: التوقف مبكرًا، وإضافة بيانات، أو زيادة الإسقاط على متنبئ المدة.

#### المخطط السابع: حدّة الصوت

![اتساع حدّة الصوت وخطؤها](img/07-pitch.png)

- `pitch_spread_ratio`: نحو 0.98 في التدريب، ونحو 0.88 إلى 0.91 في التحقق. يتحرك اللحن المتوقع على نص جديد أقل
  من لحن النموذج المعلّم بنحو 10%.
- `pitch_error_semitones`: نحو 0.8 في التدريب، ونحو 1.0 في التحقق. متوسط الخطأ أقل من نصف نغمة واحدة.

ينفصل خطا التدريب والتحقق بعد الخطوة 20,000 تقريبًا. هذا نمط فرط الملاءمة نفسه من المخطط الثاني، لكنه
أصغر.

بالنسبة للأذن، يصبح اللحن أمسطح. الإصلاح المجاني عند الاستدلال هو `--pitch-range 1.1`، كما في الدرس الثالث.

#### المخطط الثامن: سرعة التدريب

![الخطوات في الثانية](img/08-speed.png)

- نحو 7.75 خطوة في الثانية قبل الخطوة 8,000، ونحو 2.6 بعدها. تكلّف النقاد ثلاثة أضعاف الوقت.
- هبوط من نحو 2.6 إلى نحو 2.3 عند الخطوة 49,000. هذا هو الاستئناف بعد انقطاع الشبكة في E5b. عمل الجزء الثاني
  على حاوية جديدة وكان أبطأ بنحو 10%. أما التذبذب العابر الصغير قرب الخطوة 76,000 فهو الاستباق.

**إشارة التحذير:** هبوط السرعة ببطء مع الوقت في جزء واحد، وقد يعني ذلك تسرب ذاكرة أو قرصًا بطيئًا. السرعة
الأقل بكثير من هذه الأرقام على GPU نفسه تحتاج أيضًا إلى فحص باستخدام `nvidia-smi`، كما في المراجعة القسم 5
البند 5.

#### المخطط التاسع: رسم للمواءمة

![المواءمة](img/09-alignment.png)

هذا المخطط ليس من التدريب. إنه من `scripts/plot_alignments.py`، ويعرض مقطعًا واحدًا مع حدود الأصوات اللغوية التي
وجدتها أداة المواءمة. يشرح الدرس الثامن كيفية قراءته.

#### مقارنة تشغيلين

يرسم `scripts/plot_metrics.py` تشغيلًا واحدًا. لمقارنة تشغيلين، لا تُركب أرقام التحقق فوق بعضها مباشرة. تأكد
أولًا من أن كليهما يستخدم **مقاطع التحقق نفسها**. مجموعة البيانات الجديدة لها مجموعة تحقق جديدة، لذلك تكون أرقام
mel على مقياس مختلف. قارن التشغيلين على مجموعة التقييم الثابتة بصوت حقيقي، كما في الدرس التاسع.

تستطيع لوحة trackio، التي يغذّيها `scripts/trackio_feed.py` على Space باسم `abdullah/tiny-voca-ar-tracker`، عرض
عدة تشغيلات على مخطط واحد. تعيد تشغيل `metrics.jsonl` بعد انتهاء التشغيل، وليست مباشرة.

#### كل حقل في `metrics.jsonl`

كل صف هو متوسط `--log-every 10` خطوات. تحتوي الصفوف المسجلة عند الحفظ أيضًا على حقول `validation_*`.

##### دوال الخسارة، الأقل أفضل

`duration` و`pause` و`pitch` و`pitch_spread` و`voicing` و`energy` و`mel_head` و`stft` و`mel`: راجع الدرس الخامس.
`base_loss`: المجموع المرجّح دون المصطلح الخصومي. `loss`: المجموع الكلي.

##### الحقول الخصومية، من الخطوة 8,000

| الحقل | المعنى |
|---|---|
| `discriminator` | خسارة الناقد. 0.5 يعني أنه لا يستطيع التمييز، والقيمة القريبة من 0 يعني أنه مصيب دائمًا. |
| `adversarial` | خسارة النموذج المتعلّم الخصومية. 0.25 هي قيمة التعادل عندما يعطي الناقد الدرجة 0.5 للفئتين. |
| `feature_matching` | مسافة ميزات الطبقات الداخلية للنقاد بين الصوت الحقيقي والمزيف |
| `gan_scale` | العامل التلقائي على المصطلح الخصومي |

##### المؤشرات، اقرأها فهي ليست دوال خسارة

| الحقل | المعنى | نهاية v1، التحقق | الاتجاه الجيد |
|---|---|---:|---|
| `pitch_error_semitones` | متوسط خطأ حدّة الصوت على الإطارات المصوّتة | 1.00 | أقل |
| `pitch_spread_ratio` | اتساع حدّة الصوت المتوقع مقسومًا على المسجل | 0.91 | 1.0 |
| `voicing_accuracy` | نسبة الإطارات التي صُحّ تقدير صوتيتها | 0.961 | أعلى |
| `pause_accuracy` | نسبة قرارات الوقفة الصحيحة | 0.930 | أعلى |
| `pause_length_ratio` | إطارات الوقفة المتوقعة مقسومة على إطارات الوقفة المواءمة | | 1.0 |
| `duration_length_ratio` | طول المقطع المتوقع مقسومًا على الحقيقي | 0.984 | 1.0 |
| `duration_length_error` | متوسط الخطأ المطلق في الطول، كنسبة | | أقل |
| `teacher_fraction` | نسبة المقاطع التي تستخدم النبرة والإيقاع المسجلين | 0 | جدول زمني |

##### حالة التشغيل

| الحقل | المعنى |
|---|---|
| `step` و`elapsed_seconds` | موضع التشغيل |
| `steps_per_second` | السرعة |
| `audio_seconds_per_second` | ثواني الصوت المدرب عليها في كل ثانية من الزمن الفعلي |
| `learning_rate` | معدل التعلّم الحالي |
| `grad_norm` | معيار التدرج قبل القص |
| `frames` و`utterances` | المجموع خلال الخطوات العشر في الصف |

#### إلى أين تذهب بعد ذلك

- يشرح الدرس الثامن البيانات ورسم المواءمة.
- يربط الدرس العاشر كل إشارة تحذير بسبب وإصلاح.
- يشرح [مرجع المقاييس](metrics.md) كيفية حساب كل حقل، وما قد يضلله.

#### المفاهيم التي يجب تذكرها

##### Axes and phases

> **المحاور والمراحل.** اقرأ الوحدة والمقياس قبل الشكل، ثم ضع علامات على حدود الوصفة مثل بدء GAN. في المقياس اللوغاريتمي تمثل المسافات الرأسية المتساوية نسبًا متساوية.

*المفهوم كما تستخدمه الدرس 7*

##### Trend versus noise

> **الاتجاه مقابل الضوضاء.** متوسط الصف الخام 10 خطوات متذبذبة فقط، بينما الخط الداكن وسيط متحرك. تعرض نقاط التحقق الثابتة القدرة على التعميم، لكن ظروفها تختلف عن التدريب.

*المفهوم كما تستخدمه الدرس 7*

##### Plateau and overfitting

> **توقف التحسن وفرط الملاءمة.** منحنى تحقق مسطح مع استمرار تحسن التدريب إشارة توقف. استقرت `mel` المتوقعة في v1 بعد الخطوة 40,000، وهبطت دقة الوقفات مع اقتراب دقة التدريب من 100%.

*المفهوم كما تستخدمه الدرس 7*

##### Loss versus monitor

> **دالة الخسارة مقابل المؤشر.** توجه دالة الخسارة المرجّحة التحسين، بينما يترجم المؤشر النتيجة إلى كسر أو علاقة بين قيمتين أو وحدة موسيقية. اقرأ الاثنين لأن أحدهما قد يتحسن بينما يكشف الآخر مشكلة.

*المفهوم كما تستخدمه الدرس 7*

##### GAN health

> **سلامة GAN.** استقرار خسارتي الناقد والنموذج المتعلّم مع استقرار `gan_scale` أفضل من أي طرف متطرف. قيم LSGAN أهداف درجات، وليست احتمالات.

*المفهوم كما تستخدمه الدرس 7*

##### Gradient clipping

> **قص التدرج.** حد القص النشط في كل خطوة تقريبًا لم يعد يفصل التحديثات العادية عن القفزات. كان حد v1، 10، نشطًا في 100% من الخطوات قبل 40,000 و98.9% بعدها.

*المفهوم كما تستخدمه الدرس 7*
