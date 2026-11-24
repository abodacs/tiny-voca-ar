# Lesson 5: Every loss, and the adversarial phase

**Level:** intermediate. **Time:** 40 minutes.

After this lesson, you can:

- Name each loss in the total, what it measures and its weight.
- Say which losses carry most of the total.
- Say what the critics do, why the total loss jumps at step 8,000, and how `gan_scale` works.
- Say what a healthy adversarial phase looks like, and what v1 shows.

The code is `TrainingSystem.objective()` in `src/tiny_voca/train.py` and `src/tiny_voca/losses.py`.

## The total loss is a weighted sum

The trainer computes nine losses. It multiplies each by its weight and adds them. The weights are `WEIGHTS` in
`train.py`. You can change them with `--weights '{"mel": 5}'`.

| Loss | What it compares | How | Weight | v1 at step 1,000 | v1 at step 79,955 |
|---|---|---|---:|---:|---:|
| `duration` | Predicted and aligned frames per token | Squared error on log(1 + frames) | 1 | 0.095 | 0.048 |
| `pause` | Pause present or not, on pause-capable tokens | Binary cross-entropy | 1 | 0.164 | 0.0043 |
| `pitch` | Predicted and recorded log pitch | Absolute error. Untrusted frames count 10%. | 2 | 0.086 | 0.050 |
| `pitch_spread` | How much pitch moves in the sentence | Absolute error of the standard deviation | 2 | 0.019 | 0.0068 |
| `voicing` | Voiced or not, per frame | Binary cross-entropy | 1 | 0.122 | 0.049 |
| `energy` | Predicted and recorded energy | Absolute error | 1 | 0.221 | 0.105 |
| `mel_head` | Auxiliary mel head and the recorded mel | Absolute error | 2 | 0.190 | 0.114 |
| `stft` | The generated waveform's spectrum and the recording's | Multi-resolution STFT (3 sizes) | 2 | 1.129 | 0.950 |
| `mel` | The generated waveform's log-mel and the recording's | Absolute error | **10** | 0.477 | 0.328 |

### Which losses carry the total

Multiply each final value by its weight. At step 79,955:

- `mel`: 0.328 × 10 = 3.28
- `stft`: 0.950 × 2 = 1.90
- All other seven together: about 0.55

So `mel` and `stft` are about **90% of the non-adversarial loss**. The other losses are small numbers. A small number
does not mean "unimportant". The duration and pitch predictors decide the rhythm and the melody. But their loss
values will never dominate the total. Watch them on their own charts.

## Each loss, in plain words

### Duration and pause

`duration` uses log(1 + frames), not frames. A 2-frame error on a 4-frame consonant is big. A 2-frame error on a
40-frame pause is small. The log treats both fairly.

`duration` counts only tokens that have frames. `pause` is a separate yes-or-no target for pause-capable tokens
(lesson 3). A token can have the right pause decision and still have a poor duration estimate.

### Pitch and pitch spread

`pitch` is the absolute error of log pitch. The pitch tracker sometimes makes errors, such as octave jumps. Frames
marked "untrusted" by `continuous_pitch()` in `data.py` count only 10%.

`pitch_spread` addresses a known effect. A model that minimises an average error tends to predict a contour near the
middle, which is too flat. The trainer also compares the spread, or standard deviation, of pitch in each sentence.
This is the classic **global variance** correction.

The metric `pitch_spread_ratio` is predicted spread divided by recorded spread. 1.0 is perfect. v1 ended at 0.91 on
validation: its melody moves 9% less than the teacher's.

### The spectral losses: `stft` and `mel`

These compare the generated **waveform** with the recorded waveform. The waveform comes from the source-filter head.
The losses therefore send gradients through the whole model, from the encoder to the filters.

- `stft` uses three window sizes: 512, 1,024 and 2,048 samples. A small window sees fast changes. A large window sees
  fine frequency detail. Each size adds a log-magnitude distance and a **spectral convergence** term.
- `mel` is the log-mel distance. It has the highest weight, 10, because the mel scale follows how the ear resolves
  frequency.

Both losses ignore **phase**, the exact position of each wave cycle. Two waveforms can sound the same and still have
very different samples. To stop the model from learning one fixed phase, the trainer starts the oscillator at a random
phase with `random_phase=True`.

### `mel_head`

The auxiliary mel head predicts the mel spectrogram straight from frame transformer B. It gives B a direct, simple
target. The waveform losses must pass through the filter maths first. The head is thrown away at export.

## The adversarial phase

The spectral losses have one weakness. They reward the **average** spectrum. Fine detail that varies from clip to
clip, such as breath, small noise and voice texture, gets averaged away. The result can sound muffled or buzzy.

The fix is a **GAN**, or generative adversarial network. It adds **critics**, also called discriminators. A critic is a
second network. It looks at short windows of audio and scores whether each window is real, from the teacher, or fake,
from the student.

### The training game, step by step

Build it up in three parts.

First, the critic learns:

```mermaid
flowchart LR
    R[teacher window] --> C[Critic]
    F[student window] --> C
    C --> L[critic loss: say 1 for real, 0 for fake]
```

Then, add the student's reply. The student is now also trained to make the critic say "real":

```mermaid
flowchart LR
    R[teacher window] --> C[Critic]
    F[student window] --> C
    C --> L[critic loss]
    C --> A[adversarial loss: student wants 1 on fake]
```

Then, add **feature matching**. The critic's inner layers react to the real window in some pattern. The student is
also trained to cause the same pattern. This is a stable signal, even when the critic wins.

```mermaid
flowchart LR
    R[teacher window] --> C[Critic]
    F[student window] --> C
    C --> L[critic loss]
    C --> A[adversarial loss]
    C --> M[feature matching: inner layers alike]
```

### The critics in this repo

`Discriminators` in `losses.py` holds 8 critics:

- 5 **period critics** with periods 2, 3, 5, 7 and 11 samples. Each folds the waveform into rows of that length. It
  sees periodic structure, including pitch pulses.
- 3 **spectrogram critics** at the same 3 STFT sizes as the `stft` loss. They see texture in time and frequency.

The critics have 2,675,312 parameters. They are never exported.

Each step, the trainer takes `--crops 2` random windows of `--crop-samples 8192` samples, about 0.34 s, from each clip.
The critics see only these windows, not whole clips.

The loss form is **least squares**, or LSGAN. The critic wants 1 on real and 0 on fake. The student wants 1 on fake.
These are score targets, not measured probabilities.

### When it starts, and why the total loss jumps

The adversarial phase starts at `--gan-start 8000`. Before that, the student is too poor for a critic to teach it
anything useful. The critics would win at once.

At training step 8,000, a new term enters the total, so the total loss jumps. In v1 it went from 7.3 at step 8,000 to
about 41 at step 8,500. **This jump is expected. It is not a failure.** The log's first adversarial row is at step
8,010, after the phase has begun.

![Total loss of the v1 run](img/01-total-loss.png)

Also expected: the spectral losses get a little worse after the start. The student now trades some average accuracy
for realism. Validation `mel` rose from 0.488 at step 8,000 to 0.578 at step 10,000. It came back to 0.479 at step
20,000.

### `gan_scale`: the automatic balance

Fixed weights do not work for the adversarial term. In an early test, its gradient at the waveform was under 1% of
the spectral gradient. It did almost nothing.

So the trainer measures both gradients at the waveform, inside the critic windows. It then scales the combined
adversarial and feature-matching term so that its gradient is `--gan-ratio 0.7` times the spectral gradient. That
factor is `gan_scale`.

- `--gan-ramp 3000`: the ratio rises from 0 to 0.7 over 3,000 steps. The critics need time to warm up.
- `--gan-scale-max 2000`: an upper limit on the factor.
- `--feature-matching 30`: the weight of feature matching inside the adversarial term.

![Critic loss, adversarial loss and gan_scale in v1](img/04-gan-health.png)

### What v1 shows

Read the top panel first:

- **Critic loss** (red) fell from 0.75 to 0.15.
- **Adversarial loss** (blue) rose from about 0.4 to 0.77.

In least squares, a perfect stand-off has a critic loss near 0.5 and an adversarial loss near 0.25. At that point the
critic scores real and fake alike. v1 moved steadily **away** from that point. The critics separated real and fake
windows more and more clearly over the run.

This is common in vocoder GANs, and the run was stable. But it carries a message: the critics can hear a difference
in almost every window. That fits the "vocoded colour" of the source-filter head (lesson 3). It is evidence for
cause 3 in the retro (section 3.2). It is not proof.

Now read the bottom panel:

- `gan_scale` rose to about 30 near step 10,000 on the smoothed chart, then fell below 1 and stayed near 0.7 to 0.9.
  Individual logged rows were noisier and reached about 48.
- Early, the adversarial gradient was tiny, so the scale had to be large. Later, the critics became strong and their
  gradient grew, so the scale fell.

## The speed cost

The critics make each step about 3 times slower: 7.75 steps per second before step 8,000, about 2.5 after. Lesson
11 lists ways to make this phase cheaper.

## Where to go next

- Lesson 6 lists every flag in one table.
- Lesson 7 reads every chart of the v1 run.
- The [metrics reference](metrics.md) explains each training monitor and evaluation score in detail.

## Concepts to keep

- **Weighted objective.** Nine loss terms are added after weighting, and `mel` plus `stft` contribute about 90% of v1's non-adversarial total. Read the smaller terms separately because they control behaviour that the total can hide.
- **Log-duration target.** `duration` learns log(1 + frames), while `pause` learns a separate presence decision. This split lets short sounds and long silences use different targets.
- **Pitch spread.** Average pitch error can improve while the melody becomes flatter, so `pitch_spread` matches the standard deviation within each sentence. Its ratio should stay near 1.0.
- **Magnitude losses and phase.** `stft` and `mel` compare spectral magnitude, not wave-cycle phase, and random oscillator phase prevents a fixed-phase shortcut. Their gradients train the full waveform path.
- **Least-squares critics.** The critics learn to score real windows as 1 and fake windows as 0, while the student learns the opposite. Feature matching adds a steadier target from the critics' inner layers.
- **Adaptive GAN scaling.** `gan_scale` balances gradients at the waveform instead of trusting a fixed adversarial weight. The ratio ramps up while the critics warm up, and the cap prevents an extreme scale.

## الترجمة العربية

### الدرس الخامس: كل دالة خسارة، والمرحلة الخصومية

**المستوى:** متوسط. **الوقت:** 40 دقيقة.

بعد هذا الدرس، يمكنك:

- تسمية كل دالة خسارة في المجموع، وما تقيسه، ووزنها.
- تحديد دوال الخسارة التي تحمل معظم المجموع.
- شرح ما يفعله النقاد، ولماذا يقفز مجموع الخسارة عند الخطوة 8,000، وكيف يعمل `gan_scale`.
- وصف شكل المرحلة الخصومية السليمة، وما تظهره نسخة v1.

الشيفرة موجودة في `TrainingSystem.objective()` داخل `src/tiny_voca/train.py` و`src/tiny_voca/losses.py`.

#### مجموع الخسارة مجموع مرجّح

يحسب المدرّب تسع دوال خسارة. يضرب كل واحدة في وزنها ثم يجمعها. الأوزان موجودة في `WEIGHTS` داخل
`train.py`. يمكنك تغييرها باستخدام `--weights '{"mel": 5}'`.

| دالة الخسارة | ما تقارنه | الطريقة | الوزن | v1 عند الخطوة 1,000 | v1 عند الخطوة 79,955 |
|---|---|---|---:|---:|---:|
| `duration` | الإطارات المتوقعة والإطارات المواءمة لكل رمز | خطأ تربيعي على log(1 + frames) | 1 | 0.095 | 0.048 |
| `pause` | وجود وقفة أو غيابها على الرموز القابلة للوقفة | الإنتروبيا المتقاطعة الثنائية | 1 | 0.164 | 0.0043 |
| `pitch` | حدّة الصوت المسجلة والمتوقعة في مقياس اللوغاريتم | خطأ مطلق. الإطارات غير الموثوقة تُحتسب بنسبة 10%. | 2 | 0.086 | 0.050 |
| `pitch_spread` | مقدار حركة حدّة الصوت في الجملة | خطأ مطلق للانحراف المعياري | 2 | 0.019 | 0.0068 |
| `voicing` | ما إذا كان الإطار مصوّتا أم لا | الإنتروبيا المتقاطعة الثنائية | 1 | 0.122 | 0.049 |
| `energy` | الطاقة المتوقعة والمسجلة | خطأ مطلق | 1 | 0.221 | 0.105 |
| `mel_head` | رأس mel الإضافي وتمثيل mel المسجل | خطأ مطلق | 2 | 0.190 | 0.114 |
| `stft` | طيف الموجة الصوتية المولّدة وطيف التسجيل | STFT متعدد الدقة، ثلاثة أحجام | 2 | 1.129 | 0.950 |
| `mel` | تمثيل log-mel للموجة المولّدة وتمثيل التسجيل | خطأ مطلق | **10** | 0.477 | 0.328 |

##### دوال الخسارة التي تحمل المجموع

اضرب كل قيمة نهائية في وزنها. عند الخطوة 79,955:

- `mel`: 0.328 × 10 = 3.28
- `stft`: 0.950 × 2 = 1.90
- دوال الخسارة السبع الأخرى معًا: نحو 0.55

إذن تمثل `mel` و`stft` نحو **90% من الخسارة غير الخصومية**. أما الدوال الأخرى فقيمها صغيرة. القيمة الصغيرة لا
تعني أن الدالة «غير مهمة». فمتنبئا المدة وحدّة الصوت يحددان الإيقاع واللحن، لكن قيم خسارتهما لن تهيمن على
المجموع. راقبهما في مخططيهما المستقلين.

#### كل دالة خسارة بكلمات بسيطة

##### المدة والوقفة

تستخدم `duration` الدالة log(1 + frames) بدل الإطارات الخام. خطأ قدره إطاران على حرف ساكن مدته أربعة إطارات
كبير، أما خطأ إطاران على وقفة مدتها 40 إطارًا فصغير. يعامل مقياس اللوغاريتم الحالتين بعدالة.

تحتسب `duration` فقط الرموز التي لها إطارات. أما `pause` فهي قرار منفصل بنعم أو لا على الرموز القابلة
للوقفة، كما في الدرس الثالث. قد يصيب الرمز قرار الوقفة ويبقى تقدير مدة الرمز ضعيفًا.

##### حدّة الصوت واتساعها

`pitch` هي الخطأ المطلق في لوغاريتم حدّة الصوت. قد يرتكب متتبّع حدّة الصوت أخطاء، مثل القفزات
بطول أوكتاف. الإطارات التي تصفها `continuous_pitch()` في `data.py` بأنها «غير موثوقة» تُحتسب بنسبة 10% فقط.

تعالج `pitch_spread` تأثيرًا معروفًا. يميل نموذج يقلل متوسط الخطأ إلى توقع منحنى قريب من الوسط، أي مسطح أكثر من
اللازم. لذلك يقارن المدرّب أيضًا اتساع حدّة الصوت، أو انحرافها المعياري، داخل كل جملة. هذه هي تصحيح
**التباين العام** الكلاسيكي.

المقياس `pitch_spread_ratio` هو الاتساع المتوقع مقسومًا على الاتساع المسجل. القيمة 1.0 هي المثالية. انتهت v1
عند 0.91 في التحقق، أي أن لحنها يتحرك أقل من لحن النموذج المعلّم بنسبة 9%.

##### الخسارتان الطيفيتان: `stft` و`mel`

تقارن هاتان الدالتان **الموجة الصوتية** المولّدة بالتسجيل. تأتي الموجة من رأس المرشّح والمصدر، لذلك تمرّ
التدرجات عبر النموذج كله، من المرمّز إلى المرشّحات.

- يستخدم `stft` ثلاث أحجام نوافذ: 512 و1,024 و2,048 عينة. ترى النافذة الصغيرة التغيرات السريعة، وترى النافذة
  الكبيرة التفاصيل الترددية الدقيقة. يضيف كل حجم مسافة لوغاريتمية للمقدار الطيفي ومصطلح **التقارب الطيفي**.
- `mel` هي مسافة log-mel. لها أعلى وزن، 10، لأن مقياس mel يقارب الطريقة التي تفصل بها الأذن الترددات.

تتجاهل الخسارتان **الطور**، أي موضع كل دورة موجية بدقة. قد تبدو موجتان متشابهتين صوتيًا مع أن عيناتهما
مختلفة جدًا. ولمنع النموذج من تعلّم طور ثابت، يبدأ المدرّب المذبذب بطور عشوائي عبر `random_phase=True`.

##### `mel_head`

يتوقع رأس mel الإضافي تمثيل mel مباشرة من محوّل الإطارات B. يمنح ذلك B هدفًا مباشرًا وبسيطًا، بينما يجب أن
تمرّ خسارتا الموجة أولًا بحسابات المرشّح. يُستبعد هذا الرأس عند التصدير.

#### المرحلة الخصومية

للخسارتين الطيفيتين ضعف واحد. تكافئان **الطيف المتوسط**. أما التفاصيل الدقيقة التي تختلف من مقطع إلى آخر، مثل
التنفس والضوضاء الخفيفة وملمس الصوت، فتتلاشى في المتوسط. قد يصبح الناتج مكتومًا أو فيه طنين.

الحل هو **الشبكة الخصومية التوليدية**، أو GAN. تضيف هذه الشبكة **نقادًا**، ويسمون أيضًا مُميّزات. الناقد شبكة ثانية
تنظر إلى نوافذ صوتية قصيرة وتعطي درجة تدل على ما إذا كانت النافذة حقيقية من النموذج المعلّم أم مزيفة من النموذج المتعلّم.

##### لعبة التدريب خطوة بخطوة

نبنيها على ثلاث مراحل.

أولًا، يتعلّم الناقد:

```mermaid
flowchart LR
    R[نافذة النموذج المعلّم] --> C[ناقد]
    F[نافذة النموذج المتعلّم] --> C
    C --> L[خسارة الناقد: 1 للحقيقي و0 للمزيف]
```

ثم نضيف ردّ النموذج المتعلّم. يصبح النموذج المتعلّم مدربًا أيضًا على جعل الناقد يقول «حقيقي»:

```mermaid
flowchart LR
    R[نافذة النموذج المعلّم] --> C[ناقد]
    F[نافذة النموذج المتعلّم] --> C
    C --> L[خسارة الناقد]
    C --> A[الخسارة الخصومية: يريد النموذج المتعلّم 1 للمزيف]
```

ثم نضيف **مطابقة الخصائص**. تتفاعل الطبقات الداخلية للناقد مع النافذة الحقيقية في نمط معين. يُدرَّب النموذج المتعلّم أيضًا
على إنتاج النمط نفسه. هذه إشارة مستقرة حتى عندما يفوز الناقد.

```mermaid
flowchart LR
    R[نافذة النموذج المعلّم] --> C[ناقد]
    F[نافذة النموذج المتعلّم] --> C
    C --> L[خسارة الناقد]
    C --> A[الخسارة الخصومية]
    C --> M[مطابقة الخصائص: تشابه ميزات الطبقات الداخلية]
```

##### النقاد في هذا المستودع

يحتوي `Discriminators` في `losses.py` على 8 نقاد:

- خمسة **نقاد دوريين**، بأطوال دورية مقدارها 2 و3 و5 و7 و11 عينة. يطوي كل ناقد الموجة في صفوف بهذا الطول، فيرى البنية
  الدورية، بما فيها نبضات حدّة الصوت.
- ثلاثة **نقاد طيفيين** بأحجام STFT الثلاثة نفسها التي يستخدمها `stft`. يرون الملمس في الزمن والتردد.

للنقاد 2,675,312 معاملًا. لا يُصدّر أي منها.

في كل خطوة، يأخذ المدرّب `--crops 2` نافذتين عشوائيتين بطول `--crop-samples 8192` عينة، أي نحو 0.34 ثانية،
من كل مقطع. لا يرى النقاد إلا هذه النوافذ، لا المقطع كله.

صيغة الخسارة هي **المربعات الصغرى**، أو LSGAN. يريد الناقد إعطاء 1 للحقيقي و0 للمزيف، ويريد النموذج المتعلّم إعطاء
1 للمزيف. هذه أهداف درجات، وليست احتمالات مقيسة.

##### وقت البدء، ولماذا يقفز مجموع الخسارة

تبدأ المرحلة الخصومية عند `--gan-start 8000`. قبل ذلك يكون النموذج المتعلّم ضعيفًا جدًا بحيث لا يستطيع ناقد أن يعلّمه
شيئًا مفيدًا، وسيفوز النقاد فورًا.

عند خطوة التدريب 8,000 يدخل مصطلح جديد إلى المجموع، لذلك يقفز مجموع الخسارة. في v1 انتقل من 7.3 عند
الخطوة 8,000 إلى نحو 41 عند الخطوة 8,500. **هذه القفزة متوقعة، وليست فشلًا.** أول صف خصومي في السجل عند
الخطوة 8,010، بعد بدء المرحلة.

![مجموع الخسارة في تشغيل v1](img/01-total-loss.png)

ومن المتوقع أيضًا أن تسوء الخسارتان الطيفيتان قليلًا بعد البداية. يبادل النموذج المتعلّم الآن بعض دقة المتوسط بالواقعية.
ارتفعت `mel` في التحقق من 0.488 عند الخطوة 8,000 إلى 0.578 عند الخطوة 10,000، ثم عادت إلى 0.479 عند الخطوة
20,000.

##### `gan_scale`: الموازنة التلقائية

الأوزان الثابتة لا تصلح للمصطلح الخصومي. في اختبار مبكر كان تدرّجه عند الموجة أقل من 1% من التدرج الطيفي،
فلم يكن يؤثر تقريبًا.

لذلك يقيس المدرّب التدرجين عند الموجة، داخل نوافذ النقاد. ثم يضرب المصطلح المجمع للخسارة الخصومية ومطابقة
الخصائص في عامل يجعل تدرّجه يساوي `--gan-ratio 0.7` مرة التدرج الطيفي. هذا العامل هو `gan_scale`.

- `--gan-ramp 3000`: ترتفع النسبة من 0 إلى 0.7 خلال 3,000 خطوة، حتى يستعد النقاد.
- `--gan-scale-max 2000`: حد أعلى للعامل.
- `--feature-matching 30`: وزن مطابقة الخصائص داخل المصطلح الخصومي.

![خسارة الناقد والخسارة الخصومية و`gan_scale` في v1](img/04-gan-health.png)

##### ما تظهره v1

اقرأ اللوحة العليا أولًا:

- **خسارة الناقد** بالأحمر هبطت من 0.75 إلى 0.15.
- **الخسارة الخصومية** بالأزرق ارتفعت من نحو 0.4 إلى 0.77.

في صيغة المربعات الصغرى، يكون التعادل المثالي عند خسارة ناقد قريبة من 0.5 وخسارة خصومية قريبة من 0.25. عند
هذه النقطة يعطي الناقد الدرجة نفسها للحقيقي والمزيف. ابتعدت v1 باستمرار **عن** هذه النقطة، وأصبح النقاد يفصلون
بين النوافذ الحقيقية والمزيفة وضوحًا أكبر مع تقدّم التشغيل.

هذا شائع في شبكات GAN الخاصة بالمرمّزات الصوتية، وكان التشغيل مستقرا. لكنه يحمل رسالة: يستطيع النقاد سماع
فرق في كل نافذة تقريبا. وهذا يتفق مع «اللون الصوتي المرمّز» في رأس المصدر والمرشّح، كما في الدرس الثالث.
إنه دليل على السبب الثالث في المراجعة، القسم 3.2، وليس إثباتا له.

اقرأ الآن اللوحة السفلى:

- ارتفع `gan_scale` إلى نحو 30 قرب الخطوة 10,000 في المخطط المُنعَّم، ثم هبط ниже 1 واستقر قرب 0.7 إلى 0.9.
  كانت الصفوف الفردية في السجل أكثر تقلبًا ووصلت إلى نحو 48.
- في البداية كان التدرج الخصومي صغيرًا جدًا، فاحتاج العامل إلى قيمة كبيرة. لاحقًا أصبح النقاد أقوى وكبر
  تدرّجهم، فهبط العامل.

#### كلفة السرعة

تجعل النقاد كل خطوة أبطأ بنحو ثلاث مرات: 7.75 خطوة في الثانية قبل الخطوة 8,000، ونحو 2.5 بعدها. يعرض
الدرس الحادي عشر طرائق لتقليل كلفة هذه المرحلة.

#### إلى أين تذهب بعد ذلك

- يعرض الدرس السادس كل خيار في جدول واحد.
- يقرأ الدرس السابع كل مخطط من مخططات تشغيل v1.
- يشرح [مرجع المقاييس](metrics.md) كل مؤشر تدريب ودرجة تقييم بالتفصيل.

#### المفاهيم التي يجب تذكرها

##### Weighted objective

> **الهدف المرجّح.** تُجمع تسع دوال خسارة بعد ضربها في أوزانها، وتسهم `mel` و`stft` بنحو 90% من المجموع غير الخصومي في v1. اقرأ المصطلحات الأصغر منفصلة لأنها تتحكم في سلوك قد يخفيه المجموع.

*المفهوم كما تستخدمه الدرس 5*

##### Log-duration target

> **هدف المدة اللوغاريتمي.** تتنبأ `duration` بالقيمة log(1 + frames)، بينما تتعلّم `pause` قرار وجود منفصلًا. يسمح هذا الفصل للأصوات القصيرة والسكون الطويل باستخدام هدفين مختلفين.

*المفهوم كما تستخدمه الدرس 5*

##### Pitch spread

> **اتساع حدّة الصوت.** قد يتحسن متوسط خطأ الحدّة بينما يصبح اللحن أمسطح، لذلك تطابق `pitch_spread` الانحراف المعياري داخل كل جملة. ينبغي أن تبقى نسبتها قريبة من 1.0.

*المفهوم كما تستخدمه الدرس 5*

##### Magnitude losses and phase

> **خسارتا المقدار تتجاهلان الطور.** تقارن `stft` و`mel` مقدار الطيف، لا طور دورة الموجة، ويمنع الطور العشوائي للمذبذب اختصار الطور الثابت. تمرّ تدرجاتهما عبر مسار الموجة كله.

*المفهوم كما تستخدمه الدرس 5*

##### Least-squares critics

> **نقاد المربعات الصغرى.** يتعلّم النقاد إعطاء درجة 1 للنوافذ الحقيقية و0 للمزيفة، ويتعلّم النموذج المتعلّم العكس. تضيف مطابقة الخصائص هدفًا أكثر استقرارًا من الطبقات الداخلية للنقاد.

*المفهوم كما تستخدمه الدرس 5*

##### Adaptive GAN scaling

> **تحجيم GAN التكيفي.** يوازن `gan_scale` بين التدرجات عند الموجة بدل الاعتماد على وزن خصومي ثابت. ترتفع النسبة تدريجيًا أثناء استعداد النقاد، ويمنع الحد الأعلى عاملًا متطرفًا.

*المفهوم كما تستخدمه الدرس 5*
