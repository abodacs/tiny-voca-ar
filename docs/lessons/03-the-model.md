# Lesson 3: Inside the model

**Level:** beginner to intermediate. **Time:** 30 minutes.

After this lesson, you can:

- Follow one sentence through the model, part by part.
- Say what each part predicts and how many parameters it has.
- Say why the model has no neural vocoder, and what that costs.

The code is `src/tiny_voca/model.py`. The sizes are in `src/tiny_voca/config.py`. To print the parameter table
yourself, run `PYTHONPATH=src python3 -m tiny_voca.inspect`.

## The model in one sentence

The model is a **feed-forward transformer** with a **source-filter** waveform head. "Feed-forward" means it is
not autoregressive: after it predicts durations, it produces all frames in parallel rather than generating one
frame after another. The design follows FastSpeech 2 (explicit durations and pitch) and DDSP (a signal-processing
synthesizer driven by a network).

## Follow one sentence through the model

Take the sentence كَتَبَ. The front end gives the tokens `<bos> k a t a b a . <eos>`.

### Part 1: the text encoder

Each token becomes a vector of 192 numbers (`channels: 192`). The model adds two more vectors: one for the stress
of the syllable and one for the voice. The voice slots are `F2` and `M2` in v0.1.0, and `7001` and `7003` in the
current `Config`. Then 4 transformer blocks (`encoder_layers: 4`) mix information between the tokens.

```mermaid
flowchart LR
    T[tokens + stress + voice] --> E[Text encoder<br/>4 blocks]
    E --> H[one 192-number vector per token]
```

Each block has two halves:

- **Self-attention** with 4 heads (`heads: 4`). Each token looks at every other token. Positions use **rotary
  embeddings**, which encode the distance between tokens, not the absolute position. They remove the trained-length
  limit, but sentences are still capped by `max_tokens: 512`.
- A **depthwise convolution** (kernel 7) and a small feed-forward layer (640 wide). The convolution looks at 3
  neighbours on each side. This helps with local effects, like a vowel next to an emphatic consonant.

Each half is wrapped in the same way: a **layer norm** first (it rescales the numbers to a stable range), then the
half, then the input is added back (a **residual** connection). This order is called **pre-norm**. It keeps deep
stacks stable from random weights.

Each block also uses **dropout** (`dropout: 0.1`). During training, it sets 10% of the values to zero at random. The
model cannot rely on any single value, so it learns more general patterns. Dropout is off during validation and
inference. More dropout is one lever against overfitting (lesson 7).

### Part 2: add the duration predictor

The **duration predictor** reads each token vector and predicts two numbers:

1. `log(1 + frames)`: how many frames the token lasts.
2. For a pause-capable token (`<bos>`, `<eos>`, punctuation, word boundary `<sp>`): is there a pause at all?

Why two outputs? A word boundary has no pause most of the time. One number would average "no pause" and "a long
pause" into a short pause everywhere. A yes-or-no output for presence avoids that.

```mermaid
flowchart LR
    T[tokens + stress + voice] --> E[Text encoder]
    E --> D[Duration predictor<br/>frames per token, pause yes/no]
```

During training, the model does not use its own durations. It uses the durations from the annotations (the
aligner). This is called **supervised durations**. During inference, the model uses its own predictions.

### Part 3: add the expansion

The **expansion** repeats each token vector by its number of frames. If `a` lasts 8 frames, its vector appears 8
times. Each copy also gets its relative position inside the token and the token's length. Now the model has one
vector per frame, not per token.

```mermaid
flowchart LR
    T[tokens + stress + voice] --> E[Text encoder]
    E --> D[Duration predictor]
    E --> X[Expand: repeat each token by its frames]
    D --> X
    X --> F[one vector per frame]
```

### Part 4: add frame transformer A and the prosody head

**Frame transformer A** has 2 blocks (`prosody_layers: 2`). It works on frames. Its head predicts three numbers
for each frame: pitch, voicing and energy. Together these frame-level values make the frame prosody. Duration is
the other main part of prosody.

```mermaid
flowchart LR
    T[tokens + stress + voice] --> E[Text encoder]
    E --> D[Duration predictor]
    E --> X[Expand]
    D --> X
    X --> A[Frame transformer A<br/>2 blocks]
    A --> R[pitch, voicing, energy]
```

### Part 5: add frame transformer B

**Frame transformer B** has 5 blocks (`acoustic_layers: 5`). It is the biggest part. It reads the output of A and
the prosody, and it predicts the shape of the spectrum for each frame.

Before B reads the prosody, the prosody is made "hard": voicing becomes exactly 0 or 1, and pitch and energy are
clipped to a safe range (`hard_prosody` in `model.py`). This is the same thing B receives at inference.

```mermaid
flowchart LR
    T[tokens + stress + voice] --> E[Text encoder]
    E --> D[Duration predictor]
    E --> X[Expand]
    D --> X
    X --> A[Frame transformer A]
    A --> R[pitch, voicing, energy]
    A --> B[Frame transformer B<br/>5 blocks]
    R --> B
    B --> P[filter shape per frame]
```

### Part 6: add the source-filter head

The last part makes the waveform. The final sample-generation step does not use a neural network. It uses classic
signal processing, driven by the filter values that frame transformer B predicted:

1. A **pulse train** at the predicted pitch. This is a buzz rich in harmonics. It is the "source" for voiced
   sounds.
2. A **noise** signal. This is the source for breath and for س ش ف.
3. A **filter** for each source. Frame transformer B predicts the filter of each frame as a short list of numbers
   (a **cepstrum**). The filter shapes the buzz into a vowel, and the noise into a fricative.
4. The two filtered signals are added. The result is a 24 kHz waveform.

```mermaid
flowchart LR
    T[tokens + stress + voice] --> E[Text encoder]
    E --> D[Duration predictor]
    E --> X[Expand]
    D --> X
    X --> A[Frame transformer A]
    A --> R[pitch, voicing, energy]
    A --> B[Frame transformer B]
    R --> B
    B --> P[filter shapes]
    R --> O[pulse train at pitch + noise]
    O --> S[Filter the sources]
    P --> S
    S --> W[waveform, 24 kHz]
```

This is the full model.

## Why there is no neural vocoder

A neural vocoder (like HiFi-GAN) has millions of parameters. Its job is to make periodic waves from a spectrum.
A tiny network does this badly: the voice becomes buzzy or unstable.

The source-filter head moves the hard part out of the network. The oscillator makes the periodic wave directly.
The network only predicts slow changes in the filter. That head has only 25,862 parameters.

The cost: the voice has a "vocoded" colour by design. Real vocal folds make pulses that are not perfect. The
adversarial phase (lesson 5) reduces this colour. It cannot remove it completely. The retro (section 3.2, cause 3)
lists this as a likely part of "robotic".

## Parameter table (measured)

From `python3 -m tiny_voca.inspect` on the current config:

| Part | Parameters | Share |
|---|---:|---:|
| Token, stress and voice embeddings | 17,280 | 0.4% |
| Text encoder (4 blocks) | 1,588,864 | 35.0% |
| Duration predictor | 123,906 | 2.7% |
| Frame transformer A + prosody head | 795,971 | 17.5% |
| Frame transformer B (5 blocks) | 1,985,984 | 43.8% |
| Source-filter head | 25,862 | 0.6% |
| **Total at inference** | **4,537,867** | |

Two parts exist only during training. They are not in the ONNX file:

| Training-only part | Parameters | Job |
|---|---:|---|
| Auxiliary mel head | 15,440 | Predicts the mel spectrogram from B's output. It gives B a direct target. |
| Waveform discriminators | 2,675,312 | The critics of the adversarial phase (lesson 5). |

`train.py` refuses to start if the inference model has more than 5,000,000 parameters.

## Inference controls

These settings change the audio at inference. They do not need retraining.

| Control | What it does | Free fix for v1 |
|---|---|---|
| `--speed` | Divides every predicted duration. 1.3 = 30% faster. | `--speed 1.3` gives 13.6 phones/s in the six-sentence check, the human pace. |
| `--pitch-shift` | Adds to log pitch. 0.058 is about one semitone. | |
| `--pitch-range` | Scales pitch movement around the sentence mean. Above 1 = livelier. | 1.1 to 1.2 |
| Voiced vowels | Every vowel frame is forced voiced. | On by default. It stops whispered vowels (lesson 10). |
| `pitch_jitter` | Small random pitch wobble, for a less perfect pulse. | In `synthesize()` only. Not a CLI flag yet. |

The model is **deterministic**. The same text, voice, settings and seed give the same audio every time. Every
"مرحبا" is identical under those conditions. The retro lists this as a blind spot for a conversational avatar.

## Where to go next

- Lesson 4 explains how training changes the 4.5 million numbers.
- Lesson 5 explains each loss, one for each prediction in this lesson.

## Concepts to keep

- **Tokens become frames.** The encoder works on phoneme tokens, then the duration predictor and expansion turn them into frame-level vectors. This separation lets the model decide timing before it decides sound.
- **Pause presence is a separate decision.** Most word boundaries have no pause, so one duration regressor would predict a small pause everywhere. A yes-or-no output keeps "no pause" distinct from "a long pause".
- **Prosody is predicted, then conditioned on.** Frame transformer A predicts pitch, voicing and energy, while frame transformer B consumes a clamped, discrete version of them. Training must therefore expose B to both recorded and predicted prosody.
- **The network predicts a filter, not every sample.** Frame transformer B outputs spectral filter shapes, and classic signal processing turns a pulse train and noise into the waveform. This keeps the model small and stable.
- **The source-filter head makes a tradeoff.** It avoids a large neural vocoder and its instability, but its idealised pulses leave a synthetic colour. The adversarial phase can reduce that colour, not erase it.
- **Training-only parts do not ship.** The auxiliary mel head helps train B, and the waveform critics train the adversarial phase. Neither belongs in the browser model.
- **Inference controls change behaviour without retraining.** Speed, pitch shift, pitch range and vowel voicing adjust an existing checkpoint. They are useful fixes, but they do not repair every error in the learned model.

## الترجمة العربية

### الدرس 3: داخل النموذج

**المستوى:** مبتدئ إلى متوسط. **الوقت:** 30 دقيقة.

بعد هذا الدرس، يمكنك:

- أن تتبع جملة واحدة داخل النموذج، جزءا بعد جزء.
- أن توضح ما يتنبأ به كل جزء وكم عدد معاملاته.
- أن توضح لماذا لا يحتوي النموذج على مرمّز صوتي عصبي، وما تكلفة ذلك.

الكود في `src/tiny_voca/model.py`، والأحجام في `src/tiny_voca/config.py`. ولطباعة جدول المعاملات بنفسك،
شغّل `PYTHONPATH=src python3 -m tiny_voca.inspect`.

#### النموذج في جملة واحدة

النموذج **محول تغذية أمامية** له **رأس المصدر والمرشّح** لإنتاج الموجة الصوتية. لا ينتج إطارا بعد آخر
اعتمادا على إطار سابق: بعد أن يتنبأ بالمدد، ينتج جميع الإطارات على التوازي. يتبع التصميم نموذج FastSpeech 2،
الذي يستخدم مددا وحدّة صوت صريحة، ونموذج DDSP، الذي يقوده مخلّق إشارات معالجة بشبكة عصبية.

#### تتبع جملة واحدة داخل النموذج

خذ الجملة كَتَبَ. تمنحها الواجهة الأمامية الرموز `<bos> k a t a b a . <eos>`.

##### الجزء 1: مرمّز النص

يصبح كل رمز متجها من 192 عددا (`channels: 192`). ويضيف النموذج متجهين آخرين: واحدا لنبرة المقطع، وواحدا
للصوت. خانتا الصوت هما `F2` و`M2` في v0.1.0، و`7001` و`7003` في `Config` الحالي. ثم تخلط 4 كتل من
المحول (`encoder_layers: 4`) المعلومات بين الرموز.

```mermaid
flowchart LR
    T[الرموز + النبرة + الصوت] --> E[مرمّز النص<br/>4 كتل]
    E --> H[متجه من 192 عددا لكل رمز]
```

لكل كتلة نصفان:

- **الانتباه الذاتي** بـ4 رؤوس (`heads: 4`). ينظر كل رمز إلى كل رمز آخر. تستخدم المواضع **تمثيلات دوّارة**
  ترمز إلى المسافة بين الرموز، لا إلى الموضع المطلق. وهي تلغي حد الطول الذي رآه النموذج أثناء التدريب، لكن
  الجمل تبقى محدودة بـ`max_tokens: 512`.
- **التفاف عميق الاتجاه** بنواة طولها 7، وطبقة تغذية أمامية صغيرة عرضها 640. ينظر الالتفاف إلى 3 جيران في
  كل جهة. وهذا يساعد على التأثيرات المحلية، مثل حرف علّة بجوار حرف ساكن مفخّم.

يغلّف كل نصف بالطريقة نفسها: **تطبيع الطبقة** أولا، لإعادة الأعداد إلى نطاق مستقر، ثم النصف، ثم تضاف
المدخلات مرة أخرى عبر **اتصال متبق**. تسمّى هذه الترتيب **ما قبل التطبيع**، ويحافظ على استقرار الأكوام
العميقة منذ الأوزان العشوائية.

تستخدم كل كتلة أيضا **الإسقاط** (`dropout: 0.1`). أثناء التدريب، تصفّر 10% من القيم عشوائيا. فلا يستطيع
النموذج الاعتماد على قيمة واحدة، ويتعلم أنماطا أعم. ويوقف الإسقاط أثناء التحقق والاستنتاج. وزيادة الإسقاط
أحد أساليب مواجهة فرط الملاءمة، كما في الدرس 7.

##### الجزء 2: إضافة متنبئ المدة

يقرأ **متنبئ المدة** متجه كل رمز ويتنبأ بعددين:

1. `log(1 + frames)`: عدد الإطارات التي يستمر فيها الرمز.
2. بالنسبة إلى رمز يمكن أن ترتبط به وقفة، مثل `<bos>` و`<eos>` وعلامات الترقيم وحد الكلمة `<sp>`: هل توجد وقفة أصلا؟

لماذا مخرجان؟ معظم حدود الكلمات بلا وقفة. وكان العدد الواحد سيجمع «لا وقفة» و«وقفة طويلة» في وقفة قصيرة في
كل مكان. ويتجنب مخرج نعم أو لا هذه المشكلة لأن وجود الوقفة قرار منفصل.

```mermaid
flowchart LR
    T[الرموز + النبرة + الصوت] --> E[مرمّز النص]
    E --> D[متنبئ المدة<br/>إطارات لكل رمز، نعم/لا للوقفة]
```

أثناء التدريب، لا يستخدم النموذج مدده المتوقعة. بل يستخدم المدد الواردة في الوسوم الصوتية التي أنتجتها أداة
المواءمة. تسمّى هذه **المدد المشرفة**. أما أثناء الاستنتاج، فيستخدم تنبؤاته.

##### الجزء 3: إضافة التوسيع

يكرر **التوسيع** متجه كل رمز بعدد إطارات مدته. إذا استمر `a` ثمانية إطارات، ظهر متجهه ثماني مرات. تحصل
كل نسخة أيضا على موضعها النسبي داخل الرمز وعلى طول الرمز. يصبح لدى النموذج الآن متجه واحد لكل إطار، لا
لكل رمز.

```mermaid
flowchart LR
    T[الرموز + النبرة + الصوت] --> E[مرمّز النص]
    E --> D[متنبئ المدة]
    E --> X[التوسيع: تكرار كل رمز بعدد إطارات]
    D --> X
    X --> F[متجه واحد لكل إطار]
```

##### الجزء 4: إضافة محول الإطارات A ورأس النبرة والإيقاع

يحتوي **محول الإطارات A** على كتلتين (`prosody_layers: 2`). ويعمل على الإطارات. ويتنبأ رأسه بثلاثة أعداد
لكل إطار: حدّة الصوت والصوتية والطاقة. تشكّل هذه القيم على مستوى الإطار النبرة والإيقاع فيه. وتعدّ المدة
الجزء الرئيسي الآخر من النبرة والإيقاع.

```mermaid
flowchart LR
    T[الرموز + النبرة + الصوت] --> E[مرمّز النص]
    E --> D[متنبئ المدة]
    E --> X[التوسيع]
    D --> X
    X --> A[محول الإطارات A<br/>2 كتلتان]
    A --> R[حدّة الصوت، الصوتية، الطاقة]
```

##### الجزء 5: إضافة محول الإطارات B

يحتوي **محول الإطارات B** على 5 كتل (`acoustic_layers: 5`). وهو أكبر جزء. يقرأ مخرج A والنبرة والإيقاع،
ويتنبأ بشكل طيف كل إطار.

قبل أن يقرأ B النبرة والإيقاع، تجعل القيم «صارمة»: تصبح الصوتية 0 أو1 تماما، وتقص حدّة الصوت والطاقة
إلى نطاق آمن (`hard_prosody` في `model.py`). وهذا هو نفس ما يتلقاه B أثناء الاستنتاج.

```mermaid
flowchart LR
    T[الرموز + النبرة + الصوت] --> E[مرمّز النص]
    E --> D[متنبئ المدة]
    E --> X[التوسيع]
    D --> X
    X --> A[محول الإطارات A]
    A --> R[حدّة الصوت، الصوتية، الطاقة]
    A --> B[محول الإطارات B<br/>5 كتل]
    R --> B
    B --> P[شكل المرشّح لكل إطار]
```

##### الجزء 6: إضافة رأس المصدر والمرشّح

يصنع الجزء الأخير الموجة الصوتية. ولا تستخدم خطوة توليد العيّنات النهائية شبكة عصبية. بل تستخدم معالجة
إشارات كلاسيكية، تقودها قيم المرشّح التي تنبأ بها محول الإطارات B:

1. **قطار نبضات** بحدّة الصوت المتوقعة. وهو طنين غني بالتوافقيات، ويعدّ «المصدر» للأصوات المصوّتة.
2. إشارة **ضجيج**. وهي مصدر النفس وحروف س ش ف.
3. **مرشّح** لكل مصدر. يتنبأ محول الإطارات B بمرشّح كل إطار في صورة قائمة قصيرة من الأعداد، وهي
   **السيفسترم** (cepstrum). يحوّل المرشّح الطنين إلى حرف علّة، والضجيج إلى حرف احتكاكي.
4. تجمع الإشارتان بعد ترشيحهما. والنتيجة موجة صوتية بمعدل 24 kHz.

```mermaid
flowchart LR
    T[الرموز + النبرة + الصوت] --> E[مرمّز النص]
    E --> D[متنبئ المدة]
    E --> X[التوسيع]
    D --> X
    X --> A[محول الإطارات A]
    A --> R[حدّة الصوت، الصوتية، الطاقة]
    A --> B[محول الإطارات B]
    R --> B
    B --> P[أشكال المرشّحات]
    R --> O[قطار نبضات بحدّة الصوت + ضجيج]
    O --> S[ترشيح المصادر]
    P --> S
    S --> W[موجة صوتية، 24 kHz]
```

هذا هو النموذج كاملا.

#### لماذا لا يوجد مرمّز صوتي عصبي

يحتوي المرمّز الصوتي العصبي، مثل HiFi-GAN، على ملايين المعاملات. ومهمته إنتاج موجات دورية من طيف.
تؤدي الشبكة الصغيرة هذه المهمة بشكل سيئ، فيصبح الصوت طنينا أو غير مستقر.

ينقل رأس المصدر والمرشّح الجزء الصعب خارج الشبكة. ينتج المذبذب الموجة الدورية مباشرة. ولا تتنبأ الشبكة
إلا بالتغيرات البطيئة في المرشّح. ولهذا الرأس 25,862 معاملا فقط.

وتتمثل التكلفة في أن للصوت لونا «مرمّزا» بحكم التصميم. فالأحبال الصوتية الحقيقية تنتج نبضات غير مثالية. وتقلل
المرحلة الخصومية، كما في الدرس 5، هذا اللون، لكنها لا تستطيع إزالته تماما. ويسجّل تقرير المراجعة، في
القسم 3.2 والسبب 3، هذا الاحتمال كجزء من «الصوت الآلي».

#### جدول المعاملات، مقيسا

من `python3 -m tiny_voca.inspect` على الإعدادات الحالية:

| الجزء | المعاملات | النسبة |
|---|---:|---:|
| تضمينات الرموز والنبرة والصوت | 17,280 | 0.4% |
| مرمّز النص، 4 كتل | 1,588,864 | 35.0% |
| متنبئ المدة | 123,906 | 2.7% |
| محول الإطارات A ورأس النبرة والإيقاع | 795,971 | 17.5% |
| محول الإطارات B، 5 كتل | 1,985,984 | 43.8% |
| رأس المصدر والمرشّح | 25,862 | 0.6% |
| **الإجمالي أثناء الاستنتاج** | **4,537,867** | |

يوجد جزءان للتدريب فقط، ولا يدخلان ملف ONNX:

| الجزء الخاص بالتدريب فقط | المعاملات | المهمة |
|---|---:|---|
| رأس ميل المساعد | 15,440 | يتنبأ بمخطط الطيف بمقياس ميل من مخرج B، ويمنح B هدفا مباشرا. |
| نقاد الموجة | 2,675,312 | يميزون الصوت الحقيقي من الصوت المتولد في المرحلة الخصومية، كما في الدرس 5. |

يرفض `train.py` البدء إذا تجاوز نموذج الاستنتاج 5,000,000 معامل.

#### أدوات التحكم أثناء الاستنتاج

تغير هذه الإعدادات الصوت أثناء الاستنتاج، ولا تحتاج إلى إعادة تدريب.

| أداة التحكم | ما تفعله | إصلاح مجاني لـ v1 |
|---|---|---|
| `--speed` | تقسّم كل مدة متوقعة. القيمة 1.3 تعني زيادة السرعة 30%. | تعطي `--speed 1.3` معدل 13.6 صوتا لغويا في الثانية في فحص الجمل الست، أي وتيرة الإنسان. |
| `--pitch-shift` | تضيف إلى لوغاريتم حدّة الصوت. القيمة 0.058 تساوي نحو نصف نغمة. | |
| `--pitch-range` | تضبط مدى حركة حدّة الصوت حول متوسط الجملة. القيمة الأكبر من1 تعني حيوية أكثر. | 1.1 إلى 1.2 |
| حروف العلة المصوّتة | تجبر كل إطار في حرف علّة على أن يكون مصوّتا. | مفعّلة افتراضيا، وتمنع نطق حروف العلة بصوت همسي، كما في الدرس 10. |
| `pitch_jitter` | ارتجاف صغير عشوائي في حدّة الصوت، لتقليل مثالية النبضة. | داخل `synthesize()` فقط، وليست خيار سطر أوامر بعد. |

النموذج **حتمي**. النص والصوت والإعدادات والبذرة نفسها تعطي الصوت نفسه في كل مرة. وتكون كل «مرحبا»
متطابقة في هذه الشروط. ويسجّل تقرير المراجعة هذه الخاصية كنقطة عمياء أمام الشخصية الافتراضية المحادثية.

#### إلى أين نذهب بعد ذلك

- يشرح الدرس 4 كيف يغيّر التدريب 4.5 مليون عدد.
- يشرح الدرس 5 كل دالة خسارة، واحدة لكل تنبؤ في هذا الدرس.

#### المفاهيم التي ينبغي تثبيتها

##### Tokens become frames

> **تتحول الرموز إلى إطارات.** يعمل المرمّز على رموز الأصوات اللغوية، ثم يحول متنبئ المدة والتوسيع هذه الرموز إلى متجهات على مستوى الإطار. ويسمح هذا الفصل للنموذج بتحديد التوقيت قبل تحديد الصوت.

*المفهوم كما تستخدمه الدرس 3*

##### Pause presence is a separate decision

> **وجود الوقفة قرار منفصل.** معظم حدود الكلمات بلا وقفة، لذلك كان المتنبئ الواحد سيقدّر وقفة صغيرة في كل مكان. ويميّز مخرج نعم أو لا بين «لا وقفة» و«وقفة طويلة».

*المفهوم كما تستخدمه الدرس 3*

##### Prosody is predicted, then conditioned on

> **تتنبأ النبرة والإيقاع ثم تُستخدم شرطًا لها.** يتنبأ محول الإطارات A بحدّة الصوت والصوتية والطاقة، بينما يستهلك محول الإطارات B نسخة محدودة النطاق وقيمتها ثنائية، 0 أو 1. لذلك يجب أن يتعرض B أثناء التدريب للنبرة والإيقاع المسجلة والمتوقعة معًا.

*المفهوم كما تستخدمه الدرس 3*

##### The network predicts a filter, not every sample

> **تتنبأ الشبكة بمرشّح، لا بكل عيّنة.** ينتج محول الإطارات B أشكال المرشحات الطيفية، وتحوّل معالجة الإشارات الكلاسيكية قطار النبضات والضجيج إلى موجة صوتية. وهذا يحافظ على صغر النموذج واستقراره.

*المفهوم كما تستخدمه الدرس 3*

##### The source-filter head makes a tradeoff

> **رأس المصدر والمرشّح مقايضة.** يتجنب مرمّزًا صوتيًا عصبًا كبيرًا وعدم استقراره، لكن نبضاته المثالية تترك لونًا اصطناعيًا. تستطيع المرحلة الخصومية تقليل اللون، لا محوه.

*المفهوم كما تستخدمه الدرس 3*

##### Training-only parts do not ship

> **الأجزاء الخاصة بالتدريب لا تُضمَّن في نموذج النشر.** يساعد رأس mel المساعد على تدريب B، ويدرّب نقاد الموجة المرحلة الخصومية. ولا يوجد أي منهما في نموذج المتصفح.

*المفهوم كما تستخدمه الدرس 3*

##### Inference controls change behaviour without retraining

> **أدوات الاستنتاج تغير السلوك من دون إعادة تدريب.** تضبط أدوات التحكم السرعة وحدّة الصوت ومداها وصوتية حروف العلة في نقطة حفظ قائمة. وهي إصلاحات مفيدة، لكنها لا تصلح كل خطأ في النموذج المتعلّم.

*المفهوم كما تستخدمه الدرس 3*
