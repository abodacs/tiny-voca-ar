# Lesson 1: What text-to-speech is

**Level:** beginner. **Time:** 20 minutes.

After this lesson, you can:

- Say what a sample, a frame and a spectrogram are.
- Say what pitch, voicing and energy are.
- Say what the teacher and the student are in this project.

## Sound is a list of numbers

A microphone measures air pressure many times each second. Each measurement is a **sample**. A list of samples is
a **waveform**.

This project uses 24,000 samples each second. This number is the **sample rate** (`sample_rate: 24000` in
`src/tiny_voca/config.py`). One second contains 24,000 amplitude samples. Saved project audio is kept within
[-1, 1], but raw model output can peak above 1 and is scaled before writing.

## A frame is a short slice of the waveform

A waveform changes too fast to describe sample by sample. So the model works on short slices. Each slice is a
**frame**.

The distance from the start of one frame to the start of the next is the **hop**. In this project, the hop is 256
samples (`hop: 256`).

- 256 samples at 24,000 samples per second = 10.7 milliseconds.
- So there are about 94 frames in one second of audio.

The model makes one set of predictions for each frame. When you read "frames" in a log, think "units of 10.7 ms".

## A spectrogram is a picture of sound

A **spectrogram** shows which frequencies are loud at each moment.

- The horizontal axis is time (frames).
- The vertical axis is frequency (low at the bottom, high at the top).
- The colour is loudness. Bright means loud.

The tool that makes a spectrogram is the **STFT** (short-time Fourier transform). It cuts the waveform into frames
and measures the frequencies in each frame. This project uses a window of 1,024 samples (`n_fft: 1024`).

### The mel scale

People hear the difference between 100 Hz and 200 Hz clearly. They hear the difference between 8,000 Hz and
8,100 Hz badly. The **mel scale** spaces the frequency bands like the ear does: many narrow bands at low
frequencies, few wide bands at high frequencies.

A **mel spectrogram** has 80 bands in this project (`n_mels: 80`). Each band is a **mel bin**. The model compares
its output with the recording in log-mel form. "Log" means the loudness is on a log scale, like decibels.

![A real mel spectrogram from this repo, with phoneme boundaries](img/09-alignment.png)

This is one clip from the E0 rehearsal (`work/e0`). The top panel is the mel spectrogram. The bright horizontal
stripes in vowels are the **harmonics**: multiples of the pitch. The bottom panel shows loudness (grey) and pitch
(red). Lesson 8 explains the white lines and the labels.

## Three things that describe a voice at each frame

| Name | What it is | Unit in this project |
|---|---|---|
| **Pitch** (F0) | How high the voice is. It is the frequency of the vocal folds. | log(F0 / 200 Hz). 200 Hz is `pitch_reference_hz`. |
| **Voicing** | Whether the vocal folds vibrate. Vowels and م ن ل are voiced. س ف ت are voiceless. | yes or no for each frame |
| **Energy** | How loud the frame is. | log energy |

A **semitone** is one step on a piano. 12 semitones double the frequency. The logs report pitch errors in
semitones, because the ear hears pitch in ratios.

Together, the pitch, the durations and the energy of a sentence are its **prosody**. Prosody is the melody and the
rhythm of speech. Flat or badly timed prosody is one major reason a voice sounds robotic.

## Letters are not sounds

The model does not read letters. It reads **phonemes**: the sounds of the language.

- كَتَبَ has 3 letters and 6 phonemes: k a t a b a.
- The **tashkeel** (harakat) decide the vowels. كُتِبَ is k u t i b a. The letters are the same. The sound is
  different.

The **front end** (`src/tiny_voca/text.py`) turns diacritized Arabic into phonemes. It is a set of rules, not a
model. It also marks **stress** (the strong syllable) and turns numbers and dates into words. The phoneme
inventory has 79 symbols (`vocab_size: 79`).

This is why tashkeel matters so much here. The model can only say the vowels that the front end gives it.

## Pace: phones per second

The **pace** of speech is measured in **phones per second**: phonemes spoken, divided by the seconds of speech.
Silence at the start and the end does not count.

| Reader | Phones per second |
|---|---:|
| Human ClArTTS narrator | 13.5 |
| Human ASC speaker (eval set) | 11.6 |
| v1 teacher (SILMA) | 9.3 to 9.6 |
| v1 student | 10.0 |
| Target for the next release | 11–15 phones/s by default; 13–20.5 phones/s for `7003`. |

You will see this unit in every lesson about quality. It is the number that showed what was wrong with v1.

## Loudness units

- **dBFS** (decibels relative to full scale): 0 dBFS is the loudest possible sample. Speech near -14 dBFS is a normal
  level for these clips.
- **LUFS** (loudness units relative to full scale): loudness as the ear hears it, over a whole clip. Broadcast speech
  is often set to -23 LUFS. Corpus v2 audio is normalized to -23 LUFS.

## What a TTS model does

A TTS model takes phonemes and makes a waveform. It must decide four things:

1. How long each phoneme lasts (the **duration**).
2. The pitch, voicing and energy of each frame.
3. The spectrum of each frame (the colour of the voice).
4. The waveform samples that have that spectrum.

Many systems split step 4 into a separate model, the **vocoder**. This project does not use a neural vocoder.
Lesson 3 explains what it uses instead.

## Teacher and student

This project does not record a person reading 12 hours of text. It uses a large TTS program to make the audio.

- The **teacher** is the large program. In v0.1.0 it was SILMA TTS (150 million parameters). It reads the corpus
  text and makes the training clips. It never trains. Corpus v2 uses VoxCPM2, with the voice slots `7001` and
  `7003` in the current `Config`.
- The **student** is this project's model. It has 4,537,867 parameters. It learns from the teacher's clips.

This method is **distillation**: a big model makes data, and a small model learns to copy it. The student is small
enough to run in a web browser, as an ONNX file of 21.4 MB.

The teacher data sets the main quality ceiling, but it is not an absolute limit. Training can average away some
teacher errors, and inference controls can change features such as pace. Systematic errors are harder to escape:
if the teacher is usually slow, the student is usually slow. If the teacher usually misreads a vowel, the student
learns the wrong vowel. Lesson 9 shows that v1's duration was 0.97 times the teacher's duration.

## Where to go next

- Lesson 2 shows the full pipeline, stage by stage.
- The [glossary](glossary.md) has every term with one meaning.

## Concepts to keep

- **Sample and sample rate.** A sample is one pressure measurement. The sample rate says how many measurements make one second, so 24,000 samples per second gives 24,000 numbers for each second of audio.
- **Frame and hop.** A frame is a short waveform slice, and the hop is the distance between frame starts. Here a 256-sample hop gives about 94 frames per second, which sets the model's time resolution.
- **Spectrogram and mel scale.** A spectrogram maps time and frequency to loudness. The mel scale gives more frequency resolution where hearing is more sensitive, and 80 mel bins keep that representation compact.
- **Pitch, voicing and energy.** Pitch tracks the vibration rate, voicing says whether the vocal folds vibrate, and energy tracks frame loudness. The model needs all three to shape a voice rather than produce a generic buzz.
- **Phonemes and tashkeel.** Letters do not determine every vowel in Arabic. The front end turns marked text into phonemes, so missing or wrong harakat can become wrong speech even when the model is healthy.
- **Prosody and pace.** Duration, pitch and energy create the melody and rhythm of speech. Phones per second measures pace without edge silence, which makes it useful for comparing readers and finding the v1 speed problem.
- **Teacher and student.** Distillation lets a small student learn from a large teacher's audio instead of recording a person for hours. Teacher data sets the main quality ceiling, while training and inference controls can still change the result.

## الترجمة العربية

### الدرس 1: ما هو تحويل النص إلى كلام

**المستوى:** مبتدئ. **الوقت:** 20 دقيقة.

بعد هذا الدرس، يمكنك:

- أن توضح ما العيّنة والإطار ومخطط الطيف.
- أن توضح ما حدّة الصوت والصوتية والطاقة.
- أن توضح ما النموذج المعلّم والنموذج المتعلّم في هذا المشروع.

#### الصوت قائمة من الأعداد

تقيس الميكروفونة ضغط الهواء مرات كثيرة في الثانية. كل قياس **عيّنة**، وقائمة العيّنات **موجة صوتية**.

يستخدم المشروع 24,000 عيّنة في الثانية. هذا العدد هو **معدل العيّنات** (`sample_rate: 24000` في
`src/tiny_voca/config.py`)، أي 24,000 قيمة سعة في كل ثانية. يُحفظ صوت المشروع داخل المجال [-1, 1]، لكن مخرج
النموذج الخام قد تتجاوز قممه 1؛ لذا يُعاد ضبط مغلبه قبل الكتابة.

#### الإطار مقطع قصير من الموجة الصوتية

تتغير الموجة الصوتية بسرعة كبيرة، لذا يصعب وصفها عيّنة بعيّنة. لذلك يعمل النموذج على مقاطع قصيرة. كل مقطع
**إطار**.

المسافة من بداية إطار إلى بداية الإطار التالي هي **القفزة** (`hop`). في هذا المشروع، طول القفزة 256 عيّنة
(`hop: 256`).

- 256 عيّنة بمعدل 24,000 عيّنة في الثانية تساوي 10.7 ميلي ثانية.
- لذلك تحتوي الثانية الواحدة من الصوت على نحو 94 إطارًا.

يقدّم النموذج مجموعة واحدة من التنبؤات لكل إطار. وإذا قرأت كلمة «frames» في سجل، فاعتبرها وحدات زمنية مدتها
10.7 ميلي ثانية.

#### مخطط الطيف صورة للصوت

يبيّن **مخطط الطيف** قوة كل تردد في كل لحظة.

- المحور الأفقي هو الزمن، مقيسًا بالإطارات.
- المحور الرأسي هو التردد، منخفضًا في الأسفل ومرتفعًا في الأعلى.
- اللون يمثل الجهارة. اللون الأفتح يعني جهارة أعلى.

الأداة التي تصنع مخطط الطيف هي **STFT**، أي تحويل فورييه الزمني القصير. تقسّم الموجة الصوتية إلى إطارات
وتقيس الترددات في كل إطار. يستخدم هذا المشروع نافذة طولها 1,024 عيّنة (`n_fft: 1024`).

##### مقياس ميل

يسمع الإنسان الفرق بين 100 Hz و200 Hz بوضوح. أما الفرق بين 8,000 Hz و8,100 Hz فيصعب تمييزه. يوزّع
**مقياس ميل** نطاقات الترددات كما يفعل الأذن: نطاقات كثيرة وضيقة عند الترددات المنخفضة، ونطاقات قليلة
وواسعة عند الترددات العالية.

يحتوي **مخطط الطيف بمقياس ميل** على 80 نطاقًا في هذا المشروع (`n_mels: 80`). كل نطاق هو **خانة ميل**
(mel bin). يقارن النموذج مخرجاته بالتسجيل بصيغة log-mel. وتعني كلمة «Log» أن الجهارة معروضة على مقياس
لوغاريتمي، شأنها شأن الديسيبل.

![مخطط طيف حقيقي بمقياس ميل من هذا المستودع، مع حدود الأصوات اللغوية](img/09-alignment.png)

هذا مقطع صوتي واحد من تجربة E0 (`work/e0`). اللوحة العلوية هي مخطط الطيف بمقياس ميل. الخطوط الأفقية
الفاتحة داخل حروف العلة هي **التوافقيات**، أي مضاعفات حدّة الصوت. وتعرض اللوحة السفلية الجهارة باللون
الرمادي وحدّة الصوت باللون الأحمر. يشرح الدرس 8 الخطوط البيضاء والعلامات.

#### ثلاثة أشياء تصف الصوت في كل إطار

| الاسم | ما هو | الوحدة في هذا المشروع |
|---|---|---|
| **حدّة الصوت** (F0) | ارتفاع الصوت أو انخفاضه، أي تردد اهتزاز الأحبال الصوتية. | log(F0 / 200 Hz). القيمة 200 Hz هي `pitch_reference_hz`. |
| **الصوتية** | ما إذا كانت الأحبال الصوتية تهتز أم لا. حروف العلة وم ن ل مصوّتة، أما س ف ت فغير مصوّتة. | نعم أو لا لكل إطار |
| **الطاقة** | جهارة الإطار. | لوغاريتم الطاقة |

**نصف النغمة** (semitone) هي درجة واحدة على البيانو. وترتفع الترددات بمقدار الضعف كل 12 نصف نغمة. وتعرض
أخطاء حدّة الصوت في السجلات بنصف النغمة، لأن الأذن تدرك حدّة الصوت من حيث النسب.

تشكّل حدّة الصوت والمدد والطاقة في الجملة معًا **النبرة والإيقاع**، أي لحن الكلام وإيقاعه. وضعف النبرة أو
الخطأ في توقيتها سبب رئيسي للصوت الآلي.

#### الحروف ليست أصواتًا

لا يقرأ النموذج الحروف، بل **الأصوات اللغوية** (الفونيمات): أصوات اللغة.

- كَتَبَ تتكون من 3 حروف و6 أصوات لغوية: k a t a b a.
- يحدد **التشكيل** (الحركات) حروف العلة. كُتِبَ تقرأ k u t i b a. الحروف هي نفسها، أما الصوت فهو مختلف.

تحوّل **الواجهة الأمامية** (`src/tiny_voca/text.py`) النص العربي المشكول إلى أصوات لغوية. وهي قواعد لا نموذج.
وتحدد **شدة المقطع**، أي المقطع القوي، وتحوّل الأرقام والتواريخ إلى كلمات. تحتوي قائمة الأصوات اللغوية على
79 رمزًا (`vocab_size: 79`).

لذلك يهم التشكيل كثيرًا هنا. لا يستطيع النموذج نطق حروف العلة التي لا تزوده بها الواجهة الأمامية.

#### وتيرة الكلام: عدد الأصوات اللغوية في الثانية

تُقاس **وتيرة الكلام** بعدد **الأصوات اللغوية في الثانية**: عدد الأصوات المنطوقة ÷ ثواني الكلام. ولا يُحتسب
السكون في بداية المقطع ونهايته.

| القارئ | الأصوات اللغوية في الثانية |
|---|---:|
| المؤدّي الصوتي البشري في ClArTTS | 13.5 |
| المتحدث البشري في ASC، مجموعة التقييم | 11.6 |
| النموذج المعلّم في v1، SILMA | 9.3 إلى 9.6 |
| النموذج المتعلّم في v1 | 10.0 |
| الهدف للإصدار التالي | من 11 إلى 15 صوتًا لغويًا في الثانية افتراضيًا، ومن 13 إلى 20.5 صوتًا لغويًا في الثانية لـ`7003`. |

سترى هذه الوحدة في كل درس عن الجودة. وهي التي كشفت مشكلة السرعة في v1.

#### وحدات الجهارة

- **dBFS**، أي الديسيبل بالنسبة إلى مستوى الملء الكامل: تمثل 0 dBFS أعلى عيّنة ممكنة. ويعدّ مستوى قريب من
  -14 dBFS مستوى طبيعيًا للكلام في هذه المقاطع.
- **LUFS**، أي وحدات الجهارة بالنسبة إلى مستوى الملء الكامل: تمثل الجهارة كما يدركها الأذن على مدى المقطع
  كله. يضبط البث الإذاعي الكلام غالبًا على -23 LUFS. وتُطبَّع مقاطع الصوت في corpus v2 على -23 LUFS.

#### ما الذي يفعله نموذج تحويل النص إلى كلام

يأخذ نموذج تحويل النص إلى كلام الأصوات اللغوية وينتج موجة صوتية. ويحدد أربعة أشياء:

1. مدة كل صوت لغوي، أي **المدة**.
2. حدّة الصوت والصوتية والطاقة في كل إطار.
3. طيف كل إطار، وهو لون الصوت.
4. عيّنات الموجة الصوتية التي تحمل هذا الطيف.

تفصل أنظمة كثيرة الخطوة الرابعة في نموذج مستقل يسمى **المرمّز الصوتي** (vocoder). لا يستخدم هذا المشروع
مرمّزًا صوتيًا عصبًا. يشرح الدرس 3 ما يستخدمه بدلًا من ذلك.

#### النموذج المعلّم والنموذج المتعلّم

لا يسجّل هذا المشروع شخصًا يقرأ نصًا مدته 12 ساعة. بل يستخدم برنامجًا كبيرًا لتحويل النص إلى كلام لإنتاج
الصوت.

- **النموذج المعلّم** هو البرنامج الكبير. في v0.1.0 كان SILMA TTS، وله 150 مليون معامل. يقرأ نص corpus
  وينتج مقاطع التدريب. ولا يتدرّب أبدًا. ويستخدم corpus v2 نموذج VoxCPM2، بخانتي الصوت `7001` و`7003`
  في `Config` الحالي.
- **النموذج المتعلّم** هو نموذج هذا المشروع. يحتوي على 4,537,867 معاملًا، ويتعلّم من مقاطع النموذج المعلّم.

تسمى هذه الطريقة **التقطير**: ينشئ نموذج كبير البيانات، ويتعلّم نموذج صغير محاكاتها. النموذج المتعلّم صغير
بما يكفي للعمل في متصفح الويب، كملف ONNX حجمه 21.4 MB.

تحدد بيانات المعلّم السقف الرئيسي للجودة، لكنه ليس حدًا مطلقًا. قد يمحو التدريب بعض أخطاء المعلّم بالمتوسط،
كما تستطيع أدوات التحكم في الاستنتاج تغيير خصائص مثل وتيرة الكلام. لكن الأخطاء المنهجية أصعب على التغلب
عليها: إذا كان المعلّم بطيئًا عادةً، كان المتعلّم بطيئًا عادةً. وإذا كان المعلّم يخطئ في نطق حرفِ علّةٍ غالبًا،
تعلّم المتعلّم النطق الخاطئ. ويبيّن الدرس 9 أن المدد التي تنبأ بها v1 كانت تساوي 0.97 من مدة النموذج المعلّم.

#### الخطوة التالية

- يعرض الدرس 2 مسار المعالجة كاملًا، مرحلة بعد مرحلة.
- يحتوي [مسرد المصطلحات](glossary.md) على كل مصطلح بمعنى واحد.

#### المفاهيم التي ينبغي تثبيتها

##### Sample and sample rate

> **العيّنة ومعدل العيّنات.** العيّنة قياس واحد لضغط الهواء. ويحدد معدل العيّنات عدد القياسات في الثانية. لذلك يعني 24,000 عيّنة في الثانية 24,000 رقم لكل ثانية من الصوت.

*المفهوم كما تستخدمه الدرس 1*

##### Frame and hop

> **الإطار والقفزة.** الإطار مقطع قصير من الموجة الصوتية، والقفزة هي المسافة بين بدايات الإطارات. تعطي القفزة التي طولها 256 عيّنة نحو 94 إطارًا في الثانية، وهي تحدد الدقة الزمنية للنموذج.

*المفهوم كما تستخدمه الدرس 1*

##### Spectrogram and mel scale

> **مخطط الطيف ومقياس ميل.** يربط مخطط الطيف الزمن والتردد بالجهارة. ويمنح مقياس ميل دقة ترددية أكبر في النطاق الذي يكون السمع فيه أكثر حساسية، وتحفظ 80 خانة ميل هذا التمثيل بصورة مدمجة.

*المفهوم كما تستخدمه الدرس 1*

##### Pitch, voicing and energy

> **حدّة الصوت والصوتية والطاقة.** تسجّل حدّة الصوت معدل الاهتزاز، وتوضّح الصوتية ما إذا كانت الأحبال الصوتية تهتز، وتقيس الطاقة جهارة الإطار. يحتاج النموذج إلى الثلاثة ليشكّل صوتًا بدل طنين عام.

*المفهوم كما تستخدمه الدرس 1*

##### Phonemes and tashkeel

> **الأصوات اللغوية والتشكيل.** لا تحدد الحروف وحدها كل حروف العلة في العربية. تحوّل الواجهة الأمامية النص المشكول إلى أصوات لغوية، لذلك قد يتحول نقص التشكيل أو خطؤه إلى كلام خاطئ حتى لو كان النموذج سليمًا.

*المفهوم كما تستخدمه الدرس 1*

##### Prosody and pace

> **النبرة والإيقاع ووتيرة الكلام.** تحدد المدة وحدّة الصوت والطاقة لحن الكلام وإيقاعه. ويقيس عدد الأصوات اللغوية في الثانية وتيرة الكلام باستبعاد السكون في البداية والنهاية، وهو مفيد لمقارنة القراء وكشف مشكلة السرعة في v1.

*المفهوم كما تستخدمه الدرس 1*

##### Teacher and student

> **النموذج المعلّم والنموذج المتعلّم.** يتيح التقطير لنموذج صغير التعلّم من صوت نموذج كبير بدلًا من تسجيل شخص لساعات. تحدد بيانات المعلّم السقف الرئيسي للجودة، بينما يستطيع التدريب وأدوات التحكم في الاستنتاج تغيير النتيجة.

*المفهوم كما تستخدمه الدرس 1*
