# Lesson 15: The conversation loop

**Level:** wider field. **Time:** 25 minutes.

This lesson walks one turn of a voice agent, stage by stage. Each stage has a job, a name, and a way to break.
The table at the end maps symptom to stage to fix, like lesson 10 does for training glitches.

The seven stages are a diagnostic model, not a required implementation. A product can merge stages or run them at
the same time. This repo has no voice agent. It uses ASR and transcripts offline in the corpus pipeline.

After this lesson, you can:

- Name every stage of one spoken turn.
- Say how each stage breaks and what the fix looks like.
- Point at this repo's uses of the same tools (ASR, transcription) outside a conversation.

## One turn, seven stages

1. **Capture.** The microphone hands over a raw signal full of room noise and, in full-duplex systems, the agent's own playback.
2. **Voice activity detection (VAD).** Decides whether speech is present in the signal at all.
3. **Endpointing.** Decides the user has finished their turn.
4. **Speech-to-text.** Turns audio into words while the user is still speaking.
5. **The model's turn.** An LLM reads the text and writes the reply. It may call tools, retrieve documents, or refuse.
6. **Text-to-speech.** The reply becomes audio and starts playing (streaming, lesson 14).
7. **Barge-in watch.** While speaking, a full-duplex agent keeps listening for an interruption.

## Stage 1: capture, and the echo problem

The agent hears its own voice. It just said a sentence through the speaker, and the microphone picks it up as
**echo**. **Acoustic echo cancellation (AEC)** subtracts the known playback from the mic signal, so the agent does
not hear itself and trigger on it.

Two companions:

- **Noise suppression** reduces steady background sound: fans, traffic, hum.
- **Voice isolation** goes further: keep the intended speaker, suppress competing voices.

Get this stage wrong and every later stage inherits the damage: VAD triggers on the TV, the STT reads the agent's
own last sentence, and the agent interrupts itself.

## Stage 2: VAD

A **voice activity detector** answers one question per frame: speech or no speech? Simple ones threshold the
energy; better ones use small models. Its failures are two-sided:

- **False positive**: noise judged as speech. The agent wakes up and answers nobody.
- **False negative**: soft speech judged as silence. The agent misses the start of the turn and clips the first
  word.

Arabic adds a trap: fricative-heavy words and breathy pauses can sit close to the energy floor, so energy-only VADs
may clip them.

## Stage 3: endpointing

**Endpointing** decides the turn is over so processing can advance. The classic method is a silence timer: no
speech for 700 ms, end the turn. The failure is the human pause: «أريد أن أحجز… ليوم الجمعة». A timer cuts in
and the agent answers a half sentence.

**Semantic turn detection** hands the job to a model that reads the partial transcript and asks a different
question: is this sentence *complete in meaning*? It costs latency and compute, but it can reduce mid-sentence
cut-offs. Production agents often run both: the timer as a floor, the semantic check as the judge. Neither method
is perfect, so test both on real pauses.

## Stage 4: STT and the two transcripts

While the user speaks, the recogniser emits an **interim transcript**: provisional text that can change as more
audio arrives («أريد أن أحجز» ← «أريد أن أحجز رحلة طيران»). When endpointing closes the turn, the recogniser
fixes a **final transcript**: a segment it marks as complete. For a transactional reply, act on the final transcript
or a stable endpoint, not on every interim update. Acting too early answers questions nobody finished asking.

This repo already lives with transcripts, just offline: Whisper's transcript is what screening and WER compare
against the source text (lessons 8 and 9). Same tool, no clock pressure. A companion tool, **speaker
diarization**, labels which speaker spoke when in a recording. No agent stage here needs it, but data preparation
for multi-speaker corpora does.

## Stage 5: the model's turn

The LLM stage is where the agent reasons and acts:

- **Tool calling** (function calling): the model asks for an external action, such as checking a calendar or looking up an order.
- **Retrieval-augmented generation (RAG)**: the model retrieves documents into its prompt before answering, instead of trusting memory.
- The **context window** bounds how much of the conversation the model can see at once.
- **Guardrails** are the rules and checks that constrain what the agent may say or do.
- A **hallucination** is generated content that is false or unsupported by the evidence. In a spoken agent it
  sounds confident, which makes it worse than a crash.

Arabic adds a stack of its own: dialect versus MSA, mid-sentence **code-switching** (lesson 9, eval kind 10), and
the tashkeel contract before any Arabic TTS can read the reply.

## Stages 6 and 7: speaking, and being interrupted

The reply starts streaming out of the TTS. Three events can follow:

- The user **barges in**. The agent must stop its own audio and hand the turn over. The time from the start of
  the user's interruption at the microphone to the agent's audio stopping is the **interruption latency**.
- The user makes a **backchannel**: a brief "mm-hmm" that signals attention without taking a turn. The agent must
  not treat it as an interruption. Getting this wrong produces a **false interruption**: the agent wrongly stops
  for a noise or a listening sound.
- Nobody interrupts. The agent finishes playback, and control returns to the user. Endpointing then detects the
  user's next turn.

**Turn-taking** is the coordination layer for all of this: who speaks, who listens, and when turns change. Full
duplex (lesson 14) makes listening during agent speech possible; the policy above is what makes it polite.

## Symptom to stage to fix

| Symptom | Stage | Usual cause | Fix |
|---|---|---|---|
| Agent answers nobody | Capture or VAD | Noise judged as speech | AEC, noise suppression, VAD threshold |
| Agent misses the first word | VAD or endpointing | Turn start detected late | Keep capture running; reduce VAD and endpoint delay |
| Agent cuts the user off | Endpointing | Silence timer too short | Semantic turn detection; longer floor |
| Agent answers a half sentence | Endpointing | Timer fired on a pause | Semantic turn detection |
| Agent replies to the wrong words | STT | Accented or code-switched speech | Language hints; entity checks (lesson 16) |
| Agent interrupts itself | Capture | No echo cancellation | AEC with the playback reference |
| Agent stops when the user says "mm-hmm" | Barge-in watch | Backchannel read as an interruption | Backchannel filter before cancelling |
| Agent keeps talking over the user | Barge-in watch | Interruption not detected | Full-duplex capture; shorter interruption latency |
| Agent invents facts | Model turn | Hallucination | RAG, guardrails, entity accuracy scoring |

## Where to go next

- Lesson 16 scores this loop: latency, transcripts, task success.
- Lesson 10 is the same exercise for training glitches.
- Back to the [course index](README.md).

## Concepts to keep

- **Voice activity detection.** VAD labels frames as speech or non-speech. A false wake-up and a clipped first word are different failures and need different tests.
- **Endpointing.** This stage decides when the user's turn is complete. A fixed silence timer is cheap but can cut into a thinking pause.
- **Semantic turn detection.** A model checks whether the partial transcript is complete in meaning. It can reduce premature turn endings, at the cost of more compute and latency.
- **Acoustic echo cancellation.** AEC removes the known playback signal from the microphone input. Without it, a full-duplex agent can respond to its own voice.
- **Final transcript.** Interim text can change while the user speaks. A transactional action should wait for a stable final transcript or endpoint.
- **Barge-in.** The user takes the floor while the agent is speaking. Detection, playback cancellation and turn handover must all happen quickly.
- **Backchannel.** A short listening sound such as "mm-hmm" does not take the floor. Treating it as an interruption creates a false interruption.
- **Turn-taking.** The policy decides who speaks, who listens and when control changes. Full-duplex audio makes the policy possible, but does not choose it.

## الترجمة العربية

### الدرس 15: حلقة المحادثة

**المستوى:** المجال الأوسع. **الوقت:** 25 دقيقة.

يمشي هذا الدرس على دور واحد لوكيل صوتي، مرحلة بمرحلة. لكل مرحلة مهمة واسم وطريقة لاختلالها. يحول الجدول في النهاية العرض إلى مرحلة وإصلاح، كما يفعل الدرس 10 مع أعطال التدريب.

المراحل السبع نموذج تشخيصي، وليست تنفيذا إلزاميا. يستطيع المنتج دمج مراحل أو تشغيلها في الوقت نفسه. هذا المستودع لا يملك وكيلا صوتيا. ويستخدم ASR والنصوص المنقولة دون اتصال في مسار المجموعة الصوتية.

بعد هذا الدرس، يمكنك:

- تسمية كل مرحلة في دور منطوق واحد.
- شرح كيفية اختلال كل مرحلة وما يبدو عليه الإصلاح.
- الإشارة إلى استخدامات هذا المستودع للأدوات نفسها، مثل ASR وتحويل الكلام إلى نص، خارج المحادثة.

#### دور واحد في سبع مراحل

1. **الالتقاط.** يسلم الميكروفون إشارة خام فيها ضوضاء الغرفة، وفي الأنظمة المزدوجة بالكامل صوت الوكيل نفسه.
2. **كشف النشاط الصوتي (VAD).** يقرر ما إذا كان الكلام موجودا في الإشارة أصلا.
3. **تحديد نهاية الدور.** يقرر أن المستخدم انتهى من دوره.
4. **تحويل الكلام إلى نص.** يحول الصوت إلى كلمات بينما المستخدم ما زال يتكلم.
5. **دور النموذج.** يقرأ LLM النص ويكتب الرد. وقد يستدعي أدوات، أو يسترجع وثائق، أو يرفض.
6. **تحويل النص إلى كلام.** يتحول الرد إلى صوت ويبدأ التشغيل (البث المدفق، الدرس 14).
7. **مراقبة المقاطعة.** يستمر الوكيل المزدوج بالكامل في الاستماع بحثا عن مقاطعة أثناء الكلام.

#### المرحلة 1: الالتقاط ومشكلة الصدى

يسمع الوكيل صوته. لقد نطق جملة عبر مكبر الصوت، فيلتقطها الميكروفون على أنها **صدى**. يزيل **إلغاء الصدى الصوتي (AEC)** إشارة التشغيل المعروفة من إشارة الميكروفون، حتى لا يسمع الوكيل نفسه ويستجيب له.

ومعه أداتان:

- **خفض الضوضاء:** يقلل الأصوات الخلفية الثابتة، مثل المراوح والمرور والأطنان.
- **عزل الصوت:** يذهب أبعد من ذلك، فيحتفظ بالمتحدث المقصود ويخفض الأصوات المتنافسة.

إذا أخطأت هذه المرحلة، ورثت كل مرحلة لاحقة الضرر: يُفعِّل التلفاز نظام VAD، وتقرأ STT الجملة الأخيرة للوكيل نفسه، فيقاطعه الوكيل.

#### المرحلة 2: VAD

يجيب **كاشف النشاط الصوتي** عن سؤال واحد لكل إطار: كلام أم لا كلام؟ تستخدم الكواشف البسيطة عتبة للطاقة، وتستخدم الأفضل منها نماذج صغيرة. أعطالها على جانبين:

- **إيجابية كاذبة:** تعتبر الضوضاء كلاما. يستيقظ الوكيل ولا يجيب أحدا.
- **سلبية كاذبة:** تعتبر الكلام الخافت صمتا. يفوته بدء الدور فتقطع الكلمة الأولى.

وتضيف العربية فخا: قد تقترب الكلمات الغنية بالاحتكاك والوقفات المهموسة من حد الطاقة، لذلك قد تقطع كواشف VAD التي تعتمد على الطاقة وحدها.

#### المرحلة 3: تحديد نهاية الدور

يقرر **تحديد نهاية الدور** أن الدور انتهى حتى يتقدم المعالجة. الطريقة التقليدية هي مؤقت الصمت: إذا لم يوجد كلام لمدة 700 ms، انته الدور. والفشل هو الوقفة البشرية: «أريد أن أحجز… ليوم الجمعة». يقطع المؤقت الجملة فيجيب الوكيل على نصف جملة.

يسند **كشف نهاية الدور دلاليا** المهمة إلى نموذج يقرأ النص الجزئي ويسأل سؤالا مختلفا: هل هذه الجملة *مكتملة المعنى*؟ يكلف ذلك وقت استجابة وحوسبة، لكنه قد يقلل القطع في منتصف الجملة. تشغل وكلاء الإنتاج غالبا كليهما: المؤقت كحد أدنى، والفحص الدلالي كحكم. لا تنجح أي من الطريقتين نجاحا كاملا، لذلك اختبرهما على وقفات حقيقية.

#### المرحلة 4: STT والنسختان النصيتان

أثناء كلام المستخدم، يخرج المتعرف **نسخة نصية مؤقتة**: نص مبدئي قد يتغير مع وصول مزيد من الصوت («أريد أن أحجز» ← «أريد أن أحجز رحلة طيران»). وعندما يحدد نظام تحديد نهاية الدور انتهاء الدور، يثبت المتعرف **نسخة نصية نهائية**: مقطعًا يُعلنه مكتملًا. عند تنفيذ إجراء مرتبط بمعاملة، اعمل على النسخة النهائية أو على نقطة نهاية مستقرة، لا على كل تحديث مؤقت. التصرف المبكر يجيب عن أسئلة لم يكمل أحد طرحها.

يعيش هذا المستودع مع النصوص المنقولة بالفعل، لكن دون اتصال: نسخة Whisper هي ما يقارنه الفرز وWER بالنص المصدر (الدرسان 8 و9). الأداة نفسها، لكن دون قيد زمني. وأداة مرافقة هي **فصل المتحدثين**، وتحدد المتحدث الذي تكلم ومتى في تسجيل. لا تحتاج مرحلة وكيل هنا إليها، لكن إعداد البيانات لمجموعات متعددة المتحدثين يحتاجها.

#### المرحلة 5: دور النموذج

مرحلة LLM هي التي يستدل فيها الوكيل ويتصرف:

- **استدعاء الأدوات** (استدعاء الدوال): يطلب النموذج إجراء خارجيا، مثل فحص تقويم أو البحث عن طلب.
- **التوليد المعزز بالاسترجاع (RAG):** يسترجع النموذج وثائق إلى مطالعته قبل الإجابة، بدلا من الاعتماد على الذاكرة.
- تحدد **نافذة السياق** مقدار المحادثة الذي يستطيع النموذج رؤيته في الوقت نفسه.
- **حواجز الحماية** قواعد وفحوص تقيد ما يجوز للوكيل قوله أو فعله.
- **الهلوسة** محتوى مولد كاذب أو غير مدعوم بدليل. في الوكيل الصوتي تبدو واثقة، وهذا يجعلها أسوأ من الانهيار.

وتضيف العربية طبقة خاصة بها: اللهجة مقابل الفصحى، و**التبديل بين اللغات** في منتصف الجملة (الدرس 9، نوع التقييم 10)، وعقد التشكيل قبل أن يستطيع أي TTS عربي قراءة الرد.

#### المرحلتان 6 و7: الكلام والمقاطعة

يبدأ الرد بالتدفق من TTS. وقد تحدث ثلاثة أحداث:

- **يقاطع المستخدم.** يجب أن يوقف الوكيل صوته ويسلم الدور. والوقت من بداية مقاطعة المستخدم عند الميكروفون إلى توقف صوت الوكيل هو **زمن استجابة المقاطعة**.
- يصدر المستخدم **إشارة متابعة**: "mm-hmm" قصيرة تدل على الانتباه دون أخذ الدور. يجب ألا يعاملها الوكيل كمقاطعة. والخطأ هنا ينتج **مقاطعة خاطئة**: يتوقف الوكيل خطأ بسبب ضوضاء أو صوت استماع.
- لا يقاطع أحد. ينهي الوكيل التشغيل، ويعود التحكم إلى المستخدم. ثم يكشف تحديد نهاية الدور دور المستخدم التالي.

**تبادل الأدوار** طبقة التنسيق لكل ذلك: من يتكلم، ومن يستمع، ومتى تتبادل الأدوار. يتيح الاتصال المزدوج بالكامل (الدرس 14) الاستماع أثناء كلام الوكيل، أما السياسة الموصوفة أعلاه فهي التي تجعله مؤدبا.

#### من العرض إلى المرحلة إلى الإصلاح

| العرض | المرحلة | السبب المعتاد | الإصلاح |
|---|---|---|---|
| يجيب الوكيل ولا أحد موجود | الالتقاط أو VAD | الضوضاء تعتبر كلاما | AEC، وخفض الضوضاء، وعتبة VAD |
| يفوته الوكيل الكلمة الأولى | VAD أو تحديد نهاية الدور | اكتشاف بدء الدور متأخر | إبقِ الالتقاط نشطًا؛ قلل تأخير VAD وتحديد نهاية الدور |
| يقطع الوكيل المستخدم | تحديد نهاية الدور | مؤقت الصمت قصير جدا | كشف نهاية الدور دلاليا؛ مهلة أساسية أطول |
| يجيب الوكيل على نصف جملة | تحديد نهاية الدور | أطلق المؤقت على وقفة | كشف نهاية الدور دلاليا |
| يرد الوكيل على كلمات خاطئة | STT | كلام بلهجة أو بالتبديل بين اللغات | تلميحات اللغة؛ فحوص الكيانات (الدرس 16) |
| يقطع الوكيل على نفسه | الالتقاط | لا يوجد إلغاء للصدى | AEC مع مرجع التشغيل |
| يتوقف الوكيل عند "mm-hmm" | مراقبة المقاطعة | إشارة المتابعة تعتبر مقاطعة | مرشح لإشارات المتابعة قبل الإلغاء |
| يواصل الوكيل الكلام فوق المستخدم | مراقبة المقاطعة | لم تُكشف المقاطعة | التقاط مزدوج بالكامل؛ زمن استجابة مقاطعة أقصر |
| يختلق الوكيل حقائق | دور النموذج | هلوسة | RAG، وحواجز الحماية، وتقييم دقة الكيانات |

#### إلى أين تذهب بعد ذلك

- يقيس الدرس 16 هذه الحلقة: زمن الاستجابة، والنصوص، ونجاح المهمة.
- الدرس 10 هو التمرين نفسه لأعطال التدريب.
- عد إلى [فهرس الدورة](README.md).

#### المفاهيم التي ينبغي تذكرها

##### Voice activity detection

> **كشف النشاط الصوتي.** يصنف VAD الإطارات إلى كلام أو غير كلام. الاستيقاظ الكاذب وقطع الكلمة الأولى خللان مختلفان ويحتاجان اختبارين مختلفين.

*المفهوم كما تستخدمه الدرس 15*

##### Endpointing

> **تحديد نهاية الدور.** تقرر هذه المرحلة متى يكتمل دور المستخدم. مؤقت الصمت الثابت رخيص، لكنه قد يقطع وقفة تفكير.

*المفهوم كما تستخدمه الدرس 15*

##### Semantic turn detection

> **كشف نهاية الدور دلاليا.** يفحص نموذج ما إذا كان النص الجزئي مكتملا المعنى. قد يقلل إنهاء الدور مبكرا، مقابل مزيد من الحوسبة وزمن الاستجابة.

*المفهوم كما تستخدمه الدرس 15*

##### Acoustic echo cancellation

> **إلغاء الصدى الصوتي.** يزيل AEC إشارة التشغيل المعروفة من مدخل الميكروفون. دون ذلك يستطيع الوكيل المزدوج بالكامل الاستجابة لصوته.

*المفهوم كما تستخدمه الدرس 15*

##### Final transcript

> **النسخة النصية النهائية.** قد يتغير النص المؤقت أثناء كلام المستخدم. ينبغي أن ينتظر الإجراء المرتبط بمعاملة نسخة نهائية مستقرة أو نقطة نهاية مستقرة.

*المفهوم كما تستخدمه الدرس 15*

##### Barge-in

> **المقاطعة.** يأخذ المستخدم الدور بينما الوكيل يتكلم. يجب أن يحدث الكشف وإلغاء التشغيل وتسليم الدور بسرعة.

*المفهوم كما تستخدمه الدرس 15*

##### Backchannel

> **إشارة المتابعة.** صوت استماع قصير مثل "mm-hmm" لا يأخذ الدور. معاملته كمقاطعة تنشئ مقاطعة خاطئة.

*المفهوم كما تستخدمه الدرس 15*

##### Turn-taking

> **تبادل الأدوار.** تحدد السياسة من يتكلم ومن يستمع ومتى يتبدل التحكم. يتيح الصوت المزدوج بالكامل هذه السياسة، لكنه لا يختارها.

*المفهوم كما تستخدمه الدرس 15*
