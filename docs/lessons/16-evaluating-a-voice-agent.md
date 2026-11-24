# Lesson 16: Evaluating a voice agent

**Level:** wider field. **Time:** 20 minutes.

Lesson 9 scored a TTS model. An agent is harder to score: it is a pipeline with a clock, and the user's goal
matters as much as the audio. This lesson reads an agent eval report the way lesson 7 reads charts.

This repo has no voice agent. Studio has no conversation or agent-evaluation stage. The examples below show which
project measurements transfer to an agent and which new measurements an agent needs.

After this lesson, you can:

- Name every number in an agent eval report and say what it hides.
- Explain pass^k and why single-run scores lie.
- Design a small agent eval for an Arabic agent, in this course's discipline.

## Latency: the clock numbers

| Metric | What it measures | What it hides |
|---|---|---|
| **End-to-end response latency** | From the system's end-of-user-turn decision to the first audible reply at the client | Endpoint delay before the clock starts, and whether the reply is correct |
| **Time to first token (TTFT)** | LLM request to first output token | STT and endpointing before it; TTS, network and playback after it |
| **Time to first audio (TTFA)** | TTS request to the first audio sample available for playback at the client | LLM and ASR before the request; buffer and playback delay after the first sample |
| **Real-time factor (RTF)** | Processing time divided by audio duration; below 1 is faster than real time | Startup cost, pauses and conversation latency |

State where each clock starts and stops. If end-to-end latency starts at the acoustic end of the user's speech,
include the endpointing delay. If TTFA stops at the first received packet, report buffer and playback delay as
separate numbers.

In these examples, this repo defines RTF as processing time divided by audio duration. The corpus generator
reported 0.732 on an A10G against 0.958 on an L4, which helped select the A10G (experiments register, E16). The WSP
round reported RTF about 200× for the student. That means processing took about 200 times the audio duration:
fine for offline work and useless for a live agent. Do not compare a time-per-audio value with an audio-per-time
value. When you put the student in an agent, measure TTFA and interruption latency on the whole path, not offline
RTF alone.

**P50 / P95 / P99** are percentiles. P50 is the median: 50% of responses are at or below it. P95 is the value at or
below which 95% of responses fall. A median of 1.2 s with a P99 of 9 s means about 1 in 100 turns waits 9 s or
more. Report P50 and P95 at least; a median alone hides the tail, exactly as a mean hides the shape of a loss curve
(lesson 7).

## Transcripts: the accuracy numbers

- **Word error rate (WER)**: substitutions + deletions + insertions, divided by reference words. The course's
  standing warning: plain WER is blind to harakat (lesson 9), because normalisation removes the marks.
- **Semantic WER**: a name used by some evaluations for WER restricted to meaning-changing errors. It is not one
  standardized metric, so define the normalization and the judge. For Arabic it addresses a real blindness:
  كَتَبَ ("he wrote") and كُتِبَ ("it was written") differ only in vowels that plain WER never sees.
- **Entity accuracy**: how often key details, such as names, dates and numbers, come out exactly right. The course's
  digit checks are a member of this family: v1 scored digits 67 of 67 (lesson 9), and the E16 digit rows
  structurally failed because Whisper writes numerals against a spelled contract (experiments register). Measure
  the details separately; they hide inside a good average.

## Task success: the goal numbers

- **Task success rate**: the share of conversations that meet a predefined task-completion criterion. "The agent
  booked the right date" is a criterion; "the audio sounded nice" is not.
- **Repeatable reliability (pass^k)**: the share of scenarios that pass all k repeated runs. If per-run success is
  90% and the runs are independent, pass^3 = 0.9³ ≈ 72.9%. That means about 73 of 100 scenarios pass all three
  runs, and about 27 of 100 fail at least one run. Single-run evals of stochastic systems hide this variation.
  The seed-rerun test exists, but E16's determinism proof failed: structure matched 80/80 while audio duration and
  pace drifted. Frozen score sheets exist; neither test measures an agent's pass^k.

## Audio quality: the ear numbers

- **MOS**: mean opinion score, 1 to 5, from human listeners. "Predicted MOS" is a model's estimate of that
  number. This repo reports predicted MOS: 2.61 in the v1 teacher pilot and 2.542 for E16's grammar-drill category.
  It pairs those numbers with the H gates and Abdullah's ear (lesson 9). The rule transfers unchanged: predicted
  MOS screens; human listening decides.

## Agent failure modes to score

Three failure modes belong to no metric above, so score them as events:

1. **Hallucination**: a stated fact with no support. Score as a rate per 100 turns.
2. **False interruption**: the agent stops for a backchannel or a noise (lesson 15). Score as a rate per
   interruption-worthy moment. Keep true barge-ins in the denominator, but not backchannels or unrelated noise.
3. **Handoff**: the transfer of a conversation to a human or another agent, ideally with its context. Score both
   the rate and the loss: how much context survived the jump.

## Designing a small Arabic agent eval

This course's eval set (43 sentences in 10 kinds, lesson 9) is the template. The agent version:

1. **Write scenarios, not sentences.** Each scenario is a goal, such as "book a service on Thursday", not a prompt.
   Include Arabic names, dates, order ids, dialect or code-switched input, a user pause and a barge-in.
2. **Freeze the sheet.** Define the task criterion, entity checks, latency clock, allowed tools and pass rule before
   the first run. The corpus rounds froze their score sheets before bulk generation; the discipline is the same.
3. **Repeat k = 3.** Report pass^3, not the best run. Keep the model settings and tools fixed, and record any random
   seed or sampling setting.
4. **Weight entities.** Order ids, dates, Arabic names, and code-switched brand terms get their own checks,
   because averages bury them.
5. **Report P50 and P95 latency** next to task success. A fast wrong agent and a slow right one are different
   products.
6. **Keep a rejects manifest.** The corpus kept a manifest of every rejected take (experiments register). Keep
   one for failed conversations: the failure decomposition drives the next round, not the average.

## Where to go next

- Lesson 9 is the model-side half of this lesson.
- Lesson 13: the open risks of this project; an agent adds a new layer of them.
- Back to the [course index](README.md).

## Concepts to keep

- **End-to-end latency.** The clock runs from the turn decision to the first audible reply at the client. State the boundary, because endpointing delay can sit outside it.
- **Time to first audio.** TTFA measures the path from the TTS request to the first playable audio at the client. It does not include the LLM and ASR work that happened before that request.
- **Tail latency.** P95 and P99 show the slow responses that a median hides. A voice product needs both the typical wait and the bad tail.
- **Word error rate.** WER counts word edits against a reference. Normalization that removes harakat makes it blind to vowel errors.
- **Entity accuracy.** Names, dates and numbers need exact checks. A low average WER can still hide a wrong booking date.
- **Task success rate.** This measures whether the user's goal was met under a rule fixed before the run. Good audio is not proof of task completion.
- **Repeatable reliability.** pass^k counts a scenario only when all k repeated runs pass. It exposes variation that one lucky run conceals.
- **Predicted MOS.** A model estimates the 1-to-5 listening score. Use it for screening, then confirm the result with human listeners.

## الترجمة العربية

### الدرس 16: تقييم الوكيل الصوتي

**المستوى:** المجال الأوسع. **الوقت:** 20 دقيقة.

قيّم الدرس 9 نموذج TTS. أما الوكيل فأصعب تقييمًا: فهو مسار مرتبط بزمن الاستجابة، وهدف المستخدم مهم بقدر الصوت. يقرأ هذا الدرس تقرير تقييم وكيل بالطريقة التي يقرأ بها الدرس 7 المخططات.

هذا المستودع لا يملك وكيلا صوتيا. وليس في Studio مرحلة محادثة أو تقييم للوكلاء. تعرض الأمثلة التالية قياسات المشروع التي تنتقل إلى الوكيل، والقياسات الجديدة التي يحتاجها الوكيل.

بعد هذا الدرس، يمكنك:

- تسمية كل رقم في تقرير تقييم وكيل وشرح ما يخفيه.
- شرح pass^k وسبب تضليل نتائج التشغيل الواحد.
- تصميم تقييم صغير لوكيل عربي، بمنهج هذه الدورة.

#### زمن الاستجابة: أرقام الساعة

| المقياس | ما الذي يقيسه | ما الذي يخفيه |
|---|---|---|
| **زمن استجابة المسار كله** | من قرار النظام بأن دور المستخدم انتهى إلى أول رد مسموع عند العميل | تأخير تحديد نهاية الدور قبل بدء الساعة، وهل الرد صحيح |
| **الوقت حتى أول رمز (TTFT)** | من طلب LLM إلى أول رمز مخرج | STT وتحديد نهاية الدور قبله؛ وTTS والشبكة والتشغيل بعده |
| **الوقت حتى أول صوت (TTFA)** | من طلب TTS إلى أول عينة صوتية متاحة للتشغيل عند العميل | عمل LLM وASR قبل الطلب؛ وتأخير التخزين المؤقت والتشغيل بعد العينة الأولى |
| **معامل الزمن الحقيقي (RTF)** | وقت المعالجة مقسوما على مدة الصوت؛ القيمة الأقل من 1 أسرع من الزمن الحقيقي | تكلفة البدء والوقفات وزمن استجابة المحادثة |

حدد نقطة بداية كل ساعة ونهايتها. إذا بدأ زمن استجابة المسار كله عند نهاية كلام المستخدم صوتيا، فأدرج تأخير تحديد نهاية الدور. وإذا توقف TTFA عند أول حزمة مستلمة، فأبلغ عن تأخير التخزين المؤقت والتشغيل كرقمين منفصلين.

في هذه الأمثلة، يعرف هذا المستودع RTF بأنه وقت المعالجة مقسوما على مدة الصوت. أبلغ مولد المجموعة الصوتية عن 0.732 على A10G مقابل 0.958 على L4، وهذا ساعد في اختيار A10G (سجل التجارب، E16). وأبلغت جولة WSP عن RTF قدره نحو 200× للنموذج المتعلّم. أي إن المعالجة استغرقت نحو 200 مرة مدة الصوت: وهذا مناسب للعمل دون اتصال وغير صالح لوكيل مباشر. لا تقارن قيمة زمن مقابل صوت بقيمة صوت مقابل زمن. وعندما تضع النموذج المتعلّم في وكيل، فقس TTFA وزمن استجابة المقاطعة على المسار كله، لا RTF الذي يقاس دون اتصال وحده.

**P50 / P95 / P99** نسب مئوية. P50 هو الوسيط: تقع 50% من الاستجابات عنده أو دونه. أما P95 فهو القيمة التي تقع عندها أو تحتها 95% من الاستجابات. يعني وسيط قدره 1.2 s مع P99 قدره 9 s أن نحو دور واحد من كل 100 ينتظر 9 s أو أكثر. أبلغ عن P50 وP95 على الأقل؛ فالوسيط وحده يخفي الذيل، كما يخفي المتوسط شكل منحنى الخسارة (الدرس 7).

#### النصوص المنقولة: أرقام الدقة

- **معدل خطأ الكلمات (WER):** الاستبدالات والحذف والإضافات، مقسومة على كلمات المرجع. تحذر الدورة دائما من أن WER المجرد أعمى عن الحركات (الدرس 9)، لأن التطبيع يزيلها.
- **WER الدلالي:** اسم تستخدمه بعض التقييمات لـWER المقتصر على الأخطاء التي تغير المعنى. ليس مقياسا واحدا موحدا، لذلك حدد التطبيع والحكم. وبالنسبة إلى العربية يعالج عمى حقيقيا: كَتَبَ ("he wrote") وكُتِبَ ("it was written") تختلفان في الحركات فقط، ولا يرى WER المجرد هذا الفرق.
- **دقة الكيانات:** مدى خروج التفاصيل المهمة، مثل الأسماء والتواريخ والأرقام، بدقة تامة. فحوص الأرقام في الدورة من هذه العائلة: حصل v1 على 67 رقما صحيحا من 67 (الدرس 9)، وفشلت صفوف أرقام E16 بنيويا لأن Whisper يكتب الأرقام رموزًا رقمية بدل الصيغة المتهجأة المطلوبة (سجل التجارب). قس التفاصيل منفصلة، فهي تختفي داخل متوسط جيد.

#### نجاح المهمة: أرقام الهدف

- **معدل نجاح المهمة:** نسبة المحادثات التي تستوفي معيار إنجاز المهمة المحدد مسبقا. "حجز الوكيل التاريخ الصحيح" معيار، أما "بدا الصوت جميلا" فليس معيارا.
- **الموثوقية التكرارية (pass^k):** نسبة السيناريوهات التي تنجح في جميع التشغيلات k المتكررة. إذا كان معدل نجاح التشغيل الواحد 90% وكانت التشغيلات مستقلة، فإن pass^3 = 0.9³ ≈ 72.9%. أي إن نحو 73 سيناريو من كل 100 تنجح في التشغيلات الثلاثة كلها، ويفشل نحو 27 في تشغيل واحد على الأقل. تخفي تقييمات التشغيل الواحد هذا التغير في الأنظمة العشوائية. يوجد اختبار إعادة التشغيل بالبذرة نفسها، لكن إثبات الحتمية في E16 فشل: تطابقت البنية في 80 من 80 حالة، بينما انحرف مد الصوت وإيقاعه. وتوجد أوراق تقييم مجمدة؛ ولا يقيس أي من الاختبارين pass^k للوكيل.

#### جودة الصوت: أرقام الأذن

- **MOS:** متوسط درجة الرأي، من 1 إلى 5، من مستمعين بشريين. أما "MOS المتوقع" فهو تقدير نموذج لهذا الرقم. يبلغ هذا المستودع عن MOS المتوقع: 2.61 في تجربة النموذج المعلّم v1، و2.542 لفئة التدريب النحوي في E16. ويقرن تلك الأرقام ببوابات H واستماع عبد الله (الدرس 9). تنتقل القاعدة كما هي: MOS المتوقع للفرز، والاستماع البشري هو الذي يقرر.

#### أنماط فشل الوكلاء التي ينبغي تقييمها

ثلاثة أنماط فشل لا يغطيها أي مقياس مما سبق، لذلك قيّمها كأحداث:

1. **الهلوسة:** حقيقة مذكورة بلا دعم. قيمها كمعدل لكل 100 دور.
2. **المقاطعة الخاطئة:** يتوقف الوكيل بسبب إشارة متابعة أو ضوضاء (الدرس 15). قيمها كمعدل لكل لحظة تستحق المقاطعة. أبق المقاطعات الحقيقية في المقام، لكن لا تدخل إشارات المتابعة أو الضوضاء غير المرتبطة.
3. **تحويل المحادثة:** نقل المحادثة إلى إنسان أو وكيل آخر، مع سياقها إن أمكن. قيم المعدل والفقد معا: مقدار السياق الذي نجى من الانتقال.

#### تصميم تقييم صغير لوكيل عربي

مجموعة التقييم في هذه الدورة، وهي 43 جملة في 10 أنواع (الدرس 9)، هي القالب. نسخة الوكيل:

1. **اكتب سيناريوهات، لا جمل.** كل سيناريو هدف، مثل "احجز خدمة يوم الخميس"، وليس مجرد مُوجَّه. أضف أسماء عربية، وتواريخ، ومعرفات طلبات، ومدخلا بلهجة أو بالتبديل بين اللغات، ووقفة مستخدم، ومقاطعة.
2. **جمد الورقة.** حدد معيار المهمة، وفحوص الكيانات، ونقاط بداية ونهاية قياس زمن الاستجابة، والأدوات المسموحة، وقاعدة النجاح قبل أول تشغيل. جمدت جولات المجموعة الصوتية أوراق تقييمها قبل التوليد الجماعي، والمنهج نفسه.
3. **أجرِ k = 3 تشغيلات.** أبلغ عن pass^3، لا عن أفضل تشغيل. ثبت إعدادات النموذج والأدوات، وسجل أي بذرة عشوائية أو إعداد لأخذ العينات.
4. **أعط الكيانات وزنا.** لمعرفات الطلبات والتواريخ والأسماء العربية ومصطلحات العلامات التجارية التي تظهر في سياق التبديل بين اللغات فحوص مستقلة، لأن المتوسطات تدفنها.
5. **أبلغ عن P50 وP95 لزمن الاستجابة** بجانب نجاح المهمة. الوكيل السريع الخاطئ والوكيل البطيء الصحيح منتجان مختلفان.
6. **احتفظ بسجل المحاولات المرفوضة.** احتفظت المجموعة الصوتية بسجل لكل مقطع مرفوض (سجل التجارب). احتفظ بسجل للمحادثات الفاشلة: تحليل الفشل يقود الجولة التالية، لا المتوسط.

#### إلى أين تذهب بعد ذلك

- الدرس 9 هو نصف هذا الدرس الخاص بالنموذج.
- الدرس 13: المخاطر المفتوحة في هذا المشروع، ويضيف الوكيل طبقة جديدة منها.
- عد إلى [فهرس الدورة](README.md).

#### المفاهيم التي ينبغي تذكرها

##### End-to-end latency

> **زمن استجابة المسار كله.** تجري الساعة من قرار انتهاء الدور إلى أول رد مسموع عند العميل. حدد الحد، لأن تأخير تحديد نهاية الدور قد يقع خارجه.

*المفهوم كما تستخدمه الدرس 16*

##### Time to first audio

> **الوقت حتى أول صوت.** يقيس TTFA المسار من طلب TTS إلى أول صوت قابل للتشغيل عند العميل. ولا يشمل عمل LLM وASR السابق لذلك الطلب.

*المفهوم كما تستخدمه الدرس 16*

##### Tail latency

> **زمن استجابة الذيل.** يظهر P95 وP99 الاستجابات البطيئة التي يخفيها الوسيط. يحتاج المنتج الصوتي إلى الانتظار المعتاد والذيل السيئ معا.

*المفهوم كما تستخدمه الدرس 16*

##### Word error rate

> **معدل خطأ الكلمات.** يحسب WER تعديلات الكلمات مقابل مرجع. التطبيع الذي يزيل الحركات يجعله أعمى عن أخطاء الحركات.

*المفهوم كما تستخدمه الدرس 16*

##### Entity accuracy

> **دقة الكيانات.** تحتاج الأسماء والتواريخ والأرقام إلى فحوص تامة. قد يخفي WER المنخفض تاريخ حجز خاطئ.

*المفهوم كما تستخدمه الدرس 16*

##### Task success rate

> **معدل نجاح المهمة.** يقيس ما إذا تحقق هدف المستخدم وفق قاعدة ثابتة قبل التشغيل. الصوت الجيد ليس دليلا على إنجاز المهمة.

*المفهوم كما تستخدمه الدرس 16*

##### Repeatable reliability

> **الموثوقية التكرارية.** يحسب pass^k السيناريو فقط إذا نجحت جميع التشغيلات k. يكشف تغيرا يخفيه تشغيل واحد محظوظ.

*المفهوم كما تستخدمه الدرس 16*

##### Predicted MOS

> **MOS المتوقع.** يقدر نموذج درجة الاستماع من 1 إلى 5. استخدمه للفرز، ثم أكد النتيجة بمستمعين بشريين.

*المفهوم كما تستخدمه الدرس 16*
