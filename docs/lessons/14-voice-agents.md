# Lesson 14: Voice agents and where TTS sits

**Level:** wider field. **Time:** 20 minutes.

This lesson leaves the training bench. It maps the field this course sits inside: **voice agents**. This repo has
no voice agent. Studio synthesizes speech on request and has no listening or conversation stage. The corpus
pipeline uses Whisper as an offline judge, not as part of a live conversation. This course builds the speech output
component. These three lessons describe the system around it.

After this lesson, you can:

- Draw the two voice-agent architectures and name the parts.
- Say where TTS sits and what an agent demands from it.
- Place this repo's Studio and pipeline on the map.

## What a voice agent is

A **voice agent** is a system that holds a spoken conversation: it listens, decides, and speaks. Text-to-speech is
one part of it, the mouth. The rest of the course trains the mouth. These three lessons cover the body around it.

## Two architectures

### Cascaded

The **cascaded architecture** chains three separate stages:

1. **Speech-to-text (STT/ASR)** turns the user's audio into text.
2. A **large language model (LLM)** reads the text and writes a reply in text.
3. **Text-to-speech** turns the reply into audio.

Every stage is a separate model, so you can swap each one and debug each one. The cost: errors compound. A
misheard word becomes a wrong answer spoken fluently. The reply text also loses the user's tone and hesitation,
because the audio was reduced to plain words at stage 1.

### Native speech-to-speech

**Native speech-to-speech (S2S)** is a speech model that takes audio in and makes audio out, without a separate text
transcript between the stages. It can preserve tone and hesitation, and it removes the ASR-to-LLM-to-TTS handoffs
from the latency budget. The cost is less modularity and less inspectability. You may not be able to read what the
model intended to say, although some systems also produce a transcript. Fewer stage boundaries do not guarantee
lower latency; measure the whole path.

| | Cascaded | Native S2S |
|---|---|---|
| Parts | Separate ASR, LLM and TTS models | Speech model; a product may add modules |
| Debugging | Intermediate text is visible | Audio path may be opaque; a transcript may be optional |
| Errors | Can compound across stages | Not removed; concentrated in one model |
| Latency | Serial handoffs | Fewer boundaries; measure it |
| Emotion | Plain text loses prosody | Can survive; not guaranteed |

This repo's pipeline is not an agent. It uses two tools that also appear in agents: the teacher makes audio, then
Whisper's ASR reads it back and the score compares text (lesson 8). Here ASR is an offline judge, not a
conversation stage.

## Streaming

A **streaming** stage works in chunks: it emits what it has instead of waiting for the whole input or output.
Streaming TTS can start speaking the first words while later words are still being generated. Streaming ASR can
emit provisional text before the user finishes.

The Studio's worker already splits synthesis and playback in the browser: it synthesises and plays without a server
round trip (`site/` worker; lesson 2). That is output streaming for a reading tool, not a live listening stage.

## Duplex

A **half-duplex** system either listens or speaks, one direction at a time. Walkie-talkie rules. A **full-duplex**
system can listen while it speaks, so it can hear a user interrupt mid-sentence. Full-duplex makes simultaneous
listening possible; the agent still needs a policy for when to stop or keep talking (lesson 15).

Studio is not a duplex conversation system. It only synthesizes when asked. That is the right design for a reading
tool, and the wrong design for a conversation.

## What an agent demands from TTS

Plain TTS and agent TTS differ in four demands:

| Demand | Why | What breaks without it |
|---|---|---|
| Low **time to first audio** | The agent must answer within a human pause | Dead air; users repeat themselves |
| **Streaming** output | Speech starts before generation ends | Perceived latency grows by the whole reply |
| Cancellable mid-stream | The user **barges in**; the agent must stop at once | Two people talk at once |
| Steady voice identity | Every turn is a separate synthesis call | The "same agent" drifts between turns |

The last row is quiet but critical. The released v1 trained one voice slot, `M2`. Current `Config.speakers` has two
slots for the next model: `7001` and `7003`. An agent normally fixes one narrator for the whole conversation. If it
calls TTS 50 times, all 50 calls need the same narrator, pace and loudness. Corpus v2 audio is normalized to -23
LUFS, and release gates pace and RMS speech level; LUFS itself is not a release gate.

## Speakable text is a contract

An LLM writes for the eye: `7,280.50`, `Dr.`, `AWS`. A TTS front end reads for the ear: it needs words. Lesson 1
showed the front end (`src/tiny_voca/text.py`); the corpus digit contract spells numbers out because Whisper
scores spelled words (lesson 8). An agent has the same problem twice: the LLM's output must pass through a front
end, and Arabic adds the tashkeel requirement. Bare text leaves the vowels to guess (lesson 9).

## Where to go next

- Lesson 15 walks one turn through the loop, stage by stage.
- Lesson 16 scores the whole loop with agent metrics.
- Back to the [course index](README.md).

## Concepts to keep

- **Voice agent.** Listening, decision-making and speaking form one conversation system. TTS supplies only the speaking part.
- **Cascaded architecture.** Separate ASR, LLM and TTS stages expose intermediate text for debugging. Their errors can compound at each handoff.
- **Native speech-to-speech.** A speech model maps audio to audio without a required text transcript between stages. It can retain prosody, but it is less modular and needs its own evaluation.
- **Streaming.** Chunks are emitted before the full input or output exists. It reduces waiting, but the first chunk must still be correct and playable.
- **Full-duplex.** The system can listen while it speaks. This enables barge-in, but a turn-taking policy must decide how to react.
- **Barge-in cancellation.** Spoken playback must stop quickly when the user takes the floor. Otherwise the agent and the user overlap.
- **Speakable text contract.** The model's output must be normalized into words and pronunciations that the TTS can read. Arabic also requires a deliberate tashkeel policy.

## الترجمة العربية

### الدرس 14: الوكلاء الصوتيون ومكان تحويل النص إلى كلام

**المستوى:** المجال الأوسع. **الوقت:** 20 دقيقة.

يخرج هذا الدرس من منصة التدريب. ويرسم خريطة المجال الذي تقع داخله هذه الدورة: **الوكلاء الصوتيون**. لا يوجد في هذا المستودع وكيل صوتي. ينشئ Studio الكلام عند الطلب، وليس فيه مرحلة استماع أو محادثة. يستخدم مسار المجموعة الصوتية أداة Whisper كحكم يعمل دون اتصال، لا كجزء من محادثة مباشرة. تبني هذه الدورة مكون إخراج الكلام. وتصف هذه الدروس الثلاثة النظام المحيط به.

بعد هذا الدرس، يمكنك:

- رسم البنيتين المعماريتين للوكيل الصوتي وتسمية أجزائهما.
- تحديد مكان تحويل النص إلى كلام وما يطلبه الوكيل منه.
- وضع Studio ومسار هذا المستودع على الخريطة.

#### ما هو الوكيل الصوتي

**الوكيل الصوتي** نظام يجري محادثة منطوقة: يستمع، ويقرر، ثم يتكلم. تحويل النص إلى كلام جزء منه، وهو الفم. تدرّب بقية الدورة هذا الفم. وتغطي هذه الدروس الثلاثة بقية الجسم حوله.

#### بنيتان للوكيل الصوتي

##### بنية متسلسلة

تسلسل **البنية المتسلسلة** ثلاث مراحل منفصلة:

1. **تحويل الكلام إلى نص (STT/ASR):** يحول صوت المستخدم إلى نص.
2. **نموذج لغوي كبير (LLM):** يقرأ النص ويكتب الرد في صورة نص.
3. **تحويل النص إلى كلام:** يحول الرد إلى صوت.

كل مرحلة نموذج منفصل، لذلك يمكن استبدال كل منها وتصحيح أخطائها على حدة. لكن الأخطاء تتراكم. فالكلمة المسموعة خطأ تتحول إلى إجابة خاطئة منطوقة بطلاقة. كما يفقد نص الرد نبرة المستخدم وتردده، لأن الصوت اختزل إلى كلمات مجردة في المرحلة الأولى.

##### تحويل صوتي أصلي من كلام إلى كلام

**التحويل الصوتي الأصلي من كلام إلى كلام (S2S)** نموذج صوتي يتلقى صوتا ويخرج صوتا، دون نسخة نصية منفصلة بين المراحل. يستطيع الحفاظ على النبرة والتردد، ويزيل انتقالات ASR إلى LLM إلى TTS من ميزانية زمن الاستجابة. مقابل ذلك تقل القدرة على تفكيك النظام واستبدال أجزائه وفحصها. قد لا تتمكن من قراءة ما قصد النموذج قوله، مع أن بعض الأنظمة تنتج نسخة نصية أيضا. ولا يضمن تقليل حدود المراحل انخفاض زمن الاستجابة؛ قس المسار كله.

| | البنية المتسلسلة | التحويل الصوتي الأصلي S2S |
|---|---|---|
| الأجزاء | نماذج منفصلة لـASR وLLM وTTS | نموذج صوتي، وقد يضيف المنتج وحدات أخرى |
| تصحيح الأخطاء | النص الوسيط مرئي | قد يكون مسار الصوت غير شفاف، والنسخة النصية اختيارية |
| الأخطاء | قد تتراكم عبر المراحل | لا تختفي، بل تتركز في نموذج واحد |
| زمن الاستجابة | انتقالات متسلسلة | حدود أقل، لكن يجب قياسها |
| التعبير العاطفي | يفقد النص المجرد الإيقاع الصوتي | يمكن أن يبقى، لكن ذلك غير مضمون |

مسار هذا المستودع ليس وكيلًا. يستخدم أداتين تظهران أيضًا في الوكلاء: ينشئ النموذج المعلّم صوتًا، ثم يقرأه نظام ASR التابع لـWhisper، ويقارن التقييم النص الناتج بالنص المرجعي (الدرس 8). هنا يُستخدم ASR كحكم يعمل دون اتصال، لا كمرحلة محادثة.

#### البث المدفق

تعمل مرحلة **البث المدفق** على أجزاء: تخرج ما لديها بدلا من انتظار المدخل أو المخرج كاملا. يستطيع TTS المدفق بدء نطق الكلمات الأولى بينما ما زالت الكلمات اللاحقة قيد التوليد. وتستطيع ASR المدفقة إخراج نص مؤقت قبل أن ينهي المستخدم كلامه.

يقسم عامل Studio توليد الكلام وتشغيله إلى أجزاء في المتصفح بالفعل: يولد الصوت ويشغله دون رحلة إلى الخادم (`site/` worker؛ الدرس 2). هذا بث مدفق للمخرج في أداة قراءة، وليس مرحلة استماع مباشر.

#### الاتصال المزدوج

النظام **نصف المزدوج** إما يستمع أو يتكلم، في اتجاه واحد في كل مرة. كقواعد أجهزة الاتصال اللاسلكي. أما النظام **المزدوج بالكامل** فيستطيع الاستماع أثناء الكلام، لذلك يسمع المستخدم يقاطعه في منتصف الجملة. يتيح الاتصال المزدوج بالكامل الاستماع المتزامن، لكن الوكيل ما زال يحتاج سياسة تحدد متى يتوقف أو يواصل الكلام (الدرس 15).

Studio ليس نظام محادثة مزدوجا. لا ينشئ الكلام إلا عند الطلب. هذا التصميم مناسب لأداة قراءة، وغير مناسب للمحادثة.

#### ما يطلبه الوكيل من TTS

يختلف TTS العادي عن TTS الخاص بالوكيل في أربعة متطلبات:

| المتطلب | السبب | ما الذي يختل بدونه |
|---|---|---|
| انخفاض **الوقت حتى أول صوت** | يجب أن يجيب الوكيل في حدود وقفة بشرية | صمت محرج؛ يكرر المستخدمون كلامهم |
| **مخرج بث متدفق** | يبدأ الكلام قبل انتهاء التوليد | يزداد زمن الاستجابة المحسوس بمدة الرد كله |
| قابل للإلغاء أثناء البث | **يقاطع** المستخدم، فيجب أن يتوقف الوكيل فورا | يتكلم شخصان في الوقت نفسه |
| هوية صوتية ثابتة | كل دور استدعاء توليد منفصل | يتبدل "الوكيل نفسه" بين الأدوار |

الصف الأخير هادئ لكنه حاسم. دربت النسخة v1 المنشورة خانة صوت واحدة هي `M2`. وتحتوي `Config.speakers` الحالية على خانتين للنموذج التالي: `7001` و`7003`. يثبت الوكيل عادة المؤدّي الصوتي نفسه للمحادثة كلها. وإذا استدعى TTS خمسين مرة، فيجب أن تستخدم الاستدعاءات الخمسون جميعها المؤدّي الصوتي والإيقاع والجهارة نفسها. تُطبّع أداة المجموعة الصوتية corpus v2 الصوت إلى -23 LUFS، وتطبق بوابات الإصدار الإيقاع ومستوى RMS للكلام؛ أما LUFS نفسه فليس بوابة إصدار.

#### النص القابل للنطق عقد

يكتب LLM للعين: `7,280.50` و`Dr.` و`AWS`. أما الواجهة الأمامية لـTTS فتقرأ للأذن، وتحتاج إلى كلمات. عرض الدرس 1 الواجهة الأمامية (`src/tiny_voca/text.py`)؛ وعقد أرقام المجموعة الصوتية يتهجى الأرقام لأن Whisper يقيم الكلمات المتهجأة (الدرس 8). تواجه الوكيل المشكلة نفسها مرتين: يجب أن يمر مخرج LLM عبر واجهة أمامية، ويضيف العربية شرط التشكيل. ويترك النص المجرد الحركات للتخمين (الدرس 9).

#### إلى أين تذهب بعد ذلك

- يمشي الدرس 15 على دور واحد داخل الحلقة، مرحلة بمرحلة.
- يقيس الدرس 16 الحلقة كاملة بمقاييس الوكلاء.
- عد إلى [فهرس الدورة](README.md).

#### المفاهيم التي ينبغي تذكرها

##### Voice agent

> **الوكيل الصوتي.** يشكل الاستماع واتخاذ القرار والكلام نظام محادثة واحدا. لا يوفر TTS إلا جزء الكلام.

*المفهوم كما تستخدمه الدرس 14*

##### Cascaded architecture

> **البنية المتسلسلة.** تعرض مراحل ASR وLLM وTTS المنفصلة النص الوسيط لتصحيح الأخطاء. ويمكن أن تتراكم أخطاؤها عند كل انتقال.

*المفهوم كما تستخدمه الدرس 14*

##### Native speech-to-speech

> **التحويل الصوتي الأصلي من كلام إلى كلام.** يحول نموذج صوتي الصوت إلى صوت دون اشتراط نسخة نصية بين المراحل. يستطيع الحفاظ على الإيقاع الصوتي، لكنه أقل قابلية للتفكيك والاستبدال ويحتاج تقييما خاصا به.

*المفهوم كما تستخدمه الدرس 14*

##### Streaming

> **البث المدفق.** تخرج الأجزاء قبل اكتمال المدخل أو المخرج كله. يقلل الانتظار، لكن الجزء الأول يجب أن يكون صحيحا وقابلا للتشغيل.

*المفهوم كما تستخدمه الدرس 14*

##### Full-duplex

> **الاتصال المزدوج بالكامل.** يستطيع النظام الاستماع أثناء الكلام. يتيح ذلك المقاطعة، لكن سياسة تبادل الأدوار يجب أن تحدد كيفية الاستجابة.

*المفهوم كما تستخدمه الدرس 14*

##### Barge-in cancellation

> **إلغاء المقاطعة.** يجب أن يتوقف التشغيل الصوتي بسرعة عندما يأخذ المستخدم الدور. وإلا يتداخل صوت الوكيل مع المستخدم.

*المفهوم كما تستخدمه الدرس 14*

##### Speakable text contract

> **عقد النص القابل للنطق.** يجب تطبيع مخرج النموذج إلى كلمات ونطق يستطيع TTS قراءته. تتطلب العربية أيضا سياسة صريحة للتشكيل.

*المفهوم كما تستخدمه الدرس 14*
