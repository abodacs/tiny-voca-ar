# Lesson 12: Explaining your training to other people

**Level:** intermediate. **Time:** 20 minutes.

After this lesson, you can:

- Explain the project in 30 seconds and in 3 minutes.
- Explain any chart with a claim, evidence and a limit.
- Write a run report that a reviewer can check.
- Answer the hard questions clients and engineers ask.

## Rules for every explanation

1. **Lead with the result.** Then the evidence. Then the limit.
2. **Use one name for one thing.** Say "teacher" for the large TTS and "teacher forcing" for the training method. Never mix them. The [glossary](glossary.md) has the names.
3. **Give numbers with their unit and sample size.** Say "WER 0.053 on 43 sentences", not "WER is great".
4. **Say what you did not measure.** It makes the rest believable.
5. **Separate measured from estimated.** Say "estimate" every time.

## The 30-second version

> tiny-voca-ar is a 4.5-million-parameter Arabic voice that runs inside a web browser. A large TTS model, the teacher, read about 12 hours of fully diacritized text. Our small model learned from those recordings. In v0.1.0, 99% of vowels agree with the text, and every digit in the phone-number and order-id test cases is correct. Its weak point is the sound: it is slower and flatter than a human. The slow pace came from the teacher. The other sound differences are still being tested.

## The 3-minute version

Use this order:

1. **The goal.** A voice that is correct first, natural second, and small enough for a browser.
2. **The method.** Rules turn diacritized text into phonemes. A teacher makes the audio. The student learns from it. See lesson 2's diagram.
3. **The v0.1.0 result.** WER 0.053, judges 99.1% and 98.9%, digits 67 of 67, minimal pairs 91 of 92.
4. **The finding.** At release, the gates measured words and vowels, not sound. The v1 student read at 10.0 phones/s versus 13.5 for the ClArTTS narrator: about 26% lower pace, or about 35% longer duration. The roughly 45%-longer figure applies to the 9.3 phones/s teacher. The cause of the slow pace was found in the teacher's code: it counted harakat as characters. The current release script now gates pace, pitch spread, RMS speech level, lead silence and skipped Latin terms. The proposed -23 LUFS and predicted-MOS gates are not implemented, and H4 has not run.
5. **The next step.** Finish the corpus and annotation work, fine-tune from v1, then run H4 before a public release. Round-2 audio is private, round-3 text is not rendered, and E17 has not started.

## Explaining a chart: claim, evidence, limit

For each chart, say three sentences.

**Example, chart 2 (mel distance):**

- *Claim:* "Training stopped helping at about step 40,000."
- *Evidence:* "Validation predicted mel was 0.470 at 40,000 and 0.470 at 79,955, while the training value kept falling from 0.375 to 0.328."
- *Limit:* "This is v1 with 32 validation clips, and mel distance is not a listening score after the GAN starts."

**Example, chart 4 (GAN health):**

- *Claim:* "The critics can tell our audio from the teacher's in most windows."
- *Evidence:* "Critic loss fell steadily to 0.15. The balance point for this loss is 0.5."
- *Limit:* "The run was stable, and this is common for vocoder GANs. It supports, but does not prove, that the waveform head limits naturalness."

**Example, chart 6 (pauses):**

- *Claim:* "The pause predictor overfits."
- *Evidence:* "Training pause accuracy rose to almost 100%. Validation fell from 0.963 at step 5,000 to 0.930."
- *Limit:* "These are pause decisions on v1's 32 validation clips. The effect on the ear is not measured yet."

## A run report template

Copy this for every training run. Fill every line. Write "not measured" when it is not measured.

```markdown
## Run <name> (<date>)

**Question:** <what this run tests, in one sentence>
**Pass rule:** <decided before the run>
**Result:** <pass or fail, one sentence>

| | Value |
|---|---|
| Start | from scratch / --init-from <checkpoint> at step <n> |
| Data | <annotation identity>, <clips>, <hours>, median <x> phones/s |
| Recipe changes from the last run | <flags> |
| Steps | <start> to <end>, stopped because <reason> |
| Time and cost | <hours> on <GPU>, <USD> (ledger id <id>) |
| Validation predicted mel | <start> to <end>, best <value> at <step> |
| WER / judge 1 / judge 2 / digits / H3 | <values> (teacher: <values>) |
| Phones/s, F0 spread, lead silence, MOS | <values> (v1 / human: <values>) |
| Listening | <who, how many clips, what they heard> |

**What I did not measure:** <list>
**Surprises:** <list, with the chart>
**Next:** <one step>
```

For current work, write "not run" for H4 and "not started" for E17. Do not leave their status implicit.

## Hard questions and honest answers

| Question | Answer |
|---|---|
| "Is it as good as ElevenLabs?" | No. It is a 4.5M model for offline and browser use. A large model on a GPU sounds better. Decision D1 is whether the small model is the product voice or the fallback. |
| "Why does it sound robotic?" | The measured problem is pace: v1 reads at 10.0 phones/s against 13.5 for the ClArTTS narrator, so it sounds slow. Robotic quality has several possible contributors that have not been isolated: a flatter melody, source-filter colour and deterministic output. We have measurements and listening observations for some of these differences, but no A/B test proves which one is the main cause of the robotic sound. |
| "Can it read text without tashkeel?" | It can attempt bare text, but `infer.py` does not warn about missing tashkeel; the rule front end supplies vowels. For a client, require diacritized or reviewed text, or run a diacritizer upstream. |
| "How do you know the harakat are right?" | Two automatic judges of different design and 92 minimal pairs give evidence. The judges cannot hear shadda or tell ظ from ذ. H4 is the native listening gate for those cases, but it has not run. |
| "Why not train longer?" | In v1, the validation number stopped improving at about 40,000 steps. Longer training learned the training clips more closely, not the language (charts 2 and 6). |
| "Why not a bigger batch? The GPU has room." | The frame budget already fills the A10G: 9,000 padded frames and a median of 12 clips (lesson 4). Quality comes from updates, not batch size. At the same step count, the update count is unchanged. At the same number of training clips or audio budget, a smaller batch gives more updates and more epochs, and changes generalization. Memory follows the longest clip in the batch, not the clip count. |
| "Whose voice is it?" | v1 is a clone of the Arabic Speech Corpus talent (CC BY 4.0). Whether that consent covers an avatar is an open legal question. The next voices are designed synthetic narrators, `7001` and `7003`. |
| "Can we use the training audio commercially?" | Teacher output and source text have separate licences. VoxCPM2 is Apache-2.0, but the round-2 course text is disclosed as licence-unclear. Check the dataset card before commercial use. |
| "Is the second model ready?" | No. Round-2 audio is private, round-3 text has not been rendered, E17 has not started, and H4 has not run. The budget has 0.1517 USD free as of 2026-11-24. |

## Words to avoid

| Avoid | Say instead | Why |
|---|---|---|
| "The model understands Arabic" | "The model maps phonemes to sound" | The front end does the language work. |
| "Accuracy 99%" | "Judge 1 agrees on 99.13% of 1,375 vowels" | Say which accuracy, on what. |
| "The loss went up, it broke" | "The adversarial term started at 8,000" | The jump is expected. |
| "Better" | "WER 0.053 against 0.065, on 43 sentences" | Give the size of the difference. |
| "Natural" | "Predicted MOS <x>; listener said <y>" | Naturalness is not measured by WER. |

## Where to go next

- Lesson 13 covers the gaps and the unknown unknowns.

## Concepts to keep

- **Claim.** State one result in one sentence. A claim should be specific enough to test.
- **Evidence.** Give the number, unit, sample size and comparison. A reviewer must be able to find the same evidence.
- **Limit.** Say what the evidence does not prove. Small samples, untested listeners and report-only metrics all belong here.
- **Measured versus estimated.** A ledger cost is measured, while a future run cost is an estimate. Predicted MOS is also an estimate, not a listening result.
- **One name per thing.** "Teacher" is the TTS model, while "teacher forcing" is a training method. Mixing them makes the explanation wrong.
- **Run provenance.** Record the question, pass rule, data identity, flags, steps, cost and listening result. This lets another person reproduce and audit the claim.
- **Honest status.** Say what has not started or has not been measured. E17 and H4 are still open, and the current sound gates do not include -23 LUFS or predicted MOS.

## الترجمة العربية

### الدرس 12: شرح تدريبك للآخرين

**المستوى:** متوسط. **الوقت:** 20 دقيقة.

بعد هذا الدرس، تستطيع:

- شرح المشروع في 30 ثانية وفي 3 دقائق.
- شرح أي مخطط باعتماد ادعاء ودليل وحد.
- كتابة تقرير تشغيل يستطيع المراجع التحقق منه.
- الإجابة عن الأسئلة الصعبة التي يطرحها العملاء والمهندسون.

#### قواعد كل شرح

1. **ابدأ بالنتيجة.** ثم الدليل، ثم الحد.
2. **استخدم اسمًا واحدًا لشيء واحد.** قل «النموذج المعلّم» لنموذج TTS الكبير، و«فرض المعلّم» لطريقة التدريب. لا تخلط بينهما. تحتوي [مسرد المصطلحات](glossary.md) على الأسماء.
3. **أعط الأرقام مع وحدتها وحجم العينة.** قل «WER 0.053 على 43 جملة»، لا «WER ممتاز».
4. **قل ما لم تقسه.** هذا يجعل بقية الشرح موثوقًا.
5. **افصل المقاس عن التقديري.** قل «تقدير» في كل مرة.

#### النسخة التي تستغرق 30 ثانية

> tiny-voca-ar صوت عربي يحتوي على 4.5 مليون معامل ويعمل داخل متصفح الويب. قرأ نموذج TTS كبير، هو النموذج المعلّم، نحو 12 ساعة من النص المشكول بالكامل. تعلم نموذجنا الصغير من تلك التسجيلات. في النموذج v0.1.0، توافقت 99% من الحركات مع النص، وكانت كل أرقام حالات أرقام الهاتف ومعرّفات الطلبات صحيحة. نقطة ضعفه هي الصوت: فهو أبطأ وأمسح من صوت الإنسان. جاء الإيقاع البطيء من النموذج المعلّم. أما الفروق الصوتية الأخرى فلا تزال قيد الاختبار.

#### النسخة التي تستغرق 3 دقائق

استخدم هذا الترتيب:

1. **الهدف.** صوت تكون صحته أولًا، وطبيعته ثانيًا، وصغره كافيًا للعمل في المتصفح.
2. **الطريقة.** تحوّل القواعد النص المشكول إلى أصوات لغوية (فونيمات). يصنع النموذج المعلّم الصوت. ويتعلم النموذج المتعلّم منه. انظر إلى مخطط الدرس 2.
3. **نتيجة v0.1.0.** WER 0.053، والمُحكّمان 99.1% و98.9%، والأرقام 67 من 67، والأزواج الأدنى 91 من 92.
4. **النتيجة المستخلصة.** عند الإصدار، كانت البوابات تقيس الكلمات والحركات، لا الصوت. قرأ النموذج المتعلّم v1 بسرعة 10.0 فونيم/ثانية مقابل 13.5 لمؤدّي ClArTTS الصوتي: أي إيقاع أقل بنحو 26%، أو مدة أطول بنحو 35%. أما الزيادة التقريبية البالغة 45% في المدة فتخص النموذج المعلّم الذي قرأ بسرعة 9.3 فونيم/ثانية. وسبب الإيقاع البطيء موجود في شفرة النموذج المعلّم: كان يحسب الحركات كأحرف. يفحص برنامج الإصدار الحالي الآن الإيقاع واتساع ارتفاع الصوت ومستوى RMS للكلام والصمت قبل الكلام والمصطلحات اللاتينية المتخطاة. لم تُنفَّذ بوابة -23 LUFS المقترحة ولا بوابة MOS المتوقعة، ولم تُنفَّذ H4.
5. **الخطوة التالية.** إكمال عمل مجموعة البيانات الصوتية وملفات annotations، ثم الضبط الدقيق من v1، ثم تنفيذ H4 قبل الإصدار العام. صوت الجولة الثانية خاص، ونص الجولة الثالثة لم يُولَّد له صوت، ولم يبدأ E17.

#### شرح مخطط: ادعاء ودليل وحد

لكل مخطط، قل ثلاث جمل.

**مثال، المخطط 2 (مسافة Mel):**

- *الادعاء:* «توقف التدريب عن تحقيق تحسن إضافي عند نحو الخطوة 40,000».
- *الدليل:* «كان Mel المتوقع في التحقق 0.470 عند 40,000 و0.470 عند 79,955، بينما استمرت قيمة التدريب في الانخفاض من 0.375 إلى 0.328».
- *الحد:* «هذه نتيجة النموذج v1 على 32 مقطع تحقق، ومسافة Mel ليست درجة استماع بعد بدء GAN».

**مثال، المخطط 4 (صحة GAN):**

- *الادعاء:* «يستطيع النقاد تمييز صوتنا عن صوت النموذج المعلّم في معظم النوافذ».
- *الدليل:* «انخفضت خسارة النقاد باطراد إلى 0.15. ونقطة التوازن لهذه الخسارة هي 0.5».
- *الحد:* «كان التشغيل مستقرًا، وهذا شائع في شبكات GAN الخصمية الخاصة بالمشفّرات الصوتية. ويدعم هذا احتمال أن رأس الموجة هو ما يحد من الطبيعية، لكنه لا يثبته».

**مثال، المخطط 6 (الوقفات):**

- *الادعاء:* «متنبئ الوقفات يعاني من فرط الملاءمة».
- *الدليل:* «ارتفعت دقة الوقفات في التدريب إلى نحو 100%. وانخفضت قيمة التحقق من 0.963 عند الخطوة 5,000 إلى 0.930».
- *الحد:* «هذه قرارات وقفات على 32 مقطع تحقق في النموذج v1. ولم يُقس أثرها على المستمع بعد».

#### قالب تقرير التشغيل

انسخ هذا لكل تشغيل تدريب. املأ كل سطر. اكتب «لم يُقس» عندما لا يكون القياس موجودًا.

```markdown
## التشغيل <name> (<date>)

**السؤال:** <ما الذي يختبره هذا التشغيل، في جملة واحدة>
**قاعدة النجاح:** <تُحدد قبل التشغيل>
**النتيجة:** <نجاح أو فشل، في جملة واحدة>

| | القيمة |
|---|---|
| البداية | من الصفر / --init-from <checkpoint> عند الخطوة <n> |
| البيانات | <هوية annotations>، <عدد المقاطع>، <الساعات>، وسيط <x> فونيم/ثانية |
| تغييرات الوصفة عن التشغيل السابق | <flags> |
| الخطوات | من <start> إلى <end>، وتوقف بسبب <reason> |
| الزمن والتكلفة | <hours> على <GPU>، <USD> (معرّف سجل الميزانية <id>) |
| Mel المتوقع في التحقق | من <start> إلى <end>، وأفضل قيمة <value> عند الخطوة <step> |
| WER / المُحكّم 1 / المُحكّم 2 / الأرقام / H3 | <values> (النموذج المعلّم: <values>) |
| الفونيمات/ثانية، واتساع F0، والصمت قبل الكلام، وMOS | <values> (v1 / الإنسان: <values>) |
| الاستماع | <من استمع، وكم مقطعًا، وما سمعه> |

**ما الذي لم أقسه:** <قائمة>
**المفاجآت:** <قائمة، مع المخطط>
**التالي:** <خطوة واحدة>
```

بالنسبة للعمل الحالي، اكتب «لم تُنفَّذ» في H4 و«لم يبدأ» في E17. لا تترك حالتهما ضمنية.

#### أسئلة صعبة وإجابات صادقة

| السؤال | الإجابة |
|---|---|
| «هل جودته مثل ElevenLabs؟» | لا. إنه نموذج 4.5M للعمل من دون اتصال وفي المتصفح. النموذج الكبير على وحدة معالجة الرسومات أفضل صوتًا. القرار D1 هو ما إذا كان النموذج الصغير هو صوت المنتج أم البديل. |
| «لماذا يبدو صوته آليًا؟» | المشكلة المقاسة هي الإيقاع: يقرأ النموذج v1 بسرعة 10.0 فونيم/ثانية مقابل 13.5 لمؤدّي ClArTTS الصوتي، لذلك يبدو بطيئًا. أما النبرة الآلية في الصوت فلها عدة أسباب محتملة لم تُعزل: لحن أمسح، ولون مرشح المصدر، وتوليد حتمي. لدينا قياسات وملاحظات استماع لبعض هذه الفروق، لكن لا يوجد اختبار أ/ب يثبت أيها السبب الرئيسي للنبرة الآلية في الصوت. |
| «هل يستطيع قراءة نص غير مشكول؟» | يستطيع محاولة قراءة نص غير مشكول، لكن `infer.py` لا يحذر من غياب التشكيل؛ فالواجهة الأمامية القائمة على القواعد هي التي توفر الحركات. بالنسبة للعميل، اشترط نصًا مشكولًا أو مراجعًا، أو شغّل مُشكِّلًا تلقائيًا قبل النموذج. |
| «كيف تعرف أن الحركات صحيحة؟» | يقدم مُحكّمان آليان مختلفان في التصميم و92 زوجًا أدنى دليلًا. لا يستطيع المُحكّمان سماع الشدة أو تمييز ظ من ذ. البوابة H4 هي بوابة الاستماع البشري لهذه الحالات، لكنها لم تُنفَّذ. |
| «لماذا لا ندرب مدة أطول؟» | في النموذج v1، توقف مقياس التحقق عن التحسن عند نحو 40,000 خطوة. التعلم الأطول قرّب النموذج من مقاطع التدريب، لا من اللغة (المخططان 2 و6). |
| «لماذا لا نستخدم دفعة أكبر؟ وحدة معالجة الرسومات فيها متسع.» | ميزانية الإطارات تملأ A10G بالفعل: 9,000 إطار مبطن ووسيط 12 مقطعًا (الدرس 4). الجودة تأتي من التحديثات، لا من حجم الدفعة. عند العدد نفسه من الخطوات لا يتغير عدد التحديثات. وعند العدد نفسه من مقاطع التدريب أو الميزانية الصوتية، تعطي الدفعة الأصغر تحديثات أكثر ودورات أكثر، وتغيّر التعميم. وتعتمد الذاكرة على أطول مقطع في الدفعة، لا على عدد المقاطع. |
| «لمن هذا الصوت؟» | صوت النموذج v1 مستنسخ من صوت أحد المشاركين في ملف Arabic Speech Corpus (CC BY 4.0). وما إذا كان ذلك الموافقة يغطي شخصية افتراضية مسألة قانونية مفتوحة. أما الأصوات التالية فهي مؤدّيان صوتيان اصطناعيان مصممان، `7001` و`7003`. |
| «هل يمكن استخدام صوت التدريب تجاريًا؟» | لناتج النموذج المعلّم ونص المصدر ترخيصان منفصلان. VoxCPM2 بترخيص Apache-2.0، لكن ترخيص النص الدراسي في الجولة الثانية غير واضح. راجع بطاقة مجموعة البيانات قبل الاستخدام التجاري. |
| «هل النموذج الثاني جاهز؟» | لا. صوت الجولة الثانية خاص، ونص الجولة الثالثة لم يُولَّد له صوت، ولم يبدأ E17، ولم تُنفَّذ H4. الرصيد المتاح في الميزانية 0.1517 USD في 2026-11-24. |

#### كلمات يجب تجنبها

| تجنب | قل بدلًا منها | السبب |
|---|---|---|
| «النموذج يفهم العربية» | «النموذج يحول الفونيمات إلى صوت» | الواجهة الأمامية هي التي تتعامل مع اللغة. |
| «دقة 99%» | «يتفق المُحكّم 1 على 99.13% من 1,375 حركة» | حدد الدقة وما قيسته. |
| «ارتفعت الخسارة، لذلك انكسر» | «بدأ المصطلح الخصومي عند 8,000» | القفزة متوقعة. |
| «أفضل» | «WER 0.053 مقابل 0.065، على 43 جملة» | أعط حجم الفرق. |
| «طبيعي» | «MOS المتوقع <x>؛ قال المستمع <y>» | WER لا يقيس الطبيعية. |

#### إلى أين تذهب بعد ذلك

- يعالج الدرس 13 الثغرات والمشكلات غير المتوقعة.

#### المفاهيم التي يجب تذكرها

##### Claim

> **الادعاء.** اذكر نتيجة واحدة في جملة واحدة. يجب أن يكون الادعاء محددًا بما يكفي لاختباره.

*المفهوم كما تستخدمه الدرس 12*

##### Evidence

> **الدليل.** أعط الرقم والوحدة وحجم العينة والمقارنة. يجب أن يستطيع المراجع العثور على الدليل نفسه.

*المفهوم كما تستخدمه الدرس 12*

##### Limit

> **الحد.** قل ما لا يثبته الدليل. العينات الصغيرة والمستمعون الذين لم يختبروا بعد والمقاييس المعروضة فقط، كلها مكانها هنا.

*المفهوم كما تستخدمه الدرس 12*

##### Measured versus estimated

> **المقاس والتقديري.** التكلفة المسجلة في سجل الميزانية بعد اكتمال التشغيل قيمة مقاسة، أما تكلفة تشغيل مستقبلي فهي تقدير. وMOS المتوقع تقدير أيضًا، وليس نتيجة استماع.

*المفهوم كما تستخدمه الدرس 12*

##### One name per thing

> **اسم واحد لشيء واحد.** «النموذج المعلّم» هو نموذج TTS، أما «فرض المعلّم» فهو طريقة تدريب. خلط الاسمين يجعل الشرح خاطئًا.

*المفهوم كما تستخدمه الدرس 12*

##### Run provenance

> **أصل التشغيل.** سجل السؤال وقاعدة النجاح وهوية البيانات والخصائص والخطوات والتكلفة ونتيجة الاستماع. هذا يسمح لشخص آخر بإعادة الإنتاج ومراجعة الادعاء.

*المفهوم كما تستخدمه الدرس 12*

##### Honest status

> **الحالة الصادقة.** قل ما لم يبدأ أو لم يُقس. ما زال E17 وH4 مفتوحين، ولا تشمل بوابات الصوت الحالية -23 LUFS أو MOS المتوقع.

*المفهوم كما تستخدمه الدرس 12*
