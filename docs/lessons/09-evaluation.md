# Lesson 9: Evaluation: what each number can and cannot tell you

**Level:** intermediate. **Time:** 35 minutes.

After this lesson, you can:

- Say what WER, the two judges, digit accuracy and the H gates measure.
- Read the sound measures for pace, pitch spread, level and silence.
- Explain why v1 passed its original release gates and still sounds slow.
- Decide how big a difference must be before you trust it.

## Two kinds of numbers

- **Training monitors** (lesson 7) are computed on mel and pitch during training. They tell you whether training works. They do not tell you whether the voice is good.
- **Evaluation numbers** are computed on real synthesized audio with the same settings a user has. This lesson is about these numbers.

`scripts/eval_student.sh <checkpoint> <name>` runs the evaluation on the laptop for free, in about 2 minutes:

```bash
scripts/eval_student.sh work/release/runs/v1/inference.pt v1
```

It writes `work/evals/student-<name>` and `work/h3-<name>`.

## The eval set

The set has 43 sentences in 10 kinds: short, medium, long, numbers, phone, date, order id, question, `arabic` (hard Arabic sounds/forms), and code switch.

The set was designed to be held out from training. A later audit found one leak in v1: training row `written_v1-0005` contains eval case `short-3`. Treat v1's score on that case as contaminated. The corpus builders and `tiny_voca.prepare` now reject exact matches, contained eval sentences and rows that share an 8-word run with an eval sentence.

43 is small. One wrong word moves the WER by about 0.002. One wrong digit moves digit accuracy by 1.5%. Keep this in mind for every comparison below.

## Words: WER

**Word error rate** (WER) = (substituted + deleted + inserted words) / words in the text. Whisper (`large-v3-turbo`, language `ar`) transcribes the audio. Both the text and the transcript are normalised first with `scoring_text`: tashkeel is removed and some letter forms are unified. So **WER cannot see a wrong haraka.**

| | WER |
|---|---:|
| Teacher (SILMA) on the eval set | 0.070 |
| Student v1, step 79,955 | 0.053 |
| Student, step 30,000 | 0.065 |

Gate: student WER no more than 2 points above the teacher.

## Vowels: the two judges and the H gates

### Judge 1

A phoneme recogniser (`wav2vec2-lv-60-espeak-cv-ft`, the same model as the aligner) scores each written vowel against the other vowels. v1: 99.13% of vowels agree (teacher 98.98%).

### Judge 2

A second recogniser with a different design: a Whisper-small model fine-tuned to write full tashkeel (`NightPrince/stt-arabic-whisper-finetuned-diactires`). v1: 98.87% (teacher 98.39%). It was trained on Quranic recitation, so its letters can differ. Words that do not align are reported, not hidden.

Two judges of different design catch different errors. When both flag the same vowel, trust it more.

### The H gates (`docs/experiments.md`)

| Gate | Question | v1 |
|---|---|---|
| H1 | Does the front end turn text into the right phonemes? | Tests pass. 97.35% agreement with reference phonemes on 1,812 sentences. |
| H2 | Does the teacher say what the marks say? | SILMA 90 of 92 minimal pairs |
| H3 | Does the student say what the marks say? | 91 of 92 at step 79,955. 92 of 92 at step 30,000. |
| H4 | Does a native listener hear no wrong haraka? | **Not run.** |
| H5 | How good is automatic tashkeel on bare text? | Reported only |

A **minimal pair** is two words that differ only in the harakat: كَتَبَ، كُتِبَ، كُتُبٌ. For each word, the audio must match its own spelling better than its twin's. The one v1 failure is عِقْدٌ. The teacher fails it too. The student copied the teacher's error.

### What the judges cannot hear

The recogniser has no labels for shadda, merges ظ with ذ, and has weak labels for emphatic consonants. So H2 and H3 say nothing about these. Only H4, a human listening test, covers them.

### The human ceiling

On real recordings of the ASC speaker, judge 1 agrees on 98.49% of vowels. The student's 99.13% is higher than the real human. That does not mean the student is better than a human. It means the judge is not exact, and 99% is about as high as this judge can measure. Differences below about 1 point are not meaningful with this judge.

## Digits

On phone numbers and order ids, Whisper's transcript is turned back into digits and compared with the text. v1: 67 of 67 (teacher 65 of 67). Gate: 100%.

Scope: this gate covers the phone and order-id cases in the 43-case eval set. It is not a complete test of every IBAN, date or number format.

## Sound: the numbers added after v1

`src/tiny_voca/sound.py` and `scripts/sound_report.py` (E15) measure how a clip sounds.

| Measure | How | Student v1 | Teacher | Human ASC |
|---|---|---:|---:|---:|
| Phones per second | Phonemes / speech time, with edge silence removed | 10.0 | 9.63 | 11.56 |
| F0 spread (semitones) | Standard deviation of pitch around its median | 1.74 | 1.66 | 2.00 |
| Median F0 (Hz) | | 115.9 | 115.9 | 123.5 |
| Voiced share | | 0.87 | 0.84 | 0.81 |
| Speech level (dBFS) | RMS of the speech part | -14.0 | -14.9 | -14.8 |
| Lead silence (s) | Silence before speech | **0.00** | **0.00** | 0.09 |
| Trail silence (s) | Silence after speech | 0.38 | 0.35 | 0.08 |

Medians over 43 eval clips, and 40 clips for the human. The ClArTTS narrator, a different human, reads at 13.5 phones/s.

How to read this table:

- **Pace:** the student is slower than both humans. It copied the teacher.
- **Pitch spread:** the student moves its pitch less than the human. This matches the `pitch_spread_ratio` of 0.91 in lesson 7.
- **Lead silence of 0.00:** speech starts at the very first sample, for both the teacher and the student. A human clip has 0.09 s of silence first. Zero lead silence means the first phone may be cut or may start with a click. It fits the swallowed first words seen in the pace A/B test.
- **Trail silence:** the student keeps about 0.4 s of silence at the end. In a conversation, that is a slow reply.

**Predicted MOS** (mean opinion score) estimates how natural a clip sounds, from 1 to 5. The pilot uses UTMOS22 through SpeechMOS. The code is MIT-licensed, but the predictor was trained on English. Treat predicted MOS as a reported number, not a release gate, until it is calibrated against native listening.

## The release gates (`scripts/release.py`)

v0.1.0 had three release gates: digits 100%, H3 at least 98%, and WER within 2 points of the teacher. All three passed.

**None of those original gates could fail on how the voice sounds.** The v1 student read at 10.0 phones/s versus 13.5 for the ClArTTS narrator: about 26% lower pace, or about 35% longer duration. The roughly 45%-longer figure applies to the 9.3 phones/s teacher.

The current script is different. `stage` now requires `--sound`, reads thresholds from `scripts/release_gates.json`, and adds these checks:

- Pace inside the voice's band: 11 to 15 phones/s by default, or 13 to 20.5 phones/s for `7003`.
- Pitch movement at least 80% of the teacher's.
- Speech level within 3 dB of the teacher's.
- Lead silence of at least 0.05 s.
- No skipped Latin term except the one eval word marked as deliberately unknown.

On the v0.1.0 evidence, the current script would fail pace and lead silence. Predicted MOS and speaker similarity remain report-only. The proposed -23 LUFS and predicted-MOS gates are not implemented. H4 has not run, the listening score sheet still needs to be completed, and corpus `score sheet v3.3` still needs to be written, calibrated and frozen, then pre-failed against the existing fixtures in `tests/known_bad/gate_cases.json` before the next render.

## More steps are not always better

| Checkpoint | WER | H3 | Training time |
|---|---:|---:|---:|
| Step 30,000 | 0.065 | 92 / 92 | about 2.7 h |
| Step 79,955 | 0.053 | 91 / 92 | about 8.4 h |

The WER difference is 0.012: about 6 words in 43 sentences. The H3 difference is one word. With sets this small, both differences are near the noise. The retro's rule is to evaluate every 10,000 steps and stop when predicted mel improves less than 0.5% in 10,000 steps and the gates pass.

## How big must a difference be?

Rough rules for this repo's eval set:

- WER: under 0.01, about 5 words, is noise. Look at the words that changed, not only the number.
- Judges: under 1 point is noise.
- H3: one pair is noise. A pattern, such as the same vowel type failing, is real.
- Sound measures: compare medians over at least 20 clips.
- Listening: the final judge. Use an A/B test with the same sentences.

## The listening gate (H4)

`docs/eval.md ("Listening guide")` explains how to listen to the pack in `work/listen-v0.1.0/`. H4 has not run. The retro adds a rule: give 3 native listeners the pack and an open field, "what sounds wrong?". Group the answers. A new group is an unknown unknown.

## Where to go next

- Lesson 10 turns each bad number into a cause and a fix.
- The [metrics reference](metrics.md) gives the formula, unit and blind spots of each score on this page.

## Concepts to keep

- **Metric scope.** Each number measures one part of the output. WER checks words, the vowel judges check written vowels, and sound measures check acoustics. None replaces native listening.
- **Held-out evaluation.** A test sentence must stay out of training, including inside longer rows. The `short-3` leak shows why containment and near-duplicate checks matter.
- **Independent judges.** Judges with different designs fail in different ways. Agreement is stronger evidence, but shared blind spots remain.
- **Automatic limits.** WER removes tashkeel, and the phoneme recogniser cannot label shadda or separate some emphatic consonants. High automatic scores do not prove every mark is right.
- **Sound evidence.** Pace, pitch spread, level and edge silence describe how speech sounds. Compare medians on the same clips and against a human reference.
- **Gate versus report.** A gate blocks a release when it fails. A reported metric, such as predicted MOS, can guide work without having authority to block.
- **Human listening.** H4 catches errors the automatic judges cannot hear. It has not run, so the current evidence is incomplete.
- **Noise floor.** A 43-sentence set is small enough for one word or digit to move a score visibly. Inspect the changed cases before calling a difference real.

## الترجمة العربية

### الدرس 9: التقييم: ما الذي تخبرك به كل قيمة وما الذي لا تخبرك به

**المستوى:** متوسط. **الوقت:** 35 دقيقة.

بعد هذا الدرس، تستطيع:

- شرح ما تقيسه قيمة WER والمُحكّمان ودقة الأرقام وبوابات H.
- قراءة المقاييس الصوتية للإيقاع واتساع ارتفاع الصوت والمستوى والصمت.
- تفسير سبب اجتياز النموذج v1 لبوابات إصداره الأصلية مع بقاء صوته بطيئًا.
- تحديد حجم الفرق الذي يمكن الوثوق به.

#### نوعان من الأرقام

- **مراقبات التدريب** (الدرس 7) تُحسب على Mel وارتفاع الصوت أثناء التدريب. تخبرك إن كان التدريب يعمل، لكنها لا تخبرك إن كان الصوت جيدًا.
- **مقاييس التقييم** تُحسب على صوت مُولَّد فعلي بالإعدادات نفسها التي يستخدمها المستخدم. وهذا الدرس عن هذه المقاييس.

تشغّل الأداة `scripts/eval_student.sh <checkpoint> <name>` التقييم على الحاسوب المحمول مجانًا، ويستغرق نحو دقيقتين:

```bash
scripts/eval_student.sh work/release/runs/v1/inference.pt v1
```

ويكتب النتائج في `work/evals/student-<name>` و`work/h3-<name>`.

#### مجموعة التقييم

تتكون المجموعة من 43 جملة في 10 أنواع: قصيرة، ومتوسطة، وطويلة، وأرقام، وهاتف، وتاريخ، ومعرّف طلب، وسؤال، و`arabic` (أصوات وصور عربية صعبة)، وتبديل بين العربية واللاتينية.

صُممت المجموعة لتبقى خارج بيانات التدريب. لكن مراجعة لاحقة وجدت تسربًا واحدًا في النموذج v1: يحتوي صف التدريب `written_v1-0005` على حالة التقييم `short-3`. لذلك تعامل مع نتيجة v1 على هذه الحالة على أنها ملوثة. أصبحت أدوات بناء مجموعات البيانات و`tiny_voca.prepare` ترفض التطابقات التامة والجمل التي تحتوي على جملة تقييم والصفوف التي تشترك مع جملة تقييم في سلسلة من 8 كلمات.

العدد 43 صغير. تحرّك كلمة خاطئة واحدة قيمة WER بنحو 0.002، ويحرّك رقم خاطئ واحد دقة الأرقام بنسبة 1.5%. ضع ذلك في حسابك عند كل مقارنة أدناه.

#### الكلمات: WER

**معدل خطأ الكلمات** (WER) = (الكلمات المستبدلة + المحذوفة + المضافة) / عدد كلمات النص. ينسخ Whisper (`large-v3-turbo`، باللغة `ar`) الصوت إلى نص. يُوحَّد النص والنسخة أولًا باستخدام `scoring_text`: يُزال التشكيل وتُوحَّد بعض صور الحروف. لذلك **لا يستطيع WER كشف حركة خاطئة.**

| | WER |
|---|---:|
| النموذج المعلّم (SILMA) على مجموعة التقييم | 0.070 |
| النموذج المتعلّم v1، الخطوة 79,955 | 0.053 |
| النموذج المتعلّم، الخطوة 30,000 | 0.065 |

البوابة: لا يتجاوز WER الخاص بالنموذج المتعلّم قيمة النموذج المعلّم بأكثر من نقطتين مئويتين.

#### الحركات: المُحكّمان وبوابات H

##### المُحكّم 1

يستخدم مُعرِّفًا للفونيمات (`wav2vec2-lv-60-espeak-cv-ft`، وهو النموذج نفسه المستخدم في المحاذاة) لمقارنة كل حركة مكتوبة بالحركات الأخرى. في النموذج v1، طابقت 99.13% من الحركات النص، مقابل 98.98% للنموذج المعلّم.

##### المُحكّم 2

هو مُعرِّف آخر بتصميم مختلف: نموذج Whisper-small خُضع لضبط دقيق ليكتب التشكيل الكامل (`NightPrince/stt-arabic-whisper-finetuned-diactires`). في النموذج v1، طابقت النتيجة 98.87%، مقابل 98.39% للنموذج المعلّم. تدرب هذا النموذج على تلاوة القرآن، لذلك قد تختلف حروفه. وتُعرض الكلمات التي لا تتم محاذاتها بدل إخفائها.

يُلتقط المُحكّمان المختلفان في التصميم أخطاء مختلفة. عندما يشير كلاهما إلى الحركة نفسها، تكون الثقة في النتيجة أكبر.

##### بوابات H (`docs/experiments.md`)

| البوابة | السؤال | v1 |
|---|---|---|
| H1 | هل تحوّل الواجهة الأمامية النص إلى الفونيمات الصحيحة؟ | نجحت الاختبارات. توافق 97.35% مع الفونيمات المرجعية على 1,812 جملة. |
| H2 | هل ينطق النموذج المعلّم ما تقوله الحركات؟ | نجح SILMA في 90 من 92 زوجًا أدنى. |
| H3 | هل ينطق النموذج المتعلّم ما تقوله الحركات؟ | 91 من 92 عند الخطوة 79,955. و92 من 92 عند الخطوة 30,000. |
| H4 | هل يسمع مستمع أصلي أي حركة خاطئة؟ | **لم تُنفَّذ.** |
| H5 | ما جودة التشكيل التلقائي للنص غير المشكول؟ | رقم للعرض فقط |

**الزوج الأدنى** كلمتان تختلفان في الحركات فقط: كَتَبَ، كُتِبَ، كُتُبٌ. يجب أن يطابق صوت كل كلمة كتابتها أكثر من مطابقتها لكلمتها التوأم. الإخفاق الوحيد في النموذج v1 هو عِقْدٌ. ويفشل النموذج المعلّم فيه أيضًا؛ وقد نسخ النموذج المتعلّم خطأه.

##### ما لا يستطيع المُحكّمان سماعه

لا يحتوي المُعرِّف على وسوم للشدة، ويدمج ظ مع ذ، ووسومه للحروف المفخمة ضعيفة. لذلك لا تقول البوابتان H2 وH3 شيئًا عن هذه الحالات. تغطيها فقط البوابة H4 من خلال استماع بشري.

##### المعيار البشري

على تسجيلات حقيقية للمتحدث في ملف ASC، يتفق المُحكّم 1 على 98.49% من الحركات. نتيجة النموذج المتعلّم، 99.13%، أعلى من نتيجة الإنسان الحقيقي. هذا لا يعني أن النموذج المتعلّم أفضل من الإنسان، بل يعني أن المُحكّم غير دقيق وأن 99% تقارب الحد الأعلى لما يستطيع قياسه. الفروق الأقل من نقطة واحدة ليست ذات معنى مع هذا المُحكّم.

#### الأرقام

في أرقام الهاتف ومعرّفات الطلبات، يُحوَّل نص Whisper مرة أخرى إلى أرقام ويُقارن بالنص. في النموذج v1، النتيجة 67 من 67، مقابل 65 من 67 للنموذج المعلّم. البوابة: 100%.

نطاق هذه البوابة هو حالات الهاتف ومعرّفات الطلبات في مجموعة التقييم المكونة من 43 حالة. وهي ليست اختبارًا كاملًا لكل صيغة IBAN أو تاريخ أو رقم.

#### الصوت: الأرقام التي أُضيفت بعد v1

يقيس `src/tiny_voca/sound.py` و`scripts/sound_report.py` (E15) كيف يبدو المقطع الصوتي.

| المقياس | الطريقة | النموذج المتعلّم v1 | النموذج المعلّم | الإنسان ASC |
|---|---|---:|---:|---:|
| الفونيمات في الثانية | عدد الفونيمات / زمن الكلام بعد إزالة الصمت الطرفي | 10.0 | 9.63 | 11.56 |
| اتساع F0 (نصف نغمة) | الانحراف المعياري لارتفاع الصوت حول وسيطه | 1.74 | 1.66 | 2.00 |
| وسيط F0 (Hz) | | 115.9 | 115.9 | 123.5 |
| نسبة الإطارات ذات الصوت | | 0.87 | 0.84 | 0.81 |
| مستوى الكلام (dBFS) | RMS لجزء الكلام | -14.0 | -14.9 | -14.8 |
| الصمت قبل الكلام (s) | الصمت الذي يسبق الكلام | **0.00** | **0.00** | 0.09 |
| الصمت بعد الكلام (s) | الصمت الذي يلي الكلام | 0.38 | 0.35 | 0.08 |

هذه قيم وسيطة على 43 مقطع تقييم، وعلى 40 مقطعًا بشريًا. ويقرأ مؤدّي ClArTTS الصوتي، وهو إنسان آخر، بسرعة 13.5 فونيم/ثانية.

كيف تقرأ هذا الجدول:

- **الإيقاع:** النموذج المتعلّم أبطأ من الإنسانين. لقد نسخ إيقاع النموذج المعلّم.
- **اتساع ارتفاع الصوت:** يحرك النموذج المتعلّم صوته أقل من الإنسان. وهذا يطابق قيمة `pitch_spread_ratio` البالغة 0.91 في الدرس 7.
- **الصمت قبل الكلام البالغ 0.00:** يبدأ الكلام من العينة الأولى لدى النموذج المعلّم والنموذج المتعلّم. أما المقطع البشري فيبدأ بصمت مدته 0.09 s. قد يعني انعدام الصمت أن أول فونيم مقطوع أو أن بدايته مصحوبة بنقرة. وهذا يتفق مع ابتلاع الكلمات الأولى في اختبار أ/ب للإيقاع.
- **الصمت بعد الكلام:** يحتفظ النموذج المتعلّم بنحو 0.4 s من الصمت في النهاية. وفي المحادثة، يعني ذلك ردًا بطيئًا.

**MOS المتوقع** (متوسط درجات الرأي) يقدّر مدى طبيعية المقطع الصوتي على مقياس من 1 إلى 5. يستخدم الاختبار التجريبي UTMOS22 من خلال SpeechMOS. الشفرة بترخيص MIT، لكن نموذج التوقع تدرب على الإنجليزية. لذلك تعامل مع MOS المتوقع كرقم للعرض، لا كبوابة إصدار، إلى أن تُعاير نتائجه مقابل الاستماع البشري الأصلي.

#### بوابات الإصدار (`scripts/release.py`)

كان إصدار v0.1.0 يضم ثلاث بوابات: دقة أرقام 100%، وH3 بنسبة 98% على الأقل، وWER ضمن نقطتين من النموذج المعلّم. ونجحت البوابات الثلاث جميعًا.

**لم تكن أي من تلك البوابات الأصلية قادرة على رفض مخرج صوتي بسبب جودته المسموعة.** قرأ النموذج المتعلّم v1 بسرعة 10.0 فونيم/ثانية مقابل 13.5 لمؤدّي ClArTTS الصوتي: أي إيقاع أقل بنحو 26%، أو مدة أطول بنحو 35%. أما الزيادة التقريبية البالغة 45% في المدة فتخص النموذج المعلّم الذي قرأ بسرعة 9.3 فونيم/ثانية.

البرنامج الحالي مختلف. أصبح أمر `stage` يتطلب `--sound`، ويقرأ الحدود من `scripts/release_gates.json`، ويضيف الفحوص التالية:

- إيقاع داخل نطاق الصوت: من 11 إلى 15 فونيم/ثانية افتراضيًا، أو من 13 إلى 20.5 فونيم/ثانية للصوت `7003`.
- تغير ارتفاع الصوت لا يقل عن 80% من تغير ارتفاع صوت النموذج المعلّم.
- مستوى الكلام داخل فرق 3 dB من النموذج المعلّم.
- صمت قبل الكلام لا يقل عن 0.05 s.
- ألا تُتخطى المصطلحات اللاتينية، باستثناء كلمة التقييم الواحدة المعلّمة عمدًا بأنها مجهولة.

على أدلة النموذج v0.1.0، سيفشل البرنامج الحالي في بوابة الإيقاع وبوابة الصمت قبل الكلام. أما MOS المتوقع وتشابه المتحدث فيبقيان للعرض فقط.

لم تُنفَّذ بوابة -23 LUFS المقترحة ولا بوابة MOS المتوقعة. ولم تُنفَّذ H4، وما زالت ورقة تقييم الاستماع تحتاج إلى إكمال. كما تحتاج ورقة تقييم مجموعة البيانات `score sheet v3.3` إلى الكتابة والمعايرة والتجميد، ثم التأكد مسبقًا من أن بواباتها ترفض الأمثلة السيئة الموجودة في `tests/known_bad/gate_cases.json` قبل التوليد التالي.

#### المزيد من الخطوات ليس أفضل دائمًا

| نقطة الحفظ | WER | H3 | زمن التدريب |
|---|---:|---:|---:|
| الخطوة 30,000 | 0.065 | 92 / 92 | نحو 2.7 h |
| الخطوة 79,955 | 0.053 | 91 / 92 | نحو 8.4 h |

الفرق في WER هو 0.012، أي نحو 6 كلمات في 43 جملة. والفرق في H3 هو كلمة واحدة. مع مجموعة بهذا الصغر، يقع الفرقان قريبين من مستوى الضجيج. تنص قاعدة المراجعة على التقييم كل 10,000 خطوة، والتوقف عندما يتحسن Mel المتوقع بأقل من 0.5% خلال 10,000 خطوة وتنجح البوابات.

#### ما حجم الفرق الذي يمكنك الوثوق به؟

قواعد تقريبية لمجموعة التقييم في هذا المستودع:

- WER: القيمة الأقل من 0.01، أي نحو 5 كلمات، ضجيج. انظر إلى الكلمات التي تغيرت، لا إلى الرقم وحده.
- المُحكّمان: الفرق الأقل من نقطة واحدة ضجيج.
- H3: الزوج الواحد ضجيج. أما النمط، مثل تكرار فشل نوع الحركة نفسه، فحقيقي.
- المقاييس الصوتية: قارن القيم الوسيطة على 20 مقطعًا على الأقل.
- الاستماع: هو الحكم النهائي. استخدم اختبار أ/ب على الجمل نفسها.

#### بوابة الاستماع البشري (H4)

يشرح `docs/eval.md ("Listening guide")` كيفية الاستماع إلى الحزمة الموجودة في `work/listen-v0.1.0/`. لم تُنفَّذ H4. تضيف قاعدة المراجعة إعطاء الحزمة إلى 3 مستمعين أصليين مع حقل مفتوح: «ما الذي يبدو خاطئًا؟». اجمع الإجابات في مجموعات. المجموعة الجديدة هي مشكلة لم تكن متوقعة.

#### إلى أين تذهب بعد ذلك

- يحوّل الدرس 10 كل رقم سيئ إلى سبب وإصلاح.
- يقدم [مرجع المقاييس](metrics.md) الصيغة والوحدة والنقاط العمياء لكل مقياس في هذه الصفحة.

#### المفاهيم التي يجب تذكرها

##### Metric scope

> **نطاق المقياس.** يقيس كل مقياس جانبًا واحدًا من الناتج. يفحص WER الكلمات، ويفحص المُحكّمان الحركات المكتوبة، وتفحص المقاييس الصوتية الخصائص الصوتية. ولا يغني أي منها عن الاستماع البشري الأصلي.

*المفهوم كما تستخدمه الدرس 9*

##### Held-out evaluation

> **التقييم المحجوز.** يجب أن تبقى جملة الاختبار خارج التدريب، حتى داخل صفوف أطول. يُظهر تسرب `short-3` لماذا يلزم فحص الاحتواء والتشابه القريب.

*المفهوم كما تستخدمه الدرس 9*

##### Independent judges

> **المُحكّمان المستقلان.** يخطئ المُحكّمان المختلفان في التصميم بطرق مختلفة. الاتفاق دليل أقوى، لكن النقاط العمياء المشتركة تبقى.

*المفهوم كما تستخدمه الدرس 9*

##### Automatic limits

> **حدود القياس التلقائي.** يحذف WER التشكيل، ولا يستطيع مُعرِّف الفونيمات وسم الشدة أو التمييز بين بعض الحروف المفخمة. لذلك لا تثبت الدرجات التلقائية العالية صحة كل حركة.

*المفهوم كما تستخدمه الدرس 9*

##### Sound evidence

> **الدليل الصوتي.** يصف الإيقاع واتساع ارتفاع الصوت والمستوى والصمت الطرفي شكل الكلام المسموع. قارن القيم الوسيطة على المقاطع نفسها وبمرجع بشري.

*المفهوم كما تستخدمه الدرس 9*

##### Gate versus report

> **البوابة والتقرير.** توقف البوابة الإصدار عند الفشل. أما المقياس المعروض، مثل MOS المتوقع، فيوجه العمل من دون أن يملك سلطة المنع.

*المفهوم كما تستخدمه الدرس 9*

##### Human listening

> **الاستماع البشري.** تلتقط H4 أخطاء لا تسمعها المقاييس التلقائية. لم تُنفَّذ بعد، لذا لا يزال الدليل ناقصًا.

*المفهوم كما تستخدمه الدرس 9*

##### Noise floor

> **حد الضجيج.** مجموعة من 43 جملة صغيرة بما يكفي لتؤثر فيها كلمة أو رقم واحد بوضوح في الدرجة. افحص الحالات المتغيرة قبل اعتبار الفرق حقيقيًا.

*المفهوم كما تستخدمه الدرس 9*
