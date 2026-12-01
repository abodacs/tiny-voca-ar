# Lesson 13: Gaps, blind spots and unknown unknowns

**Level:** advanced. **Time:** 30 minutes. Read it again before every paid run.

After this lesson, you can:

- Name the gaps that the review of this course found, and how each was fixed.
- Name the gaps in the repo that are still open.
- Use four methods to find the problems that nobody has named yet.

## Three kinds of not knowing

- **Known gaps:** you know the problem and you know it is not solved. Example: H4 has not run.
- **Blind spots:** you know the area exists, but nobody has looked. Example: browser speed on a low-end phone.
- **Unknown unknowns:** problems nobody has named. Example, before the retro: the teacher counting harakat as
  characters. You cannot list these. You can only use methods that bring them to light.

The difference is the state of the evidence. A known gap has a named test or remedy. A blind spot needs a search
plan. An unknown unknown needs a discovery method.

## Part 1: gaps found in this course, and the fix

Each lesson was checked against the code after the first draft. These gaps were found and fixed in the lessons.

| Lesson | Gap in the first draft | Fix |
|---|---|---|
| 1 | Used "phones per second", dBFS and LUFS before defining them | Added the "Pace" and "Loudness units" sections |
| 2 | Did not say where each file lives (laptop, Modal volumes, Hugging Face) | Added "Where things live" |
| 3 | Lesson 7 says "more dropout" but dropout was never explained. Layer norm and residuals were missing. | Added pre-norm, residual and dropout |
| 4 | No word on number precision (TF32 is on, bf16 is not) | Added "Number precision" |
| 6 | No `prepare` or export flags. No warning that voice names must be `F2` or `M2`. | Added both tables |
| 7 | Did not warn that two runs with different validation sets cannot be compared | Added "Comparing two runs" |
| 10 | No Modal failures (detach, preemption, ledger time, auto-resume) | Added "Modal and budget failures" |
| 10 | Said "fewer critic updates" as if it were a flag | Corrected: it needs a code change |
| 11 | The rehearsal command used a checkpoint the laptop does not have | Added `modal volume get` for `last.pt` |

## Part 2: findings in the v1 run that no gate reported

These came from reading the v1 charts and sound report for this course (`scripts/plot_metrics.py`, lesson 7). The
retro names edge silence only as a blind spot, and it does not name the others.

Status checked against the repository code and run records on 2026-11-25.

| Finding | Evidence | Why it matters | What to do | Status |
|---|---|---|---|---|
| Gradient clipping is active on almost every step | `grad_norm` above 10 on 98.9% to 100% of steps | The clip is not a spike guard in this recipe | A/B a higher `--grad-clip` (50 or 100) at a few thousand steps | Open: default still 10.0, no A/B yet |
| Pause accuracy diverges on validation | Train pause accuracy near 100%, validation down from 0.963 to 0.930 | This is consistent with overfitting, but the effect on listeners is not measured | Stop earlier; check pauses by ear | Watch in the next run's charts |
| The critics win more and more | Critic loss 0.75 to 0.15; balance point 0.5 | Supports "vocoded colour" as a cause of robotic sound, but does not prove it | Listen; consider waveform-head work later | Watch in the next run's charts |
| After the GAN start, teacher-forced mel never returns to its pre-GAN value | 0.368 at step 8,000, 0.437 at the end | The objective changes at the GAN start, so values across that boundary are not one quality curve | Read free-running predicted mel within comparable conditions, plus sound measures and listening | Handled in part: the release now gates sound measures; the chart still needs phase-aware reading |
| Speech starts at sample 0 in teacher and student clips | Lead silence 0.00 s against 0.09 s for the human | Possible cut first phones and clicks | Pad 0.1 s before `prepare`; check the pilot teachers | **Closed:** corpus v2 adds a 0.1 s lead pad; the release gates lead silence ≥ 0.05 s |
| Validation scores only 32 of 122 clips | `--validation-size 32` | Noisy validation curves | `--validation-size 122` for the next run | **Closed:** default is 122 |

## Part 3: open gaps in the repo

Status checked against the repository code and run records on 2026-11-25.

| Gap | Where | Lesson | Status |
|---|---|---|---|
| `modal_train.py` could not fine-tune (no `--init-from` pass-through), resumed by name, and had fixed annotation paths | `scripts/modal_train.py` | 11 (G1 to G4) | **Closed:** `--init-from` (a runs-volume path), `--new-data`, `--annotations`, `--learning-rate`, `--weights`, `--gan-start`, `--validation-size`; a used name is refused without `--resume`. Still open: no Modal stage writes corpus-v2 features to a new annotations folder. |
| The release had no sound gates | `scripts/release.py` | 9, 11 | **Closed:** pace per voice, pitch movement, level, lead silence, skipped Latin terms (`--sound`). v0.1.0 would fail pace and lead silence. |
| `phonemize()` dropped Latin text without an error | `src/tiny_voca/text.py` | 8, 11 | **Closed for users:** `infer.py` prints a warning naming every skipped word; the release gates skipped terms. |
| `--voice` defaulted to the untrained `F2` | `src/tiny_voca/infer.py` | 3, 6 | **Closed:** with no `--voice`, v0.1.0 uses `M2`; other checkpoints use their first configured speaker, currently `7001`. The code does not detect which voices were trained. Same-count, same-order voice renaming is allowed with `--new-data`. Current `Config.speakers` is `("7001", "7003")`. |
| The pilot sentence builder did not drop eval-set sentences. `build_corpus.py` did. | `scripts/build_teacher_pilot.py` | below | **Closed:** `tiny_voca.prepare` rejects any train row that leaks an eval sentence, whatever built it |
| `docs/training.md §15` described the upstream English model (Qwen3-TTS teacher, LibriTTS, 104,737 steps) | `docs/training.md §15` | below | **Closed:** rewritten for v0.1.0 and corpus v2 |
| `docs/training.md` said the teacher was SILMA and that nothing was on Hugging Face. Both were out of date. | `docs/training.md` | below | **Closed:** VoxCPM2, the fine-tune command, the release gates |
| CI exists, but the quality workflow is red | `.github/` | retro 4.5 | Open: the latest `main` run for `43a138e` is red, and the text-gate step has not run. The workflow also expects 13 vocalized files, while the checkout has 17. |
| H4 (native listening) has never run | `docs/experiments.md` | 9 | Open: the listening pack exists, but there is no native-listener sign-off |
| Corpus v2 round-2 audio is still private | `abdullah/tiny-voca-ar-v2` | 8, 11 | Verified: private, with 1,438 accepted clips and 2.26 h. Public release still waits on listening and the owner's decision. |
| Round-3 text is committed but not rendered | `data/text/corpus_v2_r3.jsonl` | 11, 13 | Verified: 5,820 rows are committed on current `main`; `43a138e` applies the adjudication patch to the original `4838990` build. The bulk render has not run. |
| E17 training has not started | `docs/experiments.md` | 11 | Open: it waits for round-3 audio, a v4-fingerprint annotation rebuild, more budget and the owner's go |
| Round-3 adjudication leaves deferred text work | `docs/reviews/arabic-text-review-2026-11-25.md` | 13 | Open: 47 definite MSA, case and tashkeel errors and 171 policy questions remain deferred. They need front-end and raw/spoken parity decisions before final text sign-off. |
| The round-3 builder omits the 900 E22 entity rows | `scripts/build_corpus_v2_r3.py` | 11, 13 | Open: the builder still reads the written `.txt` pools only, so all 900 E22 rows are outside `data/text/corpus_v2_r3.jsonl`. |
| Round-3 text needs a final rebuild before rendering or E17 | `data/text/corpus_v2_r3.jsonl` | 11, 13 | Open: rebuild after E22 ingestion and the deferred-work decisions, then rerun pre-flight. Rendering and E17 stay blocked until it passes. |

### Eval-set leakage into a new corpus

`check_leakage()` in `train.py` compares train with **validation** only. It does not know the eval set. The eval set
was protected only because `scripts/build_corpus.py` dropped sentences that are in `tiny_voca.evalset`, and only
exact matches.

**Fixed 2026-11-21.** `tiny_voca.evalset.LeakFinder` finds an eval sentence that is exact, inside a longer row, or
sharing an 8-word run (numerals ignored). Both builders drop such rows, `tiny_voca.prepare` rejects them from the
train split, and `scripts/leak_check.py` lists them. The first scan found one real leak: `written_v1-0005` holds
eval case `short-3` and was in v0.1.0's training set. The protection now covers future training, but v0.1.0's score
on `short-3` remains contaminated.

## Part 4: unknown unknowns for the second run

These are the risks most likely to surprise you in the second run. Each has a way to detect it.

| Risk | Why it can happen | How to detect it |
|---|---|---|
| v1 skills get lost (**forgetting**) | Corpus v2 has a new mix. Kinds with few clips can get worse. | Evaluate per kind (phone, date, order id). Compare with v1 per kind, not only the mean. |
| The new teacher's pace is not uniform | Pace can vary by sentence length, by Latin terms, or by chunking. Round 2 showed a large voice difference: median 11.98 phones/s for 7001 and 16.01 for 7003. | Plot phones/s against sentence length for each voice and block; listen to the tails. |
| The new teacher reads tashkeel differently | A new teacher's text handling may differ from the pilot teacher's | Compare marked and bare input on the same rows; use two independent judges and listen |
| The voice slot carries the old voice | A fine-tune maps `F2` -> `7001` and `M2` -> `7003`; `M2` starts as the ASC timbre, `F2` as noise | Listen at the first evaluation; measure speaker similarity to each narrator sample |
| The critics expect the old voice | They are loaded from v1 | `discriminator` and `adversarial` in the first 2,000 steps |
| A licence restriction travels into the student | OpenRAIL-M "Derivative of the Model" clause | Read the licence before training, not before upload |
| Whisper's errors shape the corpus | Screening rejects words Whisper does not know (course terms, Latin) | Read 20 rejected clips per category. Count teacher errors against Whisper errors. |
| Validation numbers are compared across corpora | v2 has new validation clips | Never compare v1 and v2 validation mel. Compare eval-set audio. |
| The fine-tune LR is lower than you think | Warm-up restarts in a branch. From step 79,955, step 80,000 has LR about 2.6% of base, ≈7.9e-6 at base 3e-4. It approaches 57%, ≈1.7e-4, only after the 1,000-step warm-up. | The `learning_rate` chart |
| A local run stops after one hour | `--max-seconds` default 3,600 | The last log line says why it stopped |
| The browser serves stale files | The cache `VERSION` in `worker.js` was not bumped | The fingerprint check error in the browser |
| Text over 32 s in one sentence fails | `max_frames` 3,000 | `UtteranceTooLong`; long course paragraphs need sentence splits |
| This SVD sweep found no usable compression headroom for this model at this size and data volume | Weight-space round 1 (E19): SVD at rank 23% tripled WER; at 5× the model collapses. One method and one 4.5M student trained on 11.7 h do not prove a universal limit. | Any future "make it smaller/faster" claim goes through the E19 harness (matched-rank control, red lines), never through one metric |
| One judge improves while the model breaks | Doubtful vowels fell (1.02% → 0.15%) at the same compression where WER tripled. A degraded render is spectrally cleaner to the vowel judge. | The E19 red-line set: WER + per-kind + digits + two speaker cosines + flux, all in the same gate |

## Part 5: methods that find unknown unknowns

You cannot list unknown unknowns in advance. These four methods bring them out.

1. **Log every decision, then read the logs.** The pace bug was invisible because SILMA's length choice was not
   logged. For every stage, ask: "What did this program decide that I did not set?" Log it per clip. Then plot it.
   For the corpus, inspect `teacher_text`, `reference_audio`, `generation_seed`, `duration_seconds` and
   `phones_per_second`. Group the plots by voice, block and sentence length, then inspect the outliers.
2. **Compare with a human, not only with the teacher.** Every v1 gate compared student with teacher. The teacher was
   wrong in a way those gates could not show. Keep a human reference (ASC, ClArTTS) in every report. Use the same
   text, metric and preprocessing for the human and the model, and report the gap instead of only the model score.
3. **Ask open questions.** Give 3 native listeners a blind pack and one field: "What sounds wrong?" Count and group
   the answers. A group you did not expect is an unknown unknown. Turn each new group into a test case before the
   next paid run.
4. **Plot what you have never plotted.** This course plotted the v1 log for the first time and found 6 things in Part
   2. Do the same for the teacher manifest (phones/s, lead silence, LUFS per clip) and for the annotations (phone
   length per phoneme type). Split each plot by voice and block. Inspect outliers, listen to their clips, and record
   what the existing gates missed.

## Where to go next

- Back to the [course index](README.md).
- Before the second run: lesson 11, then this lesson again.

## Concepts to keep

- **Known gap.** The problem and its unfinished state are both known. A named test or remedy tells the team what would close it.
- **Blind spot.** The area is known, but no one has examined it. A planned measurement turns the blind spot into evidence.
- **Unknown unknown.** The problem has no name yet, so a checklist cannot contain it. Logs, human comparisons, open questions and new plots are discovery tools.
- **Evidence.** A chart value or code path supports a claim only within the conditions that produced it. State those conditions with the claim.
- **Confidence.** Evidence can support a likely cause without proving it. Keep that distinction when a listener has not yet tested the cause.
- **Human reference.** A model can copy a teacher's mistake perfectly. A human baseline exposes errors that model-to-model comparisons hide.
- **Falsifiable check.** Every suspected failure needs a measurement that can fail and an action when it does. A check that cannot reject the bad case is not a gate.

## الترجمة العربية

### الدرس 13: الفجوات والنقاط العمياء والمجهولات غير المعروفة

**المستوى:** متقدم. **الوقت:** 30 دقيقة. أعد قراءته قبل كل تشغيل مدفوع.

بعد هذا الدرس، يمكنك:

- تحديد الفجوات التي كشفها مراجعة هذه الدورة وكيف عولجت.
- تحديد الفجوات التي ما زالت مفتوحة في المستودع.
- استخدام أربع طرائق لكشف المشكلات التي لم يسمها أحد بعد.

#### ثلاثة أنواع من عدم المعرفة

- **الفجوات المعروفة:** تعرف المشكلة وتعرف أنها لم تحل. مثال: لم تُنفَّذ H4 بعد.
- **النقاط العمياء:** تعرف أن المجال موجود، لكن لم يفحصه أحد. مثال: سرعة المتصفح على هاتف ضعيف.
- **المجهولات غير المعروفة:** مشكلات لم يسمها أحد. مثال قبل المراجعة بأثر رجعي: كان النموذج المعلّم يحسب الحركات كأنها أحرف. لا يمكن حصر هذه المشكلات مسبقا. لا يمكنك إلا استخدام طرائق تظهرها.

الفرق هو حالة الدليل. للفجوة المعروفة اختبار أو علاج محدد. وتحتاج النقطة العمياء إلى خطة بحث. ويحتاج المجهول غير المعروف إلى طريقة اكتشاف.

#### الجزء 1: الفجوات التي كشفها مسار هذه الدورة، ومعالجتها

دققت كل درس مقابل الشيفرة بعد المسودة الأولى. عولجت الفجوات التالية في الدروس.

| الدرس | الفجوة في المسودة الأولى | المعالجة |
|---|---|---|
| 1 | استخدم "phones per second" وdBFS وLUFS قبل تعريفها | أُضيف القسمان "Pace" و"Loudness units" |
| 2 | لم يوضح مكان كل ملف: الحاسوب المحمول، أو وحدات تخزين Modal، أو Hugging Face | أضيف قسم "Where things live" |
| 3 | يقول الدرس 7 "more dropout"، لكن لم يشرح الإسقاط. كما غاب تطبيع الطبقات والوصلات المتبقية. | أضيف التطبيع المسبق والوصلات المتبقية والإسقاط |
| 4 | لم يتناول دقة الأعداد: TF32 مفعل وbf16 غير مفعل | أضيف قسم "Number precision" |
| 6 | لم يعرض خيارات `prepare` أو التصدير. ولم يحذر من أن أسماء الأصوات يجب أن تكون `F2` أو `M2`. | أضيف الجدولين |
| 7 | لم يحذر من أن تشغيلين بمجموعتي تحقق مختلفتين لا يمكن مقارنتهما | أضيف قسم "Comparing two runs" |
| 10 | لم يعرض أعطال Modal: الفصل، والاستباق، ووقت السجل، والاستئناف التلقائي | أضيف قسم "Modal and budget failures" |
| 10 | ذكر "تقليل تحديثات الناقد" كأنه خيار متاح | صحح الأمر: يتطلب ذلك تعديل الشيفرة |
| 11 | استخدم أمر التدريب نقطة حفظ غير موجودة على الحاسوب المحمول | أضيف `modal volume get` لجلب `last.pt` |

#### الجزء 2: نتائج تشغيل v1 التي لم يبلغ عنها أي بوابة

جاءت هذه النتائج من قراءة مخططات v1 وتقرير الصوت في هذه الدورة (`scripts/plot_metrics.py`، الدرس 7). ذكرت المراجعة بأثر رجعي صمت البداية كنقطة عمياء فقط، ولم تسم بقية النتائج.

دققت الحالة مقابل شيفرة المستودع وسجلات التشغيل في 2026-11-25.

| النتيجة | الدليل | لماذا تهم | ما الذي يجب فعله | الحالة |
|---|---|---|---|---|
| قص التدرجات نشط في كل خطوة تقريبا | `grad_norm` أعلى من 10 في 98.9% إلى 100% من الخطوات | لا يعمل القص هنا كحارس من الارتفاعات المفاجئة | اختبر A/B قيمة أعلى لـ`--grad-clip`، وهي 50 أو 100، على بضعة آلاف من الخطوات | مفتوحة: القيمة الافتراضية ما زالت 10.0، ولم ينفذ اختبار A/B بعد |
| تتباعد دقة الوقفات على مجموعة التحقق | دقة الوقفات في التدريب قريبة من 100%، والتحقق ينخفض من 0.963 إلى 0.930 | يتسق ذلك مع فرط الملاءمة، لكن أثره على المستمعين لم يقس | توقف مبكرا؛ افحص الوقفات بالسمع | راقبها في مخططات التشغيل التالي |
| النقاد يفوزون بصورة متزايدة | خسارة الناقد من 0.75 إلى 0.15؛ نقطة التوازن 0.5 | يدعم "اللون الصوتي المشفر" كسبب محتمل للصوت الآلي، لكنه لا يثبته | استمع؛ فكر لاحقا في العمل على رأس الموجة | راقبها في مخططات التشغيل التالي |
| بعد بدء GAN، لا تعود قيمة `teacher-forced mel` (mel عند فرض المعلّم) إلى قيمتها قبل GAN | 0.368 عند الخطوة 8,000، و0.437 في النهاية | يتغير الهدف عند بدء GAN، لذلك ليست القيم الواقعة على جانبي هذا الحد منحنى جودة واحدا | اقرأ predicted mel في التشغيل الحر ضمن شروط قابلة للمقارنة، مع مقاييس الصوت والاستماع | عولجت جزئيا: أصبح الإصدار يطبق بوابات للصوت، ولا يزال قراءة المخطط تحتاج إلى مراعاة المرحلة |
| يبدأ الكلام عند العينة 0 في مقاطع النموذج المعلّم والنموذج المتعلّم | صمت البداية 0.00 s مقابل 0.09 s للإنسان | قد تكون الأصوات الأولى مقطوعة أو مصحوبة بنقرات | أضف 0.1 s قبل `prepare`؛ افحص النماذج المعلّمة التجريبية | **مغلقة:** تضيف المجموعة الصوتية corpus v2 حشوا من 0.1 s في البداية، وتطلب بوابة الإصدار صمت بداية ≥ 0.05 s |
| تقيس التحقق 32 مقطعا فقط من 122 | `--validation-size 32` | منحنيات تحقق متذبذبة | استخدم `--validation-size 122` في التشغيل التالي | **مغلقة:** القيمة الافتراضية هي 122 |

#### الجزء 3: الفجوات المفتوحة في المستودع

دققت الحالة مقابل شيفرة المستودع وسجلات التشغيل في 2026-11-25.

| الفجوة | الموضع | الدرس | الحالة |
|---|---|---|---|
| لم يستطع `modal_train.py` الضبط الدقيق لعدم وجود تمرير لـ`--init-from`، وكان يستأنف بالاسم، وله مسارات ثابتة لملفات annotations | `scripts/modal_train.py` | 11 (G1 إلى G4) | **مغلقة:** يدعم `--init-from` بمسار على وحدة التخزين الخاصة بالتشغيلات، و`--new-data`، و`--annotations`، و`--learning-rate`، و`--weights`، و`--gan-start`، و`--validation-size`. ويرفض الاسم المستخدم دون `--resume`. ما زال مفتوحا: لا توجد مرحلة Modal تكتب خصائص المجموعة الصوتية corpus v2 في مجلد ملفات annotations جديد. |
| لم تكن بوابات للصوت في الإصدار | `scripts/release.py` | 9، 11 | **مغلقة:** بوابات للإيقاع لكل صوت، وحركة النبرة، والمستوى، وصمت البداية، والمصطلحات اللاتينية المتخطاة (`--sound`). كان v0.1.0 سيفشل في بوابتي الإيقاع وصمت البداية. |
| كانت `phonemize()` تتخطى النص اللاتيني دون خطأ | `src/tiny_voca/text.py` | 8، 11 | **مغلقة للمستخدمين:** يطبع `infer.py` تحذيرا يسمي كل كلمة متخطاة، وتفحص بوابات الإصدار المصطلحات المتخطاة. |
| كانت قيمة `--voice` الافتراضية هي `F2` غير المدرب | `src/tiny_voca/infer.py` | 3، 6 | **مغلقة:** عند عدم تحديد `--voice`، تستخدم v0.1.0 الصوت `M2`، وتستخدم نقاط الحفظ الأخرى أول صوت مهيأ في إعداداتها، وهو `7001` حاليا. ولا تكتشف الشيفرة الأصوات المدربة. يسمح `--new-data` بإعادة تسمية الأصوات بالعدد نفسه والترتيب نفسه. قيمة `Config.speakers` الحالية هي `("7001", "7003")`. |
| لم يكن باني جمل التجربة يستبعد جمل مجموعة التقييم، بخلاف `build_corpus.py` | `scripts/build_teacher_pilot.py` | أدناه | **مغلقة:** يرفض `tiny_voca.prepare` أي صف تدريب يسرب جملة تقييم، أيا كان بانيه |
| كان `docs/training.md §15` يصف نموذج الإنجليزي الأصلي: نموذج Qwen3-TTS المعلّم، وLibriTTS، و104,737 خطوة | `docs/training.md §15` | أدناه | **مغلقة:** أعيدت كتابته لـv0.1.0 وللمجموعة الصوتية corpus v2 |
| كان `docs/training.md` يقول إن النموذج المعلّم هو SILMA وإن لا شيء موجود على Hugging Face. كلتاهما كانتان قديمتين. | `docs/training.md` | أدناه | **مغلقة:** يذكر VoxCPM2، وأمر الضبط الدقيق، وبوابات الإصدار |
| التكامل المستمر موجود، لكن سير العمل للجودة فاشل | `.github/` | المراجعة بأثر رجعي 4.5 | مفتوح: آخر تشغيل للفرع `main` عند `43a138e` فاشل، ولم تُنفَّذ خطوة بوابات النص. ويتوقع سير العمل 13 ملفا مشكلا، بينما المستودع يحتوي على 17. |
| لم تُنفَّذ H4، أي الاستماع البشري الأصلي، قط | `docs/experiments.md` | 9 | مفتوحة: حزمة الاستماع موجودة، لكن لا توجد موافقة من مستمع أصلي |
| ما زال صوت المجموعة الصوتية corpus v2 من الجولة الثانية خاصا | `abdullah/tiny-voca-ar-v2` | 8، 11 | متحقق منه: خاص، وفيه 1,438 مقطعا مقبولا و2.26 h. وما زال الإصدار العام ينتظر الاستماع وقرار المالك. |
| نص الجولة الثالثة مُثبَّت في Git لكن لم يُولَّد له صوت | `data/text/corpus_v2_r3.jsonl` | 11، 13 | متحقق منه: 5,820 صفًا مُثبّتة على `main` الحالي؛ ويطبّق `43a138e` تصحيح التحكيم على البناء الأصلي `4838990`. ولم يُنفَّذ التحويل الجماعي بعد. |
| لم يبدأ تدريب E17 | `docs/experiments.md` | 11 | مفتوح: ينتظر صوت الجولة الثالثة، وإعادة بناء ملفات annotations ببصمة v4، وميزانية إضافية، وموافقة المالك |
| ما زال عمل التحكيم النصي المؤجل مفتوحًا في الجولة الثالثة | `docs/reviews/arabic-text-review-2026-11-25.md` | 13 | مفتوح: بقي 47 خطأً مؤكدًا في الفصحى والإعراب والتشكيل و171 سؤالًا يتعلق بالسياسات مؤجلة. وهي تحتاج قرارات بشأن الواجهة الأمامية وتطابق النص الخام مع النص المنطوق قبل الاعتماد النهائي. |
| يتجاهل باني الجولة الثالثة صفوف E22 البالغة 900 | `scripts/build_corpus_v2_r3.py` | 11، 13 | مفتوح: لا يزال الباني يقرأ ملفات `.txt` المكتوبة فقط، لذلك لا توجد صفوف E22 البالغة 900 في `data/text/corpus_v2_r3.jsonl`. |
| يحتاج نص الجولة الثالثة إلى إعادة بناء نهائية قبل التحويل إلى صوت أو E17 | `data/text/corpus_v2_r3.jsonl` | 11، 13 | مفتوح: أعد البناء بعد إدخال E22 وبعد حسم العمل المؤجل، ثم أعد فحوص ما قبل التشغيل. يبقى التحويل إلى صوت وE17 متوقفين حتى نجاحها. |

##### تسرب مجموعة التقييم إلى مجموعة صوتية جديدة

يقارن `check_leakage()` في `train.py` التدريب بالتحقق فقط. ولا يعرف مجموعة التقييم. كانت المجموعة محمية فقط لأن `scripts/build_corpus.py` كان يتخلص من الجمل الموجودة في `tiny_voca.evalset`، وبالمطابقة التامة فقط.

**عولج في 2026-11-21.** يجد `tiny_voca.evalset.LeakFinder` جملة تقييم مطابقة تماما، أو داخل صف أطول، أو تشترك معها في متتالية من 8 كلمات، مع تجاهل الأرقام. يحذف كلا مُنشئَي المجموعة من هذه الصفوف، ويرفضها `tiny_voca.prepare` من قسم التدريب، ويسردها `scripts/leak_check.py`. كشف الفحص الأول تسربا حقيقيا: يحتوي `written_v1-0005` على حالة التقييم `short-3` وكان ضمن مجموعة تدريب v0.1.0. صارت الحماية تشمل التدريب المستقبلي، لكن نتيجة v0.1.0 على `short-3` ما زالت ملوثة.

#### الجزء 4: المجهولات غير المعروفة في التشغيل الثاني

هذه هي المخاطر الأكثر احتمالا للمفاجأة في التشغيل الثاني. ولكل منها طريقة كشف.

| الخطر | لماذا يمكن أن يحدث | كيفية كشفه |
|---|---|---|
| قد تضيع مهارات v1 (**النسيان**) | للمجموعة الصوتية corpus v2 مزيج جديد. قد تتراجع الأنواع ذات المقاطع القليلة. | قيم كل نوع على حدة: الهاتف، والتاريخ، ومعرف الطلب. قارنه بنفس نوع v1، لا بالمتوسط وحده. |
| إيقاع النموذج المعلّم الجديد غير منتظم | قد يتغير الإيقاع بطول الجملة، أو المصطلحات اللاتينية، أو تقسيم النص. أظهرت الجولة الثانية فرقا كبيرا بين الصوتين: الوسيط 11.98 phones/s لـ7001 و16.01 لـ7003. | ارسم phones/s مقابل طول الجملة لكل صوت وكتلة، واستمع إلى المقاطع الواقعة في طرفي التوزيع. |
| النموذج المعلّم الجديد يقرأ التشكيل بطريقة مختلفة | قد تختلف معالجة النص في النموذج المعلّم الجديد عن النموذج المعلّم في التجربة | قارن المدخل المشكول والمدخل المجرد على الصفوف نفسها، واستخدم المُحكّمين المستقلين ثم استمع |
| تحمل خانة الصوت الصوت القديم | يربط الضبط الدقيق `F2` بـ`7001` و`M2` بـ`7003`؛ يبدأ `M2` بالصفة الصوتية لـASC، ويبدأ `F2` بالتشويش | استمع عند أول تقييم، وقس تشابه المتحدث مع المؤدّيين الصوتيين |
| يتوقع النقاد الصوت القديم | لأنهم محملون من v1 | راقب `discriminator` و`adversarial` في أول 2,000 خطوة |
| ينتقل قيد ترخيص إلى النموذج المتعلّم | بسبب بند "Derivative of the Model" في OpenRAIL-M | اقرأ الترخيص قبل التدريب، لا قبل الرفع |
| تشكل أخطاء Whisper المجموعة الصوتية | لأن الفرز يرفض كلمات لا يعرفها Whisper، مثل مصطلحات الدورة والمصطلحات اللاتينية | اقرأ 20 مقطعا مرفوضا من كل فئة. قارن أخطاء النموذج المعلّم بأخطاء Whisper. |
| تقارن أرقام التحقق بين مجموعات مختلفة | لأن v2 له مقاطع تحقق جديدة | لا تقارن validation mel بين v1 وv2. قارن صوت مجموعة التقييم نفسها. |
| معدل التعلم الفعلي للضبط الدقيق أقل مما تظن | يعاد الإحماء في التفرع. انطلاقا من الخطوة 79,955، تكون قيمة LR عند الخطوة 80,000 نحو 2.6% من القيمة الأساسية، أي 7.9e-6 تقريبا عند قيمة أساسية 3e-4. ولا تقترب من 57%، أي 1.7e-4 تقريبا، إلا بعد إحماء مدته 1,000 خطوة. | مخطط `learning_rate` |
| يتوقف التشغيل المحلي بعد ساعة | لأن القيمة الافتراضية لـ`--max-seconds` هي 3,600 | يقول السطر الأخير في السجل سبب التوقف |
| يقدم المتصفح ملفات قديمة | لأن `VERSION` الخاص بالذاكرة المؤقتة في `worker.js` لم يرفع | رسالة خطأ فحص البصمة في المتصفح |
| تفشل الجملة إذا تجاوز مدتها 32 s | لأن `max_frames` يساوي 3,000 | `UtteranceTooLong`؛ تحتاج الفقرات الطويلة في الدورة إلى تقسيم |
| لم يجد مسح SVD هذا هامش ضغط قابلا للاستخدام لهذا النموذج عند هذا الحجم وحجم البيانات | في الجولة الأولى لبرمجة مساحة الأوزان (E19)، تضاعفت WER ثلاث مرات عند رتبة SVD قدرها 23%، وانهار النموذج عند 5×. طريقة واحدة وتجربة واحدة على النموذج المتعلّم بحجم 4.5M مدرب على 11.7 h لا تثبتان حدا عاما. | يمر أي ادعاء مستقبلي بأن النموذج سيصبح أصغر أو أسرع عبر منصة E19: مجموعة ضبط مطابقة للرتبة وخطوط حمراء، لا عبر مقياس واحد |
| يتحسن حكم واحد بينما يتراجع النموذج | انخفضت الحركات المشكوك فيها من 1.02% إلى 0.15% عند الضغط الذي تضاعفت فيه WER ثلاث مرات. فالصوت المتدهور أنقى طيفيا بالنسبة لحكم الحركات. | مجموعة الخطوط الحمراء في E19: WER، والنتيجة لكل نوع، والأرقام، ودرجتا تشابه المتحدثين، والتدفق، كلها في البوابة نفسها |

#### الجزء 5: طرائق كشف المجهولات غير المعروفة

لا يمكن حصر المجهولات غير المعروفة مسبقا. تكشفها الطرائق الأربع التالية.

1. **سجل كل قرار ثم اقرأ السجلات.** كان خطأ الإيقاع غير مرئي لأن اختيار SILMA للطول لم يسجل. في كل مرحلة اسأل: "ما القرار الذي اتخذه هذا البرنامج ولم أضبطه؟" سجله لكل مقطع، ثم ارسمه. وبالنسبة إلى المجموعة الصوتية، افحص `teacher_text` و`reference_audio` و`generation_seed` و`duration_seconds` و`phones_per_second`. اجمع المخططات حسب الصوت والكتلة وطول الجملة، ثم افحص القيم الشاذة.
2. **قارن بإنسان، لا بالنموذج المعلّم فقط.** كانت كل بوابات v1 تقارن النموذج المتعلّم بالنموذج المعلّم. وكان النموذج المعلّم مخطئا بطريقة لا تستطيع تلك البوابات إظهارها. ضع مرجعا بشريا، من ASC أو ClArTTS، في كل تقرير. استخدم النص والمقياس والمعالجة المسبقة نفسها للإنسان والنموذج، وأبلغ عن الفارق لا عن نتيجة النموذج وحدها.
3. **اطرح أسئلة مفتوحة.** أعط 3 مستمعين أصليين حزمة عمياء وحقلا واحدا: "ما الذي يبدو خاطئا؟" عد الإجابات واجمعها في مجموعات. المجموعة التي لم تتوقعها هي مجهول غير معروف. وحول كل مجموعة جديدة إلى حالة اختبار قبل التشغيل المدفوع التالي.
4. **ارسم ما لم ترسمه من قبل.** رسمت هذه الدورة سجل v1 لأول مرة فوجدت 6 نتائج في الجزء 2. افعل الأمر نفسه مع بيان النموذج المعلّم: phones/s، وصمت البداية، وLUFS لكل مقطع. وافعله مع ملفات annotations: طول كل فونيم حسب نوعه. قسم كل مخطط حسب الصوت والكتلة. افحص القيم الشاذة، واستمع إلى مقاطعها، وسجل ما فوته فحص البوابات الحالي.

#### إلى أين تذهب بعد ذلك

- عد إلى [فهرس الدورة](README.md).
- قبل التشغيل الثاني: اقرأ الدرس 11، ثم أعد قراءة هذا الدرس.

#### المفاهيم التي ينبغي تذكرها

##### Known gap

> **الفجوة المعروفة.** المشكلة وحالتها غير المنجزة معروفتان. يحدد الاختبار أو العلاج المسمى ما الذي سيغلقها.

*المفهوم كما تستخدمه الدرس 13*

##### Blind spot

> **النقطة العمياء.** المجال معروف، لكن لم يفحصه أحد. يحول القياس المخطط النقطة العمياء إلى دليل.

*المفهوم كما تستخدمه الدرس 13*

##### Unknown unknown

> **المجهول غير المعروف.** المشكلة بلا اسم بعد، لذلك لا يمكن أن تحتوي عليها قائمة تحقق. السجلات والمقارنات البشرية والأسئلة المفتوحة والمخططات الجديدة أدوات اكتشاف.

*المفهوم كما تستخدمه الدرس 13*

##### Evidence

> **الدليل.** تدعم قيمة مخطط أو مسار شيفرة ادعاء ما فقط ضمن الشروط التي أنتجتها. اذكر هذه الشروط مع الادعاء.

*المفهوم كما تستخدمه الدرس 13*

##### Confidence

> **الثقة.** يمكن للدليل أن يدعم سببا محتملا دون إثباته. حافظ على هذا الفرق عندما لم يختبر المستمع السبب بعد.

*المفهوم كما تستخدمه الدرس 13*

##### Human reference

> **المرجع البشري.** يمكن للنموذج أن ينسخ خطأ النموذج المعلّم بدقة. يكشف المرجع البشري أخطاء تخفيها المقارنات بين النماذج.

*المفهوم كما تستخدمه الدرس 13*

##### Falsifiable check

> **الفحص القابل للتكذيب.** لكل عطل مشتبه به قياس يمكن أن يفشل وإجراء عند فشله. الفحص الذي لا يستطيع رفض الحالة السيئة ليس بوابة.

*المفهوم كما تستخدمه الدرس 13*
