# Lesson 10: Debugging and the glitch catalogue

**Level:** intermediate to advanced. **Time:** 45 minutes, then reference.

After this lesson, you can:

- Use one method to find the cause of any problem.
- Map a symptom, meaning an error, a chart or a sound, to the stage that causes it.
- Fix the glitches that this project has already met.

## The method

Do these steps in order. Do not skip to a fix.

1. **Describe the symptom exactly.** "Robotic" is not exact. "The first word is cut on 4 of 18 clips" is exact. Name the clips.
2. **Find the stage.** Make the same sentence with the **teacher**. If the teacher has the problem, the student copied it. Fix the data, not the training. If only the student has it, look at the training or inference.
3. **Find the evidence.** Read the log, the chart, the manifest row and the alignment plot. Listen.
4. **Write one hypothesis.** For example: "The lead silence is 0, so the first phone has no onset."
5. **Change one thing. Run an A/B test** on the same sentences with the same seed.
6. **Write a test** if the cause was in code. Each bug found becomes a test. This follows H4's rule.

The second step saves the most time. In this project, most "student" problems were teacher or front-end problems.

```mermaid
flowchart TD
    S[Symptom in student audio] --> T{Same problem in the teacher clip?}
    T -->|yes| D[Data problem: teacher, screening, text]
    T -->|no| F{Same problem on plain words?}
    F -->|no, only dates or numbers| FE[Front end: text.py version, fingerprint]
    F -->|yes| TR{Visible in training charts?}
    TR -->|yes| R[Recipe: losses, overfitting, steps]
    TR -->|no| I[Inference: settings, voice, export, browser]
```

## Errors that stop training

These are real messages from `src/tiny_voca/train.py`.

| Message | Cause | Fix |
|---|---|---|
| `CUDA out of memory` | Batch too big for the GPU. Most often in the adversarial phase. | Use `--batch-frames 3000` on 6 GB, or train on Modal. |
| `RuntimeError: The total norm ... is non-finite` | A gradient became `nan` or infinite. `error_if_nonfinite=True` stopped the run before a bad save. | Go back to the last good `step-*.pt`. Branch with a lower `--learning-rate`. Look for a bad clip in the batch. |
| `train/validation leakage; split by sentence/text_id across BOTH voices` | A validation text is also in training. | Fix the split. Never turn the check off. |
| `train and validation manifests come from different annotation runs` | You mixed two `annotate` outputs. | Use both files from one annotation folder. |
| `durations do not sum to the acoustic frame count` | Annotations and features do not match. | Run `annotate` again on these features. |
| `output directory is not empty; use --resume or a new directory` | The folder has an old run. | Use a new folder, or use `--resume`. |
| `resume recipe or dataset mismatch` | A flag or the data changed since the run started. | Use the same flags for `--resume`. For a change, use `--init-from`. |
| `checkpoint was trained with a different front end or annotation run` | `text.py` or the annotations changed. | Use `--init-from` with `--new-data`. |
| `checkpoint was trained with a different model configuration` | A `Config` field changed. | Train from scratch, or restore the config. Same-count, same-order voice-slot renaming is allowed with `--new-data`. |
| `cannot branch: X changed shape` | A tensor became smaller or changed rank. | Not supported. Train from scratch. |
| `checkpoint already reached requested total steps` | `--steps` is not above the checkpoint's step. | With `--init-from`, the step counter continues. Set `--steps` to the old step plus the new steps. |
| `inference parameter budget exceeded` | The model is over 5M parameters. | Make the config smaller. |
| `the cloud budget deadline has passed` | The deadline file is in the past. | Make a new reservation with `scripts/budget.py`. |

## Modal and budget failures

| Symptom | Cause | Fix |
|---|---|---|
| The run stopped when the laptop lost its network (seen, E5) | `modal run` was used without `--detach`. | Always use `modal run --detach`. For a run whose `Config` matches the current defaults, reuse `--name` with `--resume`. The current wrapper cannot resume v0.1.0 unchanged because it does not pass `--config`; add that pass-through or use another launcher supplying v1's saved config. |
| The container restarted in the middle (seen, E5b, step 76,060) | **Preemption:** Modal moved the job. | Inside the container, the wrapper resumes from `last.pt` automatically. A later launch needs `--resume`. You lose at most 1,000 steps. |
| The ledger shows a short time after a preemption (seen) | Container time counts only the last container. | Use the `wall_seconds` value printed by the wrapper, then close the ledger with the scaled time it prints. |
| `budget.py check` refuses | Spent plus reserved plus the new cap would pass 37 USD. | This is a budget decision, not a code fix. As of 2026-11-24, 36.8483 USD was spent, 0 USD was reserved and 0.1517 USD was free. |
| The run stops early with time left | `--max-seconds` was lowered to fit `--cap`. | Read the "max-seconds lowered" line. Raise the cap only after a budget decision. |
| A new run would continue an old one (old behaviour) | The same `--name` already has `last.pt`. | The current launcher refuses this unless you pass `--resume`. Use a new `--name`, or resume deliberately. |

## Chart symptoms

| Chart symptom | Likely cause | Check | Fix |
|---|---|---|---|
| Loss flat from step 0 | No learning: wrong data, LR 0 or frozen weights. | `learning_rate` chart; a `--subset 8` run. | Fix the data path or the LR. |
| Loss jumps at 8,000 | The adversarial term starts. | `gan_scale` appears. | None. Expected. |
| Loss jumps at another step and stays | A bad clip, or LR too high. | Find the step and inspect the batch. | Lower LR; remove the clip. |
| `nan` | Explosion. | `grad_norm` before it. | Last good checkpoint; lower LR. |
| Train falls, validation flat or up | Overfitting or plateau. | Chart 2 and chart 6. | Stop; add data; increase dropout. |
| Validation noisy, jumping up and down | v1 scored only 32 of 122 validation clips. | Recipe and `validation_size`. | New runs default to `--validation-size 122`. Keep 32 when resuming v1 because its recipe must not change. |
| Critic loss near 0 for a long time | Critics win completely. | Chart 4. | Listen first. `--gan-ratio` changes the student's side only. No flag slows the critics today; that needs a code change, such as a critic update every second step. |
| `gan_scale` stuck at 2,000 | The adversarial gradient vanished. | Chart 4. | Check the critic crops and the GAN settings. |
| Speed drops in the middle | New container, slow disk or CPU bound. | `steps_per_second`. | Check `nvidia-smi` utilisation; raise `cpu=` in `modal_train.py`. |
| `duration_length_ratio` far from 1 | Duration predictor is wrong. | Validation monitor. | Check the alignment plots. |

### The memorisation check

If you do not know whether the model can learn at all, use `--subset 8`. The model trains on 8 clips. In a few thousand steps, the training loss must fall very low, and the audio of those 8 clips must sound close to the originals. If it does not, the bug is in the data or the code, not in the amount of data.

## Sound symptoms: the catalogue

Each row is a real or likely glitch in this project. "Seen" means it happened here.

| You hear | Stage | Cause | How to confirm | Fix |
|---|---|---|---|---|
| Slow, even, stretched speech (seen, v1) | Teacher | SILMA set length from diacritized character counts. | `phones/s`: student 10.0, human 13.5. | Fix the teacher's length. Use inference `--speed 1.3` for v1. |
| The first word is swallowed (seen, pace A/B) | Teacher | Speed too high, or no lead silence. | Lead silence 0.00 s; compare with the text. | Lower speed; add 0.1 s of silence before `prepare`. |
| A word repeats in a loop, "جي جي جي" (seen, pace A/B E) | Teacher | SILMA gave each text chunk the whole fixed duration. | Long sentence only; clip much too long. | Set length per chunk, not per sentence. |
| A vowel is whispered (seen, early runs) | Data + model | Pitch tracker missed creaky vowels; the voicing predictor learned to drop vowels. | Dotted pitch over vowels in the alignment plot. | Use voiced-vowel targets, the default, and force voiced vowels at inference. |
| Confident wrong words, only on dates or codes (seen, session 13) | Front end | Browser used front end v1; model was trained on v2. | Compare `frontend_fingerprint()` with the checkpoint. | Copy the right `text.py`; bump the cache `VERSION` in `worker.js`. |
| Noise instead of speech (seen in v0.1.0) | Inference | `--voice F2` selected the untrained slot in that checkpoint. | Inspect `Config.speakers` and the recipe. v0.1.0 trained only `M2`. | Omit `--voice` to use the checkpoint's safe default, or name a trained slot such as `M2` for v0.1.0. |
| A wrong vowel, the same as the teacher (seen: عِقْدٌ) | Teacher | The teacher falls back to the common twin word. | The teacher clip has the same error. | Remove such clips; use minimal-pair screening. |
| A Latin term is missing (historical and current risk) | Front end | `text.py` reads many lexicon terms and spells capitalised acronyms. A lowercase or mixed-case word outside `LEXICON` has no reading and enters `Phonemized.unknown`. | Check the warning and `Phonemized.unknown`; compare with the release skipped-Latin check. | Add the term to `LEXICON` or add a tested rule. `infer.py` now warns, and the release gate blocks unexpected skipped terms. |
| A number read as a quantity (known) | Front end | Words between the carrier and the number: `رَقْمُ التَّحَقُّقِ الْخَاصُّ بِكَ هُوَ 739204`. | The spoken text from `normalize_text`. | Add a rule and a test in `text.py`. |
| Flat melody (seen, mild) | Model | Regression to the mean; `pitch_spread_ratio` 0.91. | Chart 7; F0 spread 1.74 against 2.0. | Try `--pitch-range 1.1`; raise the `pitch_spread` weight. |
| Buzzy or "vocoded" colour (seen) | Model | Source-filter head; perfect pulses. | Critics win, shown in chart 4. | Tune the GAN; add real speech to the data; use `pitch_jitter`. |
| Muffled, smooth sound | Training | Spectral losses average the detail; GAN too weak. | Compare before and after step 8,000. | Keep the GAN on; check `gan_scale`. |
| Metallic ringing or chirps | Training | GAN too strong, or critics broken. | Chart 4 for spikes. | Lower `--gan-ratio`; go back to a checkpoint. |
| Pause in the wrong place, or no breath | Model | Pause predictor overfit, shown in chart 6. | `validation_pause_accuracy` 0.93. | Stop earlier; add more varied data. |
| Long silence after the last word | Teacher + model | Teacher trail silence 0.35 s, copied by the student. | Trail silence measure. | Trim edges to 0.1 s before `prepare`. |
| Every "مرحبا" is identical | Model design | Deterministic synthesis. | Synthesize twice. | Add prosody noise or a sentence embedding in future work. |
| Click at the start or end | Data or export | No fade at the edges. | Look at the waveform start. | Add a short fade-in and fade-out. |
| Browser audio differs from Python | Export or browser | ONNX mismatch, stale cache or front end. | `scripts/check_onnx.py`; the fingerprint check. | Re-export; bump `VERSION`. |

## Data symptoms

| Symptom | Cause | Fix |
|---|---|---|
| Rejection rate over 10% | Whisper misreads rare words, or the teacher is bad. | Read `review.jsonl`. Group the reasons. Fix the biggest group. |
| Many `overlong_phone` rejections | Teacher stretches or hesitates. | Listen to 10 rejected clips. |
| Many `weak_alignment` | Text and audio do not match. | Check the label map and the text the teacher read. |
| Accepted hours far below the plan | Strict gates on hard text. | Accept the bias, or change the judge, not only the threshold. |

## Case study: the stale phonemizer (session 13)

The user reported "broken output audio" and suspected the ONNX conversion. The chain of evidence was:

1. The Hugging Face model was unchanged since v0.1.0. The site's `model.onnx` was byte-identical to it.
2. `scripts/check_onnx.py` compared 10 renderings. ONNX and PyTorch matched, with error at most 0.024 against a bar of 0.05. The conversion was clean.
3. Then came the front end. The site served `text.py` with `FRONTEND_VERSION 1`. The model was trained on version 2. The symbols were the same, so nothing crashed. But dates and order ids gave different tokens. The model read the wrong tokens with full confidence.
4. Plain words did not change from v1 to v2. That is why the preset sentences sounded fine.

The lessons are to test cheap, likely things in order. The symptom, "broken audio", pointed at the wrong stage. A silent mismatch is the worst kind, so add a check that fails loudly. The fix added the fingerprint check to the browser worker and a cache version bump.

## Where to go next

- Lesson 11 is the runbook for the second training run. E17 has not started, and the current budget blocks paid work.

## Concepts to keep

- **Symptom versus cause.** A symptom is what you observe, such as a clipped word or a flat chart. The cause is the stage and mechanism that produced it. Keep them separate until evidence connects them.
- **Stage isolation.** Replay the same sentence through the teacher, front end, training and inference. The first stage that shows the fault narrows the search.
- **Evidence before fix.** Logs, manifests, alignments, charts and listening constrain the hypothesis. A fix without evidence can hide the real bug.
- **One-variable A/B test.** Change one setting and keep the sentences and seed fixed. Otherwise you cannot attribute the result to the change.
- **Fail-loud checks.** Fingerprints, budget reservations and reused-name refusals stop silent mistakes before they become expensive. Treat a refusal as information, not an obstacle to remove.
- **Regression test.** Every bug found in code should become a test that fails on the old behaviour. This turns one repair into a permanent guard.
- **Preemption versus resume.** A preempted container continues from `last.pt` inside the same launch. A later launch needs an explicit `--resume` with the same name.
- **Known-good checkpoint.** Keep the last finite, validated save. When gradients explode or a change harms quality, branch from that save instead of patching a broken run.

## الترجمة العربية

### الدرس 10: تشخيص الأخطاء وسجل الأعطال

**المستوى:** متوسط إلى متقدم. **الوقت:** 45 دقيقة، ثم الرجوع إليه عند الحاجة.

بعد هذا الدرس، تستطيع:

- استخدام طريقة واحدة للعثور على سبب أي مشكلة.
- ربط العرض، سواء كان خطأ أو مخططًا أو صوتًا، بالمرحلة التي سبّبته.
- إصلاح الأعطال التي واجهها هذا المشروع بالفعل.

#### الطريقة

نفّذ هذه الخطوات بالترتيب. لا تنتقل إلى الإصلاح مباشرة.

1. **صف العرض بدقة.** عبارة «آلي» غير دقيقة. عبارة «الكلمة الأولى مقطوعة في 4 من 18 مقطعًا» دقيقة. سمِّ المقاطع.
2. **حدد المرحلة.** ولّد الجملة نفسها بال**النموذج المعلّم**. إذا كانت المشكلة ظاهرة لديه، فالنموذج المتعلّم نسخها. أصلح البيانات، لا التدريب. وإذا كانت ظاهرة لدى النموذج المتعلّم فقط، فافحص التدريب أو الاستدلال.
3. **اجمع الأدلة.** اقرأ السجل والمخطط وصف الصف في بيان البيانات ومخطط المحاذاة، واستمع.
4. **اكتب فرضية واحدة.** مثل: «الصمت قبل الكلام يساوي 0، لذلك لا يوجد بداية واضحة لأول فونيم».
5. **غيّر شيئًا واحدًا. نفّذ اختبار أ/ب** على الجمل نفسها بالبذرة نفسها.
6. **اكتب اختبارًا** إذا كان السبب في الشفرة. كل خطأ يُكتشف يصبح اختبارًا. وهذا يتبع قاعدة H4.

الخطوة الثانية توفر أكبر قدر من الوقت. في هذا المشروع، كانت معظم مشكلات «النموذج المتعلّم» مشكلات في النموذج المعلّم أو الواجهة الأمامية.

```mermaid
flowchart TD
    S[عطل في صوت النموذج المتعلّم] --> T{هل تظهر المشكلة نفسها في مقطع النموذج المعلّم؟}
    T -->|نعم| D[مشكلة في البيانات: النموذج المعلّم أو الفرز أو النص]
    T -->|لا| F{هل تظهر المشكلة نفسها في الكلمات العادية؟}
    F -->|لا، في التواريخ أو الأرقام فقط| FE[الواجهة الأمامية: إصدار text.py أو البصمة]
    F -->|نعم| TR{هل تظهر في مخططات التدريب؟}
    TR -->|نعم| R[الوصفة: قيم الخسائر أو فرط الملاءمة أو الخطوات]
    TR -->|لا| I[الاستدلال: الإعدادات أو الصوت أو التصدير أو المتصفح]
```

#### أخطاء توقف التدريب

هذه رسائل حقيقية من `src/tiny_voca/train.py`.

| الرسالة | السبب | الإصلاح |
|---|---|---|
| `CUDA out of memory` | حجم الدفعة أكبر من سعة وحدة معالجة الرسومات. يحدث غالبًا في مرحلة الخصومة. | استخدم `--batch-frames 3000` على ذاكرة 6 GB، أو درب على Modal. |
| `RuntimeError: The total norm ... is non-finite` | أصبح التدرج `nan` أو غير منتهٍ. أوقفه `error_if_nonfinite=True` قبل حفظ سيئ. | ارجع إلى آخر نقطة حفظ سليمة (`step-*.pt`). ابدأ فرعًا بقيمة `--learning-rate` أقل. ابحث عن مقطع سيئ في الدفعة. |
| `train/validation leakage; split by sentence/text_id across BOTH voices` | نص التحقق موجود أيضًا في التدريب. | أصلح التقسيم. لا توقف الفحص. |
| `train and validation manifests come from different annotation runs` | خلطت بين ناتجين من `annotate`. | استخدم الملفين من مجلد annotations واحد. |
| `durations do not sum to the acoustic frame count` | ملفات annotations لا تطابق الخصائص. | أعد تشغيل `annotate` على هذه الخصائص. |
| `output directory is not empty; use --resume or a new directory` | المجلد يحتوي على تشغيل قديم. | استخدم مجلدًا جديدًا أو استخدم `--resume`. |
| `resume recipe or dataset mismatch` | تغيّر خيار أو تغيّرت البيانات منذ بدء التشغيل. | استخدم الخيارات نفسها مع `--resume`. وإذا أردت تغييرًا، فاستخدم `--init-from`. |
| `checkpoint was trained with a different front end or annotation run` | تغير `text.py` أو ملفات annotations. | استخدم `--init-from` مع `--new-data`. |
| `checkpoint was trained with a different model configuration` | تغير حقل في `Config`. | درب من الصفر، أو استعد الإعدادات. ويُسمح بإعادة تسمية الخانات الصوتية بالعدد نفسه والترتيب نفسه باستخدام `--new-data`. |
| `cannot branch: X changed shape` | صغر حجم الموتر أو تغير ترتيب أبعاده. | غير مدعوم. درب من الصفر. |
| `checkpoint already reached requested total steps` | قيمة `--steps` ليست أكبر من خطوة نقطة الحفظ. | مع `--init-from` يستمر عدّاد الخطوات. اجعل قيمة `--steps` مجموع الخطوة القديمة والخطوات الجديدة. |
| `inference parameter budget exceeded` | عدد معاملات النموذج أكبر من 5M. | صغّر النموذج. |
| `the cloud budget deadline has passed` | ملف الموعد النهائي في الماضي. | أنشئ حجزًا جديدًا باستخدام `scripts/budget.py`. |

#### أعطال Modal والميزانية

| العرض | السبب | الإصلاح |
|---|---|---|
| توقف التشغيل عند فقدان الحاسوب المحمول للشبكة (شوهد، E5) | استُخدم `modal run` من دون `--detach`. | استخدم `modal run --detach` دائمًا. لتشغيل تطابق فيه `Config` مع القيم الافتراضية الحالية، أعد استخدام `--name` مع `--resume`. لا يستطيع الغلاف الحالي استئناف v0.1.0 من دون تغيير لأنه لا يمرر `--config`؛ أضف تمرير هذا الخيار أو استخدم مشغّلًا آخر يزوّد الغلاف بإعدادات النموذج v1 المحفوظة. |
| أُعيد تشغيل الحاوية في المنتصف (شوهد، E5b، الخطوة 76,060) | **الاستباق:** نقل Modal المهمة. | يستأنف الغلاف التدريب من `last.pt` تلقائيًا داخل الحاوية. أما التشغيل اللاحق فيحتاج إلى `--resume`. لا تفقد أكثر من 1,000 خطوة. |
| يعرض سجل الميزانية زمنًا قصيرًا بعد الاستباق (شوهد) | زمن الحاوية يحسب الحاوية الأخيرة فقط. | استخدم قيمة `wall_seconds` التي يطبعها الغلاف، ثم أغلق السجل بالزمن المعدّل الذي يطبعه. |
| `budget.py check` يرفض الحجز | المصروف والمحجوز والحجز الجديد سيتجاوزون 37 USD. | هذا قرار ميزانية، وليس إصلاحًا للشفرة. في 2026-11-24، كان المصروف 36.8483 USD والمحجوز 0 USD والمتاح 0.1517 USD. |
| يتوقف التشغيل مبكرًا مع بقاء وقت | خُفضت `--max-seconds` لتناسب `--cap`. | اقرأ سطر «max-seconds lowered». ارفع السقف فقط بعد قرار الميزانية. |
| يتابع تشغيل جديد تشغيلًا قديمًا (سلوك قديم) | الاسم `--name` نفسه لديه `last.pt` بالفعل. | يرفض المُشغّل الحالي ذلك إلا إذا مررت `--resume`. استخدم `--name` جديدًا أو استأنف عمدًا. |

#### أعراض المخططات

| عرض المخطط | السبب المرجح | ما تفحصه | الإصلاح |
|---|---|---|---|
| الخسارة ثابتة من الخطوة 0 | لا تعلم: بيانات خاطئة أو LR يساوي 0 أو أوزان مجمدة. | مخطط `learning_rate` وتشغيل `--subset 8`. | أصلح مسار البيانات أو LR. |
| تقفز الخسارة عند 8,000 | يبدأ المصطلح الخصومي. | ظهور `gan_scale`. | لا شيء. هذا متوقع. |
| تقفز الخسارة عند خطوة أخرى وتبقى مرتفعة | مقطع سيئ أو LR مرتفع. | حدد الخطوة وافحص الدفعة. | خفّض LR وأزل المقطع. |
| `nan` | انفجار عددي. | `grad_norm` قبله. | آخر نقطة حفظ سليمة؛ خفّض LR. |
| التدريب ينخفض والتحقق ثابت أو مرتفع | فرط ملاءمة أو استقرار. | المخططان 2 و6. | توقف؛ أضف بيانات؛ زد dropout. |
| التحقق متذبذب ويقفز صعودًا وهبوطًا | قيّس النموذج v1 فقط 32 من 122 مقطع تحقق. | الوصفة و`validation_size`. | التشغيلات الجديدة تستخدم `--validation-size 122` افتراضيًا. أبقِ 32 عند استئناف v1 لأن وصفته يجب ألا تتغير. |
| خسارة النقاد قريبة من 0 مدة طويلة | فاز النقاد تمامًا. | المخطط 4. | استمع أولًا. يغير `--gan-ratio` جانب النموذج المتعلّم فقط. لا يوجد خيار يبطئ النقاد اليوم؛ يلزم تغيير في الشفرة، مثل تحديث كل ناقد كل خطوتين. |
| `gan_scale` عالق عند 2,000 | اختفى التدرج الخصمي. | المخطط 4. | افحص قصاصات النقاد وإعدادات GAN. |
| تنخفض السرعة في المنتصف | حاوية جديدة أو قرص بطيء أو محدودية في وحدة المعالجة المركزية. | `steps_per_second`. | افحص استخدام `nvidia-smi`؛ ارفع `cpu=` في `modal_train.py`. |
| `duration_length_ratio` بعيد عن 1 | متنبئ المدة خاطئ. | مراقب التحقق. | افحص مخططات المحاذاة. |

##### فحص تذكّر النموذج

إذا لم تعرف ما إذا كان النموذج يستطيع التعلم أصلًا، استخدم `--subset 8`. يتدرب النموذج على 8 مقاطع. خلال بضعة آلاف من الخطوات، يجب أن تنخفض خسارة التدريب كثيرًا، ويجب أن يقترب صوت تلك المقاطع الثمانية من الأصل. إذا لم يحدث ذلك، فالخطأ في البيانات أو الشفرة، لا في كمية البيانات.

#### أعراض الصوت: السجل

كل صف عطل حقيقي أو محتمل في هذا المشروع. كلمة «شوهد» تعني أنه حدث هنا.

| ما تسمعه | المرحلة | السبب | كيف تؤكده | الإصلاح |
|---|---|---|---|---|
| كلام بطيء ومتساوٍ وممطوط (شوهد، v1) | النموذج المعلّم | حدد SILMA الطول بعدد الأحرف المشكولة. | `phones/s`: النموذج المتعلّم 10.0 والإنسان 13.5. | أصلح طول النموذج المعلّم. استخدم `--speed 1.3` في الاستدلال للنموذج v1. |
| الكلمة الأولى مبتلعة (شوهد، اختبار أ/ب للإيقاع) | النموذج المعلّم | السرعة مرتفعة أو لا يوجد صمت قبل الكلام. | الصمت قبل الكلام 0.00 s؛ قارن بالنص. | خفّض السرعة؛ أضف 0.1 s من الصمت قبل `prepare`. |
| تتكرر كلمة في حلقة، «جي جي جي» (شوهد، اختبار أ/ب E) | النموذج المعلّم | أعطى SILMA كل جزء من النص المدة الثابتة كلها. | الجملة الطويلة فقط؛ المقطع أطول بكثير. | حدد الطول لكل جزء، لا لكل جملة. |
| حركة تُهمَس (شوهد، التشغيلات المبكرة) | البيانات + النموذج | فات متتبع ارتفاع الصوت الحركات ذات النطق المُجتَر؛ وتعلّم متنبئ الإطار الصوتي إسقاط الحركات. | ارتفاع الصوت المنقّط فوق الحركات في مخطط المحاذاة. | استخدم أهداف الحركات ذات الإطار الصوتي، وهي الافتراضية، وأجبر الحركات على أن تكون ذات إطار صوتي عند الاستدلال. |
| كلمات خاطئة بثقة، في التواريخ أو الرموز فقط (شوهد، الجلسة 13) | الواجهة الأمامية | استخدم المتصفح الواجهة الأمامية v1، والنموذج تدرب على v2. | قارن `frontend_fingerprint()` بنقطة الحفظ. | انسخ `text.py` الصحيحة؛ ارفع `VERSION` في ذاكرة `worker.js` المؤقتة. |
| ضجيج بدل الكلام (شوهد في v0.1.0) | الاستدلال | اختار `--voice F2` خانة غير مدربة في نقطة الحفظ تلك. | افحص `Config.speakers` والوصفة. تدرب v0.1.0 على `M2` فقط. | احذف `--voice` لاستخدام الافتراض الآمن من نقطة الحفظ، أو سمِّ خانة مدربة مثل `M2` للنموذج v0.1.0. |
| حركة خاطئة مثل النموذج المعلّم (شوهد: عِقْدٌ) | النموذج المعلّم | يرجع النموذج المعلّم إلى الكلمة التوأم الشائعة. | مقطع النموذج المعلّم يحمل الخطأ نفسه. | أزل هذه المقاطع؛ استخدم فرز الأزواج الأدنى. |
| مصطلح لاتيني مفقود (تاريخي وخطر حالي) | الواجهة الأمامية | يقرأ `text.py` مصطلحات كثيرة من المعجم ويتهجى الاختصارات التي تبدأ بحروف كبيرة. أما الكلمة المكتوبة بحروف صغيرة أو بحالة أحرف مختلطة غير الموجودة في `LEXICON` فلا قراءة لها وتدخل في `Phonemized.unknown`. | افحص التحذير و`Phonemized.unknown`؛ قارن بفحص المصطلحات اللاتينية المتخطاة في الإصدار. | أضف المصطلح إلى `LEXICON` أو أضف قاعدة مختبرة. يحذر `infer.py` الآن، وتمنع بوابة الإصدار تخطّي مصطلحات غير متوقعة. |
| رقم يُقرأ ككمية (معروف) | الواجهة الأمامية | كلمات بين العبارة الحاملة والرقم: `رَقْمُ التَّحَقُّقِ الْخَاصُّ بِكَ هُوَ 739204`. | النص المنطوق من `normalize_text`. | أضف قاعدة واختبارًا في `text.py`. |
| لحن مسطح (شوهد، بسيط) | النموذج | ارتداد إلى المتوسط؛ `pitch_spread_ratio` 0.91. | المخطط 7؛ اتساع F0 1.74 مقابل 2.0. | جرّب `--pitch-range 1.1`؛ ارفع وزن `pitch_spread`. |
| لون طنين أو «مشفّر صوتيًا» (شوهد) | النموذج | رأس مرشح المصدر؛ نبضات مثالية. | فوز النقاد في المخطط 4. | اضبط GAN؛ أضف كلامًا حقيقيًا إلى البيانات؛ استخدم `pitch_jitter`. |
| صوت مكتوم وناعم | التدريب | توسط الخسائر الطيفية يفقد التفاصيل، وGAN ضعيف. | قارن قبل الخطوة 8,000 وبعدها. | أبقِ GAN مفعّلًا؛ افحص `gan_scale`. |
| رنين معدني أو زقزقة | التدريب | GAN قوي أو نقاد معطلة. | المخطط 4 عند القفزات. | خفّض `--gan-ratio`؛ ارجع إلى نقطة حفظ. |
| وقفة في مكان خاطئ أو لا نفس | النموذج | فرط ملاءمة متنبئ الوقفات في المخطط 6. | `validation_pause_accuracy` 0.93. | توقف مبكرًا؛ أضف بيانات أكثر تنوعًا. |
| صمت طويل بعد الكلمة الأخيرة | النموذج المعلّم + النموذج المتعلّم | صمت النموذج المعلّم بعد الكلام والبالغ 0.35 s، ونسخه النموذج المتعلّم. | مقياس الصمت بعد الكلام. | قصّ الحواف إلى 0.1 s قبل `prepare`. |
| كل نطق لكلمة «مرحبا» متطابق | تصميم النموذج | توليد حتمي. | ولّد مرتين. | أضف ضجيجًا في الإيقاع النبراني أو تضمينًا للجملة في عمل لاحق. |
| نقرة في البداية أو النهاية | البيانات أو التصدير | لا يوجد تلاشٍ تدريجي عند الحواف. | افحص بداية الموجة. | أضف تلاشيًا تدريجيًا قصيرًا في البداية والنهاية. |
| صوت المتصفح يختلف عن Python | التصدير أو المتصفح | عدم تطابق ONNX أو ذاكرة مؤقتة قديمة أو واجهة أمامية مختلفة. | `scripts/check_onnx.py` وفحص البصمة. | أعد التصدير؛ ارفع `VERSION`. |

#### أعراض البيانات

| العرض | السبب | الإصلاح |
|---|---|---|
| نسبة الرفض أعلى من 10% | يسيء Whisper قراءة كلمات نادرة، أو النموذج المعلّم سيئ. | اقرأ `review.jsonl`. اجمع الأسباب في مجموعات. أصلح أكبر مجموعة. |
| رفض كثير بسبب `overlong_phone` | النموذج المعلّم يمطط الكلام أو يتردد. | استمع إلى 10 مقاطع مرفوضة. |
| `weak_alignment` كثير | النص والصوت لا يتطابقان. | افحص خريطة التسميات والنص الذي قرأه النموذج المعلّم. |
| الساعات المقبولة أقل بكثير من الخطة | بوابات صارمة على نص صعب. | اقبل الانحياز أو غيّر المُحكّم، لا الحد فقط. |

#### دراسة حالة: عدم تطابق محوّل النص إلى فونيمات (الجلسة 13)

أبلغ المستخدم عن «صوت ناتج معطل» واشتبه في تحويل ONNX. وكانت سلسلة الدليل:

1. لم يتغير نموذج Hugging Face منذ v0.1.0. وكان ملف `model.onnx` في الموقع مطابقًا له بايتًا ببايت.
2. قارن `scripts/check_onnx.py` بين 10 نتائج توليد. تطابق ONNX وPyTorch بخطأ أقصاه 0.024 مقابل حد 0.05. لذلك كان التحويل سليمًا.
3. ثم جاء فحص الواجهة الأمامية. كان الموقع يقدم `text.py` بالإصدار `FRONTEND_VERSION 1`، بينما تدرب النموذج على الإصدار 2. كانت الرموز نفسها، فلم يحدث انهيار. لكن التواريخ ومعرّفات الطلبات أعطت رموزًا مختلفة. قرأ النموذج الرموز الخاطئة بثقة كاملة.
4. لم تتغير الكلمات العادية بين v1 وv2. لذلك بدت الجمل الجاهزة سليمة.

الدروس هي اختبار الأشياء الرخيصة والمرجحة أولًا. أشار العرض، «صوت معطل»، إلى مرحلة خاطئة. وعدم التطابق الصامت هو أسوأ أنواع الأعطال، لذلك أضف فحصًا يفشل بوضوح. أضاف الإصلاح فحص البصمة إلى عامل المتصفح ورفع إصدار الذاكرة المؤقتة.

#### إلى أين تذهب بعد ذلك

- الدرس 11 هو دليل تشغيل التدريب الثاني. لم يبدأ E17، والميزانية الحالية تمنع العمل المدفوع.

#### المفاهيم التي يجب تذكرها

##### Symptom versus cause

> **العرض مقابل السبب.** العرض هو ما تراه، مثل كلمة مقطوعة أو مخطط ثابت. والسبب هو المرحلة والآلية التي أنتجت العرض. افصلهما حتى يربط بينهما الدليل.

*المفهوم كما تستخدمه الدرس 10*

##### Stage isolation

> **عزل المرحلة.** أعد الجملة نفسها عبر النموذج المعلّم والواجهة الأمامية والتدريب والاستدلال. أول مرحلة تظهر فيها المشكلة تضيق نطاق البحث.

*المفهوم كما تستخدمه الدرس 10*

##### Evidence before fix

> **الدليل قبل الإصلاح.** تقيّد السجلات وصفوف البيانات والمحاذاة والمخططات والاستماع الفرضية. والإصلاح من دون دليل قد يخفي الخطأ الحقيقي.

*المفهوم كما تستخدمه الدرس 10*

##### One-variable A/B test

> **اختبار أ/ب بمتغير واحد.** غيّر إعدادًا واحدًا وأبقِ الجمل والبذرة ثابتة. وإلا فلن تستطيع نسبة النتيجة إلى التغيير.

*المفهوم كما تستخدمه الدرس 10*

##### Fail-loud checks

> **الفحوص التي تفشل بوضوح.** تمنع البصمات وحجوزات الميزانية ورفض الأسماء المستخدمة الأخطاء الصامتة قبل أن تصبح مكلفة. تعامل مع الرفض كمعلومة، لا كعائق يجب إزالته.

*المفهوم كما تستخدمه الدرس 10*

##### Regression test

> **اختبار الانحدار.** كل خطأ في الشفرة يجب أن يصبح اختبارًا يفشل على السلوك القديم. وهذا يحول الإصلاح مرة واحدة إلى حاجز دائم.

*المفهوم كما تستخدمه الدرس 10*

##### Preemption versus resume

> **الاستباق مقابل الاستئناف.** تستأنف الحاوية التي أوقف Modal تشغيلها استباقًا من `last.pt` داخل التشغيل نفسه. أما التشغيل اللاحق فيحتاج إلى `--resume` صريح بالاسم نفسه.

*المفهوم كما تستخدمه الدرس 10*

##### Known-good checkpoint

> **نقطة حفظ سليمة معروفة.** احتفظ بآخر حفظ منته وقيماته سليمة. عندما تنفجر التدرجات أو يضر التغيير بالجودة، فرّع من ذلك الحفظ بدل إصلاح تشغيل معطل.

*المفهوم كما تستخدمه الدرس 10*
