# Lesson 2: The pipeline, stage by stage

**Level:** beginner. **Time:** 25 minutes.

After this lesson, you can:

- Name the stages from text to a released model.
- Name the file that each stage writes.
- Say which change forces which stage to run again.

## The stages, one at a time

### Step 1: text becomes clips

The teacher reads each sentence and writes a clip. This diagram shows the v0.1.0 path. Corpus v2 uses
`scripts/modal_corpus_v2.py` and the VoxCPM2 teacher instead.

```mermaid
flowchart LR
    T[Corpus text<br/>data/text/*.jsonl] --> G[Teacher<br/>scripts/generate_audio.py]
    G --> C[Clips<br/>audio/*.flac]
```

### Step 2: add screening

Each clip is checked before it is kept. Whisper writes down what it hears. A phoneme recogniser checks each vowel.
On phone numbers and order ids, the digits Whisper hears must match the text. A clip that fails is made again with
a new seed. A clip that fails twice is rejected.

```mermaid
flowchart LR
    T[Corpus text] --> G[Teacher]
    G --> C[Clips]
    C --> S{Screening<br/>WER, vowels, digits}
    S -->|pass| M[manifest.jsonl]
    S -->|fail twice| R[review.jsonl]
```

### Step 3: add features and alignment

The trainer cannot read FLAC files fast. So two steps prepare the data first.

- `tiny_voca.prepare` stores each clip as **features**: the waveform, the log-mel spectrogram, the pitch, the
  voicing and the energy. It does not phonemize text. It still reads text to hash it, check for eval-set leaks and
  carry provenance into the feature manifest.
- `tiny_voca.annotate` adds **annotations**: the phonemes of each clip and the duration of each phoneme in frames.
  An **aligner** (a speech recogniser) finds where each phoneme starts. Lesson 8 explains it.

```mermaid
flowchart LR
    T[Corpus text] --> G[Teacher]
    G --> C[Clips]
    C --> S{Screening}
    S -->|pass| M[manifest.jsonl]
    M --> P[prepare<br/>features/*.pt]
    P --> A[annotate<br/>annotations/train.jsonl]
```

### Step 4: add training and export

The trainer reads the annotations and the features. It writes checkpoints. The export step turns
`inference.pt` into an ONNX file for the browser.

```mermaid
flowchart LR
    T[Corpus text] --> G[Teacher]
    G --> C[Clips]
    C --> S{Screening}
    S -->|pass| M[manifest]
    M --> P[prepare]
    P --> A[annotate]
    A --> TR[train<br/>last.pt, inference.pt]
    TR --> X[export<br/>model.onnx]
```

### Step 5: add evaluation and the release gate

The evaluation step makes audio from the student and scores it. The release script refuses to publish if a gate
fails.

```mermaid
flowchart LR
    T[Corpus text] --> G[Teacher]
    G --> C[Clips]
    C --> S{Screening}
    S -->|pass| M[manifest]
    M --> P[prepare]
    P --> A[annotate]
    A --> TR[train]
    TR --> X[export]
    TR --> E[evaluate<br/>scripts/eval_student.sh]
    E --> RG{release gates<br/>scripts/release.py}
    X --> RG
    RG -->|pass| HF[Hugging Face]
```

## What each stage cost in v0.1.0

| Stage | Where | Cost | Result |
|---|---|---:|---|
| Teacher and screening (E3) | Modal, T4 and L4 | 8.20 USD | 6,179 clips accepted, 12.12 h. 1,550 rejected (20.1%). |
| Features and alignment (E4) | Modal, CPU and T4 | 1.40 USD | 5,968 train + 122 validation clips. 89 rejected (1.4%). |
| Training (E5, E5b) | Modal, A10G | 12.20 USD | 79,955 steps in two legs. |
| Evaluation (E6) | Laptop | 0 USD | WER 0.0532, H3 91 of 92. |
| Release (E7) | Hugging Face | 0.03 USD | `abdullah/tiny-voca-ar` v0.1.0 |

Training was the biggest cost. The teacher was the second biggest. Lesson 11 shows how to make both cheaper.

## Where things live

| Thing | Where | Note |
|---|---|---|
| Corpus text (v1) | `data/text/` (git) | `corpus_v1.jsonl`, `teacher_pilot.jsonl` |
| Corpus v2 text | `data/text/` (git) | Round 2 has 1,268 rows. Round 3 has 5,820 committed rows and is not rendered. |
| Teacher clips, features, annotations (v1) | Modal Volume `tiny-voca-corpus` | Made on Modal, never uploaded from the laptop |
| Corpus v2 round-2 audio | Modal Volume `tiny-voca-corpus-v2-r2`; Hugging Face `abdullah/tiny-voca-ar-v2` | Published privately. The release contains round-2 takes only; round 1 was withdrawn. |
| Training runs (v1) | Modal Volume `tiny-voca-runs`, one folder per `--name` | `last.pt`, `inference.pt`, `step-*.pt`, `metrics.jsonl` |
| Next training run (E17) | Modal Volume `tiny-voca-runs` when launched | Not started |
| Small run files on the laptop | `work/release/runs/<name>/` | Copied with `modal_train.py --fetch` |
| Spend ledger | `experiments/ledger.jsonl` (git) | Written by `scripts/budget.py` |
| Experiment register | `docs/experiments.md` (git) | A row before every paid run, a result after |
| Released model and data (v0.1.0) | Hugging Face `abdullah/tiny-voca-ar` | Model and dataset repos |
| Browser runtime | `site/public/runtime/` and `web/public/` | Must hold the same `text.py` as the model |

`work/` is git-ignored scratch space. Anything you need to keep goes in git, on Hugging Face, or in the register.

The same v1 places, drawn as containers:

```mermaid
flowchart TB
    subgraph LT["Laptop"]
        TX["Corpus text<br/>data/text/ (git)"]
        WK["Small run files<br/>work/release/runs/"]
        LG["Ledger + register<br/>experiments/, docs/"]
    end
    subgraph MO["Modal volumes"]
        CV["tiny-voca-corpus<br/>clips, features, annotations"]
        RU["tiny-voca-runs<br/>checkpoints, metrics"]
    end
    subgraph HF["Hugging Face"]
        RL["Released model + dataset<br/>abdullah/tiny-voca-ar"]
    end
    subgraph BR["Browser"]
        RT["runtime/<br/>text.py, worker.js, model.onnx"]
    end
    TX -->|"step 1 on Modal"| CV
    CV -->|"step 3"| RU
    RU -->|"--fetch"| WK
    RU -->|"export"| RL
    RL -->|"download"| RT
    classDef box fill:#fffdf8,stroke:#5a4a33,color:#241c12;
    class TX,WK,LG,CV,RU,RL,RT box
    style LT fill:none,stroke:#8a8a8a,stroke-dasharray: 4 4
    style MO fill:none,stroke:#8a8a8a,stroke-dasharray: 4 4
    style HF fill:none,stroke:#8a8a8a,stroke-dasharray: 4 4
    style BR fill:none,stroke:#8a8a8a,stroke-dasharray: 4 4
```

Corpus v2 round 2 uses the separate Modal volume and private dataset listed in the table.

## What corpus v2 changes

Corpus v2 is a series of better datasets: new course text, two designed narrators, and checks that v1 did not run.
The diagram shows the planned flow. Its dashed boxes mark work beyond v1, not work that is all still in flight.

As of 2026-11-25, round-2 audio is published privately as `abdullah/tiny-voca-ar-v2`: 1,438 accepted clips,
2.26 hours. Round 3 has 5,820 committed text rows, but no round-3 audio has been rendered. E17 training has not
started.

Round-3 text is not launch-ready: adjudication work remains deferred, and the builder still omits the 900 E22
rows. A final text rebuild is required before rendering.

```mermaid
flowchart LR
    OCR["indra force-OCR<br/>MoE + عالم المعرفة PDFs"] --> DI["Diacritise<br/>CATT + flan-t5 + byt5<br/>majority vote"]
    DI --> GN["Render<br/>narrators 7001 + 7003"]
    GN --> NC["New checks<br/>pace, similarity, F0 band,<br/>CER, artifacts"]
    NC --> PB["Publish (private first)<br/>per-take scores in metadata"]
    classDef later fill:#fffdf8,stroke:#5a4a33,color:#241c12,stroke-dasharray: 5 5;
    class OCR,DI,GN,NC,PB later
```

The new checks close three v1 holes. Speaker similarity and the F0 band catch narrator drift. CER adds
character-level sensitivity on course text, where whole-word WER can hide small errors. Artifact checks catch
rough endings. Each published row carries its scores, so a reader can re-filter the data without re-rendering it.

## Fingerprints: how the stages stay in sync

Each stage writes a **fingerprint**. A fingerprint is a hash (a long hex string) of a declared identity or set of
settings. If that identity changes, the fingerprint changes. The next stage can then refuse stale output.

| Fingerprint | Made from | Checked by |
|---|---|---|
| Acoustic fingerprint | Sample rate, hop, FFT size, mel bins, pitch range, plus feature-schema constants | `annotate`, `train` |
| Front-end fingerprint | Front-end version, language, phonemizer kind, symbol list and pause list (`frontend_fingerprint()`) | `train`, `infer`, the browser worker |
| Annotation identity | Annotation version, acoustic fingerprint, front end, aligner model and revision, alignment settings, dataset revision, smoke-test `--limit`, and source-manifest hashes | `train` (`--resume` refuses a different one) |
| Config fingerprint | Every field of `Config`; `--new-data` allows same-count, same-order speaker renaming | `train --resume`, `train --init-from` |

The front-end fingerprint does not hash the rule source in `text.py`. A rule change needs a `FRONTEND_VERSION`
bump, or the old fingerprint can wrongly approve new behaviour.

Annotation gate thresholds are not part of the annotation identity. They decide which rows are accepted into the
final manifests. Training also hashes the actual bytes of the train and validation manifests, so a threshold change
that alters those files is still detected.

This design has one big benefit. **A front-end change does not force you to remake the audio or the features.**
You only run `annotate` again. That step is cheap (E4 cost 1.40 USD in total, and most of that was features).

This design also caught a real bug. In session 13, the browser used front end version 1. The model was trained on
version 2. Plain words sounded fine. Dates and order ids came out as confident wrong words. The fix added a
fingerprint check to `web/public/worker.js` and `site/public/runtime/worker.js`. Lesson 10 has the full story.

## What forces what to run again

| You change | Run again from | Why |
|---|---|---|
| The teacher, the voice or the corpus text | Step 1 (teacher) | The audio is different. |
| A screening threshold | A fresh output root or an explicit rescoring path | Only the accept list should change. Rerunning the teacher in the same root skips journaled attempts. |
| `sample_rate`, `hop`, `n_fft`, `n_mels`, `f0_min`, `f0_max` | Step 3 (prepare) | The features are different. |
| A front-end rule in `text.py` | `annotate`, after a `FRONTEND_VERSION` bump | The phonemes are different. The audio is the same. |
| An aligner setting or gate | `annotate` | Alignment settings change the identity. Gate thresholds change which rows enter the final manifests. |
| A model size field in `Config` | Train from scratch | Old weights do not fit the new shapes. |
| A recipe flag (learning rate, weights, GAN settings) | Train, with `--init-from` | Branch from a checkpoint. Lesson 4 explains branching. |

## Journals: every stage can stop and continue

The teacher and `annotate` write a **journal**: one line for each finished item. If a run stops, you run the same
command again. The stage reads its journal and skips the finished items. This is why a preemption on Modal costs
minutes, not hours.

The trainer does the same thing with checkpoints. Lesson 4 explains `--resume`.

## Where to go next

- Lesson 3 opens the model itself.
- Lesson 8 goes deep into stage 1 to stage 3 (data and alignment).

## Concepts to keep

- **Artifacts define the handoffs.** Each stage writes a concrete manifest, feature set, annotation file or checkpoint. The next stage reads that artifact, so its name and location are part of the pipeline contract.
- **Screening comes before training.** A failed clip is retried or rejected instead of teaching the student a known error. This spends some teacher compute to protect the smaller model.
- **Features and annotations are separate.** Acoustic features depend on audio settings, while phonemes and durations also depend on the front end and aligner. Separating them lets a text-rule change reuse expensive audio features.
- **Fingerprints make stale data visible.** Hashes connect outputs to the identities that produced them. They work only when the declared identity includes every relevant change, so rule changes need explicit version bumps.
- **Journals trade storage for restartability.** One line per finished item lets a preempted job continue instead of starting over. The same mechanism means changed screening rules need a new output root or a rescoring path.
- **The release gate is separate from training.** A low training loss does not prove good speech. Evaluation and release gates check the exported student before anything is published.
- **Corpus rounds are independent releases.** Round-2 audio is already published privately, while round-3 text waits for rendering and E17 has not started. Keeping those states separate prevents text progress from being mistaken for a trained model.

## الترجمة العربية

### الدرس 2: مسار المعالجة، مرحلة بعد مرحلة

**المستوى:** مبتدئ. **الوقت:** 25 دقيقة.

بعد هذا الدرس، يمكنك:

- أن تسمّي مراحل المسار من النص إلى نموذج منشور.
- أن تسمّي الملف الذي تكتبه كل مرحلة.
- أن توضح أي مرحلة يجب إعادة تشغيلها عند كل تغيير.

#### المراحل، مرحلة تلو الأخرى

##### المرحلة 1: يتحول النص إلى مقاطع صوتية

يقرأ النموذج المعلّم كل جملة ويكتب مقطعًا صوتيًا. يوضح هذا الرسم مسار v0.1.0. أما corpus v2 فيستخدم
`scripts/modal_corpus_v2.py` ونموذج VoxCPM2 بدلًا من ذلك.

```mermaid
flowchart LR
    T[نص مجموعة البيانات<br/>data/text/*.jsonl] --> G[النموذج المعلّم<br/>scripts/generate_audio.py]
    G --> C[المقاطع الصوتية<br/>audio/*.flac]
```

##### المرحلة 2: إضافة الفرز

يفحص كل مقطع قبل الاحتفاظ به. يكتب Whisper ما سمعه، ويفحص متعرّف الأصوات اللغوية كل حرف علّة. وفي أرقام
الهواتف ومعرفات الطلبات، يجب أن تطابق الأرقام التي سمعها Whisper النص. تُعاد محاولة إنتاج المقطع الفاشل ببذرة
عشوائية جديدة، ويُرفض إذا فشل مرتين.

```mermaid
flowchart LR
    T[نص مجموعة البيانات] --> G[النموذج المعلّم]
    G --> C[المقاطع الصوتية]
    C --> S{الفرز<br/>WER، حروف العلة، الأرقام}
    S -->|ناجح| M[manifest.jsonl]
    S -->|فشل مرتين| R[review.jsonl]
```

##### المرحلة 3: إضافة السمات والمواءمة

لا يستطيع المدرب قراءة ملفات FLAC بسرعة. لذلك تُحضَّر البيانات أولًا في خطوتين.

- يخزّن `tiny_voca.prepare` كل مقطع في صورة **سمات**: الموجة الصوتية ومخطط الطيف اللوغاريتمي بمقياس ميل
  وحدّة الصوت والصوتية والطاقة. وهو لا يحوّل النص إلى أصوات لغوية. لكنه يقرأ النص لحساب بصمته وفحص تسرب
  مجموعة التقييم، وينقل بيانات المصدر إلى سجل السمات.
- يضيف `tiny_voca.annotate` **وسومًا صوتية**: الأصوات اللغوية لكل مقطع ومدة كل صوت لغوي بالإطارات. وتحدد أداة
  **المواءمة**، وهي متعرّف صوتي، موضع بداية كل صوت لغوي. ويشرح الدرس 8 عملها.

```mermaid
flowchart LR
    T[نص مجموعة البيانات] --> G[النموذج المعلّم]
    G --> C[المقاطع الصوتية]
    C --> S{الفرز}
    S -->|ناجح| M[manifest.jsonl]
    M --> P[التحضير<br/>features/*.pt]
    P --> A[الوسم الصوتي<br/>annotations/train.jsonl]
```

##### المرحلة 4: إضافة التدريب والتصدير

يقرأ المدرب الوسوم الصوتية والسمات، ويكتب نقاط الحفظ. وتحوّل خطوة التصدير ملف `inference.pt` إلى ملف ONNX
يعمل في المتصفح.

```mermaid
flowchart LR
    T[نص مجموعة البيانات] --> G[النموذج المعلّم]
    G --> C[المقاطع الصوتية]
    C --> S{الفرز}
    S -->|ناجح| M[manifest]
    M --> P[التحضير]
    P --> A[الوسم الصوتي]
    A --> TR[التدريب<br/>last.pt, inference.pt]
    TR --> X[التصدير<br/>model.onnx]
```

##### المرحلة 5: إضافة التقييم وبوابة الإصدار

ينتج التقييم صوتا من النموذج المتعلّم ويقيمه. ويرفض برنامج الإصدار النشر إذا فشلت أي بوابة.

```mermaid
flowchart LR
    T[نص مجموعة البيانات] --> G[النموذج المعلّم]
    G --> C[المقاطع الصوتية]
    C --> S{الفرز}
    S -->|ناجح| M[manifest]
    M --> P[التحضير]
    P --> A[الوسم الصوتي]
    A --> TR[التدريب]
    TR --> X[التصدير]
    TR --> E[التقييم<br/>scripts/eval_student.sh]
    E --> RG{بوابات الإصدار<br/>scripts/release.py}
    X --> RG
    RG -->|ناجح| HF[Hugging Face]
```

#### ما تكلفته كل مرحلة في v0.1.0

| المرحلة | المكان | التكلفة | النتيجة |
|---|---|---:|---|
| النموذج المعلّم والفرز، E3 | Modal، T4 وL4 | 8.20 USD | قُبل 6,179 مقطعًا، مدتها 12.12 ساعة. ورُفض 1,550 مقطعًا، أي 20.1%. |
| السمات والمواءمة، E4 | Modal، وحدة المعالجة المركزية وT4 | 1.40 USD | 5,968 مقطع تدريب و122 مقطع تحقق. رُفض 89 مقطعًا، أي 1.4%. |
| التدريب، E5 وE5b | Modal، A10G | 12.20 USD | 79,955 خطوة في مرحلتين. |
| التقييم، E6 | الحاسوب المحمول | 0 USD | معدل خطأ الكلمات (WER) 0.0532، وH3 91 من 92. |
| الإصدار، E7 | Hugging Face | 0.03 USD | `abdullah/tiny-voca-ar` v0.1.0 |

كان التدريب أكبر تكلفة، وجاء النموذج المعلّم ثانيًا. ويعرض الدرس 11 كيفية خفض التكلفتين.

#### أين توجد الأشياء

| الشيء | المكان | ملاحظة |
|---|---|---|
| نص مجموعة بيانات v1 | `data/text/` في git | `corpus_v1.jsonl` و`teacher_pilot.jsonl` |
| نص corpus v2 | `data/text/` في git | تحتوي الجولة الثانية على 1,268 صفًا. وتحتوي الجولة الثالثة على 5,820 صفًا نصيًا في المستودع، ولم يُولَّد لها صوت بعد. |
| مقاطع النموذج المعلّم والسمات والوسوم الصوتية في v1 | وحدة تخزين Modal المسماة `tiny-voca-corpus` | أُنشئت على Modal ولم تُرفع من الحاسوب المحمول |
| صوت corpus v2 من الجولة الثانية | وحدة تخزين Modal المسماة `tiny-voca-corpus-v2-r2`، وHugging Face `abdullah/tiny-voca-ar-v2` | نُشر في مستودع خاص. ولا يحتوي الإصدار إلا على مقاطع الجولة الثانية، وسُحبت الجولة الأولى. |
| تشغيلات التدريب في v1 | وحدة تخزين Modal المسماة `tiny-voca-runs`، ومجلد لكل `--name` | `last.pt` و`inference.pt` و`step-*.pt` و`metrics.jsonl` |
| تشغيل التدريب التالي، E17 | وحدة تخزين Modal المسماة `tiny-voca-runs` عند تشغيله | لم يبدأ |
| ملفات التشغيل الصغيرة على الحاسوب المحمول | `work/release/runs/<name>/` | تُنسخ باستخدام `modal_train.py --fetch` |
| سجل الإنفاق | `experiments/ledger.jsonl` في git | يكتبه `scripts/budget.py` |
| السجل التجريبي | `docs/experiments.md` في git | صف قبل كل تشغيل مدفوع، ونتيجة بعده |
| النموذج والبيانات المنشوران في v0.1.0 | Hugging Face `abdullah/tiny-voca-ar` | مستودعا النموذج والبيانات |
| بيئة التشغيل في المتصفح | `site/public/runtime/` و`web/public/` | يجب أن تحتوي على `text.py` المطابقة للنموذج |

مجلد `work/` مساحة عمل مؤقتة مستثناة من git. كل ما تريد الاحتفاظ به يوضع في git أو على Hugging Face أو في
السجل التجريبي.

نفس أماكن v1، مرسومة على هيئة حاويات:

```mermaid
flowchart TB
    subgraph LT["الحاسوب المحمول"]
        TX["نص مجموعة البيانات<br/>data/text/ (git)"]
        WK["ملفات التشغيل الصغيرة<br/>work/release/runs/"]
        LG["سجل الإنفاق + السجل التجريبي<br/>experiments/, docs/"]
    end
    subgraph MO["وحدات تخزين Modal"]
        CV["tiny-voca-corpus<br/>المقاطع، السمات، الوسوم الصوتية"]
        RU["tiny-voca-runs<br/>نقاط الحفظ، المقاييس"]
    end
    subgraph HF["Hugging Face"]
        RL["النموذج المنشور ومجموعة البيانات المنشورة<br/>abdullah/tiny-voca-ar"]
    end
    subgraph BR["المتصفح"]
        RT["runtime/<br/>text.py, worker.js, model.onnx"]
    end
    TX -->|"المرحلة 1 على Modal"| CV
    CV -->|"المرحلة 3"| RU
    RU -->|"--fetch"| WK
    RU -->|"التصدير"| RL
    RL -->|"التنزيل"| RT
    classDef box fill:#fffdf8,stroke:#5a4a33,color:#241c12;
    class TX,WK,LG,CV,RU,RL,RT box
    style LT fill:none,stroke:#8a8a8a,stroke-dasharray: 4 4
    style MO fill:none,stroke:#8a8a8a,stroke-dasharray: 4 4
    style HF fill:none,stroke:#8a8a8a,stroke-dasharray: 4 4
    style BR fill:none,stroke:#8a8a8a,stroke-dasharray: 4 4
```

تستخدم الجولة الثانية من corpus v2 وحدة التخزين المنفصلة ومجموعة البيانات الخاصة المذكورتين في الجدول.

#### ما الذي يغيره corpus v2

corpus v2 سلسلة من مجموعات بيانات أفضل: نص دراسي جديد، ومؤدّيان صوتيان مصممان، وفحوص لم تشغّلها v1. يوضح
الرسم التدفق المخطط. وتشير المربعات المتقطعة إلى أعمال أُضيفت بعد v1، ولا تعني أن كل هذه الأعمال ما زالت
قيد التنفيذ.

اعتبارًا من 2026-11-25، نُشر صوت الجولة الثانية في مستودع خاص باسم `abdullah/tiny-voca-ar-v2`: 1,438 مقطعًا
مقبولًا، ومدته 2.26 ساعة. وتحتوي الجولة الثالثة على 5,820 صفًا نصيًا في المستودع، لكن لم يُولَّد لها صوت. كما
لم يبدأ تدريب E17.

نص الجولة الثالثة ليس جاهزًا للإطلاق: ما زالت أعمال الفصل في الحالات المتنازع عليها مؤجلة، ولا تزال أداة البناء
تستبعد صفوف E22 البالغ عددها 900. ويلزم إعادة بناء نهائية للنص قبل إنتاج الصوت.

```mermaid
flowchart LR
    OCR["indra force-OCR<br/>MoE + ملفات PDF من عالم المعرفة"] --> DI["إضافة التشكيل<br/>CATT + flan-t5 + byt5<br/>تصويت الأغلبية"]
    DI --> GN["إنتاج الصوت<br/>المؤدّان الصوتيان 7001 + 7003"]
    GN --> NC["فحوص جديدة<br/>وتيرة الكلام، تشابه المتحدث، نطاق F0،<br/>CER، العيوب الصوتية"]
    NC --> PB["النشر، خاص أولا<br/>نتائج كل محاولة في البيانات الوصفية"]
    classDef later fill:#fffdf8,stroke:#5a4a33,color:#241c12,stroke-dasharray: 5 5;
    class OCR,DI,GN,NC,PB later
```

تغلق الفحوص الجديدة ثلاث ثغرات في v1. يكتشف تشابه المتحدث ونطاق F0 انحراف صوت المؤدّي. ويضيف معدل خطأ
الأحرف (CER) قياسًا على مستوى الحرف لنص الدروس، حيث قد يخفي معدل خطأ الكلمات (WER) أخطاء صغيرة داخل كلمات
كاملة. وتكتشف فحوص العيوب الصوتية النهايات الخشنة. ويحمل كل صف منشور درجاته، فيستطيع القارئ إعادة فرز
البيانات من دون إعادة إنتاج الصوت.

#### البصمات: كيف تبقى المراحل متزامنة

تكتب كل مرحلة **بصمة**. والبصمة قيمة تجزئة، أي سلسلة طويلة من الرموز السداسية العشرية، تُحسب لهوية معلنة أو
مجموعة إعدادات. إذا تغيرت الهوية، تغيرت البصمة، فتستطيع المرحلة التالية رفض المخرجات القديمة.

| البصمة | مما تنشأ | من يتحقق منها |
|---|---|---|
| بصمة السمات الصوتية | معدل العيّنات وhop وحجم FFT وحزم ميل ونطاق F0، إضافة إلى ثوابت مخطط السمات | `annotate` و`train` |
| بصمة الواجهة الأمامية | إصدار الواجهة الأمامية واللغة ونوع محوّل النص إلى أصوات لغوية وقائمة الرموز وقائمة علامات التوقف، عبر `frontend_fingerprint()` | `train` و`infer` وعامل المتصفح |
| هوية الوسوم الصوتية | إصدار الوسوم الصوتية، وبصمة السمات الصوتية، والواجهة الأمامية، وطراز أداة المواءمة وإصدارها، وإعدادات المواءمة، وإصدار مجموعة البيانات، وحد `--limit` للاختبار الصغير، وبصمات ملفات البيان المصدر | `train`، ويرفض `--resume` هوية مختلفة |
| بصمة الإعدادات | كل حقل في `Config`، مع استثناء إعادة تسمية فتحات الصوت بالعدد والترتيب نفسيهما عند استخدام `--new-data` | `train --resume` و`train --init-from` |

لا تحسب بصمة الواجهة الأمامية تجزئة لمصدر القواعد في `text.py`. لذلك يحتاج تغيير القاعدة إلى زيادة
`FRONTEND_VERSION`، وإلا فقد توافق البصمة القديمة على سلوك جديد عن غير قصد.

حدود بوابات الوسم الصوتي ليست جزءًا من هوية الوسوم الصوتية، لكنها تحدد الصفوف المقبولة في الملفات النهائية.
كما يحسب التدريب بصمة من البايتات الفعلية لملفي التدريب والتحقق؛ لذلك يكتشف تغير الحد إذا غيّر هذين الملفين.

يمنح هذا التصميم ميزة كبيرة. **تغيير الواجهة الأمامية لا يلزمك بإعادة إنتاج الصوت أو السمات.** يكفي أن
تشغّل `annotate` مرة أخرى. وهذه الخطوة رخيصة، إذ بلغت تكلفة E4 كلها 1.40 USD، وكانت معظمها للسمات.

وكشف هذا التصميم خطأً حقيقيًا. في الجلسة 13، استخدم المتصفح الواجهة الأمامية الإصدار 1، بينما درّب النموذج
على الإصدار 2. بدت الكلمات العادية سليمة، لكن التواريخ ومعرفات الطلبات خرجت كلمات خاطئة بثقة عالية. وأضاف
الإصلاح فحص البصمة إلى `web/public/worker.js` و`site/public/runtime/worker.js`. ويعرض الدرس 10 القصة كاملة.

#### ما الذي يستلزم إعادة تشغيل ماذا

| التغيير | أعد التشغيل من | السبب |
|---|---|---|
| النموذج المعلّم أو الصوت أو نص مجموعة البيانات | المرحلة 1، النموذج المعلّم | الصوت مختلف. |
| حد من حدود الفرز | مجلد إخراج جديد أو مسار إعادة تقييم صريح | يجب أن تتغير قائمة المقبولين فقط. وإعادة تشغيل المعلّم في المجلد نفسه تتجاوز المحاولات المسجلة. |
| `sample_rate` أو `hop` أو `n_fft` أو `n_mels` أو `f0_min` أو `f0_max` | المرحلة 3، التحضير | السمات مختلفة. |
| قاعدة في `text.py` | `annotate`، بعد رفع `FRONTEND_VERSION` | الأصوات اللغوية مختلفة، أما الصوت فهو نفسه. |
| إعداد أداة المواءمة أو بوابة لها | `annotate` | تغير إعدادات المواءمة الهوية. وتغير حدود البوابات الصفوف الداخلة إلى الملفات النهائية. |
| حقل يحدد حجم النموذج في `Config` | التدريب من الصفر | الأوزان القديمة لا تطابق الأشكال الجديدة. |
| خيار من خيارات الوصفة، مثل معدل التعلّم أو الأوزان أو إعدادات الشبكة الخصومية المولّدة (GAN) | التدريب باستخدام `--init-from` | التفريع من نقطة حفظ. ويشرح الدرس 4 التفريع. |

#### السجلات: كل مرحلة يمكن أن تتوقف وتستأنف

يكتب النموذج المعلّم و`annotate` **سجلا**: سطرا واحدا لكل عنصر منته. إذا توقف التشغيل، فأعد تشغيل الأمر
نفسه. تقرأ المرحلة سجلها وتتجاوز العناصر المنتهية. لهذا تكلف المقاطعة على Modal دقائق لا ساعات.

يفعل المدرب الأمر نفسه بنقاط الحفظ. ويشرح الدرس 4 خيار `--resume`.

#### إلى أين نذهب بعد ذلك

- يفتح الدرس 3 النموذج نفسه.
- يتعمق الدرس 8 في المرحلة 1 إلى المرحلة 3، أي البيانات والمواءمة.

#### المفاهيم التي ينبغي تثبيتها

##### Artifacts define the handoffs

> **المخرجات تحدد نقاط التسليم.** تكتب كل مرحلة ملفًا محددًا: سجلًا أو سمات أو وسومًا صوتية أو نقطة حفظ. تقرأ المرحلة التالية هذا الملف، لذا يصبح اسمه ومكانه جزءًا من عقد المسار.

*المفهوم كما تستخدمه الدرس 2*

##### Screening comes before training

> **الفرز يسبق التدريب.** يُعاد إنتاج المقطع الفاشل أو يُرفض، بدلًا من تعليم النموذج المتعلّم خطأً معروفًا. تستهلك هذه العملية بعض موارد المعلّم لحماية النموذج الأصغر.

*المفهوم كما تستخدمه الدرس 2*

##### Features and annotations are separate

> **السمات والوسوم الصوتية منفصلتان.** تعتمد السمات الصوتية على إعدادات الصوت، بينما تعتمد الأصوات اللغوية والمدد أيضًا على الواجهة الأمامية وأداة المواءمة. ويسمح الفصل بإعادة استخدام السمات الصوتية باهظة الثمن عند تغيير قاعدة نصية.

*المفهوم كما تستخدمه الدرس 2*

##### Fingerprints make stale data visible

> **البصمات تظهر البيانات القديمة.** تربط البصمات المخرجات بالهويات التي أنتجتها. ولا تعمل إلا إذا شملت الهوية كل تغيير مؤثر؛ لذلك تحتاج تغييرات القواعد إلى زيادة صريحة للإصدار.

*المفهوم كما تستخدمه الدرس 2*

##### Journals trade storage for restartability

> **السجلات تبادل مساحة التخزين بالقدرة على الاستئناف.** يسمح سطر واحد لكل عنصر مكتمل للمهمة المتوقفة بالاستئناف بدل البدء من جديد. وبالآلية نفسها، تحتاج قواعد الفرز المغيّرة إلى مجلد إخراج جديد أو مسار إعادة تقييم.

*المفهوم كما تستخدمه الدرس 2*

##### The release gate is separate from training

> **بوابة الإصدار منفصلة عن التدريب.** انخفاض قيمة الخسارة في التدريب لا يثبت جودة الكلام. وتفحص خطوات التقييم والإصدار النموذج المتعلّم بعد تصديره وقبل نشره.

*المفهوم كما تستخدمه الدرس 2*

##### Corpus rounds are independent releases

> **جولات مجموعة البيانات إصدارات مستقلة.** نُشر صوت الجولة الثانية على نحو خاص، بينما ينتظر نص الجولة الثالثة إنتاج الصوت، ولم يبدأ E17. ويمنع هذا الفصل الخلط بين تقدم النص ونموذج مدرّب.

*المفهوم كما تستخدمه الدرس 2*
