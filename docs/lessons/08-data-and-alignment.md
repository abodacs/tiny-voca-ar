# Lesson 8: Data, screening and alignment

**Level:** intermediate. **Time:** 40 minutes.

After this lesson, you can:

- Say what the teacher decides for each clip, and why you must log it.
- Read the screening and alignment rejection reports.
- Read an alignment plot and find a bad boundary.
- Say why the data decides the quality more than any flag.

## The data decides the ceiling

A 4.5M model trained on 12 hours copies its data closely. v1 proves it: the student's duration was 0.97 times the
teacher's. The student's WER was even a little lower than the teacher's, 0.053 against 0.070, because it averages
away some teacher errors. The training data sets the main ceiling. Training can average away some errors, and
inference controls can change pace, but systematic teacher errors are hard to escape.

So the order of work for a better voice is: data first, then the recipe, then the model.

### Current corpus status

As of 2026-11-25:

- Round-2 audio is private in `abdullah/tiny-voca-ar-v2`: 1,438 accepted clips, 2.26 h.
- The committed round-3 text build, `data/text/corpus_v2_r3.jsonl`, has 5,820 rows. It has not been rendered.
- E17, the student training run on corpus v2, has not started.

Round 3 is not ready to render yet. Adjudication work remains deferred, the builder currently omits the 900 E22
entity rows, and a final text rebuild is required before rendering.

These are current project facts. The v1 results below remain the historical baseline.

## Stage 1: the teacher

Frame 1 of 3: from sources to clips. The yellow pills name the teacher. A pill is provenance: the tool or licence
behind a stage.

```mermaid
flowchart LR
    SRC(["Text sources<br/>6,149 ClArTTS + 1,327 templates<br/>+ written sentences"]) --> T["Teacher renders<br/>each sentence"]
    T --> C["Clips<br/>7,729 judged"]
    P1["SILMA (v1)<br/>clones voice M2"] -. "decision: length from<br/>character count" .-> T
    P2["VoxCPM2 (pilot)<br/>designed 7001 + 7003"] -.-> T
    classDef io fill:#e7f4ec,stroke:#177a45,stroke-width:1.5px,color:#1c3a28;
    classDef box fill:#fffdf8,stroke:#5a4a33,color:#241c12;
    classDef pill fill:#ffe9b0,stroke:#9a7d1c,color:#3d2f08;
    class SRC io
    class T,C box
    class P1,P2 pill
```

### What the teacher decides

For each sentence, the teacher decides many things that you do not see:

| Decision | v1 (SILMA) | Pilot (VoxCPM2, Supertonic 3) |
|---|---|---|
| The voice | Cloned from a reference clip (ASC talent, voice `M2`) | Designed narrator (VoxCPM2) or a fixed style (Supertonic) |
| The length of the clip | From **character** counts, the pace bug | Read the code before you trust it |
| The text it really reads | Its own ASR transcript of the cut reference | Log it |
| How it handles tashkeel | Reads diacritized text | Unknown for Supertonic: test bare against diacritized |
| Sampling steps and seed | 48 steps, a seed per attempt | Logged per clip |

### The pace bug, as an example of a hidden decision

SILMA sets the clip length from `len(text)`. Python's `len()` counts every haraka. Diacritized text has a median of
1.68 times the characters of bare text. SILMA also cut the 14 s reference to 8 s and re-transcribed it **without**
tashkeel. So the reference rate was in bare characters and the target length in diacritized characters.

Result: the corpus read at 9.3 phones/s. The human narrator of the same sentences reads at 13.5. Every gate passed.
The bug was found only by reading `silma_tts/infer/utils_infer.py` after release.

Rule from the retro, section 4.7: **read the teacher's inference code before you generate, and log every decision
for every clip.** The pilot plan, section 4, makes this a rule: log the duration chosen, the speed, the seed, the
design parameters and phones/s per clip.

### Licence of the teacher's output

The teacher's licence must allow you to train on its output. Read the licence file, not the model card.

- Fish Audio and Higgs TTS 3 forbid distillation. They are banned in the project review, E9 and pilot D1.
- OmniVoice weights are CC-BY-NC. Out.
- VoxCPM2 is Apache-2.0.
- Supertonic 3 is OpenRAIL-M. A reading of its LICENSE, section 1(e), counts a model trained on its synthetic output
  as a "Derivative of the Model". A derivative carries the licence's use restrictions. So a student distilled from it
  would not be plain Apache-2.0. This is the project's reading, not legal advice.

## Stage 2: screening

`scripts/generate_audio.py` first runs basic duration, speaking-rate and silence checks. If those pass, it checks each
clip with three judges:

1. **Whisper** (`large-v3-turbo`, language `ar`) writes what it hears. The **word error rate** (WER) compares it with
   the text after both are normalised. Reject above 0.15.
2. **The vowel judge** (`harakat.vowel_margins`): a phoneme recogniser scores each written vowel against rival vowels
   of the same length. Reject when a written vowel scores 1.0 below another one, using `--min-vowel-margin -1`.
3. **Digit hear-back**: on phone numbers, order ids, OTPs and IBANs, every written digit must come back from Whisper.

A failed clip gets a second attempt with a new seed. Two fails means rejected.

Frame 2 adds the three judges and what they kept in v1:

```mermaid
flowchart LR
    C["Clips<br/>7,729 judged"] --> S{"Screening<br/>3 judges"}
    S -->|"pass 6,179 (79.9%)"| M["manifest.jsonl<br/>mean WER 0.027"]
    S -->|"fail twice 1,550 (20.1%)"| R["review.jsonl"]
    J1["Whisper large-v3-turbo<br/>WER ≤ 0.15"] -.-> S
    J2["Vowel judge<br/>margin ≥ -1"] -.-> S
    J3["Digit hear-back<br/>100% required"] -.-> S
    NB["Most Whisper rejects were<br/>misreadings, not teacher errors.<br/>The gate shapes the corpus."] -.-> S
    classDef box fill:#fffdf8,stroke:#5a4a33,color:#241c12;
    classDef pill fill:#ffe9b0,stroke:#9a7d1c,color:#3d2f08;
    classDef note fill:#fbf7ec,stroke:#8a8a8a,color:#3d3a33;
    class C,M,R box
    class J1,J2,J3 pill
    class NB note
```

### v1 screening result (E3)

| | Count |
|---|---:|
| Accepted | 6,179 clips, 12.12 h, mean WER 0.027 |
| Rejected | 1,550 (20.1%, over the 10% target) |
| Rejected by Whisper | 1,015 |
| Rejected by the vowel judge | 467 |
| Rejected by digits | 67 |
| Rejected by duration | 1 |

Read this table with care. Most Whisper rejections were Whisper misreading Classical vocabulary, not teacher errors.
So the strict WER gate removed some good clips. That costs data. It also shifts the corpus towards words Whisper
knows. This is a **selection bias**: the gate shapes the data, not only cleans it.

### What screening does not check

The v1 screening measured words and vowels. It did not measure:

- Pace, in phones per second. The pilot adds this, with a flag below 10 or above 16.
- Loudness (LUFS) and edge silence.
- Naturalness, predicted as MOS. The pilot uses UTMOS22 through SpeechMOS, under an MIT licence.
- Speaker similarity to the reference.
- Shadda, emphatic consonants, and ظ against ذ. The recogniser has no labels for these, as in lesson 9.

## Stage 3a: features (`tiny_voca.prepare`)

`prepare` turns each accepted clip into one `.pt` file: the waveform, log-mel spectrogram, pitch, voicing and
energy. It reads the text to compute `text_hash`, check train rows for eval leakage and preserve provenance, but it
does not phonemize the text. A front-end or aligner change therefore does not force this acoustic step to run again.
A change to the input text or source files does change the preparation identity.

Clips shorter than 32 frames, about 0.34 s, are refused by `MIN_FRAMES`.

## Stage 3b: alignment (`tiny_voca.annotate`)

The trainer needs the duration of every phoneme in frames. Nobody wrote these down. The **aligner** finds them.

### How the aligner works

The aligner is `facebook/wav2vec2-lv-60-espeak-cv-ft`, a speech recogniser trained to output eSpeak phoneme labels.
It is used only to label data. None of it enters the TTS model.

1. The front end gives the phoneme sequence. A **label map** turns each phoneme into the recogniser's label, for
   example by mapping a geminate to a single consonant and `sˤ` to its eSpeak name.
2. **CTC Viterbi alignment** finds the best path of those labels through the recogniser's 20 ms frames. The order is
   fixed by the text. Only the timing is searched.
3. The recogniser emits a label at the **start** of a phone. Measurement put the phone onset about 19 ms before its
   first emission frame, recorded as `onset_offset_seconds = -0.019` in
   `scripts/calibrate_aligner_timing.py`.
4. Silence comes from signal energy. It goes to the nearest pause-capable token: `<bos>`, `<sp>`, punctuation or
   `<eos>`. Silence under 7 frames, about 75 ms, stays with the adjacent phones. A stop consonant has a short silence
   inside it.
5. The durations are counted on the 10.7 ms frame grid. They sum to the clip's frame count exactly. Every phoneme
   gets at least one frame.

`AnnotatedDataset` rejects a bad duration sum with `durations do not cover the frames exactly: <id>`. `train.py` also
retains a later consistency check with `durations do not sum to the acoustic frame count`.

### Geminates and the aligner

A **geminate**, or shadda sound such as تّ, is one token in this front end: `tː`. The CTC aligner cannot take two equal
labels next to each other without a blank between them, so a doubled token would fail. One long token avoids that. The
recogniser has no geminate label, so it aligns `tː` as a single `t`. The model learns the length difference from the
duration; the aligner does not verify it.

### Alignment gates (v1, E4)

| Reason | Rejected |
|---|---:|
| `overlong_phone`, one phone over 70 frames | 84 |
| `weak_alignment`, over 25% of phones weak | 2 |
| `low_confidence`, mean probability under 0.5 | 3 |
| **Total** | **89 of 6,179 (1.4%)** |

Timing probe: 72% of vowel-to-voiceless boundaries were within 2 frames, and 96% of fricative-to-vowel boundaries
were within 2 frames. The vowel-to-voiceless case was the less exact one.

`--refine N` can sharpen boundaries with a small classifier trained from scratch on these labels in `refine.py`. It
moves a boundary by at most 4 frames. v1 used the CTC durations with `--stage ctc`.

Frame 3 adds features, alignment and the split. This completes the data flow:

```mermaid
flowchart LR
    M["6,179 accepted<br/>clips"] --> F["prepare<br/>features/*.pt"]
    F --> A["annotate<br/>durations per phone"]
    A -->|"89 rejected (1.4%)"| X["overlong 84<br/>weak 2<br/>low conf 3"]
    A -->|"6,090 clean"| S(["5,968 train<br/>+ 122 validation"])
    WP["wav2vec2<br/>eSpeak-label CTC"] -.-> A
    classDef io fill:#e7f4ec,stroke:#177a45,stroke-width:1.5px,color:#1c3a28;
    classDef box fill:#fffdf8,stroke:#5a4a33,color:#241c12;
    classDef pill fill:#ffe9b0,stroke:#9a7d1c,color:#3d2f08;
    class S io
    class M,F,A,X box
    class WP pill
```

## Reading an alignment plot

```bash
PYTHONPATH=src .venvs/teacher/bin/python scripts/plot_alignments.py --annotations <annotations dir> \
  --split validation --per-voice 3 --output work/align-plots
```

The script reads the voices that are in the split you point it at. Pass `--speakers M2` (or any comma-separated
list) to draw a subset, for example one voice from an A/B. A voice that is absent stops the run with the list of
voices that are present.

This script loads no model and opens no GPU. It reads the feature files the annotate stage already wrote, so it needs
about 0.7 GB of memory and about 3 seconds. Do not confuse it with `scripts/generate_audio.py` or
`scripts/teacher_nano.py`, which do load a teacher.

![Alignment of لِمَاذَا تَأَخَّرَتِ الطَّائِرَةُ عَنْ مَوْعِدِهَا؟](img/09-alignment.png)

How to read it:

- **Top panel:** the log-mel spectrogram. Each white vertical line is the start of a token. The label above is the
  token. Shaded cyan areas are pause tokens: `sp` and `EOS`.
- **Bottom panel:** grey is loudness in dB. Red is the pitch the oscillator is trained on. A solid red line is
  measured pitch. A dotted red line is **interpolated**: the tracker said "unvoiced" there, and the curve is filled.

What is right in this example:

- The `sp` after `arati` sits on a dark gap. The loudness dips there. That is a real pause.
- The `EOS` shading starts where the harmonics stop.
- Vowels sit on the bright harmonic stripes. Consonants sit on gaps or noise.

What to look at more closely:

- Between about 0.57 s and 0.83 s the pitch is dotted. That stretch covers `a ʔ a xː`. The `xː`, خّ, is voiceless, so a
  gap is right. But the vowels next to the glottal stop `ʔ` should be voiced. The tracker probably missed **creaky
  voice** there: a rough, low voice that pitch trackers often miss near a glottal stop. This is the effect behind the
  "voiced vowels" fix in lessons 3 and 10.

### Red flags in an alignment plot

| You see | It means |
|---|---|
| A boundary in the middle of a steady vowel | The boundary is off. The model learns a wrong length. |
| Pause shading over bright harmonics | Speech labelled as silence. |
| One phone much wider than its neighbours | `overlong_phone`. Often a teacher stretch or a hesitation. |
| Dotted pitch over a long vowel | The tracker lost the voice. If common, vowels can come out whispered. |
| Many one-frame phones in a row | The aligner gave up and squeezed tokens together, a weak alignment. |
| The labels do not match the sound at all | The text and the audio do not match. A teacher error the screening missed. |

## The corpus mix

The corpus is built from fixed shares in `docs/experiments.md`, under "Generality". v1 text had 6,149 ClArTTS
sentences, 1,327 templates for numbers, dates and phones, and written sentences. About 80% was Classical book text.
The retro asks for about 50% conversational text for the avatar. The pilot adds course narration for grades 1 to 12,
with Latin terms.

### Latin terms now

In v1, unsupported Latin text could disappear from `phonemize()` without an error. That is no longer the whole
picture.

Current `text.py` normalises known Latin words through `LEXICON`, spells short unknown capitalised acronyms with Arabic
letter names, and handles formulas and codes such as `H2O`, `CPU` and `SV1024`. Other unknown Latin words, including
lowercase words outside the lexicon, are skipped and returned in `Phonemized.unknown`.

`infer.py` prints a warning that lists skipped words. The release gates also fail when a Latin term is skipped, except
for a deliberately unknown eval case. Client terms still need lexicon coverage and tests. A rule that handles common
acronyms does not prove that a new product name will be read correctly.

## Leakage

`check_leakage()` in `train.py` refuses a validation sentence that is also in training, in any voice. It uses
`text_hash`. Two sentences that differ by one haraka have different hashes, so a near-duplicate can still leak. Keep
the validation sentences far from the training sentences, not only different.

## Where to go next

- Lesson 9 explains the evaluation numbers.
- Lesson 10 is the glitch catalogue.

## Concepts to keep

- **Data ceiling.** A small student copies the teacher's timing, errors and voice habits. Better data raises the ceiling before a recipe or architecture change can help.
- **Provenance and hidden defaults.** Log the teacher, reference, duration rule, seed and sampling settings for every clip. SILMA's pace bug survived because a hidden character-count decision was not measured.
- **Screening and selection bias.** A gate changes the corpus it admits, not only the noise it removes. Whisper's vocabulary can make a strict WER gate prefer familiar words.
- **Features versus annotations.** Acoustic preparation reads text for identity, leak checks and provenance but does not phonemize it. Text labels and durations live in a separate, versioned annotation layer.
- **Forced-alignment invariants.** The text fixes phoneme order while CTC searches timing, and the final durations must cover every acoustic frame exactly. Boundary probes and rejection reports show where those timings are weak.
- **Leakage.** Exact `text_hash` matching catches repeated sentences across voices, but one changed haraka creates a new hash. Keep near-duplicates out of validation too.
- **Latin coverage.** Known terms, acronyms, formulas and codes have normalisation rules, while unknown words are reported as skipped. Client vocabulary still needs explicit lexicon entries and listening tests.

## الترجمة العربية

### الدرس الثامن: البيانات والفرز والمواءمة

**المستوى:** متوسط. **الوقت:** 40 دقيقة.

بعد هذا الدرس، يمكنك:

- شرح ما يقرره النموذج المعلّم لكل مقطع، ولماذا يجب تسجيله.
- قراءة تقارير رفض المقاطع بعد الفرز وبعد المواءمة.
- قراءة رسم للمواءمة وتحديد حد خاطئ فيه.
- شرح لماذا تحدد البيانات الجودة أكثر من أي خيار.

#### البيانات تحدد السقف

نموذج ذو 4.5M معامل، مدرب على 12 ساعة، ينسخ بياناته عن قرب. تثبت v1 ذلك: كانت المدد التي تنبأ بها النموذج
المتعلّم تساوي 0.97 من مدة النموذج المعلّم. وكان معدل خطأ الكلمات لدى النموذج المتعلّم أقل قليلًا من معدل النموذج
المعلّم، 0.053 مقابل 0.070. يخفف التدريب بعض أخطاء النموذج المعلّم بالمتوسط، لكن بيانات التدريب تحدّد السقف
الرئيسي. تستطيع أدوات التحكم في الاستدلال تغيير وتيرة الكلام، لكن الأخطاء المنهجية في النموذج المعلّم يصعب
الخروج منها.

لذلك ترتيب العمل على صوت أفضل هو: البيانات أولًا، ثم الوصفة، ثم النموذج.

##### حالة المجموعة الحالية

حتى 2026-11-25:

- صوت الجولة الثانية متاح في مستودع خاص باسم `abdullah/tiny-voca-ar-v2`: 1,438 مقطعًا مقبولًا، مدتها 2.26 ساعة.
- بنية نص الجولة الثالثة المثبتة في المستودع، `data/text/corpus_v2_r3.jsonl`، تحتوي 5,820 صفًا. ولم يُولَّد
  صوتها بعد.
- لم يبدأ E17، وهو تشغيل تدريب النموذج المتعلّم على corpus-v2.

الجولة الثالثة ليست جاهزة للتوليد الصوتي بعد. لا تزال أعمال المراجعة والفصل مؤجلة، ويستبعد البناء حاليًا صفوف
الكيانات الـ900 في E22، ويجب إعادة بناء النص نهائيًا قبل توليد الصوت.

هذه حقائق حالية عن المشروع. أما نتائج v1 أدناه فهي خط الأساس التاريخي.

#### المرحلة الأولى: النموذج المعلّم

الإطار الأول من ثلاثة: من المصادر إلى المقاطع. تحدد البطاقات الصفراء اسم النموذج المعلّم. والبطاقة تمثل أصل المرحلة:
الأداة أو الترخيص الذي يقف خلفها.

```mermaid
flowchart LR
    SRC(["مصادر النص<br/>6,149 ClArTTS + 1,327 قالبًا<br/>+ جمل مكتوبة"]) --> T["ينطق النموذج المعلّم<br/>كل جملة"]
    T --> C["مقاطع<br/>7,729 خضعت للحكم"]
    P1["SILMA، v1<br/>يستنسخ الصوت M2"] -. "القرار: المدة من<br/>عدد الأحرف" .-> T
    P2["VoxCPM2، تجربة<br/>صوتان مصممان 7001 + 7003"] -.-> T
    classDef io fill:#e7f4ec,stroke:#177a45,stroke-width:1.5px,color:#1c3a28;
    classDef box fill:#fffdf8,stroke:#5a4a33,color:#241c12;
    classDef pill fill:#ffe9b0,stroke:#9a7d1c,color:#3d2f08;
    class SRC io
    class T,C box
    class P1,P2 pill
```

##### ما يقرره النموذج المعلّم

لكل جملة، يقرر النموذج المعلّم أمورًا كثيرة لا تظهر لك:

| القرار | v1، SILMA | التجربة، VoxCPM2 وSupertonic 3 |
|---|---|---|
| الصوت | مستنسخ من مقطع مرجعي لموهبة من ASC، الصوت `M2` | مؤدّ صوتي مصمم في VoxCPM2 أو نمط ثابت في Supertonic |
| طول المقطع | من **عدد الأحرف**، وهي علة الوتيرة | اقرأ الشيفرة قبل الوثوق به |
| النص الذي يقرؤه فعلًا | تفريغه الصوتي الخاص للمقطع المرجعي بعد القص | سجّله |
| طريقة التعامل مع التشكيل | يقرأ نصًا مشكولًا | غير معروفة في Supertonic: قارن النص المجرد بالمشكول |
| خطوات أخذ العينات والبذرة | 48 خطوة، وبذرة لكل محاولة | تُسجّل لكل مقطع |

##### علة الوتيرة، مثال على قرار خفي

يحدد SILMA طول المقطع باستخدام `len(text)`. تحسب دالة `len()` في Python كل حركة تشكيل. ويحتوي النص المشكول
على عدد أحرف يبلغ وسيطه 1.68 من عدد أحرف النص المجرد. كما قص SILMA المقطع المرجعي من 14 ثانية إلى 8 ثوانٍ
وأعد تفريغه **دون** تشكيل. لذلك كانت سرعة المقطع المرجعي محسوبة بالأحرف المجردة، بينما كانت المدة المستهدفة
محسوبة بالأحرف المشكولة.

النتيجة: كانت المجموعة تُقرأ بوتيرة 9.3 أصوات لغوية في الثانية. يقرأ المؤدّي الصوتي البشري للجمل نفسها بوتيرة 13.5.
مرّت المجموعة عبر جميع البوابات. لم تُكتشف العلة إلا بقراءة `silma_tts/infer/utils_infer.py` بعد الإصدار.

القاعدة المستفادة من المراجعة، القسم 4.7: **اقرأ شيفرة استدلال النموذج المعلّم قبل التوليد، وسجّل كل قرار لكل
مقطع.** تجعل خطة التجربة، القسم 4، ذلك قاعدة: سجّل المدة المختارة والسرعة والبذرة ومعاملات التصميم وعدد
الأصوات اللغوية في الثانية لكل مقطع.

##### ترخيص مخرجات النموذج المعلّم

يجب أن يسمح ترخيص النموذج المعلّم بالتدريب على مخرجاته. اقرأ ملف الترخيص، لا بطاقة النموذج.

- يمنع Fish Audio وHiggs TTS 3 التقطير، لذلك استبعدهما المشروع في المراجعة، E9 والقرار D1 في التجربة.
- أوزان OmniVoice بموجب CC-BY-NC، لذلك هي خارج الاختيار.
- VoxCPM2 بموجب Apache-2.0.
- Supertonic 3 بموجب OpenRAIL-M. ويفسّر المشروع LICENSE، القسم 1(e)، على أن نموذجًا مدربًا على مخرجه
  التركيبية يصبح «Derivative of the Model». ويحمل المشتق قيود استخدام الترخيص. لذلك لن يكون نموذج متعلّم مقطّر منه بموجب
  Apache-2.0 وحده. هذا تفسير المشروع، وليس مشورة قانونية.

#### المرحلة الثانية: الفرز

تشغّل `scripts/generate_audio.py` أولًا فحوص المدة الأساسية ومعدل الكلام والسكون. إذا نجحت، تفحص كل مقطع بثلاثة
حكّام:

1. **Whisper**، النموذج `large-v3-turbo` واللغة `ar`، يكتب ما سمعه. يقارن **معدل خطأ الكلمات**، WER، تفريغه
   بالنص بعد تسوية الاثنين. ارفض المقطع إذا تجاوز 0.15.
2. **فاحص حروف العلة**، عبر `harakat.vowel_margins`: يقيّم متعرّف الأصوات اللغوية كل حرف متحرك مكتوب مقابل حروف
   متحركة منافسة بالطول نفسه. ارفض المقطع عندما تكون درجة الحرف المكتوب أقل من حرف آخر بمقدار 1.0، باستخدام
   `--min-vowel-margin -1`.
3. **إعادة سماع الأرقام**: في أرقام الهاتف ومعرّفات الطلبات ورموز OTP وأرقام IBAN، يجب أن يعيد Whisper كل
   رقم مكتوب.

يحصل المقطع الراسب على محاولة ثانية ببذرة جديدة. إذا رسب مرتين يُرفض.

يضيف الإطار الثاني الحكّام الثلاثة ونتيجة الفرز في v1:

```mermaid
flowchart LR
    C["مقاطع<br/>7,729 خضعت للحكم"] --> S{"الفرز<br/>3 حكّام"}
    S -->|"نجاح 6,179، 79.9%"| M["manifest.jsonl<br/>متوسط WER 0.027"]
    S -->|"رسوب مرتين 1,550، 20.1%"| R["review.jsonl"]
    J1["Whisper large-v3-turbo<br/>WER ≤ 0.15"] -.-> S
    J2["فاحص حروف العلة<br/>الهامش ≥ -1"] -.-> S
    J3["إعادة سماع الأرقام<br/>مطلوب 100%"] -.-> S
    NB["معظم مرفوضات Whisper كانت<br/>أخطاء في التعرف، لا أخطاء النموذج المعلّم.<br/>تشكّل البوابة المجموعة."] -.-> S
    classDef box fill:#fffdf8,stroke:#5a4a33,color:#241c12;
    classDef pill fill:#ffe9b0,stroke:#9a7d1c,color:#3d2f08;
    classDef note fill:#fbf7ec,stroke:#8a8a8a,color:#3d3a33;
    class C,M,R box
    class J1,J2,J3 pill
    class NB note
```

##### نتيجة الفرز في v1، E3

| | العدد |
|---|---:|
| المقبول | 6,179 مقطعًا، 12.12 ساعة، متوسط WER 0.027 |
| المرفوض | 1,550، أي 20.1%، فوق الهدف 10% |
| المرفوض بواسطة Whisper | 1,015 |
| المرفوض بواسطة فاحص حروف العلة | 467 |
| المرفوض بواسطة الأرقام | 67 |
| المرفوض بواسطة المدة | 1 |

اقرأ الجدول بحذر. كان معظم رفض Whisper ناتجًا عن سوء قراءة منه للمفردات الكلاسيكية، لا عن أخطاء النموذج المعلّم. لذلك
أزالت بوابة WER الصارمة بعض المقاطع الجيدة. هذا يكلّف بيانات، كما يحوّل المجموعة نحو الكلمات التي يعرفها
Whisper. هذا **انحياز الاختيار**: تشكّل البوابة البيانات، لا تنظفها فقط.

##### ما لا يفحصه الفرز

قاس فرز v1 الكلمات والحروف المتحركة. ولم يقس:

- وتيرة الكلام، بالأصوات اللغوية في الثانية. تضيفها التجربة، مع إشارة عند أقل من 10 أو أكثر من 16.
- الجهارة، بوحدات LUFS، والسكون في بداية المقطع ونهايته.
- الطبيعية، بتقدير MOS. تستخدم التجربة UTMOS22 عبر SpeechMOS، بموجب ترخيص MIT.
- تشابه المتحدث مع الصوت المرجعي.
- الشدة والحروف المفخّمة والفرق بين ظ وذ. لا يملك المتعرّف ملصقات لها، كما في الدرس التاسع.

#### المرحلة 3أ: السمات، `tiny_voca.prepare`

يحوّل `prepare` كل مقطع مقبول إلى ملف `.pt` واحد يحتوي الموجة الصوتية وتمثيل log-mel الطيفي وحدّة الصوت
والتصويت والطاقة. يقرأ النص لحساب `text_hash` والتأكد من عدم تسرّب نصوص مجموعة التقييم إلى صفوف التدريب وحفظ بيانات
مصدر المقطع، لكنه لا يحوّل النص إلى أصوات لغوية. لذلك لا يفرض تغيير الواجهة الأمامية أو أداة المواءمة إعادة تشغيل هذه
الخطوة الصوتية. أما تغيير النص المدخل أو ملفات المصدر فيغيّر هوية التحضير.

ترفض `MIN_FRAMES` المقاطع الأقصر من 32 إطارًا، أي نحو 0.34 ثانية.

#### المرحلة 3ب: المواءمة، `tiny_voca.annotate`

يحتاج المدرّب إلى مدة كل صوت لغوي، بالإطارات. لم يكتبها أحد، لذلك تجدها **أداة المواءمة**.

##### كيف تعمل أداة المواءمة

أداة المواءمة هي `facebook/wav2vec2-lv-60-espeak-cv-ft`، وهي متعرّف صوتي مدرب على إخراج ملصقات الأصوات
اللغوية في eSpeak. تُستخدم فقط لتسمية البيانات، ولا يدخل أي جزء منها إلى نموذج تحويل النص إلى كلام.

1. تعطي الواجهة الأمامية تسلسل الأصوات اللغوية. تحوّل **خريطة الملصقات** كل صوت إلى ملصق المتعرّف، مثل تحويل
   الصوت المشدد إلى صوت مفرد، و`sˤ` إلى اسمه في eSpeak.
2. يجد **مواءمة CTC Viterbi القسرية** أفضل مسار لهذه الملصقات عبر إطارات المتعرّف البالغة 20 مللي ثانية. يثبت النص
   الترتيب، ويُبحث عن التوقيت فقط.
3. يُصدر المتعرّف الملصق عند **بداية** الصوت. قاست القياسات أن بداية الصوت تسبق أول إطار صدور له بنحو
   19 مللي ثانية، وسُجل ذلك في `onset_offset_seconds = -0.019` داخل
   `scripts/calibrate_aligner_timing.py`.
4. يأتي السكون من طاقة الإشارة. يُسنَد إلى أقرب رمز قابل للوقفة: `<bos>` أو `<sp>` أو علامة ترقيم أو
   `<eos>`. يبقى السكون الأقصر من 7 إطارات، أي نحو 75 مللي ثانية، مع الأصوات المجاورة. يحتوي الصوت الساكن
   الانفجاري على سكون قصير داخله.
5. تُحسب المدد على شبكة إطارات مقدارها 10.7 مللي ثانية. ويجب أن يساوي مجموعها عدد إطارات المقطع بدقة. يحصل
   كل صوت لغوي على إطار واحد على الأقل.

يرفض `AnnotatedDataset` مجموع مدد غير صحيح برسالة `durations do not cover the frames exactly: <id>`. ويحتفظ
`train.py` أيضًا بفحص اتساق لاحق برسالة `durations do not sum to the acoustic frame count`.

##### الأصوات المشددة وأداة المواءمة

الصوت **المشدد**، مثل تّ، هو رمز واحد في هذه الواجهة الأمامية: `tː`. لا تستطيع أداة المواءمة
CTC أخذ ملصقين متطابقين متجاورين دون فراغ بينهما، لذلك ستفشل الرمز المكرر. يتجنب الرمز الطويل ذلك. لا
يملك المتعرّف ملصقًا للصوت المشدد، لذلك يواءم `tː` كصوت `t` واحد. يتعلّم النموذج فرق الطول من المدة، ولا
تتحقق أداة المواءمة منه.

##### بوابات المواءمة في v1، E4

| السبب | المرفوض |
|---|---:|
| `overlong_phone`، صوت واحد يتجاوز 70 إطارًا | 84 |
| `weak_alignment`، أكثر من 25% من الأصوات ضعيفة | 2 |
| `low_confidence`، متوسط الاحتمال أقل من 0.5 | 3 |
| **الإجمالي** | **89 من 6,179، أي 1.4%** |

فحص التوقيت: كان 72% من الحدود بين حرف متحرك وحرف غير مصوّت ضمن إطارين، و96% من الحدود بين احتكاكي وحرف
متحرك ضمن إطارين. كانت حالة الحرف المتحرك إلى الحرف غير المصوّت هي الأقل دقة.

تستطيع `--refine N` تحسين الحدود بمصنّف صغير يُدرَّب من الصفر على هذه الملصقات في `refine.py`. لا يحرك الحد
أكثر من 4 إطارات. استخدمت v1 مدد CTC عبر `--stage ctc`.

يضيف الإطار الثالث السمات والمواءمة والتقسيم. بذلك يكتمل مسار البيانات:

```mermaid
flowchart LR
    M["6,179 مقطعًا<br/>مقبولًا"] --> F["تحضير<br/>features/*.pt"]
    F --> A["الوسم الصوتي<br/>المدة لكل صوت لغوي"]
    A -->|"89 مرفوضًا، 1.4%"| X["طويل جدًا 84<br/>ضعيف 2<br/>ثقة منخفضة 3"]
    A -->|"6,090 سليمًا"| S(["5,968 تدريب<br/>+ 122 تحقق"])
    WP["wav2vec2<br/>CTC بملصقات eSpeak"] -.-> A
    classDef io fill:#e7f4ec,stroke:#177a45,stroke-width:1.5px,color:#1c3a28;
    classDef box fill:#fffdf8,stroke:#5a4a33,color:#241c12;
    classDef pill fill:#ffe9b0,stroke:#9a7d1c,color:#3d2f08;
    class S io
    class M,F,A,X box
    class WP pill
```

#### قراءة رسم للمواءمة

```bash
PYTHONPATH=src .venvs/teacher/bin/python scripts/plot_alignments.py --annotations <annotations dir> \
  --split validation --per-voice 3 --output work/align-plots
```

يقرأ السكربت الأصوات الموجودة في الملف الذي تشير إليه. مرّر `--speakers M2` أو قائمة مفصولة بفواصل لرسم جزء منها،
مثل صوت واحد من مقارنة A/B. وإذا كان الصوت غائبًا توقف التشغيل وعرض الأصوات الموجودة.

لا يحمّل هذا السكربت أي نموذج ولا يفتح كرت الرسوم. يقرأ ملفات السمات التي كتبتها مرحلة annotate، فيحتاج نحو
0.7 GB من الذاكرة وثلاث ثوانٍ تقريبًا. لا تخلطه بـ `scripts/generate_audio.py` أو `scripts/teacher_nano.py`
فهما يحمّلان معلّمًا فعلًا.

![مواءمة الجملة لِمَاذَا تَأَخَّرَتِ الطَّائِرَةُ عَنْ مَوْعِدِهَا؟](img/09-alignment.png)

كيف تقرأه:

- **اللوحة العليا:** تمثيل log-mel الطيفي. كل خط أبيض رأسي هو بداية رمز، والملصق أعلاه هو اسم الرمز.
  المناطق المظللة باللون السماوي هي رموز الوقفة: `sp` و`EOS`.
- **اللوحة السفلى:** الرمادي هو الجهارة بوحدة dB. والأحمر هو حدّة الصوت التي يُدرَّب عليها المذبذب. الخط
  الأحمر المصمت هو حدّة صوت مقيسة، والخط الأحمر المنقّط **مُستكمل بالاستيفاء**: قال المتتبّع «غير مصوّت» هناك، فمُلئ المنحنى.

ما هو صحيح في هذا المثال:

- تقع `sp` بعد `arati` على فجوة داكنة، وتنخفض الجهارة هناك. هذه وقفة حقيقية.
- يبدأ ظل `EOS` عند توقف التوافقيات.
- تقع الحروف المتحركة على الشرائط التوافقية المضيئة، وتقع الحروف الساكنة على فجوات أو ضوضاء.

ما ينبغي فحصه عن قرب:

- بين نحو 0.57 ثانية و0.83 ثانية تكون حدّة الصوت منقّطة. يغطي هذا المقطع `a ʔ a xː`. الصوت `xː`، أي خّ، غير مصوّت،
  لذلك الفجوة صحيحة. لكن حروف العلة المجاورة للهمزة `ʔ` ينبغي أن تكون مصوّتة. على الأرجح فات المتتبّع **التصويت
  المُخشّش** هناك: صوت خشن ومنخفض يفوته متتبّعو حدّة الصوت غالبًا قرب الهمزة. هذا هو الأثر وراء إصلاح «حروف العلة
  المصوّتة» في الدرسين الثالث والعاشر.

##### إشارات التحذير في رسم المواءمة

| ما تراه | ما يعنيه |
|---|---|
| حد في منتصف حرف متحرك ثابت | الحد خاطئ، ويتعلّم النموذج مدة غير صحيحة. |
| ظل وقفة فوق توافقيات مضيئة | كلام صُنّف كسكون. |
| صوت واحد أوسع كثيرًا من جيرانه | `overlong_phone`، وغالبًا يكون مدًّا من النموذج المعلّم أو ترددًا. |
| حدّة صوت منقّطة فوق حرف متحرك طويل | فقد المتتبّع الصوتية. إذا تكرر، فقد تخرج الحروف المتحركة كهمس. |
| أصوات كثيرة مدتها إطار واحد على التوالي | استسلمت أداة المواءمة وحشرت الرموز معًا، وهي مواءمة ضعيفة. |
| الملصقات لا تطابق الصوت إطلاقًا | النص والصوت لا يتطابقان، وهو خطأ من النموذج المعلّم فات الفرز. |

#### مزيج المجموعة

تُبنى المجموعة بنسب ثابتة في `docs/experiments.md`، تحت عنوان "Generality". احتوى نص v1 على 6,149 جملة من
ClArTTS و1,327 قالبًا للأرقام والتواريخ والهواتف، إضافة إلى الجمل المكتوبة. وكان نحو 80% من النص كتبًا
كلاسيكية. تطلب المراجعة أن يكون نحو 50% من النص محادثيا للشخصية الافتراضية. تضيف التجربة سرد الدروس من الصف الأول
إلى الثاني عشر، مع مصطلحات لاتينية.

##### المصطلحات اللاتينية الآن

في v1، كان يمكن أن يختفي النص اللاتيني غير المدعوم من `phonemize()` دون خطأ. لم تعد هذه هي الصورة الكاملة.

تُسوّي `text.py` الحالي الكلمات اللاتينية المعروفة عبر `LEXICON`، وتهجئ الاختصارات الرأسمالية القصيرة غير المعروفة
بأسماء الحروف العربية، وتتعامل مع الصيغ والرموز مثل `H2O` و`CPU` و`SV1024`. أما الكلمات اللاتينية الأخرى غير
المعروفة، بما فيها الكلمات بحروف صغيرة خارج المعجم، فتُتخطى وتُعاد في `Phonemized.unknown`.

يطبع `infer.py` تحذيرًا يسرد الكلمات المتخطاة. وتفشل بوابات الإصدار أيضًا عند تخطي مصطلح لاتيني، باستثناء حالة
تقييم مجهولة عمدًا. لا تزال مصطلحات العميل بحاجة إلى تغطية في المعجم وإلى اختبارات. فالقاعدة التي تتعامل مع
الاختصارات الشائعة لا تثبت أن اسم منتج جديد سيُقرأ قراءة صحيحة.

#### التسريب

يرفض `check_leakage()` في `train.py` جملة تحقق توجد أيضًا في التدريب، بأي صوت. يستخدم الفحص `text_hash`. جملتان
تختلفان بحركة تشكيل واحدة لهما بصمتان مختلفتان، لذلك قد يظل تكرار شبه مطابق تسريبًا. أبعد جمل التحقق عن جمل
التدريب، لا تجعلها مختلفة فقط.

#### إلى أين تذهب بعد ذلك

- يشرح الدرس التاسع أرقام التقييم.
- الدرس العاشر هو دليل الأعطال.

#### المفاهيم التي يجب تذكرها

##### Data ceiling

> **سقف البيانات.** ينسخ النموذج المتعلّم الصغير توقيت النموذج المعلّم وأخطاءه وعاداته الصوتية. تحسّن البيانات يرفع السقف قبل أن يساعد تغيير بنية النموذج.

*المفهوم كما تستخدمه الدرس 8*

##### Provenance and hidden defaults

> **أصل البيانات والافتراضيات الخفية.** سجّل النموذج المعلّم والمرجع وقاعدة المدة والبذرة وإعدادات أخذ العينات لكل مقطع. نجت علة وتيرة SILMA لأن قرارًا خفيًا في عدد الأحرف لم يخضع للقياس.

*المفهوم كما تستخدمه الدرس 8*

##### Screening and selection bias

> **الفرز وانحياز الاختيار.** تغيّر البوابة المجموعة التي تقبلها، لا الأخطاء التي تزيلها فقط. قد يجعل مفردات Whisper بوابة WER الصارمة تفضل الكلمات المألوفة.

*المفهوم كما تستخدمه الدرس 8*

##### Features versus annotations

> **السمات مقابل الوسوم الصوتية.** يقرأ التحضير الصوتي النص للهوية وفحص التسريب وحفظ الأصل، لكنه لا يحوّله إلى أصوات لغوية. تعيش ملصقات النص والمدد في طبقة من الوسوم الصوتية مستقلة ومحددة الإصدار.

*المفهوم كما تستخدمه الدرس 8*

##### Forced-alignment invariants

> **ثوابت المواءمة القسرية.** يثبت النص ترتيب الأصوات اللغوية بينما يبحث CTC عن التوقيت، ويجب أن تغطي المدد النهائية كل إطار صوتي بدقة. تكشف فحوص الحدود وتقارير الرفض مواضع ضعف هذه التوقيتات.

*المفهوم كما تستخدمه الدرس 8*

##### Leakage

> **التسريب.** يكتشف تطابق `text_hash` الدقيق الجمل المكررة بين الأصوات، لكن تغيير حركة تشكيل واحدة ينشئ بصمة جديدة. أبعد التكرارات شبه المطابقة عن التحقق أيضًا.

*المفهوم كما تستخدمه الدرس 8*

##### Latin coverage

> **تغطية النص اللاتيني.** للمصطلحات المعروفة والاختصارات والصيغ والرموز قواعد تسوية، بينما تُبلّغ الكلمات المجهولة كمتخطاة. لا يزال مفردات العميل بحاجة إلى مداخل صريحة في المعجم وإلى اختبارات استماع.

*المفهوم كما تستخدمه الدرس 8*
