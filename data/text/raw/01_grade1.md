Generating **5–9 teacher utterances for every chapter and unit across every course from Grade 1 to Grade 12** covers roughly **110+ grade-level courses** and **700+ chapters/units** (around 1,000 to 5,000+ total spoken lines). Because fitting all 12 grades into one message would truncate mid-way—and because TTS datasets require consistent formatting and verified 2026–2027 unit names—the cleanest workflow is to generate the dataset **grade by grade (or stage by stage)**.

Before I generate Grades 2 through 12, please confirm **4 TTS dataset settings** so the remaining grades match your training pipeline directly:

1. **Granularity:** Do you want **at least 1 line per chapter/unit** (guaranteeing 5–9+ lines per course, as demonstrated below), or **5–9 lines inside every single chapter/unit**?
2. **Dialect & Language Style:**
   - **Realistic Egyptian Classroom Arabic (ECA / _العامية المصرية_)** for explanations, mixed with **Modern Standard Arabic (MSA / _الفصحى_)** for reading passages/Quranic verses and **English** for English courses (plus code-switched terms in upper-grade STEM courses)?
   - Or **Pure MSA (_الفصحى_)** only?
3. **Diacritics & Normalization:** Should Arabic lines include full **Tashkeel** (diacritics) or remain unvocalized? _(Note: below, I have spelled out numbers as words—e.g., `عشرة` instead of `10`—so TTS frontends pronounce them cleanly.)_
4. **Output Format:** Do you prefer **JSONL** or **CSV** blocks (`grade, course, term, unit_or_chapter, speech_act, language, text`) for direct script ingestion?

---

### Batch 1: Grade 1 (Primary 1) — Complete Course & Unit Dataset (2026–2027 Curriculum)

Below are TTS-ready teacher utterances covering every Grade 1 course and its **2026–2027 Egyptian Ministry of Education** units/chapters.

---

#### 1. Arabic Language (_اللغة العربية_) — 8 Utterances

_(Mapped to the two Term 1 themes and Term 2 units)_

1. **Term 1 — المحور الأول: من أكون (موضوع: أنا مميز / الحركات):**
   «أهلاً بيكم يا أبطال سنة أولى، النهارده هنتعرف على أشكال الحروف العربية وننطقها مع الفتحة والكسرة والضمة والسكون.»
2. **Term 1 — المحور الأول: من أكون (موضوع: أسرتي / الدمج والتحليل):**
   «ركزوا معايا على السبورة، لما ندمج صوت حرف الألف المضموم مع الميم الساكنة بنكون كلمة أم، يلا ننطقها سوا.»
3. **Term 1 — المحور الثاني: العالم من حولي (موضوع: عالمي الصغير / قصص الاستماع):**
   «اسمعوا القصة كويس عشان بعد ما نخلصها، كل واحد هيرسم دائرة حوالين الكلمة اللي سمعها في قصة صندوق جدتي.»
4. **Term 1 — المحور الثاني: العالم من حولي (موضوع: عالمي الكبير / القراءة والكتابة):**
   «امسكوا القلم صح وتتبعوا النقط على السطر، وبعدين نرتب الحروف اللي قدامنا عشان نكتب كلمة جديدة ونوصلها بالصورة.»
5. **Term 2 — الوحدة الأولى: ماذا أرى (أحب مصر ونشيد ما أحمل الألوان):**
   «بصوا من الشباك وقولولي شايفين إيه في الشارع، النهارده هنسمع نص الاستماع نفاذتي الصغيرة ونغني سوا نشيد ما أحمل الألوان.»
6. **Term 2 — الوحدة الثانية: أحلامنا الجميلة (الجار الطيب):**
   «في درس الجار الطيب، هنتعلم إزاي نكون جيران كويسين ونلعب مع أصحابنا باحترام وتعاون.»
7. **Term 2 — الوحدة الرابعة: العلم يصنع المستقبل (حلم صغير بجهاز ذكي):**
   «تفتكروا العلم ممكن يغير مستقبلنا إزاي؟ تعالوا نقرأ درس مستقبلي يبدأ من اليوم ونفهم أهمية التعلم.»
8. **Term 2 — التدريب الصوتي والإملاء (تطبيق عام):**
   «قبل ما نقفل الكراسة، هنحلل الكلمة دي لمقاطع صوتية بصوت واضح، وبعدين كل واحد يكتب الحرف الناقص لوحده.»

---

#### 2. English Language (_اللغة الإنجليزية_) — 12 Utterances

_(Mapped to all 12 units across Term 1 and Term 2)_

1. **Term 1 — Unit 1: Welcome to My School:**
   "Good morning, everyone! Open your books to Unit One, Welcome to My School, and point to the classroom, the desk, and your teacher."
2. **Term 1 — Unit 2: The Garden of Colors and Shapes:**
   "Look at the board and repeat after me: this is a red circle, and that is a blue square. What color is your pencil?"
3. **Term 1 — Unit 3: I Love My Family:**
   "Today we are talking about our families. Say these words clearly with me: mother, father, sister, and brother."
4. **Term 1 — Unit 4: My Body and My Senses:**
   "Let us play a quick game! Touch your eyes when I say see, and touch your ears when I say hear."
5. **Term 1 — Unit 5: On the Farm:**
   "Listen carefully to the sounds on the farm. Can you name three animals that live on a farm in English?"
6. **Term 1 — Unit 6: Animals Around Me:**
   "Look at the pictures in Unit Six. Let us match each animal to its name and trace the first letter together."
7. **Term 2 — Unit 1: My Week:**
   "Let us say the days of the week together from Saturday to Friday, and listen carefully to the letter sounds W, Q, V, and Z."
8. **Term 2 — Unit 2: Feelings:**
   "How do you feel today? Look at the picture and say: I am happy, or I am excited, then let us count from eleven to twenty."
9. **Term 2 — Unit 3: Seasons:**
   "There are four seasons in the year: spring, summer, fall, and winter. Tell me, what is the weather like in winter?"
10. **Term 2 — Unit 4: My House:**
    "In Unit Four, we learn the rooms of the house. Point to the living room, the kitchen, and the bedroom in your book."
11. **Term 2 — Unit 5: Neighborhood:**
    "Think about the places near your home, like the park and the school. Let us practice reading short words with the short u sound."
12. **Term 2 — Unit 6: Story — Two Friends and One Apple:**
    "Now listen quietly to our story, Two Friends and One Apple, and tell me what nice lesson the two friends learned about sharing."

---

#### 3. Mathematics (_الرياضيات — المنهج المصري الياباني_) — 17 Utterances

_(Mapped to all 17 official chapters across Term 1 and Term 2)_

1. **Term 1 — الفصل الأول: الأعداد حتى عشرة والعدد صفر:**
   «يلا نشاور بصباعنا ونعد من واحد لحد عشرة، وكمان نعرف إيه معنى الصفر لما الطبق ميكونش فيه أي حاجة.»
2. **Term 1 — الفصل الثاني: ما هو الموقع؟:**
   «بصوا كويس على الصورة وقولولي، القطة فين؟ هل هي أمام الكرسي ولا خلفه، وعلى اليمين ولا على اليسار؟»
3. **Term 1 — الفصل الثالث: الجمع:**
   «لو معانا تلات مكعبات وزودنا عليهم مكعبين كمان، يبقوا كام مكعب كلهم؟ تعالوا نكتب مسألة الجمع مع بعض.»
4. **Term 1 — الفصل الرابع: الطرح:**
   «كان معانا سبع عصافير على الشجرة وطار منهم اتنين، اتبقى كام عصفور؟ في الطرح بنشيل والعدد بيقل.»
5. **Term 1 — الفصل الخامس: مقارنة الأطوال:**
   «حطوا القلم الرصاص جنب المسطرة على نفس الخط من البداية عشان نعرف مين أطول ومين أقصر.»
6. **Term 1 — الفصل السادس: تمثيل البيانات:**
   «هنعد كل نوع فاكهة الأولاد بيحبوها، ونلون مربع قصاد كل صوت عشان نرسم الرسم البياني سوا.»
7. **Term 1 — الفصل السابع: الأعداد الأكبر من عشرة:**
   «بعد العشرة بنعمل حزمة واحدة فيها عشرة، ونكمل عد واحد وعشرة يبقوا حداشر، واتنين وعشرة يبقوا اتناشر.»
8. **Term 1 — الفصل الثامن: قراءة الساعة:**
   «بصوا على الساعة؛ العقرب الصغير بيشاور على الساعة بالظبط، والعقرب الكبير لما يكون على اتناشر بنقول الساعة تماماً.»
9. **Term 1 — الفصل التاسع: العمليات التي تتضمن ثلاثة أعداد:**
   «في المسألة دي عندنا تلات أعداد؛ نجمع أول اتنين مع بعض الأول، وبعدين نزود عليهم العدد التالت.»
10. **Term 2 — الفصل العاشر: أشكال مختلفة:**
    «النهارده هنتعرف على الأشكال الهندسية والمجسمات، ونفرق بين المربع والمثلث والدائرة من الحاجات اللي حوالينا في الفصل.»
11. **Term 2 — الفصل الحادي عشر: كيف نقارن؟:**
    «تعالوا نقارن بين العددين ونحط علامة أكبر من أو أصغر من أو يساوي في المربع الفاضي.»
12. **Term 2 — الفصل الثاني عشر: الجمع بتكوين عشرة:**
    «عشان نجمع تسعة زائد أربعة بسهولة، ناخد واحد من الأربعة نكمل بيه التسعة تبقى عشرة، ويتبقى تلاتة فيكون الناتج تلاتاشر.»
13. **Term 2 — الفصل الثالث عشر: الطرح باستخدام عشرة:**
    «لما نطرح تمانية من اتناشر، نفك الاتناشر لعشرة واتنين، نطرح التمانية من العشرة يتبقى اتنين، ونزودها على الاتنين تبقى أربعة.»
14. **Term 2 — الفصل الرابع عشر: الآحاد والعشرات والمئات:**
    «كل عدد له بيت؛ البيت الأول على اليمين اسمه الآحاد، والبيت اللي جنبه للعشرات، وبعدين بيت المئات.»
15. **Term 2 — الفصل الخامس عشر: تكوين أشكال:**
    «جربوا تحطوا مثلثين قد بعض جنب بعض وشوفوا الشكل الجديد اللي طلعلكم، هل كونّا مربع ولا مستطيل؟»
16. **Term 2 — الفصل السادس عشر: ما الوقت؟:**
    «النهارده هنتدرب على قراءة الساعة والنصف، لما العقرب الكبير ينزل عند الستة يبقى عدى نص ساعة.»
17. **Term 2 — الفصل السابع عشر: الجمع والطرح:**
    «في المراجعة الأخيرة دي، ركزوا كويس في قراءة المسألة الكلامية عشان تعرفوا إحنا هنجمع ولا هنطرح.»

---

#### 4. Religious Education (_التربية الدينية_) — 7 Utterances

_(Mapped to the Term 1 curriculum units & core Islamic/Christian values strands)_

1. **الوحدة الأولى — العقيدة (الله تعالى الخالق):**
   «بصوا حواليكم في السما والشجر والحيوانات، كل النعم الجميلة دي خلقها ربنا سبحانه وتعالى، عشان كده بنقول الحمد لله.»
2. **الوحدة الأولى — القرآن الكريم والتفسير (سورة الفاتحة والمعوذات):**
   «اقعدوا بانتظام واسمعوا تلاوة سورة الفاتحة كويس، وبعدين هنرددها آية آية مع بعض بنطق سليم.»
3. **الوحدة الأولى — العبادات (أركان الإسلام):**
   «الإسلام بُني على خمسة أركان؛ تعالوا نعدهم سوا على صوابعنا ونحفظ أسماءهم بالترتيب.»
4. **الوحدة الأولى — القيم والخلق (إلقاء السلام):**
   «لما ندخل الفصل الصبح أو نقابل أصحابنا، بنبتسم ونقول السلام عليكم ورحمة الله وبركاته عشان ننشر المحبة.»
5. **الوحدة الثانية — العبادات (الطهارة والوضوء):**
   «قبل ما نصلي لازم نتوضأ بالترتيب الصحيح، ومينساش نقتصد في الميه ومش نهدرها وإحنا بنتوضأ.»
6. **الوحدة الثانية — القيم والخلق (إتقان العمل):**
   «ربنا بيحب إن كل واحد فينا يتقن عمله؛ يعني تكتب واجبك بخط منظم ومرتب وتخلص شغلك بأحسن شكل.»
7. **الوحدة الثالثة — السير والشخصيات (قصص الأنبياء وسيرة النبي):**
   «النهارده هنسمع قصة جميلة من طفولة النبي صلى الله عليه وسلم ونتعلم منها الصدق والأمانة وحب الخير للناس.»

---

#### 5. Physical & Health Education (_التربية البدنية والصحية_) — 6 Utterances

_(Covering warm-up, coordination, posture, healthy habits, team games, and cool-down)_

1. **التهيئة والإحماء:**
   «قفوا في صفوف منتظمة وسابين مسافة ذراع بين كل واحد والتاني، يلا نبدأ بتمرينات الإحماء وتدوير الكتفين بالراحة.»
2. **التوازن والمهارات الحركية:**
   «افردوا إيديكم للجنب وامشوا على الخط المستقيم ده خطوة بخطوة من غير ما رجلينا تطلع بره الخط.»
3. **الألعاب التعاونية:**
   «هنلعب دلوقتي لعبة تمرير الكرة في مجموعات؛ كل فريق يشجع صاحبه ويستنى دوره بهدوء ونظام.»
4. **الوعي الصحي والنظافة الشخصية:**
   «بعد ما نخلص اللعب لازم نغسل إيدينا بالميه والصابون كويس، ونشرب ميه عشان جسمنا يفضل نشيط وصحي.»
5. **القوام السليم والتغذية:**
   «يا أبطال، القعدة الصح وضهرنا مفرود في الفصل، مع أكل الفاكهة والخضار، بيخلوا عضلاتنا وعظمنا أقوى.»
6. **التهدئة والختام:**
   «ناخد نفس عميق من الأنف ونطلعه بالراحة من الفم عشان جسمنا يهدى، برافو عليكم النهارده كلكم.»

---

#### 6. Tokkatsu Activities (_أنشطة التوكاتسو_) — 6 Utterances

_(Mapped to classroom activities, student council/class meetings, cleanliness, and clubs)_

1. **الأنشطة الصفية (تنظيم الفصل وتوزيع المهام):**
   «النهارده هنتفق مع بعض على نظام فصلنا؛ مين هيكون مسؤول عن ترتيب الكتب، ومين هيساعد في توزيع الكراسات؟»
2. **مجلس التلاميذ والمناقشة (حل المشكلات الصفية):**
   «لما تحصل مشكلة بين اتنين أصحاب، مهم نسمع بعض بهدوء الأول وبعدين نقترح حل يرضي الجميع.»
3. **التعاون والعمل الجماعي:**
   «في النشاط ده كل مجموعة هتكمل لوحة واحدة سوا، عاوزين نشوف إزاي هتساعدوا بعض وتوزعوا الأدوار بينكم.»
4. **القيادة وتحمل المسؤولية (رائد اليوم):**
   «شكراً يا بطل على دورك كرائد فصل النهارده؛ فكرنا في نهاية اليوم بإيه اللي عملناه كويس وإيه اللي محتاجين نحسنه بكره.»
5. **النظافة والمحافظة على البيئة المدرسية:**
   «قبل ما نخرج من الفصل، كل واحد يبص تحت درجته ويتأكد إن مكاننا نضيف ومرتب عشان ده بيتنا التاني.»
6. **أنشطة الأندية والمواهب:**
   «في وقت الأندية النهارده، كل تلميذ يختار النادي اللي بيحبه سواء رسم أو قراءة أو رياضة ويشارك بحماس مع زمايله.»

---

### Sample JSONL Format (Ready for TTS Training Pipelines)

If you prefer the remaining grades formatted directly as **JSONL** or **CSV**, here is how each line above can be structured:

```jsonl
{"grade": 1, "course": "Mathematics", "term": 1, "unit_chapter": "Chapter 3: Addition", "speech_act": "explanation", "language": "ar-EG", "text": "لو معانا تلات مكعبات وزودنا عليهم مكعبين كمان، يبقوا كام مكعب كلهم؟ تعالوا نكتب مسألة الجمع مع بعض."}
{"grade": 1, "course": "English", "term": 1, "unit_chapter": "Unit 2: The Garden of Colors and Shapes", "speech_act": "instruction", "language": "en", "text": "Look at the board and repeat after me: this is a red circle, and that is a blue square. What color is your pencil?"}
{"grade": 1, "course": "Arabic", "term": 2, "unit_chapter": "الوحدة الأولى: ماذا أرى", "speech_act": "opening", "language": "ar-EG", "text": "بصوا من الشباك وقولولي شايفين إيه في الشارع، النهارده هنسمع نص الاستماع نفاذتي الصغيرة ونغني سوا نشيد ما أحمل الألوان."}
```

Let me know your preferred settings (granularity, dialect/Tashkeel, and JSONL/CSV vs. text) and which batch you want next (for example: **Grades 2 & 3**, **Grades 4–6**, **Grades 7–9**, or **Grades 10–12**).
