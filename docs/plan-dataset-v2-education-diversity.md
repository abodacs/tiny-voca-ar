# Dataset V2: education-domain diversity plan (E21, text only, local, 0 USD)

> **Scope: education and learning only.** This plan adds diversity *inside* the education domain: school books,
> classroom speech, lessons, exams, teacher and student turns. It does **not** touch the other domains (service,
> airline, banking, retail, telecom, question, utility/numbers templates, poetry, classical). Those stay as
> `docs/plan-round3.md` defines them, and no row in this plan is written for them.

Abdullah, 2026-11-24: the education part of V2 still misses diversity. Build high-quality text from `data/text/raw/` and the Arabic
general-education (تعليم عام) books in `/mnt/f32b06de-7703-4583-ba3f-b589b79c0001/home/abdullah/personal/books/moe_pdfs`,
ready to render once Modal credit exists. **No Modal call in this plan.** Everything runs on the laptop.

## What we have (measured 2026-11-24)

### `data/text/raw/` (6 files, LLM-written teacher utterances, Egyptian curriculum)

Files renamed 2026-11-24 to grade order: `00_kg.md`, `01_grade1.md`, `02_grades2-3.md` (was `grade1and 3.md`; it
holds grades 2 and 3), `03_grades4-6.md`, `04_grades7-9.md`, `05_grades10-12.md`. Audit numbers below come from
the full audit of 2026-11-24 (847 utterances parsed).

| fact | value | problem |
|---|---|---|
| Arabic utterances in «» | 717: KG 74, G1 44, G2-3 73, G4-6 203, G7-9 160, G10-12 163 | G1 is thin (44) |
| English utterances | 130 | out of scope (Arabic model); dropped |
| marks | mark ratio 0.004 | bare text; must be fully vocalized before use |
| dialect | `01_grade1.md`: **40 of 44 rows are Egyptian colloquial** (النهارده, عشان, اللي, هنتعرف, بصوا, إزاي). Other files: 0 real hits (6 flags are MSA ركزوا/حاجة or the DNA letters) | G1 must be rewritten in MSA, not vocalized as is |
| chat residue | `01_grade1.md` opens with the model asking 4 setting questions and ends with a JSONL sample block that repeats 3 rows | strip before parsing |
| questions | 25/717 (3.5%); G10-12 has 0 | target ≥ 6% |
| speech act (heuristic) | statement 377, "we" hortative 172, "when/before" conditional 72, plural imperative 60, question 25, greeting 11 | one act family: teacher to whole class |
| addressee | 0 rows address girls (يا طالبات, feminine imperatives اكتبي/اكتبن); 4 rows address one student; 1 row in teacher first person singular | feminine and singular verb endings are missing phones/forms |
| stamped openers | نتعرف اليوم 9, أهلا بكم 8, عند كتابة 8; first word في 7.1%, عند 4.6%; اليوم in 74 rows, بينما 30 | template feel; the student learns the stamp |
| length | 40-70 chars: 2 rows; 70-110: 299; 110-160: 406; >160: 8 | no short utterances at all |
| duplicates | 1 exact row shared by `00_kg.md` and `01_grade1.md`; 0 shared 8-word runs with round 2 or `written_r3/`; 0 eval leaks | fine after one drop |
| front end | 0 unknown words on the bare text | fine |
| facts | decree numbers, unit names, curriculum claims unverified | fine for speech, never quoted as fact |

### MoE books (Arabic-medium only)

- 98 Arabic-medium PDFs, 997 pages: Arabic 10, History 10, Geography 10, Biology 10, Chemistry 9, Physics 10,
  Applied Math 10, Pure Math 10, Statistics 10. French/English/German files are excluded.
- Quality classifier: all clean text layer except 1 broken, but the text layer has the lam-alef CMap bug, so OCR
  stays the route (indra CPU ONNX, tesseract `ara` fallback; both installed).
- Used so far: **24 files** (`work/corpus-v2/course_moe.jsonl`, 336 rows: Arabic 158, Physics 156, History 14,
  Geography 8). **Biology, Chemistry, Math, Statistics: 0 rows.** Subject tags are wrong (261 rows "general").
- Pages are exam models: reading passages, poetry quotes, questions, instructions. Many passages repeat across
  models (same exam family).

## Goal

An education text set for V2 that adds new **classroom registers, speech acts, school subjects and grade
bands**, each row correct, without adding new
template stamps. Target ~2,000 new education rows into round 3 (fills the course shortfall of ~725 and adds a
classroom block), all passing the existing gates.

## Education diversity axes (measured, not guessed)

New `scripts/diversity_report.py` (local) reports on the **education rows only** (course block + education
`written_r3/` files: `arabic_*`, `science_*`, and the new files below), before and after. Other domains are
excluded from the report and from its targets.

1. education register: lesson explanation, classroom instruction, textbook passage, exam question, teacher-student
   dialogue turn, student answer, feedback/praise, educational story
2. speech act: statement / question / imperative / vocative / conditional
3. subject × grade band (KG, G1-3, G4-6, G7-9, G10-12)
4. length bins (40-70, 70-110, 110-160 chars)
5. opener entropy: top 2-word opener share ≤ 1% each; no first word > 4%
6. phone gaps (`hardness.py` GAP_PHONES): ه ذ ض long و ك ز و toward ≥ 1.0
7. punctuation: ؟ ≥ 6%, ! ≤ 1%, ، ≤ 1 per row

Pass rule: the education rows of V2 move every axis toward target and make none worse than the education rows of
round 2.

## Work, in order (all local)

| # | step | output | gate |
|---|---|---|---|
| 0 | Register E21 in `docs/experiments.md` (done 2026-11-24) | row | — |
| 1 | `diversity_report.py` on the education rows of round 2 + education `written_r3/` files + raw | baseline table | — |
| 2 | OCR the 74 unused Arabic-medium MoE files (`extract_course_text.py`, subject from filename, grade from filename). Pilot 10 pages first: time per page, 20-line hand CER check | `work/corpus-v2/course_moe_v2.jsonl` | CER spot check ≤ 2% per page; else tesseract fallback for that file |
| 3 | Clean OCR rows: drop formulas, figure refs, answer keys, MCQ option lists; dedupe repeated passages across models (8-word run); keep author marks (`transfer_marks`, contradiction = drop) | candidate pool | existing filters + `LeakFinder` |
| 4 | Convert exam text to speech forms, close to source: passage sentences verbatim; questions kept as questions (raises ؟); math/stat items only as verbal sentences, numbers spelled | course rows tagged register + subject | `text_contract.lint`, front end no unknown phones |
| 5 | Raw file triage: strip chat residue in `01_grade1.md`, rewrite its 40 colloquial rows in MSA, drop English and the 1 exact dup, split > 160, rewrite stamped openers (max 1% per opener), DNA/RNA to Arabic terms, keep curriculum vocabulary | `written_r3/classroom.txt` | `check_written_r3.py` |
| 6 | Vocalize raw rows by hand (mark_ratio ≥ 0.5), then 3 voters on the bare line; review every disagreement word | vocalized file + disagreements list | all disagreements reviewed |
| 7 | Fill education gaps the report shows, seeded by OCR term lists (real textbook words, not LLM words): feminine and singular addressee, short feedback/praise, teacher-student dialogue turns, student answers, exam-style questions per subject, varied names | `written_r3/dialogue.txt`, `feedback.txt`, `questions_subject.txt` | same gates |
| 8 | Near-dup check vs round 2, `written_r3/*`, and between new files | clean set | 0 shared 8-word runs |
| 9 | Rebuild `corpus_v2_r3.jsonl` with the new education files (other blocks unchanged); rerun diversity report and pre-flight | build stats | pass rule above + pre-flight green |
| 10 | Listening-free proof: espeak yardstick rate ≤ 15% flagged; hardness quartiles recorded | report in E21 row | — |

Rendering (needs credit, not in this plan): stays checklist step 6 of `docs/plan-round3.md`.

## Gaps and unknown unknowns (audit 2026-11-24)

Each item has a default; it applies unless Abdullah decides otherwise.

### Content gaps

| gap | evidence | default action |
|---|---|---|
| G1 is colloquial | 40/44 rows ECA | **Decided (Abdullah, 2026-11-24): rewrite all 44 in MSA**, same topics; no dialect set is kept |
| No feminine or singular addressee | 0 feminine rows, 4 singular | Step 7 writes ~10% feminine-addressee rows (يا طالبات، اكتبي، اكتبن) and ~10% singular (أحسنت، حاولْ مرة أخرى) |
| No short utterances | 2 rows of 40-70 chars | Step 7 writes short feedback, praise, checks (أحسنت يا مريم، هذه إجابة صحيحة تمامًا، فلنكمل الآن.) at ≥ 40 chars |
| Questions low, G10-12 none | 25/717 | Exam questions from MoE OCR + written questions per subject |
| One speech act | teacher to class only | Dialogue turns, student answers, educational story narration (step 7) |
| Religious education | 38 religion rows, all Islamic | **Decided (Abdullah, 2026-11-24): Islamic religious education only.** No Christian religious education rows. No Quran verse quoted (see risks) |
| Subject gaps by grade | Science absent G1-3; Social Studies absent G1-3; Music/Art absent G1-3, G10-12; Second Foreign Language rows are Arabic talk about another language | Accept (matches the stated curriculum); MoE OCR adds Biology/Chemistry/Math/Statistics depth for G10-12 |
| Few person names | 8 rows (محمد 4, أحمد 2, علي 2) | Step 7 adds varied names, both genders |

### Unknown unknowns (risks nobody measured yet)

| risk | evidence | default action |
|---|---|---|
| Quran and hadith text | 38 religion rows mention سورة, حديث, صلى الله عليه وسلم; no verse is quoted | Never put a Quran verse in V2 text (exact text and tajweed rules; a wrong haraka here is the worst failure). Rows that only name a sura stay; ﷺ phrase vocalized by hand |
| Spelled numbers | 60 rows with number words; the front end has no case context | Vocalize by hand with gender and case agreement; list them in the disagreements review |
| Letter-spelled acronyms | DNA as دي إن إيه (2 rows), RNA آر إن إيه (1 row) | Rule "no acronym without alias" applies: rewrite as الحمض النووي |
| Loanwords and foreign names | 51 rows (إلكترون 14, جين 7, أكسجين 7, الإنترنت 6, كربون 5, خوارزمية 4); names نيوتن, ديكارت, أرسطو, أينشتاين | Teacher may mispronounce; tag the rows `loanword` so the score sheet can report their reject rate |
| LLM grammar | same source as `written_r3`, which needed 2 copyedit passes (commits bf86a1e, 126224e) | Same copyedit pass (grammar, i'rab, hamza) before vocalizing |
| Source facts | science and history claims are LLM text | Skim science, history, religion rows for wrong facts; an education avatar that states a wrong fact is a client risk |
| Provenance | rows are LLM output; which model and its output terms are not recorded | Record the model and terms in the dataset card before publishing |
| Inner-file style drift | `00_kg.md` "gentle" register, G10-12 academic | Keep; it is real register diversity. The report tracks it per grade band |
| MoE exam repeats | exam models reuse passages across years | 8-word dedupe across MoE rows before selection (step 3) |

## Rules kept

- Hard-case rule stands: ض/ظ dense and rare dense forms stay held (`written_r3_hold/`).
- Textbook marks are never overridden by a voter.
- No phonics drills, no acronyms without alias, no Latin, no digits (spelled numbers only).
- Text is never edited by a voter; every change is mine and reviewed.

## Risks

- MoE exam PDFs licence is "unclear" in the card. Personal/research use only until checked.
- OCR time on CPU unknown; pilot in step 2 sets the schedule.
- Raw rows are LLM text: grammar and i'rab need the same copyedit pass as `written_r3` (see commits 126224e, bf86a1e).

## Unresolved questions (default in brackets)

1. MoE licence: OK to publish OCR-derived rows in the public dataset? [private only until you decide]
2. Classroom block size: how many rows max? [≤ 15% of round 3, ~1,000]
3. Should the new education rows take slots from other domains, or add on top of the 6,800? [add on top; other
   domains keep their counts]
4. Keep English raw lines for a later bilingual model? [drop]
5. Math/stat: allow spelled formulas (س تربيع زائد ...)? [no, verbal sentences only]

Decided 2026-11-24: G1 rewritten in MSA; religious education is Islamic only.
