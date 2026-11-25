# Subject-name rows: ق / د / ص / ط ear-review index (2026-11-25)

Source: `data/text/written_r3/subjects.txt` — **1,066 fully vocalized MSA rows across all 41
academic-field categories** (one seed row + 25 batch-authored rows per category). Per-category
sources live in `work/subjects_parts/NN_*.txt`; `work/subjects_parts/merge.py` rebuilds the
file deterministically from the frozen 41-row `seed.txt`.

**Validation:** `check_written_r3.py` on all 18 vocalized `.txt` files reports 1,066 lines in
`subjects.txt`, 0 issues, 0 duplicate 8-word runs, 0 skeleton drift; `scan_text_quality.py
--strict` reports 0 hard hits (only 28 informational hamzat-wasl notes). A test build
(`--cap-per-file 250`) lands **1,066/1,066 subject rows** with 41 distinct `@subject` tags,
4 Latin-alias rows and 2 digit rows (`2026` → `أَلْفَيْنِ وَسِتَّةٍ وَعِشْرِينَ` in `spoken_text`).
Full suite: 235 tests OK.

**No Quran verse and no hadith text is quoted anywhere in the file.** Disciplines are only
named (التفسير، التجويد، القراءات، الحديث، الفقه). Three defects found in the merged batch were
fixed at source and re-merged: one cross-file 8-word repeat (Grammar_Nahw), one adjacent
repeated word (geology), one bare-اُ hamza (general_language).

## Three-person council pass (2026-11-25)

Every category was reviewed by **three independent agents**: a staff copy editor (grammar,
i'rab, hamza, shadda, vowels, agreement), a senior proofreader (typos, haraka, punctuation,
spelling, repeated words) and a subject-matter expert for that specific field (factual and
terminological accuracy). Inputs `work/subjects_review/in/NN_<category>.txt`; reports
`out/NN_<role>.json`; applier `work/subjects_review/apply.py`.

**Agreement rule:** a fix is applied only when **at least two of the three** reviewers propose
a replacement for the same row with equivalent text (tashkeel and punctuation normalized).
Single-reviewer findings and conflicting proposals are rejected and logged by `apply.py`.

Outcome: 156 proposals reviewed, **11 agreed fixes applied** (e.g. `يُقَيَّمَ` → `يُقَيِّمَ` in
machine_learning; `الْعَلَاقُ` → `الْعِمْلاقُ` in cosmology; `تُمَدُّ` → `تَمُدُّ` in nutrition;
`الأناضولِ` → `الأناضُولِ` in Islamic history; `تُرُويهِ` → `تَرْوِيهِ` in geology). One agreed
fix that removed a legitimate article-lam shadda (`الصُّيُورَةَ`) was reverted after the strict
scan caught it. Post-council validation is unchanged: 0 gate issues, 0 dup-8, 0 strict hard
hits, 1,066/1,066 rows in the test build, 235 tests OK.

## Sound inventory (all 1,066 rows)

| sound | rows | risk |
|---|---|---|
| ق qaf | 782 | teacher sometimes reads ق as ك. Score-sheet v3.3 ق line is **still unset**; `work/listen-qaf/` (40 blind 7003 clips + `key.json`) awaits Abdullah's ears. |
| د dal | 816 | the *plain* letter. The failure is the reverse: emphatic ض being heard as dal. **The held `written_r3_hold/dad.txt` is the ض/ظ set — untouched by this batch ("dal, not dad").** 211 rows contain ض beside د. |
| ص sad | 492 | heard as س ~74% of the time in the human audit (`scripts/audit_corpus_v2.py`). Compare teacher vs human, not absolute WER. |
| ط ta | 427 | plain counterpart of ظ; track ط>ت contrasts (`scripts/ab_report_v2.py`). 160 rows contain ظ. |

594 rows contain both ق and د; 21 rows have none of the four sounds. The seed row of each
category is its first row; line numbers in the earlier 41-row index still identify those
seeds, and the 25 following rows per category are the expansion.

## What to do

1. Ear-review the ق words first, using `work/listen-qaf/` as reference, and set the v3.3 ق
   line before any of these rows render. Default stands: **no ق line; ق-dense rows held**.
   This batch expands the held pool from 33 to 782 rows — a render-blocker until the decision.
2. For dal, listen to the 211 rows where ض sits next to د; the failure is ض collapsing to
   dal, not د itself. Rows with ظ (160) are a separate held concern (`dad.txt`).
3. ص and ط need teacher-vs-human contrast scores, not absolute WER, once audio exists.
4. If the ق decision is still open at build time, keep this file out of the render pool (or
   hold its ق-dense rows) rather than letting 782 risk rows into training.
5. The real rebuild must use `--cap-per-file 250+`; the default 30 would drop almost all of
   this batch. Nothing is committed yet.
