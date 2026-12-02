# Plan: read a whole book (E25)

**Goal.** The released model reads a book of 100 to 300 pages from start to end. A listener can follow it for
hours. Every word and number is correct.

**Books (chosen 2026-11-27).**

- **عالم المعرفة:** No. 340, **الصيف الطويل**, by Brian Fagan, translated by Dr. Mustafa Fahmy. It has 296 pages.
- **Grade 6:** **`Arabic_prim6_TR2.pdf`**. This is the Arabic-language student book for primary grade 6, term 2.
  It has 144 pages. Its path is `books/elearnningcontent/2026/Primary/Primary6/Term2/StudentBook/`.

**Status.** Planned. Text work is local and costs 0 USD. The model work waits for v2 (see Phase 3).

**Related files.**

- `docs/eval.md`: failure types F1 to F9, and the v2 baseline checklist.
- `docs/plan-round3.md`: the E23 long passages.
- `docs/archive/plan-corpus-v2.md`: the OCR route and the earlier use of both sources.

---

## What we know now (measured 2026-11-27)

### Grade 6 book (chosen)

- **File:** `Arabic_prim6_TR2.pdf`, 144 pages, term 2 only. Term 1 is not on the disk.
- **Content:** reading texts (for example, a trip to the Grand Egyptian Museum), poems, grammar, exercises and
  tables.
- **Its text layer already has full vowel marks.** The classifier measures 0.54 marks a letter, and gives the
  verdict "presentation".
  - This is the big advantage of this book: the publisher wrote the marks, not a diacritizer.
  - The layer is broken in a different way. Marks are cut away from their letters, and words are split across
    lines (`ف الْ ِم ْصر ِِّي`).
  - **The repo's reader cannot replace these marks** (see "PDF reader" below). indra 1.2.0 reads 97% of the
    letters on a page, but it puts in wrong marks and wrong letters: رِحْلَّةِ, الْفَقرَبِ, الْجِيرَةِ and
    حَنَّى for رِحْلَةٍ, بِالْقُرْبِ, الْجِيزَةِ and حَتَّى.
  - So the route for grade 6 is **text-layer repair** (NFKC, re-attach the marks, join the split words). indra is
    only the check for the letters and the word order.
- **Training overlap:** no file in `data/`, `scripts/` or `work/corpus-v2/*.jsonl` comes from this folder. Run
  `leak_check.py` all the same.
- The other grade 6 books were not chosen:
  - DERASAT (128 pages, presentation forms, no marks),
  - Math and Science (scans),
  - ICT (65 pages),
  - English.

### عالم المعرفة (chosen: 340 الصيف الطويل)

- **The PDF has only images, no text layer** (`Image2PDF`). OCR is the only route: the repo's reader (see below).
- **It is a translation of one author.** The prose is narrative climate history, with names, dates and places.
- **It gave no training rows.** The 9 books in `course_alam.jsonl` (270, 303, 311, 313, 317, 323, 325, 326, 444)
  are not used for testing.
- **Not chosen:**
  - 314 البحر والتاريخ is a collection of essays by many authors, with many Latin citations inside the Arabic
    text.
  - 336, 337, 341 and 342 are translations too.
  - 341 has two editors.
- **Where the copy comes from:** the pages of 314 and 340 carry a forum watermark (منتدى سور الأزبكية). This is
  not an NCCAL copy. Remove the watermark line in P1.2. It also adds to the rights question below.
- **Not chosen: the MoE exam books** (`books/moe_pdfs`). They are exam models of 3 to 36 pages. No file has 100
  to 300 pages.

### Book text code (general: nothing names a book)

| Part | What it does |
|---|---|
| `src/tiny_voca/book.py` | Pure functions, tested in `tests/test_book.py` (17 tests, made-up text only) |
| `layer_line`, `repair_layer` | Text layer: order and marks, for a publisher layer with tashkeel |
| `repeated_lines` | Running headers, footers and watermarks: lines that come back at the top or bottom of the pages, matched fuzzily, so OCR spelling differences do not matter |
| `clean_page` | Drops page numbers, glyph fragments (`noise_line`) and config `drop_lines`; footnote bodies go to notes; footnote references are removed |
| `paragraphs` | Joins wrapped lines. A short line that ends a sentence ends the paragraph. A paragraph goes on across a page break |
| `units` | Sentences, using the split that `infer.py` reads with. Each has an ID, a hash and flags; with an OCR reference, a sentence that has words the OCR reading lacks gets the flag `ocr_mismatch` |
| `scripts/book_text.py` | CLI: `extract` (route `auto`/`layer`/`ocr`, cached for each page) and `split` |
| `data/books/<id>.json` | One config for each book: `id`, `pdf`, `route`, `read_pages`, `drop_lines`, `cross_check`, `note` |

- **Route `auto`:**
  - it samples 5 pages spread through the book;
  - it uses the text layer when the layer carries tashkeel (≥ 0.3 marks a letter);
  - otherwise it uses OCR.

  A plain Arabic text layer is never trusted, because of the lam-alef bug.
- **Cross check:** for a text-layer book, each page is also read by OCR. The OCR reading checks the order and
  the spacing of the words, not the vowel marks.
- **Split, 2026-11-27, with no book-specific rules** (`drop_lines` is empty for both books):

  | Book | Pages | Sentences | Paragraphs | Flagged | Dropped |
  |---|---|---|---|---|---|
  | alam-340 | 21–22 | 30 | 6 | 0 | running headers (with OCR spellings "الميف", "العمر"), watermark on both pages, footnote reference (٢); 1 paragraph joined across the page break |
  | g6 | 10–11 | 20 | 8 | 7 | glyph fragments of the title; flagged: 4 lines with glued or misplaced words, and 3 OCR false alarms |

- **Generality check:** a third book with no config tuning (عالم المعرفة 343 العقل, pages 31–32, scratch run,
  not kept): route `auto` chose OCR, and both running headers and the watermark were dropped. It gave 36
  sentences with 0 flags.
- **Known limits:**
  - Headers need about 6 or more extracted pages to be found.
  - A paragraph break needs a short last line. A paragraph whose last line is full width is joined to the next
    one.
  - Grade 6 vocabulary lists and exercises come out as fragments. Leave them out through `read_pages`
    (decision 9).

- **Read pilot, 2026-11-27** (`scripts/book_read.py`, general like `book_text.py`):
  - v1, voice M2, speed 1.3, the same pages as the split;
  - `--allow-frontend-mismatch`, because v1 was trained before front end v4.

  | Book | Sentences | Audio | Machine tashkeel (CATT, not reviewed) | Speed on the laptop CPU |
  |---|---|---|---|---|
  | g6 | 20 | 3 min 19 s | 1 (a heading) | 72× real time |
  | alam-340 | 30 | 6 min 9 s | 30 (1 where CATT changed letters, so the raw output was read without punctuation) | 82× real time |

  - CATT errors seen at a glance: الجُلَيْدِيِّ for الجَلِيدِيِّ, كَمُضْخَةٍ for كَمِضَخَّةٍ. This is why the vowel-mark
    review in P1.4 is needed.
  - Output: `work/book/<id>/read-v1/`, with `index.html` to listen, `score_sheet.csv` for F1–F9, and `book.wav`.
  - **Ear (Abdullah):** F7 (buzz) is the most common fault, with a robotic sound.
  - **Measured on the 50 clips:**
    - pace 13.0 to 13.5 phones/s (median), inside the 11 to 15 band;
    - pitch movement 1.57 to 1.64 semitones (human ASC 1.73);
    - lead silence 0.0 s on every clip, which fails the release gate of 0.05 s;
    - spectral flatness about 0.000, so the buzz gate did not fire.

    So the robotic sound is not mainly pace or pitch range. It points to the buzz in voiced sound (the waveform
    head, `docs/training.md` §9), which no gate measures yet (`docs/eval.md`, F7).
  - For a book, hours of buzz are the main obstacle. **Decision (Abdullah, 2026-11-27): the buzz fix comes
    before v2 training** (decision 7 below). A buzz detector was found (`docs/eval.md`, F7). **No Modal for this
    work without Abdullah's go.**
- **Cutting rebuilt and a second tashkeel check added, 2026-11-27.** This is book-text work, not training.
  - **Cutting** (`book.book_sentences`, which `units` now uses):
    - no cut inside «» or brackets, or after a lone letter or a number;
    - an ellipsis followed by a conjunction (و ف ثم أو لكن بل حتى) is a pause, not an end, and is spoken as a
      comma (`reading_text`);
    - a sentence longer than 200 letters is cut at the clause mark nearest its middle (؛ first, then ، or :).
  - **Root cause of the wrong vowel marks** (محددة, سلمون, سنخمن, and the place names): the reader used **one**
    diacritizer (CATT), with no check. Its habits reached the voice:
    - a shadda with no vowel (مُحَدّدَة),
    - Arabic morphology applied to foreign names: case endings, a verb prefix (فَيُزِيرُ), a spurious shadda,
    - a wrong word form (الجُلَيْدِيِّ).
  - **Fix: a second check** (`book.vote_marks`, `mark_issues`, `quoted_names`; `scripts/book_read.py`):
    - CATT, rawi-v3 and flan-t5 vote on each word, compared as phones;
    - a word with no majority keeps CATT's form and is flagged `marks_split`. It is not guessed;
    - a shadda with no vowel is replaced by a voter's clean form that sounds the same, or else flagged;
    - a name in «» loses its case ending and is flagged `name_check`;
    - a noun after digits is flagged `number_case`;
    - publisher text (grade 6) is spoken as written, and a word that two voters read differently from the book
      is flagged `marks_suspect` (never replaced).
  - **Result on 340, pages 21–22 (30 sentences):**
    - CATT was outvoted on 21 words. The vote fixed مُحَدَّدَةٍ, الجَلِيدِيِّ, فِيزِيرْ, الأُورُوبِيِّ, تَنْضُجُ and
      جَيِّدًا;
    - 23 words have no majority (14 sentences): سنخمن, دوردوني, مضخة, تكنولوجيتهم and others;
    - some majorities are still wrong, where two voters share one mistake: عَالِمُ for عَالَمُ (context), سَلْمُون
      for سَلَمُون.
  - The vote narrows the human review to the words listed in `tashkeel_report.jsonl` (P1.4). It does not
    replace the review.
  - **Grade 6:** 8 of 22 sentences are flagged `marks_suspect`. Most of them are voter errors against correct
    publisher marks (هَيَّا, الْمُتْحَفِ). One is a real layer error (بِأَنَ for بِأَنْ).

### PDF reader

Use the reader that the repo already has: **`scripts/extract_course_text.py::ocr_file(pdf, first, last)`**.

- It runs **indra-ocr**, datalab's CPU ONNX model with an RTL recogniser, at 200 dpi, in logical order.
- If indra fails, it falls back to `pdftoppm` and `tesseract ara` by itself.
- Cache the raw page text as `scripts/ocr_moe_v2.py` does (one JSON line per page), so the cleaning can run again
  without the OCR.
- Do not add a second OCR tool.

**Version.** indra-ocr was upgraded from 1.1.2 to **1.2.0** on 2026-11-27 (`pip install -U indra-ocr`, the miniconda
base Python). No file in the repo pins the version. Record it with every OCR run.

**Retest, 1.1.2 against 1.2.0 (same pages, same code):**

| Page | 1.1.2 | 1.2.0 | Text layer |
|---|---|---|---|
| Grade 6, p. 10 | 93 letters (most of the page missed), marks broken | 622 letters, 0.74 marks a letter, many marks and some letters wrong | 643 letters, 532 marks, as the publisher wrote them |
| Grade 6, pp. 11 and 12 | not run | 836 and 591 letters (text layer: 838 and 627) | |
| 340, p. 20 | 1,543 letters, clean prose, 15.8 s | 1,544 letters, clean prose, 19.1 s; lost the hamza in المتأخر, and the dash in الكرو- مانيون | 16 letters (images only) |

These results come from 1 to 3 pages. P0.2 measures them on 10 pages.

- For grade 6, 1.2.0 is a large gain: it reads almost the whole page. Its marks still cannot be used.
- For 340, the two versions are about the same. 1.2.0 is slower: about 19 s a page on the laptop CPU, so about
  95 minutes for 296 pages.
- The E21 figure of 0.6 s a page does not hold for these pages.

### Size (estimate)

- **الصيف الطويل:** 296 pages. At about 250 to 300 words a page, that is 75,000 to 90,000 words, or about
  **10 hours** of audio at 130 words a minute. That is about 5,500 sentences.
- **Grade 6 book:** 144 pages. Its pages have less text (exercises, pictures), so perhaps 20,000 words, or about
  **2.5 hours** of audio. Measure it in P0.2.

### Rights

- The licence of both books is unclear: an NCCAL translation from a forum copy, and a ministry student book. Use
  them **for personal and research work only.**
  - **Do not upload** any book text or book audio to the Hub, public or private, until Abdullah clears it.
  - Keep everything in `work/book/`. Do not commit it.
- **Voice:** "Not cleared for client use" on the cards. The v2 narrators 7001 and 7003 are VoxCPM2 designed voices,
  not a cloned person. Whether that clears them for client use is Abdullah's call.
- **Quran verses:** a book can quote them.
  - Copy each verse from a trusted source that already has the marks.
  - Never let a diacritizer or a person write the marks.
  - Never generate a verse.

---

## Phase 0. Choose and check (local, 0 USD)

- [x] **P0.1 Choose the books.** 340 الصيف الطويل and `Arabic_prim6_TR2.pdf` (see above).
- [x] **P0.2 Text pilot, 10 pages from each book** (2026-11-27, `scripts/book_text.py extract`; output in
  `work/book/<id>/`: `pages.jsonl`, `report.json`, `check.md`).
  - **340, pages 20 to 29:** read with `ocr_file` (indra 1.2.0).
    - About 21 s a page (17 to 29 s), so about **1 h 45 min** for 296 pages.
    - 277 words a page, so about 80,000 words in the book.
    - Page 23 is a part title with almost no text.
    - Page 21, checked by eye against the page image: about 1 error in 330 words. The running header gave
      "الميف" for "الصيف". **The CER of the body text is well under 1%.**
    - Clean up in P1.2:
      - the forum watermark (on all 10 pages),
      - the running header,
      - the footnote marks `(*)`, `(٢)`: 9 in 10 pages,
      - Latin words: 3 (`Steppe/Tandra`),
      - numbers in Eastern digits (`١٨٠٠٠`): 13.
  - **Grade 6, pages 10 to 19:** the text layer, read with PyMuPDF and repaired by `repair_layer` and
    `layer_line`.
    - Page 10, checked by eye against the page image: the reading text matches the print, every vowel mark
      included, except for 1 line of 18. That line has 3 bad words: a missing space, and the mark of يَنْسَابَ
      and بِأَنْ moved by one letter.
    - **Fixed by rule:**
      - marks cut away from their letter,
      - marks wrapped to the start of a line,
      - the lam-alef ligature (األولى, الأَْدَوَاتُ, آلاَ فِ),
      - guillemets in visual order,
      - lines with a highlighted word, which come in visual order (1 to 24 lines a page are put back).
    - **Not fixed:** lines cut into one-glyph pieces. The script flags them as `fragmented`, 8 to 22 lines a
      page. Most are the decorated lesson titles and exercise tables. Some are lines of the reading text.
    - Bare-word agreement with indra is 0.31 to 0.70. That number mostly measures indra's letter errors
      (الجيرة, حنى, صحم), not errors in the layer. Do not use it as a gate.
    - The 99% mark gate is met on the lines that are not fragmented (page 10).
    - **Route: text layer.** In P1, each `fragmented` line of reading text is fixed by hand against the page,
      or the diacritizer is used for that line only.
    - Take the lesson titles from `StudentBook-toc/exports/toc_all_books.csv`. The layer gives nothing usable
      for them.
- [x] **P0.3 Overlap with training.**
  - 0 of 2,703 (340) and 0 of 1,736 (grade 6) 8-word runs are shared with `corpus_v2_r2`, `corpus_v2_r3` or
    `written_r3*`.
  - `leak_check.py` against the eval set: 0 hits in 510 lines.
  - Run both checks again on the whole book in P1.
- [x] **P0.4 Translation status.** 340 is a translation (Fagan, translated by Mustafa Fahmy). The grade 6 book is
  written in Arabic.

**Exit (met, 2026-11-27):** route chosen for each book (340: indra; grade 6: text layer and hand fixes of the
fragmented lines), CER ≤ 1% on the checked page, overlap 0. Checked by Claude on one page of each book. Abdullah's
20-line hand check (`check.md`) is still open.

## Phase 1. Make the book text (local, 0 USD)

Write every file to `work/book/<book-id>/`.

- [ ] **P1.1 Get the text of the whole book**, by the route chosen in P0.2. Save one file for each page, so you
  can check any page against the PDF.
- [ ] **P1.2 Clean the text.**
  - Remove page numbers, running headers and footers, the series front matter, the forum watermark (340), and the
    hyphens that split words across lines.
  - **Grade 6:** an exercise ("أكمل", "اختر", blanks, tables) is a decision (decision 9). Default: read the
    reading texts and poems, and skip the exercises.
  - Footnotes: decision 4. Default: move them to the end of the chapter.
  - Tables and figures: drop them, and write a one-line note for each one.
- [ ] **P1.3 Split the text** (`scripts/book_text.py split`). Split into paragraphs, then sentences. Each
  sentence gets:
  - an ID in the form `<book>-p<page>-g<paragraph>-s<sentence>` (for example `alam-340-p021-g02-s03`),
  - its text, a hash of the text, and any flags.

  Chapters come from the book's table of contents later. Done on 2 pages of each book on 2026-11-27 (see "Book
  text code" below).
- [ ] **P1.4 Add the vowel marks.**
  - **Grade 6:** keep the publisher's marks if P0.2 chose them. Run `scripts/diacritize.py` only as a check.
    Send each word where it disagrees with the publisher to a person. Do not change the publisher's marks
    automatically.
  - **340:** run `scripts/diacritize.py` (CATT and a second tool vote, and espeak checks the result).
  - Send every word where the tools disagree to a person for review.
  - Plan for this to be the slowest step. E21 found 1,363 disagreements in 676 rows, so expect thousands in a
    book.
  - For verses, use the rule in "Rights" above.
- [ ] **P1.5 Write out numbers and foreign words.**
  - Search for digits, `/`, `%`, Latin letters and dates.
  - Spell out by hand each case that falls in a known gap of the front end:
    - a Hijri date is read with a Gregorian month,
    - `24/7` is read as a date,
    - `1+1` is reordered,
    - numbers get no case endings.
- [ ] **P1.6 Run the text gates.** Run `scan_text_quality.py --strict` and `check_written_r3.py` on each chapter.
  Each must give 0 issues, or each issue must have a written reason.

**Exit:** the whole book has full vowel marks, has passed the gates, and is split into sentences with IDs.

## Phase 2. Make the book test set and the v1 baseline (local, 0 USD)

- [ ] **P2.1 Choose 3 chapters of about 10 minutes each:**
  - from 340: one narrative chapter,
  - from 340: one chapter with many names, dates and numbers,
  - from grade 6: one lesson (a reading text and its poem).
- [ ] **P2.2 Check every vowel mark in these 3 chapters by hand.** This text is the ground truth. In the grade 6
  lesson, check the publisher's marks against the printed page.
- [ ] **P2.3 Protect the test set.** Add these 3 chapters to the eval leak check, so that the corpus builder drops
  any training row that hits them.
- [ ] **P2.4 Score v1 on the 3 chapters.**
  1. Run the scripts (F1 to F9 in `docs/eval.md`).
  2. Listen to each chapter, all the way through.
  3. Label the faults.

  This is checklist item **B4** in `docs/eval.md`.
- [ ] **P2.5 Run the book checks on v1:**
  - the speaker similarity of the first minute against the last minute,
  - the pace over the whole chapter (plot it),
  - the WER of each sentence by its position in the chapter.

**Exit:** the v1 baseline numbers are recorded in the E25 row of `docs/experiments.md`.

## Phase 3. Make v2 able to read a book

These steps change the v2 data and the front end. Do them before v2 training.

- [x] **P3.1 Finish E23, the long passages.** Done: all 200 are written and are in the round-3 render input (2026-12-01). They teach the model how one sentence
  leads into the next.
- [ ] **P3.2 Give book prose a larger share** of the v2 text: modern prose, classical text, and dialogue in
  quotes. Do not take rows from the test books.
- [ ] **P3.3 Use more kinds of punctuation in the training text:** commas, colons, brackets, quotes and lists.
- [ ] **P3.4 Pausal forms (waqf) at commas** in the front end. At present they are only at a full stop.
- [ ] **P3.5 Choose the reading unit** (decision 5). Either one sentence at a time, as now, or chunks of up to
  32 s (`max_frames`). With chunks, the melody does not start again at each sentence.
- [ ] **P3.6 Choose the pause rule** between units (decision 6).
- [ ] **P3.7 Test that the same text gives the same audio.** Render one chapter twice with the same seed. The
  two results must be the same.
- [ ] **P3.8 Buzz** (`docs/training.md` §9). This is not scheduled. After hours of listening, even a
  little buzz is tiring. Decision 7.

## Phase 4. Train v2

- [ ] **P4.1** Start only when `docs/eval.md` checklist item G1 is ticked.
- [ ] **P4.2** Stop when the validation loss stops improving. With v1 it was flat after about 40k steps.

## Phase 5. Test v2 on the book test set

- [ ] **P5.1** Do P2.4 and P2.5 again with v2. Use the same commit, Whisper model and sheets.
- [ ] **P5.2** Listen for 30 minutes without stopping. Write down where you got tired, and why.
- [ ] **P5.3** Compare with the done rule below.

### Done rule (write it down before you hear v2)

These are the defaults. Abdullah sets the final numbers (decision 1).

| Check | Pass |
|---|---|
| S1 faults (wrong number, missing word, different voice) | 0 in the 3 chapters |
| Digits | all correct |
| WER for each sentence | ≤ 0.15. The WER must not rise toward the end of a chapter |
| Pace | 11 to 15 phones/s (7003: 13 to 20.5), in the first minute and the last minute |
| Voice | the last minute sounds like the same person as the first minute (by ear, and by speaker cosine) |
| Loudness | the same from start to end, ±3 dB |
| Ear | 30 minutes without wanting to stop |
| Better than v1 | fewer faults than the v1 baseline for each type, and no type worse |

## Phase 6. Produce the whole book

- [ ] **P6.1** Render one file for each sentence or chunk. Skip any that are already rendered, so you can resume
  a stopped run.
- [ ] **P6.2** Run the gates on each clip. A flagged clip gets a text fix or a new seed. **Never edit the audio.**
- [ ] **P6.3** Listen to:
  - every flagged clip,
  - 1 clip in 50,
  - the first and last minute of each chapter.

  If more than 30% of a chapter is flagged, stop and find the cause.
- [ ] **P6.4** Join the clips into chapter files.
  - Match the loudness: −23 to −18 dB RMS, peaks under −3 dB.
  - Output one M4B file with chapter marks.
  - Put "synthetic voice" in the metadata.
- [ ] **P6.5** Keep the result private in `work/book/`. Abdullah decides what happens next.

**Exit:** the whole book exists as audio. Its fault counts are in the E25 row.

---

## Cost

- Phases 0 to 3 and 5: local, 0 USD.
- Phase 4 is the v2 training. Its budget is in its own E-number.
- Phase 6 renders on the CPU. Whisper checks on 7 to 8 hours of audio are slow on the CPU. Measure the time on one
  chapter in P2.4 before you choose the CPU or Modal.

## Decisions waiting on Abdullah

Each item has a default. If he does not answer, use the default.

1. **The done numbers** (Phase 5 table). Default: as written.
2. **The test books.** Chosen: 340 الصيف الطويل and `Arabic_prim6_TR2.pdf`.
3. **Training rows that overlap with the test books.** Default: remove them from v2 training, so that the books
   stay whole.
4. **Footnotes.** Default: move them to the end of the chapter.
5. **The reading unit.** Default: chunks of up to 32 s, after E23 is finished. Until then, one sentence at a time.
6. **Pauses between units.** Default: no added silence. This follows the audio rule. Change it only after an A/B
   by ear.
7. **Buzz fix before production.** Decided (Abdullah, 2026-11-27): **before v2 training**.
8. **Rights.** Default: everything stays private and in `work/book/`. Nothing goes to the Hub. No client use.
9. **Grade 6 exercises.** Default: read the reading texts and poems, and skip the exercises and tables.
10. **Grade 6 term 1.** It is not on the disk. Default: term 2 only.
