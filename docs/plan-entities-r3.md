# Round 3 entity rows (E22, text only, local, 0 USD)

2026-11-24. This adds rows to round 3 (`data/text/written_r3`) that the round-3 prose leaves out
on purpose ("no digits, no Latin letters"): symbols, acronyms, dates (Gregorian and Hijri), times, loanwords,
numbers, money, stress and prosody. There are 100 rows per category (900 in all). About 13% of them, the hard cases,
are held in a separate file.

## Files

| File | Rows | What |
|---|---|---|
| `data/text/written_r3/symbols.tsv` | 86 | %, currency signs, @ . * # + × = ° & /, Arabic unit abbreviations |
| `data/text/written_r3/acronyms.tsv` | 88 | Latin acronyms, Arabic abbreviations (د. ص.ب إلخ), flight codes, H2O |
| `data/text/written_r3/dates.tsv` | 85 | numeric, ISO, day-month-year, Hijri, ranges, century |
| `data/text/written_r3/times.tsv` | 87 | 12 and 24 hour, durations, ranges, AM, GMT |
| `data/text/written_r3/loanwords.tsv` | 88 | English words in Latin letters and in Arabic script |
| `data/text/written_r3/numbers.tsv` | 88 | gender and case agreement, ordinals, fractions, phone |
| `data/text/written_r3/money.tsv` | 87 | currency words, signs, ISO codes, abbreviations, subunits (a dinar has 1000 fils) |
| `data/text/written_r3/stress.tsv` | 88 | length and gemination pairs, sun letters, hamza, proclitics, pausal forms |
| `data/text/written_r3/prosody.tsv` | 88 | question types, exclamation, vocative, list, aside, quote, condition, contrast, steps, announcements |
| `data/text/written_r3_hold/entities_hard.tsv` | 115 | the hard rows of every category: email, USSD codes, 24/7, سنة + feminine count, Hijri numeric dates, card expiry, ص/م, £ with pence, decimals and subunits, long vowels before a wasl alif, quotes and dashes, echo questions |

Columns: `id, category, domain, raw, spoken, keywords, note`.

- `raw`: the text as a client types it. It tests the front end (`normalize_text(raw)` should say `spoken`).
- `spoken`: fully vocalized MSA with full case endings. This is what the teacher reads and what the student learns.
- `keywords`: the words a listener must hear. `;` separates keywords and `|` separates the written forms one keyword
  can take (spoken form first, then digit or Latin forms an ASR may write).

The `.tsv` files are not read by `build_corpus_v2_r3.py`, which globs `*.txt` only. They go into the corpus only once
the decision below is made.

## Keyword rule for eval and probes (Abdullah, 2026-11-24)

Every clip is transcribed by **Whisper and Cohere**. A keyword counts as **missed only when neither transcript contains
any of its forms**. One recogniser hearing it is enough. Matching happens after `scoring_text`, on whole words. A form
may be joined to a proclitic (و ف ب ل ك), and transcript numerals are also tried digit by digit, for phone numbers and
codes. Code: `scripts/entity_rows.py` (`missed_keywords`, `heard`). Tests: `tests/test_entity_rows.py`.

Not built yet: the Cohere ASR call itself, and the wiring into the score stage and the probe. The repo has no Cohere
client today.

## Checks run (all local)

- `python3 scripts/check_written_r3.py` on all 900 `spoken` lines: 0 issues (length, vocalization, text contract, dialect
  words, 8-word duplicates). Three skeleton-drift warnings remain; they are date phrases (من ديسمبر عام ألفين وستة
  وعشرين) that recur by design. The gate skips دي (the letter D) when a letter name is next to it.
- `python3 scripts/entity_rows.py data/text/written_r3/*.tsv data/text/written_r3_hold/entities_hard.tsv`: 0 row
  problems. Every keyword is heard in its own `spoken` text, and no `spoken` line has digits or Latin letters.
- Full suite: 235 tests OK (`PYTHONPATH=src python3 -m unittest discover -s tests`).

## Front end: gaps found, then fixed at the root (FRONTEND_VERSION 4, 2026-11-24)

On v3, only 13 of the first 140 entity rows gave the gold reading. On v4, all 900 rows give the gold phonemes
(`scripts/entity_rows.py`, test `test_entity_rows.FrontEnd`). Every spoken line was read by a person before it was
written. A sweep of the 17,233 texts in the repo (corpora, eval set, entity rows) found 0 crashes and 0 new unknown
words. 916 of them now read differently from v3; a sample of those was checked by hand.

| Root cause in v3 | What it broke | Fix in v4 |
|---|---|---|
| A number had no case. It was always pausal, or always genitive for years, days and feminine counts. | فِي 25 → عِشْرُون; دفعت 20 ريالا → عِشْرُون رِيَال | `cardinal` / `ordinal` / `counted` take a case. `_case_before` decides it once, for every rule, from the word before the number: a preposition, a construct noun, a glued بِـ / لِـ, a verb taking an object (a known verb, an imperative, a past verb with its subject suffix, or a verb or كان-sister earlier in the clause), a وَ joined to another number, or apposition to a weekday or to العدد |
| The counted-noun rule took any next word for the noun. | `1+1 على` → "وَاحِد + عَلَى وَاحِد" | A counted noun is indefinite and not a function word; operators are spelled first |
| The day ordinal kept the genitive on both parts of 11..19. | الْخَامِسِ عَشَرَ | 11..19 are fixed on fatha (الْخَامِسَ عَشَرَ); after a bare date the year is عَامَ (an adverb of time) |
| The date patterns ignored the era. | `10/12/1448هـ` → ديسمبر | `_ERA` (هـ / م) on every year pattern: Hijri months for هـ, مِيلَادِيًّا for م |
| The currency-word pattern did not allow tashkeel. | `1,250.75 رِيَالًا` → فاصلة | It matches any marks; amounts have subunits and an accusative tamyiz (رِيَالًا) |
| £ took Egyptian coins (قرش). | | £ = جُنَيْه إِسْتِرْلِينِيّ, with بِنْس; ج.م, ر.س, د.ك, د.إ and the codes SAR, USD, EUR, GBP, EGP, AED, KWD take their adjective |
| There were no rules for most symbols, abbreviations and Latin forms. | 39% of rows unread | email, USSD codes, + − × ÷ =, %, °C, units and per-unit (كم/س, /كغ), 24/7, fractions n/d, د. أ. م. ص.ب إلخ ق.م, ص/م, AM/PM, hour ranges, card expiry, codes (SV1024), formulas (H2O), 5G, الـ + Latin word, acronyms in capitals spelled with the letter names (inside Arabic text only, never "XD") |
| Gender came from a closed list. | 25 طالبة → خمسة | A singular in ة is feminine; plural nouns use a list (a plural in ات can be masculine: مطارات) |
| رقم + 4 digits was always an id. | الزبون رقم 1000 → digits | After a person who holds a rank (الزبون، المتسابق ...) it is a number; after a thing (الطلب رقم ...) it is still an id |
| The phonemizer read a wasl alif with its kasra as a long a after a proclitic. | وَاِثْنَا → waːθnaː | Silent after a proclitic (`_wasl_after_proclitic`) |
| The phonemizer had no helping vowel where two sukuns meet across words. | أَيْ الصِّفَاتِ, مِنْ الْبَيْتِ | `_helping_vowel`: kasra, fatha after مِنْ, damma after a plural pronoun م |
| The word-end checks ignored a following mark (the same fault in 6 patterns). | الخِدْمَةِ → إِلَى آخِرِهِ; صَبَاحًا → ص marker | Every word-end check includes the marks |
| The dialect gate flagged the letter D (دي) in بي دي إف. | 3 false failures | `build_corpus_v2.dialect_words` skips a letter name between letter names (used by both gates) |
| Scoring counted the case forms of a number as different words. | عشرين ≠ عشرون | `_NUMBER_FOLD` in `scoring_text` |
| Case words were matched on bare letters, so a verb or noun with the same letters counted. | حَوِّلْ 500 → حَوْلَ (GEN); آخَرَ (another) → آخِرِ (last) | `_is_reading`: when the word is vowelled, its marks must match the preposition or head (حَوْلَ, قَبْلَ, آخِرِ ...) |
| A verb with its subject in it was only seen right before the number, and nouns in تْ looked like verbs. | تَقْبَلُونَ 100 دِرْهَمٍ → مِئَةُ; وَقْتُ الْمُسَابَقَةِ 90 → تِسْعِينَ | `_verb_with_subject` (ْتُ ْتَ ْنَا, يـ...ُونَ) in the word before and in the clause scan; never a definite word or a three-letter noun (وَقْت, بَيْت) |
| Verbs that can also be a masdar right before a number (دَفْعُ, جَمْعُ) were missing from the clause scan. | دَفَعَ الْعَمِيلُ 35 دِينَارًا → nominative | Found further back in the clause (`_DURATION_VERBS`: دفع، جمع، أعطى، أعاد، تقاضى ...) |
| Subunits were always hundredths. | 1.5 دينار → خمسون فلسًا | A dinar has 1000 fils (`_subunits`); a 3-digit fraction of a 100-subunit currency is read as a decimal ($3.999) |

Known limit: in a verb-subject-object clause whose verb is not in the list (سَجَّلَ الْمَوْقِعُ 756 زِيَارَةً,
تَأَخَّرَتِ الرِّحْلَةُ 21 دَقِيقَةً) the number stays nominative. Nearby words cannot settle the case without a
parser. Each such row shows up as `sound` in `entity_rows.py`.

Reading choices made in v4 (for review by ear):

- After سَنَة, a year's units count a feminine noun (سَنَةَ ... وَخَمْسٍ وَأَرْبَعِينَ). After عَام they count a
  masculine one. This follows the classical rule; much broadcast MSA says خمسة for both.
- Decimals: X فَاصِلَةُ Y, where فاصلة takes the number's case and Y is genitive.
- + before a country code is بِلَس (the phone rule already said that).
- A Latin loanword with the article is said undeclined (الْكَارْتْ).
- A code to dial is read with a pause between its symbols (نَجْمَة، مِئَة، مُرَبَّع).
- A pausal ta marbuta is never written ةْ in gold: the front end reads ةْ as t.

Effect on data: `FRONTEND_VERSION` is now 4, so the front-end fingerprint changes. Annotations and checkpoints
made with v3 are refused until they are rebuilt. Only rows with digits, symbols or Latin letters change: 916
of the 17,233 texts.

## Unresolved (default in brackets)

1. Front-end fixes: done in v4 (above). Rebuild the corpus-v2 annotations with the v4 fingerprint before E17?
   [yes, local CPU, only after Abdullah's go for E17]
2. Grow each category from 20 to 100 rows: done (900 rows, 115 held).
3. How should the teacher read entity rows: from `spoken` (the vocalized gold) or from `normalize_text(raw)`?
   [`spoken`. `raw` stays only as a front-end test until the front end matches]
4. Prosody probe: keywords cannot measure intonation. [F0 slope over the last 500 ms; a yes/no question must rise.
   Register it under E22 when the probe is built]
5. Reading choices to confirm by ear:
   - PIN = بِنْ, IBAN = آيْبَانْ, 5G = فَايْفْ جِي, VAT = ضَرِيبَةُ الْقِيمَةِ الْمُضَافَةِ, # = مُرَبَّع, هـ = هِجْرِيًّا,
     +20 said بِلَس then its digits one by one [as written]
