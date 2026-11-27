# Handoff: round-3 dataset render (E23 nano path) — pre-registered runbook

Written 2026-11-28 from the audit of the committed tree. The tree is the only truth;
memory and old reports are stale where they disagree with this file. Owner after handoff:
one agent. Reviewer and final judge: Abdullah (ears, budget).

## 0. Ground truth (audited state)

- HEAD `2200b69` (tag `audit-r3-20261128`), tree clean. Audit commits: `d1a31b1` (E24 doc),
  `5a8914c` (E25 P0), `7953deb` (buzz scheduled), `59060f8` (18 strict-scan text fixes),
  `2200b69` (audit script).
- Gates green on the committed tree: `check_written_r3.py` 0 issues on 5,211 + 200 + 40 lines,
  0 dup-8, 0 drift; `scan_text_quality.py --strict` 0 hard hits; `entity_rows.py` 900 ok;
  full suite 269 tests OK. Note: strict scan was RED at `7953deb` (9 lam-sukun
  assimilations, 8 bare-`اُ` seats, 1 repeated word — fixed in `59060f8`).
- Dry-run proof (`--cap-per-file 250`): rows **7,672**, blocks prose 5,411 / utility 1,918 /
  course 343 — identical to `work/corpus-v2/r3_long_200_build.build_stats.json`; every drop
  counter identical (only consensus-cache counters differ). Validation share 147 (2%).
- Known gate drift: (a) `check_written_r3.py` hardcodes `MAX_PHONES=500` (matches
  `Config().max_tokens − 12` today; drifts if config changes); (b) `--cap-per-file` caps
  course files only — written prose and long passages are NOT capped by it (file size
  governs); (c) the E22 `.tsv` entity rows are gated by `entity_rows.py` and read by NO
  builder (decision open, below); (d) the builder normalizes article-lam sukun but never
  adds an assimilation shadda or fixes bare `اُ` — authored-file hygiene is load-bearing.

## 1. Frozen score sheet (constants)

`scripts/score_sheet_v3.json` stays **v3.2, frozen** — no bump before ear calibration.
Constants for this run, frozen at pre-registration:

| constant | value | last-run reference |
|---|---|---|
| accept rate, short/medium rows | **≥ 0.55** | 0.492 raw; **0.574** re-gated under v3.2 (`audit_r3_quality.py rejects`) |
| hard abort | accept < 0.492, or canary trips | sheet `canary`: every 50, pause at review-share 0.3 / 3 hard artifacts |
| WER median, all rendered clips | **≤ 0.055** | 0.0455 (accepted-only median 0.0) |
| cost per accepted clip | **≤ $0.006** | $0.005 |
| cost per rendered clip (old-engine ceiling) | $0.00244 | $6.19 / 2,542 |
| cap per file (course files) | **250** | builder flag |
| ledger hard stop | **$52.00 total** (ledger at $36.85 + $15.00 approved E23 pool) | `scripts/budget.py` |
| nano-bulk spend cap | **$10.00 per run** | `NANO_CAPS` in `scripts/modal_corpus_v2.py` |
| render sanity (engine side) | pace 6.0–24.0 phones/s, one retry at seed+1, no capped take journaled | `scripts/teacher_nano.py` |

## 2. What the last bulk's rejects say about the TEXT

Last bulk (E16, 2026-11-21, seed 20261121, 1,271 rows): 2,542 clips → 1,251 accepted (49.2%),
all-clip WER median 0.0455, pace median 13.72, $0.005/accepted. Reasons (multi-label):
asr_mismatch 741, pace_fast 471, haraka_mismatch 436, pace_slow 137, cer_flag 88,
latin_term_missed 32, f0_off 18, mid_silence 3. Reject rates: 7001 36.4%, 7003 65.2%.

| reason | n | what it says about the TEXT | fix |
|---|---|---|---|
| asr_mismatch | 741 | mostly ASR spelling/domain, not the audio; catastrophic only on letter sequences (acronym 97% reject) and isolated syllables (phonics 0/16) | keep acronyms in spoken-alias form (E22 shape); never re-add raw-Latin or letter-drill rows; per-block WER max stays 0.15 |
| pace_fast | 471 | nothing — 100% voice 7003 (median 17.35) | sheet v3.2 per-voice band [13.0, 20.5] already answers it; never change 7003 pacing |
| haraka_mismatch | 436 | short-vowel margins (i 280 / a 186 / u 117 at −1.3..−2.4 vs floor −1.0), worse at fast pace | no text fix exists; keep floor, ear-review the worst margins (listen pack) |
| pace_slow | 137 | ultra-short rows (لَا. عَفْوًا.) cannot reach the band | 40-char floor already enforced in round-3 bands; add no sub-band family |
| cer_flag | 88 | OCR-derived course words | keep flag; course_moe_v2 is hand-reviewed |
| latin_term_missed | 32 | teacher reads Latin as written, ASR cannot hear it | gate OFF in v3.2; prefer the Arabic alias inside the text (E22 does) |
| f0_off, mid_silence | 21 | voice/engine level, not text | keep gates |

Transfer to round 3: classical/poetry (ASR domain gap) are not in this round; the round-3
prose is authored-vocalized (exempt from consensus drops); the danger families the round-1
rates name are none of the round-3 shapes — the new risk is only the long passages (below).

## 3. Dry-run table (must match the build exactly — it does)

`python3 scripts/build_corpus_v2_r3.py --cap-per-file 250 --output work/corpus-v2/audit_dryrun_r3.jsonl`
→ 7,672 rows. Clips = rows × 2 voices. $ column = old-engine basis ($0.00244/clip),
a ceiling, NOT the plan — the E23 nano engine must price this run, measured at the smoke:

| family | rows | clips | $ (r1 basis) |
|---|---|---|---|
| subjects | 1076 | 2152 | 5.25 |
| classroom | 671 | 1342 | 3.27 |
| arabic_primary_reading | 510 | 1020 | 2.49 |
| arabic_primary_grammar | 510 | 1020 | 2.49 |
| date | 458 | 916 | 2.24 |
| money | 445 | 890 | 2.17 |
| course | 343 | 686 | 1.67 |
| datetime | 279 | 558 | 1.36 |
| telecom | 260 | 520 | 1.27 |
| banking | 260 | 520 | 1.27 |
| retail | 260 | 520 | 1.27 |
| airline | 260 | 520 | 1.27 |
| science_biology | 210 | 420 | 1.02 |
| questions_subject | 202 | 404 | 0.99 |
| clock | 175 | 350 | 0.85 |
| science_physics | 160 | 320 | 0.78 |
| science_chemistry | 160 | 320 | 0.78 |
| arabic_advanced_grammar | 160 | 320 | 0.78 |
| arabic_advanced_stories | 160 | 320 | 0.78 |
| dialogue | 142 | 284 | 0.69 |
| percent | 116 | 232 | 0.57 |
| phone | 110 | 220 | 0.54 |
| arabic_advanced_literature | 110 | 220 | 0.54 |
| arabic_advanced_essays | 110 | 220 | 0.54 |
| order_id | 101 | 202 | 0.49 |
| temperature | 95 | 190 | 0.46 |
| feedback | 70 | 140 | 0.34 |
| service | 70 | 140 | 0.34 |
| year_range | 63 | 126 | 0.31 |
| otp | 51 | 102 | 0.25 |
| question | 50 | 100 | 0.24 |
| iban | 25 | 50 | 0.12 |
| **total** | **7672** | **15344** | **37.44** |

Long passages: 200 rows (10 × 20 files), median 289 phones ≤ 500 cap, all in the 200–250 band.
Hours: ~24 h raw audio at full render → ~13–15 h accepted at 55%; with the ق hold (default)
~12–14 h accepted — the "at least 15 h" target needs either the full render or Abdullah's word.

## 4. Render sequence (no Modal without Abdullah's go)

```
M=/home/abdullah/miniconda3/bin; export PATH=$M:$PATH
# 1. paired smoke: 40 round-1 rows + 20 long passages, both voices, nano engine ($0.60 cap)
python3 scripts/budget.py check E23-smoke-r3 --cap 0.60
modal run --detach scripts/modal_corpus_v2.py --stage nano-smoke-r3
modal run --detach scripts/modal_corpus_v2.py --stage score --manifests nano-smoke-r3 \
    --text data/text/nano_smoke_r3.jsonl --sheet scripts/score_sheet_v3.json
# 2. GO gate: nano takes' accept rate within 5 pt of the same rows' pytorch takes;
#    zero clipped/capped takes; long-passage pace distribution recorded.
#    Measure RTF here -> project bulk cost = audio_s / RTF × $1.21/h; abort if > $15.00.
# 3. bulk (journal resumes; $10 cap per run):
python3 scripts/budget.py check E23-bulk --cap 10.0
modal run --detach scripts/modal_corpus_v2.py --stage nano-bulk \
    --text <render_r3_input.jsonl>            # derived file: dry-run rows minus holds
modal run --detach scripts/modal_corpus_v2.py --stage score --manifests nano-r3 \
    --text <render_r3_input.jsonl> --sheet scripts/score_sheet_v3.json
```

Speaker pacing rule for 7003: score sheet band [13.0, 20.5] phones/s governs scoring; the
engine keeps PACE_SANITY (6.0, 24.0) with one seed+1 retry; **never change 7003's speed
params and never edit/splice audio** (Abdullah rule). Long passages: score pace only, no
gate, report the distribution — the sheet has no long_passage band and stays frozen until
Abdullah's ears calibrate one (a 20–30 s take runs ~5–9 phones/s, far below the prose band;
without this carve-out every long take would flag pace_slow).

## 5. Open decisions (default applies if Abdullah does not answer)

1. **ق render hold scope** — 7003 reads ق→ك 22% (human 6%); no ق gate exists in v3.2.
   Default (his 2026-11-27 word): hold subject rows whose text contains ق (791 rows =
   1,582 clips) from the render input; render everything else. Alternative: hold every row
   containing ق (5,119 rows — kills ~67% of the corpus). Unlock: v3.3 ق line or his ears
   on `work/listen-qaf/` (40 blind clips, ready).
2. **E22 entity `.tsv` rows (900) into the corpus** — no builder reads them. Default: stay
   out of this render; convert the `spoken` column to prose `.txt` in a later round after
   his go.
3. **15 h target vs holds** — default render yields ~12–14 h accepted. Default: proceed at
   the default hold scope; revisit the target with him before adding families.
4. **Front-end v4 annotation rebuild** (E22 fingerprint changed; v3 annotations stale) and
   **Cohere ASR wiring** (keyword rule, not built). Default: not this run; both are eval-side.
5. **Buzz fix** is scheduled before v2 training (Abdullah, 2026-11-27, `docs/handoff-buzz-reduction.md`)
   — budget cap for it still his call. Default: propose Part-A-scoped cap.

## 6. Reproducibility (fresh agent rebuilds every count from this file alone)

```
git checkout audit-r3-20261128   # HEAD 2200b69
PYTHONPATH=src .venvs/teacher/bin/python -m unittest discover -s tests          # 269 OK
python3 scripts/check_written_r3.py data/text/written_r3/*.txt                  # 0 issues, 0 dup-8
python3 scripts/check_written_r3.py data/text/written_r3_long/*.txt             # 0 issues
python3 scripts/scan_text_quality.py --strict data/text/written_r3/*.txt \
    data/text/written_r3_long/*.txt data/text/written_r3_hold/*.txt             # 0 hard hits
python3 scripts/entity_rows.py data/text/written_r3/*.tsv \
    data/text/written_r3_hold/entities_hard.tsv                                 # 900 ok
python3 scripts/audit_r3_quality.py text                                        # coverage table
python3 scripts/audit_r3_quality.py rejects                                     # reject mining
PYTHONPATH=src python3 scripts/build_corpus_v2_r3.py --cap-per-file 250 \
    --output work/corpus-v2/audit_dryrun_r3.jsonl                               # 7,672 rows
```

Expected counts are in §3; any drift from them is a finding, not noise (templates are seeded
20261124; consensus is memoized in `work/corpus-v2/consensus_cache.json`).

## 7. Parked plans (full detail in docs, awaiting trigger)

1. **Aligner onset AR calibration** — measure-only; run BEFORE adjusting v2 training
   scripts. New `calibrate_aligner_timing_ar.py` (Arabic voiceless fricatives/stops), smoke
   on the 132 pilot clips, real run on corpus-v2 features `--split validation --count 800`;
   within ±5 ms of −19 ms keep the constant, else adopt before the v2 annotation run
   (identity embeds AlignmentSettings). Details: [docs/plan-parked.md §1](plan-parked.md).
2. **F2/M2 → 7001/7003 cleanup, 3 tiers** — tier 1: WSP scripts (`modal_wsp.py:167`
   crashes on a v2 checkpoint) at WSP round 2; tier 2: three stale doc lines, anytime;
   tier 3: site voice labels only with the v2 export + runtime config.json regeneration.
   Never-touch list applies. Details: [docs/plan-parked.md §2](plan-parked.md).
3. **VoxCPM2 timesteps A/B** — 10 vs 25 steps on round-3 smoke rows, accept rate vs ~2×
   GPU cost; engine change, Abdullah's word; CFG stays 2.0. Details:
   [docs/reviews/voxcpm2-dataset-gen-best-practices-2026-11-28.md](reviews/voxcpm2-dataset-gen-best-practices-2026-11-28.md).
