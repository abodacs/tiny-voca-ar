# Plan: teacher pilot — VoxCPM2 vs Supertonic 3 (handoff, 2026-11-19)

Handoff plan. Fresh session: read §0 first, then execute in order. Terse style; decisions are locked unless listed in §8.

**Scope: pilot GENERATION ONLY.** Generate both batches, evaluate, pack, push, stop at Abdullah's pick.
No corpus v2, no student training, no release in this plan. Those get their own plan after the pick (§7).

## 0. Read first

1. `docs/retro-2026-11-18-release-v0.1.0.md` — the whole retro. It drives every rule below.
2. `docs/experiments.md` — teacher-section rules (E14/E15 done).
3. v1 schema to reuse: `data/text/corpus_v1.jsonl` (text rows), `work/pilot/manifest.jsonl` (clip rows),
   `scripts/generate_audio.py` (spoken_text, screening), `scripts/modal_corpus.py:publish_dataset` (HF layout).
4. §1–§8 here.

## 1. Context (one paragraph)

tiny-voca-ar = Arabic TTS, ~4.5M-param student, in-browser ONNX runtime on Cloudflare Pages. v0.1.0 released
(`abdullah/tiny-voca-ar` model+dataset, public). Retro verdict: gates measured words, not sound — corpus was 1.45x
too slow (SILMA character-count duration bug), robotic. This step: pick a better teacher by generating a small
pilot from two candidates. Target domain: grade 1–12 course narration — all subjects (English, Arabic, chemistry,
biology, technology…) in Arabic with embedded English/Latin names (Hydrogen, H2O, CPU…) — PLUS the v1 utility
categories (phones, order ids, dates…) so the new teacher is checked on everything v1 already covered.

## 2. Locked decisions (Abdullah, 2026-11-19)

| # | Decision |
|---|---|
| D1 | Pilot teachers: **VoxCPM2** + **Supertonic 3**. Higgs TTS 3 BANNED (licence §IV(b)(i) forbids distilling non-Boson models). OmniVoice rejected (weights CC-BY-NC). |
| D2 | Pilot voice = **voice-DESIGNED synthetic narrator** (VoxCPM2 voice-design). NO real-person cloning in anything public. Sidesteps the unresolved ASC consent issue. |
| D3 | Course sentences come from **Abdullah's course texts** — he provides files. PENDING (§8 Q1). |
| D4 | Pilot only. No training, no corpus v2 in this plan. |
| D5 | GPU **only on Modal**. Never local. Always `modal run --detach`. |
| D6 | Push both batches to **one new PUBLIC HF dataset repo**. Proposal: `abdullah/ar-teacher-pilot`. Real pilot-subset stays private. |
| D7 | Keep v1 coverage: same categories, same text/clip fields as v1 (§5), plus new fields. |

## 3. Teacher facts (verified 2026-11-19)

| | VoxCPM2 | Supertonic 3 |
|---|---|---|
| HF | `openbmb/VoxCPM2` (files: model.safetensors 4.58 GB, audiovae.pth 377 MB, tokenizer.json, tokenization_voxcpm2.py) | `Supertone/supertonic-3` (onnx/{text_encoder 36 MB, duration_predictor 3.7 MB, vector_estimator 256 MB, vocoder 101 MB}, onnx/tts.json, onnx/unicode_indexer.json, voice_styles/{F1–F5,M1–M5}.json) |
| Code | GitHub `OpenBMB/VoxCPM` @300e426 (PyPI 2.0.3 lacks `seed` — install from git) | GitHub `supertone-inc/supertonic` @1e9799e `py/helper.py`; weights moved to `supertone-oss-archive/supertonic-3` @aafc6e3 |
| Licence | Apache-2.0 — outputs freely usable for distillation | OpenRAIL-M model + MIT code. Read 2026-11-19: outputs publishable if disclosed machine-generated; **a student trained on them = "Derivative of the Model"** (must carry Attachment A restrictions + licence text). |
| Arabic | Listed; new in v2 — verify quality empirically | Listed; one id per code point, tashkeel marks have own ids (diacritized input reaches model) |
| Voice | voice-design + cloning. RTF ~0.3 on 4090 | 10 fixed style embeddings; pick one male (M1–M5) |
| Mode | GPU (A10G fine for 60–120 clips) | ONNX — CPU on Modal is enough |

## 4. Non-negotiable rules

- **Read each teacher's inference code BEFORE generating** (retro §4.7 — the pace bug lived there). Log per clip:
  duration chosen, speed/seed/design params, phones/s.
- **Same sentence set for both teachers.** Teacher input = `spoken_text` (numbers spelled out by our front end,
  tashkeel as written), same as v1. Same text = student phonemizer labels.
- Per-clip phones/s; flag <10 or >16 (human target 11–15; ClArTTS median 13.5).
- Budget ledger on every Modal run (`scripts/budget.py`; v0.1.0 spent 22.90 of 25 USD; pilot est. **< 2 USD**,
  hard stop 3 USD).
- Working tree has Abdullah's uncommitted `site/` + `docs/*-card/release-v1.md` changes — **do not commit, revert,
  or touch them.**
- Whisper scoring: reuse `tiny_voca.evaluate.transcribe_array`; normalize IBAN/number separators before digit
  scoring (retro §7).
- Bidi is correct as-is (`1,280.50$`, `%19` in RTL) — do not "fix".
- Keep scripts in `scripts/`, outputs in `work/teacher-pilot/`. Downloaded teacher code/weights: own fresh dirs.

## 5. Sentence set + manifest schema (reuse v1)

**Sentence set (~60 rows, one JSONL `data/text/teacher_pilot.jsonl`):**

| Block | Rows | Source |
|---|---|---|
| Course narration, grades 1–12, all subjects | ~30 (≥10 mixed-script Arabic + Latin terms) | Abdullah's texts (default: drafted locally, §8 Q1) |
| v1 utility categories: `phone`, `order_id`, `otp`, `iban`, `date` (Gregorian + Hijri), `clock`, `numbers`/amounts | ~2–3 each, ~18 | v1 templates (`build_corpus.py`) — new values, not eval set |
| v1 speech categories: `talk`, `question`, `names`, `short`, `long`, `acronym` | ~1–2 each, ~10 | `pilot.tsv` / `written_v1.tsv` style |
| Tashkeel A/B: same sentence fed **with** and **without** tashkeel | ~6 pairs (subset of above) | duplicates, `input_form` differs |

**Text row fields** (v1 `corpus_v1.jsonl` fields kept + new):
- v1: `id`, `text` (diacritized), `category`, `origin`, `source_id`, `source_license`, `source_url`, `split`.
- new: `text_bare` (`strip_tashkeel`), `spoken_text` (`normalize_text`), `phonemes` (`phonemize`, unknown = reject
  row), `n_phones`, `subject`, `grade`, `has_latin`, `latin_terms` (list), `has_digits`, `input_form`
  (`tashkeel` | `bare`).

**Clip row fields** (v1 `work/pilot/manifest.jsonl` fields kept + new):
- v1: `id`, `status`, `attempt`, `text_id`, `voice_id`, `text`, `split`, `category`, `origin`, `source_id`,
  `source_license`, `source_url`, `teacher_model`, `reference_audio` (null — designed voice), `audio`,
  `duration_seconds`, `generation_seed`, `generation_seconds`, `asr_transcript`, `normalized_wer`,
  `doubtful_vowels`, `review_reasons`.
- new: `teacher` (`voxcpm2` | `supertonic3`), `design_params` / `style` , `speed`, `input_form`, `phones_per_s`,
  `pace_flag`, `digits_correct` / `digits_total` (digit categories), `latin_term_hits` / `latin_term_total`,
  `lufs`, `edge_silence_s`, `pred_mos`.
- v1 screening kept as **report flags**, not rejection: WER ≤ 0.15, vowel judge (`doubtful_vowels`), digit
  hear-back on `phone`/`order_id`/`otp`/`iban`.

## 6. Steps

| Phase | Work | Accept |
|---|---|---|
| P0 prep | Read teacher code (VoxCPM2 voice-design API + duration control; Supertonic Arabic frontend + ONNX I/O, tashkeel handling). Findings → `docs/experiments.md` teacher section. Ask Abdullah for course texts. | findings logged |
| P1 sentences | Build `data/text/teacher_pilot.jsonl` per §5 with `scripts/build_teacher_pilot.py` (reuse `build_corpus.py` templates + `text.py` helpers). | ~60 rows, every field filled, phonemize clean |
| P2 VoxCPM2 batch | `scripts/modal_teacher_pilot.py`, A10G. Design narrator voice (params logged). 2 seeds/sentence (best-of-2). WAV + clip manifest (§5). | clips + manifest, phones/s logged |
| P3 Supertonic batch | Same script, CPU. One male style. Same rows. Same fields. | clips + manifest |
| P4 eval | Per clip: Whisper WER, digit hear-back, Latin-term accuracy, vowel judge, phones/s, LUFS, edge silence, predicted MOS (licence-clean, §8 Q5). Table teacher × category + tashkeel-vs-bare A/B → `work/teacher-pilot/report.md`. | report + numbers |
| P5 pack + push | Listening pack `work/listen-teacher-pilot/index.html` (pattern `work/listen-v0.1.0/`, grouped by category, A/B side by side). Upload batches + manifests + report to HF (D6) in v1 audiofolder layout (`<split>/metadata.jsonl`), card: synthetic-only, designed voice, provenance + licences. Update project map + memory. | repo up; pack ready |
| P6 stop | Abdullah listens → picks teacher (and tashkeel input form). Record pick. **Stop.** | pick recorded |

## 7. Out of scope (next plan, after pick)

Corpus v2 (E16), student training (E17), v0.2.0 release gates (retro §6: 11–15 phones/s, WER ≤ 0.053, Latin-term
≥ 95%, F0 spread ≥ 1.7 st, −23 LUFS). Pilot P4 reports the same metrics so the next plan can reuse them.

## 8. Unresolved questions (defaults given — proceed on default if no answer)

1. **Course texts** — Abdullah to provide. Default: draft ~30 course-style sentences locally; do not upload drafts
   until he OKs them.
2. **OpenRAIL-M outputs** — redistributable publicly with attribution? Read Supertone LICENSE before upload.
   Default: VoxCPM2 clips public; Supertonic clips local-only until cleared.
3. **Narrator design params** — default: adult male, clear teacher narration, moderate pitch.
4. **Tashkeel A/B** — default: 6 pairs, both teachers. Bare-input clips scored, not used as labels.
5. **MOS model licence** — UTMOS/UTMOSv2/DNSMOS/NISQA. Default: first licence-clean one; check before use.
6. **HF repo name** — default `abdullah/ar-teacher-pilot`.
7. **Split** — v1 had train/validation. Default: all pilot clips `train`, no validation split.

## 9. Status (2026-11-19)

- P0 done: findings in `docs/experiments.md` → "Teacher pilot findings", register row E18. Budget: E18 reserved, cap 1.50.
- P1 done: `data/text/teacher_pilot.jsonl`, 66 rows (31 draft course, 18 utility, 10 speech, 7 bare). Drafts in
  `data/text/teacher_pilot_course.tsv`.
- Scripts: `scripts/build_teacher_pilot.py`, `scripts/modal_teacher_pilot.py` (stages voxcpm / supertonic / score),
  `scripts/teacher_pilot_report.py` (report + pack), `scripts/publish_teacher_pilot.py` (HF, skips draft rows).
- Q2 resolved by reading the licence: Supertonic clips published with machine-generated disclosure.
- P2/P3 done: 132 clips each (66 rows × 2 seeds). VoxCPM2 narrator = design seed 7001 (118.6 Hz); Supertonic style M4, speed 1.045, 16 steps.
- P4 done: `work/teacher-pilot/report.md` (+ report.json). Headline, best of 2: VoxCPM2 WER 0.053, 3/1616 doubtful vowels,
  MOS 2.61, F0 spread 1.60; Supertonic WER 0.097, 26/1616, MOS 3.57, F0 spread 2.43, 0.4–0.5 s edge silence.
- P5 done: pack `work/listen-teacher-pilot/index.html` + `score_sheet.csv`; public `abdullah/ar-teacher-pilot`
  (124 clips, commit 0ee72b6; draft course rows held back until approved). Cost 0.67 USD; 1.43 USD left.
- P6 done (2026-11-19): Abdullah picked **VoxCPM2** as the teacher. He keeps two narrators: the pilot narrator
  (design seed 7001, 118.6 Hz, 11.5 phones/s) and design candidate 3 (seed 7003, 106.9 Hz, 17.6 phones/s on the
  calibration line, so its pace needs checking before use). Both are committed in `data/voices/voxcpm2/` (`voices.json` has the design text, seeds and settings;
  the wavs are force-added past the `*.wav` ignore) and on the Hub in `abdullah/ar-teacher-pilot`, `voices/voxcpm2-design/narrator.wav` (7001) and
  `candidate-3.wav` (7003).
  Input form: tashkeel (default from the A/B: bare input gave VoxCPM2 up to 4 doubtful vowels per sentence; Abdullah
  did not say otherwise). Supertonic 3 dropped, so the OpenRAIL-M derivative condition does not apply.
- Pilot closed. Next: a new plan for corpus v2 with VoxCPM2 (needs Abdullah's budget word).
