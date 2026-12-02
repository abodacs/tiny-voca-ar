# Parked plans

Plans approved but parked by Abdullah's word, awaiting their trigger. Each section is the
full plan; [docs/handoff-round3-render.md §7](handoff-round3-render.md) carries the one-line
pointers. Executing any section still needs its trigger (or his explicit go).

## 1. Aligner onset AR calibration (measure-only)

Parked 2026-11-28. Trigger: the moment we adjust training scripts before the v2 training
run. Measure only — no adoption inside this plan.

Why: the onset offset is language-dependent. A Portuguese re-calibration measured −12 ms on
814 utterances vs the −19 ms English value; pauses did not move; phoneme durations shifted
1–3 ms. Our constant is English-era: `AlignmentSettings.onset_offset_seconds = -0.019`
(src/tiny_voca/align.py:61), measured on the v1 voices via
`scripts/calibrate_aligner_timing.py`; no report JSON was ever saved.

Changes at execution:

1. `scripts/calibrate_aligner_timing_ar.py` — adaptation of the existing script with
   Arabic voiceless sets: FRICATIVES = f θ s ʃ sˤ x ħ h (voiced ð z ɣ ðˤ excluded — no
   voicing flip); STOPS = t k q ʔ tˤ (no "p" exists; emphatic tˤ maps via `aligner_label`
   → "t̪"). Reuses `PhoneRecognizer`, `token_spans`, `phonemize`, `PHONE_SET`/`VOWEL_SET`
   (run with `PYTHONPATH=src`). Same report shape plus
   `suggested_onset_offset_seconds` = mean of per-speaker medians. `--count` default 800
   (mirrors the Portuguese sample); `--output` default
   `work/corpus-v2/audit/aligner_onset_ar.json`. New `--compare-offsets` flag: re-run
   `align_utterance` with −19 ms vs the measured offset on a sample; report per-phone
   duration deltas and pause-frame deltas (the Portuguese-style evidence).
2. Probe fix: extend `FRICATIVES` at src/tiny_voca/annotate.py:36 with x ħ h sˤ —
   Arabicizes the `fricative_to_vowel` timing probe; probe output only, no
   annotation-identity impact.
3. Smoke run (validates mechanics, not the number): build a tiny features dir from
   `work/teacher-pilot/voxcpm2/audio` (132 clips, voices 7001/7003) via `tiny-voca-prepare`;
   run the new script on the local RTX 3060 (CPU fallback); persist the smoke JSON under
   `work/`.
4. Real run: corpus-v2 features, `--split validation --count 800`, both voices; write the
   report JSON and record the result in docs/experiments.md.

Decision rule: suggested offset within ±5 ms of −19 ms → keep the constant; beyond →
Abdullah decides; default adopt BEFORE the v2 annotation run (`AlignmentSettings.to_dict()`
is embedded in annotation identity, so adopting before annotation avoids a re-annotate).

**Measured 2026-12-01 (E29, $0.0303, Modal cpu).** Suggested **+4.2 ms** (7001 +1.3,
7003 +7.0) against the current −19 ms, so the keep-window test fails and the constant is
unchanged. The measurement itself is weak: the slow narrator's voicing flips are found only
28–43% of the time, the two bracketing transition kinds mirror each other, and the sample is
the published validation split's **202** clips rather than 800. `--compare-offsets` shows
0/60 clips with identical durations and a 5.98 ms mean shift (the Portuguese re-calibration
moved 1–3 ms). Not enough to justify +4.2 ms. Options and the default are in `E29` of
`docs/experiments.md`.

Defaults: local RTX 3060 over Modal (modal CLI not installed locally); e0 features excluded
(77 .pt, F2/M2 — may hold English audio); teacher venv needs `PYTHONPATH=src` (tiny_voca is
not installed in it); torchaudio optional (align.py falls back to the numpy CTC path).

## 2. F2/M2 → 7001/7003 cleanup (3 tiers)

Parked 2026-11-28. Full trace done; nothing in the core pipeline breaks: speaker identity
is index-based (`nn.Embedding(len(c.speakers))`, src/tiny_voca/model.py:247); names flow
from each checkpoint's own saved config; `train.py compatible()` relabels by position
(F2→7001, M2→7003) and records it in `recipe.json`; `default_voice()` (infer.py:106) is the
one intentional F2/M2 branch, for v1 checkpoints.

Tier 1 — scripts. Trigger: WSP round 2, or any eval against a v2 checkpoint.

- `scripts/modal_wsp.py:167` `speakers.index("M2")` → ValueError crash on a v2 checkpoint
  (also M2 defaults at :79,141,244)
- `wsp_core.py:4,103`, `wsp_score.py:83`, `wsp_release.py:175`,
  `make_listening_pack.py:5,59,143`, `eval_student.sh:10` (`VOICE=${3:-M2}`),
  `teacher_pace_e14.py:53` + `teacher_pace_test.py:72` (v1 voices.json),
  `release.py:187-188` (literal "F2" filter), `check_harakat.py:38` (name-keyed
  voices.json lookup, incompatible with the `data/voices/voxcpm2/voices.json` schema),
  scratch `code/wsp_loader.py:5,55`
- Fix: defaults → `default_voice(model)` / checkpoint-driven lookup; guard the `index()`
  call; make `check_harakat.py` schema-aware.

Tier 2 — docs, **done 2026-12-01**:

- `PRODUCT.md:27,32` — no longer names F2/M2; the voice list now follows the shipped checkpoint.
- `docs/testing.md:60` — dropped `--voice F2`; the section now states that `--voice` defaults to the
  checkpoint's first trained voice and that a voice the checkpoint lacks is an error.
- `docs/eval.md:206,213` — `--voice <voice>` plus the rule "name the voice you are testing, never copy it from
  another run". The B1 command at :317 keeps `--voice M2` (correct: it scores v0.1.0) with a note that a v2
  repeat uses `7001`.
- Also fixed: `docs/listening.md:58` ("the default is F2" was wrong since G7), and
  `docs/model-card/release-v1.md:87` (now scoped to this build, with a pointer to the corpus-v2 names).
- Left alone on purpose: `docs/plan-book-reading.md:102` (dated v1 pilot record),
  `docs/annotations-v3.md` and `docs/plan-round3.md` (F2 = acoustic formant), `docs/eval.md` F1–F9 codes,
  `docs/model-card/README.md` (upstream tiny-voca's English card, not ours).

Tier 3 — site labels. Trigger: v2 export/release ONLY, together with the runtime
config.json regeneration: `site/src/pages/index.astro:28,31,87` hardcodes F2/M2 labels over
index-valued radios; `site/public/runtime/assets/config.json` still ships v0.1.0 names
(`"voices": ["F2","M2"]`). The worker (worker.js:141) and `studio.ts:199-200` are
index-based and name-agnostic — swapping labels before the export mislabels whichever
model ships. lessons/11 rule: never hardcode voice names in the site.

Never touch: legacy-compat tests (test_infer.py:271-276, test_data.py:26-105,
test_web.py:439-445 pins), e0 artifacts, the `web/` demo, "F2" = acoustic formant in
plan-round3.md, F2/F3/F9 eval fixtures in eval.md, M1–M5 style presets in
modal_teacher_pilot.py:244.
