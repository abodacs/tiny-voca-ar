# Archived docs

These files are kept for the record. They describe work that has finished and been superseded. Read the live
doc named in each row instead; the archived file is the history, not the instruction.

Archived 2026-12-01. Later the same day every remaining top-level doc was merged into four files, and the
originals moved here:
`docs/training.md`, `docs/dataset.md`, `docs/eval.md` and `docs/experiments.md`. Each merged file is copied
unchanged (headings one level lower) into the section named below, so this folder is history, not the source.

| File | What it was | Superseded by |
|---|---|---|
| `plan-corpus-v2.md` | Round-1 corpus plan (E16): OCR route, 1,271 rows, round-1 gates | `docs/dataset.md` §1 (round 3 text plan) + `docs/training.md` (the run). Round 1 was withdrawn from the release. |
| `plan-teacher-pilot.md` | The VoxCPM2 vs Supertonic 3 pilot (E18) | Decided and closed: Abdullah picked VoxCPM2 by ear. Result is in `experiments.md` E18. |
| `plan-diacritizer-bakeoff.md` | Proposed third diacritizer voter (E20) | Never started and no longer needed: the corpus build uses CATT + flan-t5 + rawi-v3. `experiments.md` E20 stays "planned". |
| `wsp-round1.md` | Weight-space programming pre-registration (E19) | Closed with a clean negative result; the published card under `abdullah/tiny-voca-ar-wsp-r1` is the record. Round 2 needs Abdullah's word. |
| `plan-v2-training.md` | One-day consolidation of the v2 training plan (2026-12-01) | `docs/training.md`, which merges it with the old training guide and the buzz handoff |
| `handoff-buzz-reduction.md` | Step-by-step handoff for the buzz fix (E26). A1 to A4 are done | `docs/training.md` §6 (X2, X4) and §9 (meter, pass rule, Part B) |
| `retro-2026-11-18-release-v0.1.0.md` | Retro for the v0.1.0 release | Still the source for why v1 sounds slow and buzzy, but it is a dated record. The lessons that came out of it are in `docs/lessons/`. |
| `plan-round3.md` | Round-3 text plan | `docs/dataset.md` §1 |
| `handoff-round3-render.md` | Round-3 render runbook (E28) | `docs/dataset.md` §2 |
| `lessons-round3-dataset.md` | Lessons from the round-3 run | `docs/dataset.md` §3 |
| `corpus-quality-design.md` | Corpus quality design | `docs/dataset.md` §4 |
| `plan-dataset-v2-education-diversity.md` | Education diversity (E21) | `docs/dataset.md` §5 |
| `plan-entities-r3.md` | Entity rows and front end v4 (E22) | `docs/dataset.md` §6 |
| `notes-tts-quality-recipe.md` | Teacher "quality recipe" notes | `docs/dataset.md` §7 |
| `plan-book-reading.md` | Reading a whole book (E25) | `docs/dataset.md` §8 |
| `model.md` | Model and data notes | `docs/training.md` §15 |
| `annotations-v3.md` | Annotation format v3 | `docs/training.md` §16 |
| `plan-parked.md` | Parked plans: aligner calibration, F2/M2 cleanup | `docs/training.md` §17 |
| `testing.md` | Testing for free on CPU and in the browser | `docs/eval.md`, "Testing for free" |
| `listening.md` | The H4 listening guide | `docs/eval.md`, "Listening guide" (`scripts/make_listening_pack.py` copies it from there into each pack) |
| `cost.png` | Unused image (the model card links upstream's copy) | — |

Kept outside the four documents on purpose:

- `DESIGN-BRIEF.md` (repo root, was `docs/design-brief-gemini.md`): the site design brief, next to `DESIGN.md`.
- `docs/lessons/`: the learning course (16 lessons, bilingual).
- `docs/model-card/`, `docs/dataset-card/`: templates that `scripts/release.py` and the publish scripts read.
- `docs/reviews/`: dated review records and the adjudication table.
