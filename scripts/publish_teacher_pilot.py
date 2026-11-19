"""Push the teacher pilot to a public Hugging Face dataset (docs/plan-teacher-pilot.md, P5, decision D6).

    python3 scripts/publish_teacher_pilot.py --repo abdullah/ar-teacher-pilot            # stage only, prints counts
    python3 scripts/publish_teacher_pilot.py --repo abdullah/ar-teacher-pilot --push     # create public + upload

Layout: audiofolder, one ``train`` split, ``train/metadata.jsonl`` with a ``teacher`` column. Both teachers' clips
(both seeds, with ``best_of_2`` marking the one the scorer kept), the teachers' manifests and run settings, and a
report made from the published rows only.

Left out on purpose:
* rows with ``origin == "draft course text"``: drafts written while Abdullah's course texts are pending; they go up
  only after he approves them (plan section 8, question 1);
* nothing of a real person: both voices are synthetic (VoxCPM2 voice design, Supertonic preset style).
"""

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from teacher_pilot_report import load, report  # noqa: E402

KEEP = ("id", "text_id", "teacher", "teacher_model", "voice_id", "text", "teacher_text", "input_form", "category",
        "origin", "source_id", "source_license", "source_url", "generation_seed", "seed_used_after_retries",
        "design_params", "speed", "duration_seconds", "generation_seconds", "lufs_native", "lufs", "asr_transcript",
        "normalized_wer", "doubtful_vowels", "vowels_checked", "digits_correct", "digits_total", "latin_term_hits",
        "latin_term_total", "phones_per_second", "pace_flag", "f0_spread_semitones", "f0_median_hz", "edge_silence_s",
        "pred_mos", "pred_mos_model", "review_reasons", "best_of_2")

CARD = """---
license: other
license_name: mixed-see-card
language:
- ar
task_categories:
- text-to-speech
tags:
- synthetic
- arabic
- tts
- teacher-comparison
pretty_name: Arabic TTS teacher pilot (VoxCPM2 vs Supertonic 3)
size_categories:
- n<1K
---

# Arabic TTS teacher pilot: VoxCPM2 vs Supertonic 3

**All audio in this dataset is machine-generated (synthetic speech).** Neither voice belongs to a real person. The
VoxCPM2 narrator was *designed* from a text description, and the Supertonic voice is one of its preset styles. No
one was cloned.

This is a small pilot. Two open TTS models read the same fully diacritized Modern Standard Arabic sentences, so that
a teacher can be chosen for the [tiny-voca-ar](https://huggingface.co/abdullah/tiny-voca-ar) student model. It is not
a training corpus.

- {clips} clips, {minutes} minutes, 24 kHz mono FLAC, loudness-normalized to -23 LUFS (the teacher's own level is in
  `lufs_native`).
- {rows} sentences × 2 teachers × 2 seeds. `best_of_2` marks the seed the automatic scorer preferred.
- Categories from the v1 corpus: phone numbers, order ids, one-time codes, IBANs, dates (Gregorian and Hijri),
  clock times, amounts, conversation, questions, names, short and long sentences, acronyms. Some rows are read
  twice, once with tashkeel and once without (`input_form`).
- The course-narration rows of the pilot are not in this release yet. They are drafts waiting for review.

## Columns

`train/metadata.jsonl`, one row per clip:

- **Text:** `text` (diacritized, as written, digits included) and `teacher_text` (what the teacher read: numbers
  spelled out by the tiny-voca-ar front end).
- **Provenance:** `teacher`, `teacher_model`, `voice_id`, `generation_seed`, `design_params`, `speed`.
- **Automatic scores:**
  - `asr_transcript` and `normalized_wer` (Whisper large-v3-turbo);
  - `doubtful_vowels` (a wav2vec2 phoneme recogniser's vowel check);
  - `digits_correct` / `digits_total`;
  - `phones_per_second`, `f0_spread_semitones`, `edge_silence_s`;
  - `pred_mos` (UTMOS22 strong; trained on English, so read it as a ranking);
  - `review_reasons` (the flags raised).
- **Origin:** `origin`, `source_id`, `source_license` (licence of the text).

`report.md` has the summary tables. `teachers/` has the generation manifests and the settings of each run.
`voices/` has the voices: the chosen VoxCPM2 narrator (`narrator.wav`, the cloning reference for every clip), the
other design candidates, and the five male Supertonic styles reading one calibration sentence.

## Teachers and licences

| Teacher | Weights | Licence | What it means for this data |
|---|---|---|---|
| [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) (OpenBMB) | `openbmb/VoxCPM2`, code `OpenBMB/VoxCPM@300e426` | Apache-2.0 | No condition on outputs. |
| [Supertonic 3](https://huggingface.co/supertone-oss-archive/supertonic-3) (Supertone) | `supertone-oss-archive/supertonic-3@aafc6e3` | OpenRAIL-M (model), MIT (code) | The licensor claims no rights in the outputs (section 6). They must be disclosed as machine-generated (Attachment A (e)). **A model trained on the `supertonic3` clips is a "Derivative of the Model" under OpenRAIL-M.** Its licence must then carry the Attachment A use restrictions and the OpenRAIL-M text. |

The sentences were written for the tiny-voca-ar project (Apache-2.0), unless `source_license` says otherwise. The
VoxCPM2 clips and the text are offered under Apache-2.0. The Supertonic 3 clips come with the OpenRAIL-M conditions
above, and the use restrictions of its Attachment A apply to them. Do not use any clip to impersonate a person or
to present synthetic speech as human.

## How it was made

`scripts/build_teacher_pilot.py` builds the sentences, `scripts/modal_teacher_pilot.py` makes the clips and scores
them (on Modal), and `scripts/teacher_pilot_report.py` writes the report. All three are in the tiny-voca-ar
repository. E18 in `docs/experiments.md` there describes the inference code of each teacher.
"""


def stage(folder, out):
    data = load(folder)
    public = {t: [r for r in rs if r["origin"] != "draft course text"] for t, rs in data.items()}
    if out.exists():
        shutil.rmtree(out)
    (out / "train").mkdir(parents=True)
    (out / "teachers").mkdir()
    rows = []
    for teacher, records in public.items():
        for record in records:
            name = Path(record["audio"]).name
            shutil.copy(folder / record["audio"], out / "train" / name)
            row = {"file_name": name, **{k: record.get(k) for k in KEEP}}
            # One type per column, so the datasets library can read it: vowels as records, settings as JSON text.
            row["doubtful_vowels"] = [{"position": int(p), "vowel": str(v), "margin": float(m)}
                                      for p, v, m in row["doubtful_vowels"] or []]
            row["design_params"] = json.dumps(row["design_params"], ensure_ascii=False)
            row["speed"] = None if row["speed"] is None else float(row["speed"])
            rows.append(row)
        run = folder / teacher / "run.json"
        if run.exists():
            shutil.copy(run, out / "teachers" / f"{teacher}-run.json")
        (out / "teachers" / f"{teacher}-manifest.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    for source, target in (("voxcpm2/design", "voices/voxcpm2-design"), ("supertonic3/styles", "voices/supertonic3-styles")):
        if (folder / source).exists():
            shutil.copytree(folder / source, out / target)
    (out / "train" / "metadata.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                                  encoding="utf-8")
    runs = {t: json.loads((folder / t / "run.json").read_text(encoding="utf-8")) for t in public
            if (folder / t / "run.json").exists()}
    text, _ = report(public, runs)
    (out / "report.md").write_text(text.replace("# Teacher pilot report", "# Teacher pilot report (published rows)", 1),
                                   encoding="utf-8")
    minutes = round(sum(r["duration_seconds"] for r in rows) / 60, 1)
    (out / "README.md").write_text(CARD.format(clips=len(rows), minutes=minutes,
                                               rows=len({r["text_id"] for r in rows})), encoding="utf-8")
    return len(rows), minutes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default="abdullah/ar-teacher-pilot")
    parser.add_argument("--folder", type=Path, default=ROOT / "work/teacher-pilot")
    parser.add_argument("--stage-dir", type=Path, default=ROOT / "work/teacher-pilot-hf")
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()
    clips, minutes = stage(args.folder, args.stage_dir)
    print(f"staged {clips} clips, {minutes} min -> {args.stage_dir}")
    if not args.push:
        return
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(args.repo, repo_type="dataset", private=False, exist_ok=True)
    commit = api.upload_folder(folder_path=str(args.stage_dir), repo_id=args.repo, repo_type="dataset",
                               commit_message="Teacher pilot: VoxCPM2 vs Supertonic 3 (published rows)")
    print(f"pushed {commit.oid if hasattr(commit, 'oid') else commit} to https://huggingface.co/datasets/{args.repo}")


if __name__ == "__main__":
    main()
