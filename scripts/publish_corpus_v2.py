"""Stage + upload corpus v2 round 1 to Hugging Face (plan §P4).

    python scripts/publish_corpus_v2.py --scored work/corpus-v2/modal/scored_manifest.jsonl \
        --audio-root work/corpus-v2/modal --repo abdullah/tiny-voca-ar-v2 [--upload]

Stages to work/corpus-v2/hf/ in audiofolder layout (train/validation with
metadata.jsonl + FLAC), copies the narrator voices + voices.json, renders the
dataset card from docs/dataset-card/release-v2.md, and — with --upload —
creates the repo PRIVATE (never flips visibility; Abdullah flips after
listening) and uploads. Course rows publish by Abdullah's decision; one flag
holds them back:

    --exclude-origin moe-exam --exclude-origin alam-almarifa
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEEP = ["file_name", "text", "spoken_text", "category", "block", "subject", "grade", "origin", "source_id",
        "source_license", "source_url", "voice_id", "teacher_model", "reference_audio", "generation_seed",
        "duration_seconds", "normalized_wer", "normalized_cer", "phones_per_second", "pace_flag",
        "f0_median_hz", "f0_spread_semitones", "pred_mos", "input_form", "has_latin", "latin_term_hits",
        "latin_term_total", "digits_correct", "digits_total", "agreement", "espeak_rate", "split"]


def stage(scored, audio_root, output, excludes):
    records = [json.loads(line) for line in scored.read_text(encoding="utf-8").splitlines() if line.strip()]
    accepted = [r for r in records if r["status"] == "accepted" and r["origin"] not in excludes]
    output.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "validation": 0}
    for record in accepted:
        split = record["split"] if record["split"] in ("train", "validation") else "train"
        target = output / split
        target.mkdir(exist_ok=True)
        source = audio_root / record["audio"]
        if not source.exists():
            print(f"missing audio for {record['id']}", file=sys.stderr)
            continue
        name = Path(record["audio"]).name
        shutil.copy(source, target / name)
        row = {key: record.get(key) for key in KEEP}
        row["file_name"] = name
        row["agreement"] = json.dumps(row.get("agreement"), ensure_ascii=False) if isinstance(row.get("agreement"), (dict, list)) else row.get("agreement")
        with (target / "metadata.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[split] += 1

    voices_dir = output / "voices"
    voices_dir.mkdir(exist_ok=True)
    voices_meta = json.loads((ROOT / "data" / "voices" / "voxcpm2" / "voices.json").read_text(encoding="utf-8"))
    for source in (ROOT / "data" / "voices" / "voxcpm2").glob("*.wav"):
        shutil.copy(source, voices_dir / source.name)
    for voice_id in ("designed-narrator-7001", "designed-narrator-7003"):
        source = audio_root / "voices" / f"{voice_id}.wav"
        if source.exists():
            shutil.copy(source, voices_dir / f"{voice_id}.wav")
    voices_meta["round"] = "corpus v2 round 1: every sentence read by both narrators"
    (voices_dir / "voices.json").write_text(json.dumps(voices_meta, ensure_ascii=False, indent=1), encoding="utf-8")

    card = (ROOT / "docs" / "dataset-card" / "release-v2.md").read_text(encoding="utf-8")
    (output / "README.md").write_text(card, encoding="utf-8")
    return {"train": counts["train"], "validation": counts["validation"], "accepted_total": len(accepted)}


def upload(staged, repo):
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo_id=repo, private=True, exist_ok=True)
    api.upload_large_folder(repo_id=repo, folder_path=str(staged))
    return {"repo": repo, "visibility": "private"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scored", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--repo", default="abdullah/tiny-voca-ar-v2")
    parser.add_argument("--exclude-origin", action="append", default=[])
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    staged = ROOT / "work" / "corpus-v2" / "hf"
    if staged.exists():
        shutil.rmtree(staged)
    summary = stage(args.scored, args.audio_root, staged, set(args.exclude_origin))
    print(json.dumps(summary, ensure_ascii=False))
    if args.upload:
        print(json.dumps(upload(staged, args.repo), ensure_ascii=False))


if __name__ == "__main__":
    main()
