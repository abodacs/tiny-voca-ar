"""Stage + upload corpus v2 round 1 to Hugging Face (plan §P4).

    python scripts/publish_corpus_v2.py --scored work/corpus-v2/modal/scored_manifest.jsonl \
        --audio-root work/corpus-v2/modal/vol --repo abdullah/tiny-voca-ar-v2 \
        --card docs/dataset-card/release-v2.md [--upload]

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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEEP = ["file_name", "text", "spoken_text", "category", "block", "subject", "grade", "origin", "source_id",
        "source_license", "source_url", "voice_id", "teacher_model", "reference_audio", "generation_seed",
        "duration_seconds", "normalized_wer", "normalized_cer", "phones_per_second", "pace_flag",
        "f0_median_hz", "f0_spread_semitones", "pred_mos", "input_form", "has_latin", "latin_term_hits",
        "latin_term_total", "digits_correct", "digits_total", "agreement", "espeak_rate", "split", "condition", "attribution"]


def stage(scored, audio_root, output, excludes, card_path, text_path):
    records = [json.loads(line) for line in scored.read_text(encoding="utf-8").splitlines() if line.strip()]
    text_rows = {r["id"]: r for r in (json.loads(line) for line in
                                     Path(text_path).read_text(encoding="utf-8").splitlines() if line.strip())}
    for record in records:                 # the teacher writes a subset of the text fields
        source = text_rows.get(record["text_id"], {})
        for key in ("spoken_text", "agreement", "espeak_rate", "attribution", "source_license", "source_url"):
            if record.get(key) is None and key in source:
                record[key] = source[key]
    accepted = [r for r in records if r["status"] == "accepted" and r["origin"] not in excludes]
    output.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "validation": 0}
    for record in accepted:
        split = record["split"] if record["split"] in ("train", "validation") else "train"
        target = output / split
        target.mkdir(exist_ok=True)
        source = audio_root / record["audio"]
        if not source.exists():   # a skipped clip once meant a silently empty publish (wrong --audio-root)
            raise SystemExit(f"missing audio for {record['id']}: {source} (audio lives under work/corpus-v2/modal/vol)")
        name = Path(record["audio"]).name
        shutil.copy(source, target / name)
        row = {key: record.get(key) for key in KEEP}
        row["file_name"] = name
        for key in ("latin_term_hits", "latin_term_total", "digits_correct", "digits_total"):
            if row[key] is None:       # a count: no Latin terms / no digits is 0 of 0, not missing
                row[key] = 0
        row["agreement"] = json.dumps(row.get("agreement"), ensure_ascii=False) if isinstance(row.get("agreement"), (dict, list)) else row.get("agreement")
        # Per-split metadata: `datasets` infers each file's column types separately and refuses splits
        # that disagree, so no column may be empty in every row of a split (2026-11-21: latin_term_hits
        # was empty in validation). Counts default to 0 above; see with_features for the declared types.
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
    voices_meta["round"] = ("corpus v2 round 2: every sentence read by both narrators with continuation cloning "
                            "(the narrator sample + its exact transcript as prompt); samples are the unedited originals")
    (voices_dir / "voices.json").write_text(json.dumps(voices_meta, ensure_ascii=False, indent=1), encoding="utf-8")

    card = Path(card_path).read_text(encoding="utf-8")
    (output / "README.md").write_text(with_features(fill_card(card, records, accepted, counts)), encoding="utf-8")
    return {"train": counts["train"], "validation": counts["validation"], "accepted_total": len(accepted)}


def fill_card(card, records, accepted, counts):
    """The card's counts come from the records being published, never typed by hand: a typed
    "2.26 h" outlived two removals (1,438 -> 1,297 clips) on 2026-11-21."""
    import re
    values = {"clips": len(records), "accepted": len(accepted),
              "accepted_pct": f"{len(accepted) / max(len(records), 1):.0%}",
              "hours": f"{sum(r['duration_seconds'] for r in accepted) / 3600:.2f}",
              "train": counts["train"], "validation": counts["validation"]}
    for voice in ("7001", "7003"):
        values[f"clips_{voice}"] = sum(r["voice_id"].endswith(voice) for r in records)
        values[f"accepted_{voice}"] = sum(r["voice_id"].endswith(voice) for r in accepted)
    card = re.sub(r"\{\{(\w+)\}\}", lambda m: f"{values[m.group(1)]:,}" if isinstance(values[m.group(1)], int)
                  else values[m.group(1)], card)
    if "{{" in card:
        raise SystemExit("unfilled placeholder in the dataset card")
    return card


# Declared column types. `datasets` otherwise infers them per split's metadata file, and a column
# that is empty in every row of the small validation split (pace_flag, latin_term_hits) became type
# null there and the splits refused to load together (2026-11-21).
FLOAT = ("duration_seconds", "normalized_wer", "normalized_cer", "phones_per_second", "f0_median_hz",
         "f0_spread_semitones", "pred_mos", "agreement", "espeak_rate")
INT = ("generation_seed", "latin_term_hits", "latin_term_total", "digits_correct", "digits_total")
BOOL = ("has_latin",)


def with_features(card):
    lines = ["dataset_info:", "  features:", "  - name: audio", "    dtype: audio"]
    for key in KEEP:
        if key == "file_name":
            continue
        dtype = "float64" if key in FLOAT else "int64" if key in INT else "bool" if key in BOOL else "string"
        lines += [f"  - name: {key}", f"    dtype: {dtype}"]
    head, rest = card.split("\n---\n", 1)
    return head + "\n" + "\n".join(lines) + "\n---\n" + rest


def upload(staged, repo):
    """Publish as Parquet shards + the card + voices/.

    1,438 loose FLAC files cost one Hub request each to load, and a free account is limited to
    1,000 requests per 5 minutes: users hit HTTP 429 just loading the dataset (2026-11-21). The
    staged folder is loaded locally (which also proves it loads) and pushed as Parquet; the repo
    then mirrors exactly: card, voices/, data/*.parquet. Anything else is removed."""
    from datasets import load_dataset
    from huggingface_hub import CommitOperationDelete, HfApi
    api = HfApi()
    api.create_repo(repo_id=repo, repo_type="dataset", private=True, exist_ok=True)
    dataset = load_dataset(str(staged))
    dataset.push_to_hub(repo, private=True)
    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(staged / "voices"), path_in_repo="voices")
    card = (staged / "README.md").read_text(encoding="utf-8")
    keep_prefixes = ("data/", "voices/")
    stale = [f for f in api.list_repo_files(repo, repo_type="dataset")
             if not f.startswith(keep_prefixes) and f not in ("README.md", ".gitattributes")]
    if stale:
        api.create_commit(repo, repo_type="dataset", operations=[CommitOperationDelete(path_in_repo=f) for f in stale],
                          commit_message=f"remove {len(stale)} loose files (now in data/*.parquet)")
    body = card.split("\n---\n", 1)[1]                    # card body is ours; push_to_hub owns the YAML
    from huggingface_hub import hf_hub_download
    current = open(hf_hub_download(repo, "README.md", repo_type="dataset", force_download=True), encoding="utf-8").read()
    yaml = current.split("\n---\n", 1)[0]
    if not current.endswith(body):
        api.upload_file(path_or_fileobj=(yaml + "\n---\n" + body).encode("utf-8"), path_in_repo="README.md",
                        repo_id=repo, repo_type="dataset", commit_message="dataset card")
    return {"repo": repo, "visibility": "private", "removed_stale": len(stale),
            "rows": {k: v.num_rows for k, v in dataset.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scored", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--repo", default="abdullah/tiny-voca-ar-v2")
    parser.add_argument("--exclude-origin", action="append", default=[])
    parser.add_argument("--card", type=Path, default=ROOT / "docs/dataset-card/release-v2.md",
                        help="dataset card template; counts come from the scored manifest")
    parser.add_argument("--text", type=Path, default=ROOT / "data/text/corpus_v2_r3.jsonl",
                        help="source text rows, used to fill fields the teacher does not write")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    staged = ROOT / "work" / "corpus-v2" / "hf"
    if staged.exists():
        shutil.rmtree(staged)
    summary = stage(args.scored, args.audio_root, staged, set(args.exclude_origin), args.card, args.text)
    print(json.dumps(summary, ensure_ascii=False))
    if args.upload:
        print(json.dumps(upload(staged, args.repo), ensure_ascii=False))


if __name__ == "__main__":
    main()
