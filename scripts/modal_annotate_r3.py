"""Round-3 training annotations (E30) on Modal: accepted clips -> features -> alignments.

Source: the round-3 render on Volume ``tiny-voca-corpus-v2``. The eight score shards in
``score-1796130544`` are combined with ``scripts/combine_score_shards.py``, exactly as
``scripts/modal_publish_r3.py`` combined them for the private HF dataset
``abdullah/tiny-voca-ar-v2-r3`` (11,066 accepted clips). Target: Volume ``tiny-voca-corpus``,
which ``scripts/modal_train.py`` mounts at ``/root/corpus``:

    <root>/inputs/shard-<k>-<split>.jsonl   prepare input, one file per shard and split
    <root>/shard-<k>/features/...           acoustic features (tiny_voca.prepare, CPU)
    <root>/{train,validation}.jsonl          merged acoustic root (paths point into shard-<k>/features)
    <root>/annotations/                      alignments (tiny_voca.annotate, T4)

The v1 corpus (``/corpus/annotations`` and ``/corpus/shard-<k>``) is never touched. Train with
``modal run --detach scripts/modal_train.py --annotations <root>/annotations ...``.

    M=/home/abdullah/miniconda3/bin; export PATH=$M:$PATH
    modal run --detach scripts/modal_annotate_r3.py --stage smoke             # X1: r3-smoke, validation + 300 train
    modal run --detach scripts/modal_annotate_r3.py --stage full --shards 16  # E30: r3, every accepted clip
    python3 scripts/budget.py done E30-prepare --gpu cpu --seconds <printed> --note "..."
    python3 scripts/budget.py done E30-annotate --gpu T4 --seconds <printed> --note "..."

The whole chain runs inside one spawned ``pipeline`` call, so a laptop that drops off the
network does not stop it (a ``.remote()`` call is cancelled with the client; it happened on
2026-12-01). The result is written to ``<root>/pipeline.json``. Every step resumes: prepare and
annotate keep journals.

Voice names: the render writes ``designed-narrator-7001``/``-7003``; ``Config.speakers`` is
``("7001", "7003")``, so the input rows carry the short name. Text: the scored ``text`` column
(the vocalized row text). Its phonemes equal ``teacher_text``'s on all 7,672 corpus rows
(checked 2026-12-01), so the alignment target is what the teacher read.

Aligner offset: unchanged at -19 ms (E29; the human ClArTTS control measured -14.7 ms, inside
the +-5 ms keep window).
"""

import json

import modal

app = modal.App("tiny-voca-ar-annotate-r3")

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch~=2.9.0", "torchaudio~=2.9.0", "transformers>=4.40,<5", "huggingface-hub>=0.34,<2",
                      "numpy", "scipy", "soundfile", "librosa")
         .add_local_dir("src", "/root/src")
         .add_local_file("scripts/combine_score_shards.py", "/root/combine_score_shards.py"))

render = modal.Volume.from_name("tiny-voca-corpus-v2")          # must exist: never create an empty one here
corpus = modal.Volume.from_name("tiny-voca-corpus")
hf_cache = modal.Volume.from_name("tiny-voca-hf-cache", create_if_missing=True)
SCORED_DIR = "score-1796130544"
SMOKE_TRAIN = 300
SPLITS = ("train", "validation")
VOICES = ("7001", "7003")
PROVENANCE = ("text_id", "origin", "source_id", "source_license", "source_url", "teacher_model", "reference_audio")


def _inputs(root, shards, smoke):
    """Accepted clips -> per-shard, per-split prepare inputs. Deterministic, so a rerun writes the same bytes."""
    import collections
    import hashlib
    import os
    import subprocess
    import sys
    subprocess.run([sys.executable, "/root/combine_score_shards.py", "--dir", f"/root/render/{SCORED_DIR}",
                    "--out", "/tmp/scored.jsonl"], check=True)
    raw = open("/tmp/scored.jsonl", "rb").read()
    revision = f"{SCORED_DIR}-{hashlib.sha256(raw).hexdigest()[:16]}"
    records = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    rows = []
    for record in records:
        if record["status"] != "accepted":
            continue
        voice = record["voice_id"].rsplit("-", 1)[-1]
        if voice not in VOICES:
            raise SystemExit(f"unknown voice {record['voice_id']!r} in {record['id']}")
        if record["split"] not in SPLITS:
            raise SystemExit(f"unexpected split {record['split']!r} in {record['id']}")
        rows.append({"id": record["id"], "text": record["text"], "voice_id": voice, "split": record["split"],
                     "audio": f"/root/render/{record['audio']}", "duration_seconds": record["duration_seconds"],
                     **{key: record[key] for key in PROVENANCE if key in record}})
    if smoke:
        rows = ([r for r in rows if r["split"] == "validation"]
                + [r for r in rows if r["split"] == "train"][:SMOKE_TRAIN])
    missing = [r["audio"] for r in rows if not os.path.exists(r["audio"])]
    if missing:
        raise SystemExit(f"{len(missing)} accepted clips have no audio on the render volume, e.g. {missing[:3]}")
    folder = f"/root/corpus/{root}/inputs"
    os.makedirs(folder, exist_ok=True)
    for k in range(shards):
        for split in SPLITS:
            part = [r for index, r in enumerate(x for x in rows if x["split"] == split) if index % shards == k]
            with open(f"{folder}/shard-{k}-{split}.jsonl", "w", encoding="utf-8") as stream:
                stream.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in part)
    corpus.commit()
    counts = collections.Counter((r["split"], r["voice_id"]) for r in rows)
    return {"revision": revision, "scored": len(records), "clips": len(rows),
            "hours": round(sum(r["duration_seconds"] for r in rows) / 3600, 2),
            "by_split_voice": {f"{s}/{v}": n for (s, v), n in sorted(counts.items())}}


@app.function(image=image, cpu=2.0, memory=4096, timeout=6 * 3600,
              volumes={"/root/corpus": corpus, "/root/render": render.read_only()})
def prepare_shard(root: str, k: int):
    """Acoustic features for one shard, both splits (tiny_voca.prepare; pYIN on CPU)."""
    import os
    import subprocess
    import sys
    import time
    begun = time.time()
    corpus.reload()
    environment = {**os.environ, "PYTHONPATH": "/root/src"}
    output = f"/root/corpus/{root}/shard-{k}/features"
    results = {}
    for split in SPLITS:
        source = f"/root/corpus/{root}/inputs/shard-{k}-{split}.jsonl"
        if not open(source, encoding="utf-8").read().strip():
            results[split] = "empty"
            continue
        command = [sys.executable, "-m", "tiny_voca.prepare", "--inputs", source, "--output", output, "--split", split]
        if os.path.exists(f"{output}/{split}.preparation.json"):
            command.append("--resume")
        results[split] = subprocess.run(command, env=environment).returncode
        corpus.commit()
    return {"shard": k, "codes": results, "seconds": round(time.time() - begun)}


@app.function(image=image, gpu="T4", timeout=8 * 3600,
              volumes={"/root/corpus": corpus, "/root/.cache/huggingface": hf_cache})
def annotate(root: str, shards: int, revision: str, limit: int = 0):
    """Merge the shards' features into one acoustic root, then align every clip."""
    import os
    import subprocess
    import sys
    import time
    begun = time.time()
    corpus.reload()
    base = f"/root/corpus/{root}"
    parts = [f"shard-{k}" for k in range(shards)]
    schema, merged = None, {}
    for split in SPLITS:
        rows, rejected = [], 0
        for part in parts:
            folder = f"{base}/{part}/features"
            meta_path = f"{folder}/{split}.preparation.json"
            if not os.path.exists(meta_path):
                continue                                  # a shard with no rows of this split
            meta = json.load(open(meta_path))
            if not meta.get("complete"):
                raise RuntimeError(f"{folder}: {split} features are not complete")
            schema = schema or open(f"{folder}/features.json").read()
            rejected += meta.get("rejected", 0)
            for line in open(f"{folder}/{split}.jsonl", encoding="utf-8"):
                if line.strip():
                    row = json.loads(line)
                    row["path"] = f"{part}/features/{row['path']}"
                    row["record_key"] = f"{part}:{row['record_key']}"
                    rows.append(row)
        with open(f"{base}/{split}.jsonl", "w", encoding="utf-8") as stream:
            stream.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        with open(f"{base}/{split}.preparation.json", "w") as stream:
            json.dump({"identity": {"merged_from": parts}, "complete": True, "accepted": len(rows),
                       "rejected": rejected}, stream)
        merged[split] = {"accepted": len(rows), "rejected": rejected}
    if schema is None:
        raise RuntimeError(f"{base}: no shard has prepared features")
    open(f"{base}/features.json", "w").write(schema)
    corpus.commit()

    from huggingface_hub import snapshot_download                     # the aligner loads with local_files_only
    sys.path[:0] = ["/root/src"]
    from tiny_voca.align import ALIGNER_MODEL
    snapshot_download(ALIGNER_MODEL)
    hf_cache.commit()

    environment = {**os.environ, "PYTHONPATH": "/root/src", "HF_HUB_OFFLINE": "1"}
    command = [sys.executable, "-m", "tiny_voca.annotate", "--features", base, "--output", f"{base}/annotations",
               "--dataset-revision", revision, "--splits", *SPLITS]
    if limit:
        command += ["--limit", str(limit)]
    if os.path.exists(f"{base}/annotations/annotations.json"):
        command.append("--resume")
    code = subprocess.run(command, env=environment).returncode
    corpus.commit()
    summary_path = f"{base}/annotations/summary.json"
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    return {"code": code, "features": merged, "summary": summary, "seconds": round(time.time() - begun)}


@app.function(image=image, cpu=0.5, memory=2048, timeout=12 * 3600,
              volumes={"/root/corpus": corpus, "/root/render": render.read_only()})
def pipeline(root: str, shards: int, smoke: bool):
    """inputs -> prepare (parallel CPU shards) -> merge + annotate (one T4). Runs remotely end to end."""
    import time
    begun = time.time()
    inputs = _inputs(root, shards, smoke)
    print(json.dumps({"inputs": inputs}), flush=True)
    prepared = list(prepare_shard.starmap([(root, k) for k in range(shards)]))
    print(json.dumps({"prepared": prepared}), flush=True)
    failed = [p for p in prepared if any(code not in (0, "empty") for code in p["codes"].values())]
    if failed:
        raise SystemExit(f"prepare failed on {len(failed)} shards: {failed}")
    annotated = annotate.remote(root, shards, inputs["revision"])
    result = {"root": root, "inputs": inputs, "annotated": annotated,
              "cpu_seconds": sum(p["seconds"] for p in prepared),     # each prepare container has 2 cores
              "t4_seconds": annotated["seconds"], "wall_seconds": round(time.time() - begun)}
    corpus.reload()
    with open(f"/root/corpus/{root}/pipeline.json", "w", encoding="utf-8") as stream:   # readable after a lost client
        json.dump(result, stream, ensure_ascii=False, indent=1)
    corpus.commit()
    return result


def _reserve(identifier, cap):
    import subprocess
    import sys
    result = subprocess.run([sys.executable, "scripts/budget.py", "check", identifier, "--cap", str(cap)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(result.stderr or result.stdout)
    print(result.stdout.strip(), flush=True)


@app.local_entrypoint()
def main(stage: str = "smoke", shards: int = 16):
    if stage == "smoke":
        root, prefix, prepare_cap, annotate_cap, shards, smoke = "r3-smoke", "E30-smoke", 0.10, 0.25, 1, True
    elif stage == "full":
        root, prefix, prepare_cap, annotate_cap, smoke = "r3", "E30", 1.20, 2.40, False
    else:
        raise SystemExit("stage must be smoke or full")
    _reserve(f"{prefix}-prepare", prepare_cap)
    _reserve(f"{prefix}-annotate", annotate_cap)
    # spawn, not remote: a .remote() call is cancelled when the laptop's client dies (2026-12-01, a DNS drop
    # cancelled the first smoke at 22:44). A spawned call in a detached app runs on; its result also lands
    # in <root>/pipeline.json on Volume tiny-voca-corpus.
    call = pipeline.spawn(root, shards, smoke)
    print(f"function call {call.object_id}; result also in tiny-voca-corpus:{root}/pipeline.json", flush=True)
    result = call.get()
    print(json.dumps(result, ensure_ascii=False), flush=True)
    print(f"close the ledger with:\n  python3 scripts/budget.py done {prefix}-prepare --gpu cpu "
          f"--seconds {result['cpu_seconds']}   # container seconds (the cpu rate is per 2-core container)\n"
          f"  python3 scripts/budget.py done {prefix}-annotate --gpu T4 --seconds {result['t4_seconds']}", flush=True)
    print(f"train with: --annotations {root}/annotations", flush=True)
