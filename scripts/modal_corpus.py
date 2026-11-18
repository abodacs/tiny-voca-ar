"""The release corpus (E3) and its features and alignments (E4), all on Modal.

    M=/home/abdullah/miniconda3/bin; export PATH=$M:$PATH
    modal run --detach scripts/modal_corpus.py --stage smoke --cap 0.6                 # 40 sentences, measure the rate
    modal run --detach scripts/modal_corpus.py --stage generate --shards 8 --cap 12 --max-seconds 9000
    modal run --detach scripts/modal_corpus.py --stage prepare --shards 8 --cap 0.5
    modal run --detach scripts/modal_corpus.py --stage annotate --shards 8 --cap 1.0

Text: ``data/text/corpus_v1.jsonl`` (``scripts/build_corpus.py``). Voice: the
studio reference of the Arabic Speech Corpus talent (CC BY 4.0, recorded with
consent for a speech corpus), ``work/voices/release``, speaker id M2. Teacher:
SILMA TTS at 48 sampling steps (Abdullah's choice after listening,
2026-11-18). Every clip goes through ``scripts/generate_audio.py`` unchanged:
Whisper, the vowel judge, the digit gate, one retry.

Rows are dealt to shards by position (row i goes to shard i % shards). Each
shard writes its own journal under ``/corpus/shard-<k>`` on Volume
``tiny-voca-corpus``, so a stopped shard resumes where it stopped. Features
(``tiny_voca.prepare``) are made per shard on CPU containers, then merged into
one acoustic root, ``/corpus``, whose ``train.jsonl`` and ``validation.jsonl``
point at ``shard-<k>/features/...``. Alignment (``tiny_voca.annotate``) writes
``/corpus/annotations``, which ``scripts/modal_train.py`` reads from the same
Volume.

Budget: every stage reserves its cap in experiments/ledger.jsonl before it
launches (ids E13-smoke, E3, E4-prepare, E4-annotate). Close each with the
measured seconds afterwards: ``python3 scripts/budget.py done <id> --gpu T4 --seconds <s>``.
"""

import modal

app = modal.App("tiny-voca-ar-corpus")

image = (modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg").run_commands(
    "pip install --no-deps silma-tts",
    "pip install 'torch~=2.9.0' 'torchaudio~=2.9.0' vocos x_transformers torchdiffeq ema_pytorch hydra-core cached_path pydub"
    " soundfile faster-whisper jiwer scipy numpy transformers matplotlib librosa unidecode",
).add_local_dir("src", "/root/src").add_local_dir("scripts", "/root/scripts", ignore=["__pycache__"])
 .add_local_file("data/text/corpus_v1.jsonl", "/root/data/corpus_v1.jsonl")
 .add_local_dir("work/voices/release", "/root/voices"))

corpus = modal.Volume.from_name("tiny-voca-corpus", create_if_missing=True)
hf_cache = modal.Volume.from_name("tiny-voca-hf-cache", create_if_missing=True)
VOLUMES = {"/root/corpus": corpus, "/root/.cache/huggingface": hf_cache}
STEPS = 48
SEED = 20261118


def _rows(shard, shards, limit=None):
    lines = [line for line in open("/root/data/corpus_v1.jsonl", encoding="utf-8") if line.strip()]
    lines = lines[:limit] if limit else lines
    return [line for index, line in enumerate(lines) if index % shards == shard]


@app.function(image=image, gpu="T4", timeout=6 * 3600, volumes=VOLUMES)
def generate(shard, shards, root, max_seconds, limit=None, hf_token=""):
    import os
    import subprocess
    import sys
    import time
    begun = time.time()
    os.makedirs(f"/root/corpus/{root}", exist_ok=True)
    scripts = f"/root/corpus/{root}/scripts.jsonl"
    with open(scripts, "w", encoding="utf-8") as stream:
        stream.writelines(_rows(shard, shards, limit))
    environment = {**os.environ, "PYTHONPATH": "/root/src"}
    if hf_token:
        environment["HF_TOKEN"] = hf_token
    command = [sys.executable, "/root/scripts/generate_audio.py", "--scripts", scripts, "--root", f"/root/corpus/{root}",
               "--references", "/root/voices", "--steps", str(STEPS), "--seed", str(SEED), "--max-seconds", str(max_seconds)]
    code = subprocess.run(command, env=environment).returncode
    corpus.commit()
    progress = open(f"/root/corpus/{root}/progress.json").read() if os.path.exists(f"/root/corpus/{root}/progress.json") else "{}"
    return {"shard": shard, "code": code, "seconds": round(time.time() - begun), "progress": progress}


@app.function(image=image, cpu=2.0, memory=4096, timeout=3 * 3600, volumes={"/root/corpus": corpus})
def prepare(root):
    import os
    import subprocess
    import sys
    import time
    begun = time.time()
    environment = {**os.environ, "PYTHONPATH": "/root/src"}
    codes = []
    for split in ("train", "validation"):
        command = [sys.executable, "-m", "tiny_voca.prepare", "--inputs", f"/root/corpus/{root}/manifest.jsonl",
                   "--output", f"/root/corpus/{root}/features", "--split", split]
        if os.path.exists(f"/root/corpus/{root}/features/{split}.preparation.json"):
            command.append("--resume")
        codes.append(subprocess.run(command, env=environment).returncode)
    corpus.commit()
    return {"root": root, "codes": codes, "seconds": round(time.time() - begun)}


@app.function(image=image, gpu="T4", timeout=3 * 3600, volumes=VOLUMES)
def annotate(roots, revision):
    """Merge the shards' features into one acoustic root, then align every clip."""
    import json
    import os
    import subprocess
    import sys
    import time
    begun = time.time()
    corpus.reload()
    base = "/root/corpus"
    schema = None
    for split in ("train", "validation"):
        rows, rejected = [], 0
        for root in roots:
            folder = f"{base}/{root}/features"
            meta = json.load(open(f"{folder}/{split}.preparation.json"))
            if not meta.get("complete"):
                raise RuntimeError(f"{folder}: {split} features are not complete")
            schema = schema or open(f"{folder}/features.json").read()
            rejected += meta.get("rejected", 0)
            for line in open(f"{folder}/{split}.jsonl", encoding="utf-8"):
                if line.strip():
                    row = json.loads(line)
                    row["path"] = f"{root}/features/{row['path']}"
                    row["record_key"] = f"{root}:{row['record_key']}"
                    rows.append(row)
        with open(f"{base}/{split}.jsonl", "w", encoding="utf-8") as stream:
            stream.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        with open(f"{base}/{split}.preparation.json", "w") as stream:
            json.dump({"identity": {"merged_from": roots}, "complete": True, "accepted": len(rows), "rejected": rejected}, stream)
    open(f"{base}/features.json", "w").write(schema)
    environment = {**os.environ, "PYTHONPATH": "/root/src", "HF_HUB_OFFLINE": "1"}
    command = [sys.executable, "-m", "tiny_voca.annotate", "--features", base, "--output", f"{base}/annotations",
               "--dataset-revision", revision, "--splits", "train", "validation"]
    if os.path.exists(f"{base}/annotations/annotations.json"):
        command.append("--resume")
    code = subprocess.run(command, env=environment).returncode
    corpus.commit()
    summary = open(f"{base}/annotations/summary.json").read() if os.path.exists(f"{base}/annotations/summary.json") else "{}"
    return {"code": code, "seconds": round(time.time() - begun), "summary": summary}


@app.function(image=image, cpu=4.0, memory=8192, timeout=4 * 3600, volumes={"/root/corpus": corpus})
def publish_dataset(roots, repo, card, notice, hf_token, tag):
    """Accepted clips of every shard, as an audiofolder dataset, to a PRIVATE Hub repository."""
    import json
    import os
    import shutil
    import time
    from huggingface_hub import HfApi
    begun = time.time()
    corpus.reload()
    stage = "/tmp/dataset"
    keep = ("text", "category", "origin", "source_id", "source_license", "source_url", "voice_id", "teacher_model",
            "duration_seconds", "generation_seed", "normalized_wer", "asr_transcript")
    counts = {}
    for split in ("train", "validation"):
        os.makedirs(f"{stage}/{split}", exist_ok=True)
        with open(f"{stage}/{split}/metadata.jsonl", "w", encoding="utf-8") as stream:
            for root in roots:
                for line in open(f"/root/corpus/{root}/manifest.jsonl", encoding="utf-8"):
                    row = json.loads(line)
                    if row["split"] != split:
                        continue
                    name = os.path.basename(row["audio"])
                    shutil.copy(f"/root/corpus/{root}/{row['audio']}", f"{stage}/{split}/{name}")
                    stream.write(json.dumps({"file_name": name, "id": row["id"], **{k: row.get(k) for k in keep}},
                                            ensure_ascii=False) + "\n")
                    counts[split] = counts.get(split, 0) + 1
    open(f"{stage}/README.md", "w", encoding="utf-8").write(card)
    open(f"{stage}/NOTICE.md", "w", encoding="utf-8").write(notice)
    api = HfApi(token=hf_token)
    if api.repo_exists(repo, repo_type="dataset"):
        if not api.repo_info(repo, repo_type="dataset").private:
            raise RuntimeError(f"{repo} is public; this function only publishes privately")
    else:
        api.create_repo(repo, repo_type="dataset", private=True)
    api.upload_large_folder(repo_id=repo, repo_type="dataset", folder_path=stage)
    head = api.repo_info(repo, repo_type="dataset").sha
    api.create_tag(repo, repo_type="dataset", tag=tag, revision=head, tag_message=f"tiny-voca-ar corpus {tag}")
    return {"counts": counts, "commit": head, "seconds": round(time.time() - begun)}


def _reserve(identifier, cap):
    import subprocess
    import sys
    result = subprocess.run([sys.executable, "scripts/budget.py", "check", identifier, "--cap", str(cap)], capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(result.stderr or result.stdout)
    print(result.stdout.strip(), flush=True)


@app.local_entrypoint()
def main(stage: str, shards: int = 8, cap: float = 0.0, max_seconds: int = 9000, limit: int = 40):
    import hashlib
    import json
    from pathlib import Path
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    token = token_file.read_text(encoding="utf-8").strip() if token_file.exists() else ""
    roots = [f"shard-{k}" for k in range(shards)]
    if stage == "smoke":
        _reserve("E13-smoke", cap or 0.6)
        print(json.dumps(generate.remote(0, 1, "smoke", 2400, limit=limit, hf_token=token)), flush=True)
    elif stage == "generate":
        _reserve("E3", cap)
        for result in generate.starmap([(k, shards, roots[k], max_seconds, None, token) for k in range(shards)]):
            print(json.dumps(result), flush=True)
    elif stage == "prepare":
        _reserve("E4-prepare", cap or 0.5)
        for result in prepare.map(roots):
            print(json.dumps(result), flush=True)
    elif stage == "annotate":
        _reserve("E4-annotate" if cap >= 0.5 else "E4-annotate-resume", cap or 1.0)
        revision = hashlib.sha256(Path("data/text/corpus_v1.jsonl").read_bytes()).hexdigest()[:16]
        print(json.dumps(annotate.remote(roots, revision)), flush=True)
    elif stage == "dataset":
        _reserve("E7-dataset", cap or 0.3)
        card = Path("docs/dataset-card/release-v1.md").read_text(encoding="utf-8")
        notice = Path("docs/model-card/NOTICE.md").read_text(encoding="utf-8")
        print(json.dumps(publish_dataset.remote(roots, "abdullah/tiny-voca-ar", card, notice, token, "v0.1.0")), flush=True)
    else:
        raise SystemExit("stage must be smoke, generate, prepare, annotate or dataset")
