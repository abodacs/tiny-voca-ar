"""Push the round-3 render from the Modal volume to a PRIVATE Hugging Face repo.

Modal -> Hub, with no laptop download. The 2026-12-01 fetch died on the way
down (shards 4-7: "Network is unreachable") while the volume itself is complete:
15,343 clips rendered, 11,066 accepted. This job runs on a CPU container, reads
the volume directly, combines the eight score shards, stages the audiofolder,
and uploads Parquet shards + the card + voices/.

    python3 scripts/budget.py check E28-r3-publish --cap 2.0
    modal run scripts/modal_publish_r3.py --dry-run     # combine + counts, no upload
    modal run scripts/modal_publish_r3.py --upload      # stage + Parquet + card
    python3 scripts/budget.py done E28-r3-publish --gpu cpu --seconds <billed>

Staging reuses ``publish_corpus_v2.stage`` and ``.upload`` so the round-3 repo
lands in exactly the round-2 shape (Parquet, not loose FLAC: 1,438 loose files
once cost Hub users HTTP 429 on load).
"""

import json
from pathlib import Path

import modal

app = modal.App("tiny-voca-ar-publish-r3")
store = modal.Volume.from_name("tiny-voca-corpus-v2", create_if_missing=True)
VOLUMES = {"/root/corpus": store}
SCORED_DIR = "score-1796130544"
REPO = "abdullah/tiny-voca-ar-v2-r3"
TOKEN_FILE = Path.home() / ".cache" / "huggingface" / "token"
CAP = 2.0

image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("libsndfile1")
         .pip_install("datasets==3.6.0", "huggingface_hub==0.36.2", "soundfile", "pyarrow")
         .add_local_dir("scripts", "/root/scripts", ignore=["__pycache__"])
         .add_local_dir("data/text", "/root/data/text")
         .add_local_dir("data/voices/voxcpm2", "/root/data/voices/voxcpm2")
         .add_local_dir("docs/dataset-card", "/root/docs/dataset-card"))


@app.function(image=image, cpu=4.0, memory=16384, timeout=5400, volumes=VOLUMES)
def publish(repo: str = REPO, scored_dir: str = SCORED_DIR, text: str = "/root/data/text/corpus_v2_r3.jsonl",
            card: str = "/root/docs/dataset-card/release-r3.md", audio_root: str = "/root/corpus",
            excludes: str = "", do_upload: bool = False, hf_token: str = ""):
    """Combine score shards, stage the accepted clips, upload. Idempotent: rerunning resumes the push."""
    import json
    import os
    import subprocess
    import sys
    import time
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token    # passes as an argument: a conditional Secret in the
                                             # decorator broke the dependency list (2026-12-01)
    begun = time.time()
    store.reload()

    combined = "/tmp/scored.jsonl"
    print(f"combining /root/corpus/{scored_dir} ...", flush=True)
    subprocess.run([sys.executable, "/root/scripts/combine_score_shards.py",
                    "--dir", f"/root/corpus/{scored_dir}", "--out", combined], check=True)
    records = [json.loads(line) for line in open(combined, encoding="utf-8") if line.strip()]
    accepted = [r for r in records if r["status"] == "accepted"]
    hours = sum(r["duration_seconds"] for r in accepted) / 3600
    voices = {v: sum(r["voice_id"].endswith(v) for r in accepted) for v in ("7001", "7003")}
    summary = {"clips": len(records), "accepted": len(accepted),
               "accepted_pct": round(len(accepted) / max(len(records), 1) * 100, 1),
               "hours": round(hours, 2), "accepted_7001": voices["7001"], "accepted_7003": voices["7003"],
               "combine_seconds": round(time.time() - begun, 1)}
    print(json.dumps(summary), flush=True)
    if not accepted:
        raise SystemExit("no accepted clips; nothing to publish")
    if not do_upload:
        print("dry run: stopped before staging/upload", flush=True)
        return summary

    sys.path[:0] = ["/root/scripts"]
    import shutil
    from pathlib import Path as P
    import publish_corpus_v2 as mod

    staged = P("/tmp/hf")
    if staged.exists():
        shutil.rmtree(staged)
    counts = mod.stage(P(combined), P(audio_root), staged, set(x for x in excludes.split(",") if x), P(card), P(text))
    print(json.dumps({"staged": counts, "seconds": round(time.time() - begun, 1)}), flush=True)
    result = mod.upload(staged, repo)
    result.update({"seconds": round(time.time() - begun, 1)})
    print(json.dumps(result), flush=True)
    return {**summary, **result}


@app.local_entrypoint()
def main(repo: str = REPO, scored_dir: str = SCORED_DIR, excludes: str = "", upload: bool = False):
    token = TOKEN_FILE.read_text(encoding="utf-8").strip() if TOKEN_FILE.exists() else ""
    print(json.dumps(publish.remote(repo, scored_dir, "/root/data/text/corpus_v2_r3.jsonl",
                                    "/root/docs/dataset-card/release-r3.md", "/root/corpus",
                                    excludes, upload, token)), flush=True)
