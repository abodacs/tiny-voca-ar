# Smoke: 4 clips through the pair generator inside the same image, before paying for 11k.
import sys, time, json
sys.path.insert(0, "/root/src")
from tiny_voca.infer import load_model
from tiny_voca.vocos_chain import LogMel
from tiny_voca.vocos_pairs import PairedDataset, write_shards
import torch
began=time.time()
model=load_model("/root/runs/v2-a/inference.pt", device="cuda")
analysis=LogMel().to("cuda")
ds=PairedDataset("/root/corpus/r3/annotations/train.jsonl", model, analysis, device="cuda")
print("rows", len(ds), flush=True)
n, secs = write_shards(ds, "/root/corpus/vocos-pairs-smoke", "train", shard_size=4, limit=4)
print(json.dumps({"pairs": n, "audio_seconds": round(secs,2), "wall": round(time.time()-began,1)}), flush=True)
p=torch.load("/root/corpus/vocos-pairs-smoke/train-00000.pt", weights_only=False)[0]
print("shapes", tuple(p["mel"].shape), tuple(p["real"].shape), p["mel"].dtype, p["real"].dtype, flush=True)
