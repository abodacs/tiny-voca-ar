"""Paired data for the Vocos fine-tune: (TTS waveform, real recording).

The TTS side is teacher-forced exactly as ``tiny_voca.train`` renders it at
line 85: recorded durations, recorded prosody, recorded F0, and a random
oscillator phase. Nothing about the recording changes.

Stored per pair: ``mel`` = log-mel of the TTS waveform (the Vocos front end is
fixed, so the waveform need not be kept), and ``real`` = the recording. 100 bins
instead of 24 kHz samples; the recording is stored once.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .config import Config
from .data import AnnotatedDataset, collate as collate_annotations

SAMPLE_RATE = 24000


class PairedDataset(Dataset):
    """Streams teacher-forced pairs. ``__getitem__`` renders one clip per call."""

    def __init__(self, manifest, model, analysis, config=None, acoustic_root=None, device="cpu"):
        self.annotations = AnnotatedDataset(manifest, config or Config(), acoustic_root=acoustic_root)
        self.model = model
        self.analysis = analysis
        self.device = device

    def __len__(self):
        return len(self.annotations)

    @torch.inference_mode()
    def __getitem__(self, index):
        item = self.annotations[index]
        # The dataset yields CPU tensors; the model lives on ``device``.
        batch = {key: value.to(self.device) for key, value in collate_annotations([item]).items()}
        m = self.model
        hidden, token_mask = m.encode(batch["tokens"], batch["stress"], batch["token_lengths"], batch["speakers"])
        frames, frame_mask, lengths = m.expand(hidden, batch["durations"], token_mask, batch["speakers"])
        prosody_hidden, _ = m.predict_prosody(frames, frame_mask)
        acoustic = m.decode(prosody_hidden, batch["prosody"].to(prosody_hidden.dtype), frame_mask)
        phase = 2 * math.pi * torch.rand(len(lengths), device=lengths.device)
        generated = m.vocoder(acoustic, m.frequency(batch["prosody"][..., 0]), lengths, phase=phase)
        n_hop = self.annotations.config.hop
        samples = item["mel"].shape[0] * n_hop
        generated = generated[0, :samples]
        return {
            "id": self.annotations.rows[index]["id"],
            "mel": self.analysis(generated[None].to(self.device))[0].half().cpu(),
            "real": item["wave"][:samples].half(),
        }


def write_shards(dataset, output, split, shard_size=250, limit=0, log=print):
    """Write ``<split>-NNNNN.pt`` shards and a small JSON summary."""
    from pathlib import Path
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    total = len(dataset) if not limit else min(limit, len(dataset))
    chunks, written, seconds = [], 0, 0.0
    for index in range(total):
        pair = dataset[index]
        chunks.append(pair)
        seconds += pair["real"].numel() / SAMPLE_RATE
        if len(chunks) >= shard_size:
            path = output / f"{split}-{written:05d}.pt"
            torch.save(chunks, path)
            written += len(chunks)
            chunks = []
            log(f"{path} ({written} pairs, {seconds:.1f} s)")
        if index % 10 == 0:
            log(f"{index + 1}/{total}")
    if chunks:
        path = output / f"{split}-{written:05d}.pt"
        torch.save(chunks, path)
        written += len(chunks)
        log(f"{path} ({len(chunks)} pairs)")
    (output / f"{split}.json").write_text(
        __import__("json").dumps({"pairs": written, "audio_seconds": round(seconds, 2)}, indent=1), encoding="utf-8")
    return written, seconds


def main() -> None:
    import argparse

    from .infer import load_model
    from .vocos_chain import LogMel

    parser = argparse.ArgumentParser(description="Write teacher-forced Vocos pairs (E32 Phase 1).")
    parser.add_argument("--annotations", default="annotations", help="folder with train/validation.jsonl")
    parser.add_argument("--checkpoint", required=True, help="TTS checkpoint to render with")
    parser.add_argument("--output", required=True, help="folder for <split>-NNNNN.pt shards")
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=0, help="stop after N pairs (0 = all)")
    parser.add_argument("--shard-size", type=int, default=250)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    import time
    begun = time.time()
    model = load_model(args.checkpoint, device=args.device)
    analysis = LogMel().to(args.device)
    manifest = f"{args.annotations}/{args.split}.jsonl"
    if not Path(manifest).exists():
        raise SystemExit(f"{manifest}: no such split")
    dataset = PairedDataset(manifest, model, analysis, device=args.device)
    print(f"{manifest}: {len(dataset)} rows", flush=True)
    written, seconds = write_shards(dataset, args.output, args.split,
                                    shard_size=args.shard_size, limit=args.limit)
    print(f"done: {written} pairs, {seconds / 3600:.2f} h of audio, {time.time() - begun:.0f} s", flush=True)


if __name__ == "__main__":
    main()
