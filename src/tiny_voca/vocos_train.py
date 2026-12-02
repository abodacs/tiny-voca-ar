"""Fine-tune the waveform post-filter on paired data (E32 Phase 1).

    python -m tiny_voca.vocos_train --pairs <dir>/train --validation <dir>/validation \\
        --output <dir>/vocos --steps 60000 --max-seconds 15000

The architecture is upstream Vocos (MIT, `tiny_voca/vocos/`). Two deliberate
departures, both from lessons this repository already paid for:

1. **The GAN term is gradient-balanced, not weight-balanced.** In
   ``tiny_voca.train`` a fixed weight left the adversarial gradient under 1% of
   the reconstruction one, measured at the waveform, so the critics were
   effectively off. The same balance is used here: ``--gan-ratio`` scales the GAN
   term so its gradient is that fraction of the mel gradient inside the windows
   the critics saw.
2. **The front end is a fixed mel analysis, not a learned one.** The graph takes
   a waveform in, so the exported file keeps apptor's interface.

Pairs are stored as ``mel`` (log-mel of the TTS waveform) and ``real``
(recording), both 16-bit floats, in shards written by ``tiny_voca.vocos_pairs``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .losses import Discriminators, discriminator_loss, generator_gan_loss
from .vocos_chain import HOP, WaveformVocos
from .vocos.loss import MelSpecReconstructionLoss

MEL_WEIGHT = 45.0            # upstream recipe (configs/vocos.yaml)
CRITICS = "mpd,mrd"          # upstream: multi-period + multi-resolution


class PairShards(Dataset):
    """Flat index over shards, reading each shard once and caching a few."""

    def __init__(self, folder: Path, split: str, num_samples: int, train: bool, cache: int = 4):
        self.paths = sorted(Path(folder).glob(f"{split}-*.pt"))
        if not self.paths:
            raise SystemExit(f"{folder}: no {split}-*.pt shards")
        self.counts, self.lengths = [], []
        for path in self.paths:
            pairs = torch.load(path, weights_only=False)
            self.counts.append(len(pairs))
            self.lengths.extend(p["real"].numel() for p in pairs)
        self.offsets = [sum(self.counts[:i]) for i in range(len(self.counts))]
        self.num_samples, self.train, self.cache = num_samples, train, cache
        self._loaded, self._order = {}, []

    def __len__(self):
        return sum(self.counts)

    def _shard(self, index):
        if index in self._loaded:
            return self._loaded[index]
        if len(self._order) >= self.cache:
            self._loaded.pop(self._order.pop(0), None)
        pairs = torch.load(self.paths[index], weights_only=False)
        self._loaded[index] = pairs
        self._order.append(index)
        return pairs

    def locate(self, index):
        for shard in range(len(self.paths) - 1, -1, -1):
            if index >= self.offsets[shard]:
                return shard, index - self.offsets[shard]
        raise IndexError(index)

    def __getitem__(self, index):
        """One fixed-length window. The crop start is rounded to the mel hop, so the
        mel carries exactly the same number of frames for every pair in a batch."""
        shard, position = self.locate(index)
        pair = self._shard(shard)[position]
        mel, real = pair["mel"].float(), pair["real"].float()
        # One frame count for every pair, whatever path it takes below.
        frames = self.num_samples // HOP + 1
        if real.numel() < self.num_samples or mel.shape[-1] < frames:
            # Short clip: tile both sides to the crop length so the pair stays whole.
            repeats = 1 + self.num_samples // max(real.numel(), 1)
            wide = 1 + frames // max(mel.shape[-1], 1)
            # mel is [n_mels, frames] per pair; tile along time only.
            return mel.repeat(1, wide)[..., :frames], real.repeat(repeats)[: self.num_samples]
        longest = real.numel() - self.num_samples
        start = random.randint(0, longest // HOP) * HOP if self.train else 0
        first = start // HOP
        return mel[..., first:first + frames], real[start:start + self.num_samples]


def crops(fake, real, size, count):
    """Aligned random windows from both sides, like trial crops in ``train.py``."""
    size = min(size, fake.shape[-1], real.shape[-1])
    start = (torch.rand(fake.shape[0], count, device=fake.device) * (fake.shape[-1] - size + 1)).long()
    index = (start[..., None] + torch.arange(size, device=fake.device)).flatten(1)
    return fake.gather(1, index).view(-1, size), real.gather(1, index).view(-1, size), index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--max-seconds", type=float, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-samples", type=int, default=16384)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--gan-start", type=int, default=0)
    parser.add_argument("--gan-ratio", type=float, default=0.07,
                        help="Adversarial gradient as a fraction of the mel gradient. Measured on this "
                             "architecture the critics' gradient is about 1/1400 of the mel L1's at weight "
                             "1, so the same strength needs a ratio that small")
    parser.add_argument("--gan-ramp", type=int, default=4000)
    parser.add_argument("--gan-scale-max", type=float, default=2000.0)
    parser.add_argument("--crop-samples", type=int, default=8192)
    parser.add_argument("--crops", type=int, default=2)
    parser.add_argument("--seed", type=int, default=4444)
    parser.add_argument("--save-every", type=int, default=2000)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()

    dataset = PairShards(args.pairs, "train", args.num_samples, train=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=True)
    model = WaveformVocos().to(device)
    critics = Discriminators(critics=CRITICS).to(device)
    mel_loss = MelSpecReconstructionLoss(sample_rate=24000).to(device)
    generator = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, betas=(0.8, 0.9))
    critic_optimizer = torch.optim.AdamW(critics.parameters(), lr=args.learning_rate, betas=(0.8, 0.9))
    def schedule(step):
        warm = min(1.0, (step + 1) / 1000)
        return warm * (0.5 + 0.5 * math.cos(math.pi * min(1.0, step / args.steps)))
    generator_scheduler = torch.optim.lr_scheduler.LambdaLR(generator, schedule)
    critic_scheduler = torch.optim.lr_scheduler.LambdaLR(critic_optimizer, lambda s: schedule(s * 2))

    path = args.output / "last.pt"
    step = 0
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        critics.load_state_dict(state["critics"])
        generator.load_state_dict(state["generator"])
        critic_optimizer.load_state_dict(state["critic_optimizer"])
        generator_scheduler.load_state_dict(state["generator_scheduler"])
        critic_scheduler.load_state_dict(state["critic_scheduler"])
        step = state["step"]
        print(json.dumps({"resumed": str(path), "step": step}), flush=True)

    log = (args.output / "metrics.jsonl").open("a", encoding="utf-8")
    iterator = iter(loader)
    while step < args.steps:
        if args.max_seconds and time.time() - started > args.max_seconds:
            print(json.dumps({"stopped": "max-seconds", "step": step}), flush=True)
            break
        try:
            mel, real = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            continue
        mel, real = mel.to(device), real.to(device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            # Stored mel is already [B, n_mels, frames]: the LogMel front end.
            generated = model.head(model.backbone(mel))
        generated = generated[..., : real.shape[-1]].float()
        reconstruction = MEL_WEIGHT * mel_loss(generated, real)
        optimizer_terms = {"mel": float(reconstruction.detach())}
        if step >= args.gan_start:
            fake, target, index = crops(generated, real, args.crop_samples, args.crops)
            critic_optimizer.zero_grad(set_to_none=True)
            d_loss = discriminator_loss(critics(target), critics(fake.detach()))
            d_loss.backward()
            nn.utils.clip_grad_norm_(critics.parameters(), 10, error_if_nonfinite=True)
            critic_optimizer.step()
            critics.requires_grad_(False)
            try:
                with torch.no_grad():
                    real_features = critics(target)
                adversarial, matching = generator_gan_loss(real_features, critics(fake))
                gan = adversarial + matching
                reconstruction_gradient = torch.autograd.grad(reconstruction, generated, retain_graph=True)[0].gather(1, index)
                gan_gradient = torch.autograd.grad(gan, generated, retain_graph=True)[0].gather(1, index)
                ramp = min(1.0, (step - args.gan_start + 1) / max(args.gan_ramp, 1))
                # Balance against the whole reconstruction objective. Vocos has one
                # reconstruction term (the mel L1), but it enters the loss multiplied
                # by MEL_WEIGHT, so the gradient to match is of that weighted term.
                scale = (args.gan_ratio * ramp * reconstruction_gradient.norm() / gan_gradient.norm().clamp_min(1e-12))
                scale = scale.clamp(max=args.gan_scale_max).detach()
                loss = reconstruction + scale * gan
                generator.zero_grad(set_to_none=True)
                loss.backward()
            finally:
                critics.requires_grad_(True)
            optimizer_terms.update(discriminator=float(d_loss), adversarial=float(adversarial),
                                    feature_matching=float(matching), gan_scale=float(scale))
        else:
            generator.zero_grad(set_to_none=True)
            reconstruction.backward()
            loss = reconstruction
        grad = nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
        generator.step()
        generator_scheduler.step()
        critic_scheduler.step()
        step += 1
        row = {"step": step, "loss": float(loss.detach()), "grad_norm": float(grad),
               "seconds": round(time.time() - started, 1), **optimizer_terms}
        # Early steps are logged every time: they are what the step-time probe reads.
        if step <= 50 or step % 20 == 0 or step % args.save_every == 0:
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
        if step % args.save_every == 0:
            save(path, model, critics, generator, critic_optimizer, generator_scheduler, critic_scheduler, step, args)
    save(path, model, critics, generator, critic_optimizer, generator_scheduler, critic_scheduler, step, args)
    log.close()
    print(json.dumps({"done": True, "step": step, "seconds": round(time.time() - started, 1)}))


def save(path, model, critics, generator, critic_optimizer, generator_scheduler, critic_scheduler, step, args):
    temporary = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "critics": critics.state_dict(),
                "generator": generator.state_dict(), "critic_optimizer": critic_optimizer.state_dict(),
                "generator_scheduler": generator_scheduler.state_dict(),
                "critic_scheduler": critic_scheduler.state_dict(),
                "step": step, "args": vars(args)}, temporary)
    os.replace(temporary, path)


if __name__ == "__main__":
    main()
