"""Loader for the WSP round-1 edited checkpoints (factorized transformer stacks).

    from wsp_loader import load_edited, speak
    model = load_edited("tiny-voca-ar-wsp-r1.pt")
    wav, rate = speak(model, "مَرْحَبًا، أَنَا جَاهِزٌ مَتَى شِئْتَ.", voice="M2")

Needs ``tiny_voca`` (the wheel shipped beside this file) and torch. The edited
checkpoint keeps the release format (format_version 4, frontend fingerprint,
config) and adds a ``wsp`` spec: which stack Linears became rank-factored pairs
(``weight_a`` [rank, in], ``weight_b`` [out, rank]) and how they were chosen.
The duration predictor, prosody head and vocoder heads are untouched, so the
model behaves exactly like ``tiny_voca.infer.load_model`` models otherwise.
"""

import torch
from torch import nn
from torch.nn import functional as F


class LowRankLinear(nn.Module):
    """A linear layer written as two matrices: x @ weight_a.T @ weight_b.T + bias."""

    def __init__(self, weight_a, weight_b, bias):
        super().__init__()
        self.weight_a = nn.Parameter(weight_a.contiguous())     # [rank, in]
        self.weight_b = nn.Parameter(weight_b.contiguous())     # [out, rank]
        self.bias = nn.Parameter(bias.contiguous() if bias is not None else torch.zeros(weight_b.shape[0]))

    def forward(self, x):
        return F.linear(F.linear(x, self.weight_a), self.weight_b, self.bias)

    def extra_repr(self):
        return f"in={self.weight_a.shape[1]}, out={self.weight_b.shape[0]}, rank={self.weight_a.shape[0]}"


def load_edited(path, device="cpu"):
    """Rebuild an edited checkpoint saved by the round-1 surgery."""
    from tiny_voca.config import Config
    from tiny_voca.model import TinyVoca
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "wsp" not in state:
        from tiny_voca.infer import load_model
        return load_model(path, device)
    model = TinyVoca(Config.from_dict(state["config"]))
    for name in state["wsp"]["layers"]:
        shape_a = state["model"][name + ".weight_a"].shape
        shape_b = state["model"][name + ".weight_b"].shape
        parent = model.get_submodule(name.rsplit(".", 1)[0])
        setattr(parent, name.rsplit(".", 1)[-1],
                LowRankLinear(torch.empty(shape_a), torch.empty(shape_b), torch.empty(shape_b[0])))
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()


def speak(model, text, voice="M2", speed=1.0, seed=0):
    """Text to (float waveform tensor, sample rate) with the released settings."""
    from tiny_voca.infer import speak_text
    wave, _ = speak_text(model, text, voice=voice, speed=speed, seed=seed)
    return wave, model.config.sample_rate
