"""Weight-space surgery for the WSP round-1 experiment (docs/wsp-round1.md).

    # covariances from base-model forward passes, then the variants
    covariances = capture_covariances(model, calibration_texts, voice="M2", seed=1917)
    edited, spec = factorize(model, covariances, method="tps", tau=0.6)
    save_edited(edited, spec, base_checkpoint, path)

Two methods, compared at identical parameter counts:

* ``plain``: standard SVD compression — keep the top-k singular values whose
  squared sum reaches ``tau`` of the total.
* ``tps``: transition-preserving SVD (Ishiki Labs, "Weight-Space Programming for
  Audio Models", block 6). Each singular direction v_i of W = U diag(s) V^T is
  scored by how much signal it carries in the joint criterion
  Sigma_joint = Cov(Z_t) + 2 * Cov(Z_t - Z_{t-1}):
      e_i = s_i^2 * v_i^T (C + 2 C_delta) v_i
  with C the covariance of that layer's input activations over calibration
  frames and C_delta the same covariance over within-utterance frame-to-frame
  differences. The smallest set of directions whose scores reach ``tau`` of the
  total is kept — not necessarily the largest singular values.

The captured layer inputs are float64 covariances about the mean. Every edit is
a forward-pass quantity: no gradient, no fitting.
"""

import copy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from tiny_voca.infer import load_model

# The edited matrices: every Linear of the transformer stacks, nothing else
# (durations, prosody head, vocoder heads and embeddings stay exact).
STACKS = ("encoder", "prosody_stack", "acoustic_stack")
SLOTS = ("attention.qkv", "attention.out", "expand", "project")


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


def target_modules(model):
    """{dotted name: nn.Linear} for the 44 stack matrices of a TinyVoca."""
    found = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and any(name.startswith(stack + ".") for stack in STACKS) \
                and any(name.endswith("." + slot) or name == slot for slot in SLOTS):
            found[name] = module
    expected = sum(model.config.encoder_layers + model.config.prosody_layers + model.config.acoustic_layers for _ in SLOTS)
    if len(found) != expected:
        raise ValueError(f"found {len(found)} target matrices, expected {expected}")
    return found


@dataclass
class Covariance:
    """Float64 covariance of one layer's inputs and their frame-to-frame deltas."""
    mean: torch.Tensor          # [d]
    cov: torch.Tensor           # [d, d]
    cov_delta: torch.Tensor     # [d, d]
    frames: int
    utterances: int


class _Capture:
    """Accumulates second-moment scatters from forward pre-hooks, batch = 1."""

    def __init__(self):
        self.frames, self.utterances = 0, 0
        self.state = {}

    def hook(self, name):
        def capture(module, args):
            x = args[0].detach().double().cpu().reshape(-1, args[0].shape[-1])
            self.frames += x.shape[0]
            state = self.state.setdefault(name, {"frames": 0, "sum": 0, "scatter": 0,
                                                 "delta_frames": 0, "delta_sum": 0, "delta_scatter": 0})
            state["frames"] += x.shape[0]
            state["sum"] = state["sum"] + x.sum(0)
            state["scatter"] = state["scatter"] + x.T @ x
            delta = x[1:] - x[:-1]
            state["delta_frames"] += delta.shape[0]
            state["delta_sum"] = state["delta_sum"] + delta.sum(0)
            state["delta_scatter"] = state["delta_scatter"] + delta.T @ delta
        return capture


def capture_covariances(model, texts, voice="M2", seed=1917, progress=None):
    """Run the base model over calibration texts and return {name: Covariance}.

    One utterance per call (batch 1), so sequences are unpadded and the
    frame-to-frame deltas stay within a real utterance. Forward passes only.
    """
    from tiny_voca.infer import speak_text
    capture = _Capture()
    handles = [module.register_forward_pre_hook(capture.hook(name)) for name, module in target_modules(model).items()]
    try:
        for index, text in enumerate(texts):
            speak_text(model, text, voice=voice, seed=seed + index)
            capture.utterances += 1
            if progress:
                progress(index + 1, len(texts))
    finally:
        for handle in handles:
            handle.remove()
    out = {}
    for name, state in capture.state.items():
        mean = state["sum"] / state["frames"]
        dmean = state["delta_sum"] / state["delta_frames"]
        out[name] = Covariance(mean=mean,
                               cov=state["scatter"] / state["frames"] - torch.outer(mean, mean),
                               cov_delta=state["delta_scatter"] / state["delta_frames"] - torch.outer(dmean, dmean),
                               frames=state["frames"], utterances=capture.utterances)
    return out


def factorize(model, covariances, method, tau, ranks=None):
    """A new model with the stack Linears replaced by rank-factored pairs.

    ``method`` is "tps" or "plain"; ``tau`` is the kept fraction of the joint
    (resp. squared-singular-value) energy. ``ranks`` overrides the choice with
    per-matrix fixed ranks — the plain-SVD control runs at the same ranks as
    TPSVD, so the pair differs only in which directions survive. Returns
    (model, spec dict).
    """
    if method not in ("tps", "plain"):
        raise ValueError("method must be tps or plain")
    edited = copy.deepcopy(model).eval()
    spec = {"method": method, "tau": tau, "layers": {}, "frames": 0, "utterances": 0}
    for name, module in target_modules(model).items():
        weight = module.weight.detach().double()
        bias = module.bias.detach().clone() if module.bias is not None else None
        left, sigma, right = torch.linalg.svd(weight, full_matrices=False)      # W = U diag(s) Vh
        scores = sigma ** 2
        covariance = covariances.get(name)
        if method == "tps":
            joint = (covariance.cov + 2 * covariance.cov_delta).to(weight.device)
            scores = (sigma ** 2 * (right @ joint @ right.T).diagonal()).clamp_min(0)
            spec["frames"], spec["utterances"] = covariance.frames, covariance.utterances
        total = float(scores.sum())
        order = torch.argsort(scores, descending=True)
        if ranks is not None:
            keep = int(ranks[name])
        else:
            cumulative = torch.cumsum(scores[order], 0) / total
            keep = int((cumulative < tau).sum().item()) + 1                    # smallest prefix reaching tau
        keep = max(1, min(keep, sigma.numel()))
        index = order[:keep]
        if method == "plain":                                                  # analytic sanity: top-k reconstruction
            rebuilt = (left[:, index] * sigma[index]) @ right[index]
            assert torch.allclose(rebuilt, (left[:, :keep] * sigma[:keep]) @ right[:keep], atol=1e-6), name
        weight_a = right[index].float()                                        # [k, in]
        weight_b = (left[:, index] * sigma[index]).float()                     # [out, k]
        old = weight.numel() + (bias.numel() if bias is not None else 0)
        new = weight_a.numel() + weight_b.numel() + (bias.numel() if bias is not None else 0)
        parent = edited.get_submodule(name.rsplit(".", 1)[0])
        setattr(parent, name.rsplit(".", 1)[-1], LowRankLinear(weight_a, weight_b, bias))
        spec["layers"][name] = {"rank": keep, "full_rank": int(sigma.numel()),
                                "params_before": int(old), "params_after": int(new),
                                "kept_weight_energy": float((sigma[index] ** 2).sum() / (sigma ** 2).sum()),
                                "kept_score_energy": float(scores[order[:keep]].sum() / total)}
    return edited, spec


def save_edited(edited, spec, base_checkpoint, path):
    """The edited weights in the release checkpoint format, plus the ``wsp`` spec."""
    state = torch.load(base_checkpoint, map_location="cpu", weights_only=True)
    torch.save({"format_version": state["format_version"], "frontend": state["frontend"],
                "config": state["config"], "model": edited.state_dict(), "step": state.get("step"),
                "base": {"repo": "abdullah/tiny-voca-ar", "tag": "v0.1.0",
                         "sha256": "87711559d78ada358dcaf3686c83b9385db288edb7c78675a1fd0989c13db6ca"},
                "wsp": spec}, path)


def load_edited(path, device="cpu"):
    """Rebuild an edited checkpoint saved by ``save_edited`` (see also code/wsp_loader.py)."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "wsp" not in state:
        return load_model(path, device)
    from tiny_voca.config import Config
    from tiny_voca.model import TinyVoca
    model = TinyVoca(Config.from_dict(state["config"]))
    for name, entry in state["wsp"]["layers"].items():
        shape_a = state["model"][name + ".weight_a"].shape
        shape_b = state["model"][name + ".weight_b"].shape
        parent = model.get_submodule(name.rsplit(".", 1)[0])
        setattr(parent, name.rsplit(".", 1)[-1],
                LowRankLinear(torch.empty(shape_a), torch.empty(shape_b), torch.empty(shape_b[0])))
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())
