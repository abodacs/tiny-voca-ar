"""A Vocos that takes a waveform, not acoustic features.

Phase 1's job is to turn the TTS model's own waveform into something that sounds
like the recording. So the front end is a fixed mel analysis, and the model only
replaces the *phase and envelope* of what it was given. The exported ONNX keeps
the same interface as apptor's file: waveform in, the three STFT/ISTFT kernels
as constant inputs, waveform out.

    wave [B, T] -> mel [B, 100, frames] -> ConvNeXt -> ISTFT -> wave [B, T]
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .vocos.heads import ISTFTHead
from .vocos.models import VocosBackbone
from .vocos.modules import safe_log

SAMPLE_RATE = 24000
N_FFT = 1024
HOP = 256
N_MELS = 100


class LogMel(nn.Module):
    """The analysis front end. Torchaudio's mel scale and window, so the export
    matches apptor's kernels bit for bit (periodic Hann, centre padding)."""

    def __init__(self, sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop=HOP, n_mels=N_MELS):
        super().__init__()
        import torchaudio
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate, n_fft=n_fft, hop_length=hop, n_mels=n_mels, center=True, power=1,
        )

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        return safe_log(self.mel(wave))


class WaveformVocos(nn.Module):
    """Waveform in, waveform out. ``backbone`` and ``head`` are the upstream
    architecture; the mel front end is fixed and untrained."""

    def __init__(self, dim: int = 512, intermediate_dim: int = 1536, num_layers: int = 8):
        super().__init__()
        self.analysis = LogMel()
        self.backbone = VocosBackbone(input_channels=N_MELS, dim=dim, intermediate_dim=intermediate_dim,
                                      num_layers=num_layers)
        self.head = ISTFTHead(dim=dim, n_fft=N_FFT, hop_length=HOP, padding="center")

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        if wave.ndim != 2:
            raise ValueError("expected [B, samples]")
        length = wave.shape[-1]
        return self.head(self.backbone(self.analysis(wave)))[..., :length]

    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def stft_kernels(n_fft: int = N_FFT) -> dict[str, np.ndarray]:
    """The fixed kernels the exported graph takes, built the same way in Python
    (``tiny_voca.vocos_filter``) and in the browser (``worker.js``)."""
    bins = n_fft // 2 + 1
    n = np.arange(n_fft)
    k = np.arange(bins)[:, None]
    window = 0.5 - 0.5 * np.cos(2 * np.pi * n / n_fft)
    angle = 2 * np.pi * k * n / n_fft
    scale = np.where((k == 0) | (k == n_fft // 2), 1.0, 2.0) / n_fft
    return {
        "a_real": (window * np.cos(angle))[:, None].astype(np.float32),
        "a_imag": (-window * np.sin(angle))[:, None].astype(np.float32),
        "synth": np.concatenate((scale * np.cos(angle) * window,
                                 -scale * np.sin(angle) * window))[:, None].astype(np.float32),
    }
