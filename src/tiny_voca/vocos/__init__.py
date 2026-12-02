"""Vendored from https://github.com/gemelo-ai/vocos (MIT, see LICENSE).

Copied rather than depended on: Modal installs this repository only, and the
upstream package pulls encodec and lightning that this project does not need.
The only change is package-relative imports. ``feature_extractors.py`` is not
copied: Phase 1 feeds the filter a waveform, not a mel spectrogram.

    models.py        VocosBackbone (ConvNeXt)
    heads.py         ISTFTHead (the Fourier head)
    modules.py       ConvNeXtBlock, safe_log, symexp
    spectral_ops.py  STFT / ISTFT
    discriminators.py  MPD and MRD critics
    loss.py          mel reconstruction, GAN and feature-matching losses
"""

from .heads import ISTFTHead
from .models import VocosBackbone

__all__ = ["ISTFTHead", "VocosBackbone"]
