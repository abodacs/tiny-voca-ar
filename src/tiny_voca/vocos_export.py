"""Export the fine-tuned filter to ONNX with apptor's interface.

The graph takes a waveform and the three fixed STFT/ISTFT kernels, and returns
the filtered waveform. That contract is what the browser runtime and
``tiny_voca.vocos_filter`` already speak, so only the file changes.

Complex tensors do not survive the legacy ONNX exporter ("Unknown number type:
complex", opset 17), so both the analysis and the synthesis are written as real
convolutions with precomputed kernels. This is the same construction apptor's
published file uses.

    python -m tiny_voca.vocos_export --checkpoint <vocos>/last.pt --output vocos.onnx
    python -m tiny_voca.vocos_export --checkpoint <vocos>/last.pt --output vocos.onnx --int8
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .vocos_chain import N_FFT, WaveformVocos, stft_kernels

HOP = 256


def _analysis_kernels(window: torch.Tensor):
    """Convolution kernels [bins, 1, n_fft] for the real and imaginary STFT."""
    fft = len(window)
    spectrum = torch.fft.rfft(torch.eye(fft) * window, dim=-1)
    return spectrum.real.T[:, None].contiguous(), spectrum.imag.T[:, None].contiguous()


def _synthesis_kernel(window: torch.Tensor):
    """Transposed-convolution kernel [2 * bins, 1, n_fft] for the windowed inverse."""
    fft = len(window)
    bins = fft // 2 + 1
    unit = torch.eye(bins, dtype=torch.complex64)
    real = torch.fft.irfft(unit, n=fft, dim=-1)
    imaginary = torch.fft.irfft(unit * 1j, n=fft, dim=-1)
    return (torch.cat((real, imaginary)) * window)[:, None].contiguous().float()


class Exportable(nn.Module):
    """Waveform in, waveform out, with the analysis and synthesis as fixed convolutions."""

    def __init__(self, model: WaveformVocos):
        super().__init__()
        self.model = model
        fft = N_FFT
        window = torch.hann_window(fft)
        self.register_buffer("window", window, persistent=False)
        real, imaginary = _analysis_kernels(window)
        self.register_buffer("analysis", torch.cat((real, imaginary)), persistent=False)   # [2*bins,1,fft]
        self.register_buffer("synthesis", _synthesis_kernel(window), persistent=False)
        self.register_buffer("mel_scale", model.analysis.mel.mel_scale.fb.T.clone())        # [n_mels, bins]

    def forward(self, audio: torch.Tensor, a_real: torch.Tensor, a_imag: torch.Tensor, synth: torch.Tensor):
        # The runtime passes the same kernels it was built with. Using the caller's
        # tensors keeps the file's contract honest: they cannot silently diverge.
        wave = audio
        bins = N_FFT // 2 + 1
        # Centre padding, as torch.stft does: frames are centred on i * hop.
        centred = torch.nn.functional.pad(wave[:, None], (N_FFT // 2, N_FFT // 2))
        spectrum = torch.nn.functional.conv1d(centred, torch.cat((a_real, a_imag)), stride=HOP)  # [B, 2*bins, frames]
        real, imaginary = spectrum[:, :bins], spectrum[:, bins:]
        mel = torch.matmul(self.mel_scale, torch.sqrt(real.square() + imaginary.square()))
        # safe_log's floor is 1e-7, not 1e-5: a mismatch shifts every silent frame
        # by ln(100) = 4.605 and the error leaks through the whole backbone.
        features = torch.log(torch.clamp(mel, min=1e-7))                                    # [B, n_mels, frames]
        hidden = self.model.backbone(features)
        coefficients = self.model.head.out(hidden).transpose(1, 2)                            # [B, fft+2, frames]
        magnitude, phase = coefficients.chunk(2, dim=1)
        magnitude = torch.clip(torch.exp(magnitude), max=1e2)
        complex_real = magnitude * torch.cos(phase)
        complex_imaginary = magnitude * torch.sin(phase)
        # Inverse STFT as a transposed convolution over [real; imaginary].
        stacked = torch.cat((complex_real, complex_imaginary), dim=1)
        out = torch.nn.functional.conv_transpose1d(stacked, synth, stride=HOP)
        # torch.istft(center=True) returns exactly (frames - 1) * hop samples: the
        # first and last half window are the padding and do not survive.
        length = (stacked.shape[-1] - 1) * HOP
        # The overlap-add window envelope is the sum of squared windows placed every
        # hop, which is exactly a transposed convolution of ones with the squared
        # window. `fold` cannot export with dynamic shapes; this can.
        ones = torch.ones(1, 1, stacked.shape[-1], dtype=out.dtype, device=out.device)
        squared = self.window.square()[None, None, :]
        envelope = torch.nn.functional.conv_transpose1d(ones, squared, stride=HOP)
        # Same slice for both: drop the leading half window, keep length samples.
        out = out[..., N_FFT // 2:N_FFT // 2 + length]
        envelope = envelope[..., N_FFT // 2:N_FFT // 2 + length]
        out = out / envelope.clamp_min(1e-8)
        # [B, 1, samples] -> [B, samples]: the contract every consumer expects.
        return out.squeeze(1)[..., : wave.shape[-1]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--int8", action="store_true", help="dynamic int8 quantization (as apptor ships)")
    parser.add_argument("--opset", type=int, default=18)
    args = parser.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = WaveformVocos()
    model.load_state_dict(state["model"])
    model.eval()
    exportable = Exportable(model).eval()
    kernels = stft_kernels(N_FFT)
    inputs = {
        "audio": torch.randn(1, 24000),
        "a_real": torch.from_numpy(kernels["a_real"]),
        "a_imag": torch.from_numpy(kernels["a_imag"]),
        "synth": torch.from_numpy(kernels["synth"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        exportable, tuple(inputs.values()), str(args.output),
        input_names=list(inputs), output_names=["output"],
        dynamic_axes={"audio": {0: "batch", 1: "samples"}},
        opset_version=args.opset, do_constant_folding=True,
        # Same choice as tiny_voca.export: the legacy exporter needs no onnxscript.
        dynamo=False,
    )
    print(f"wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")
    if args.int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantized = args.output.with_name(args.output.stem + ".int8.onnx")
        quantize_dynamic(str(args.output), str(quantized), weight_type=QuantType.QInt8)
        print(f"wrote {quantized} ({quantized.stat().st_size / 1e6:.1f} MB)")
        args.output = quantized

    # Parity: PyTorch against the exported graph.
    import onnxruntime as ort
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    worst = 0.0
    for samples in (12000, 24000, 37000):
        wave = torch.randn(1, samples) * 0.1
        with torch.no_grad():
            expected = exportable(wave, *(torch.from_numpy(kernels[name]) for name in ("a_real", "a_imag", "synth")))
        got = session.run(None, {"audio": wave.numpy(), **kernels})[0]
        reference = expected.numpy()
        # Relative to the signal: an untrained model's output scale is arbitrary,
        # and int8 quantization has its own noise floor. What must hold is that the
        # two graphs agree to well under 1% of the level.
        level = float(np.abs(reference).max()) or 1.0
        error = float(np.abs(got - reference).max()) / level
        worst = max(worst, error)
        print(f"{samples} samples: relative error {error:.2e} "
              f"(level {level:.3g}), shapes {tuple(got.shape)} vs {tuple(reference.shape)}")
    if worst > 0.02:
        raise SystemExit("export does not match PyTorch")


if __name__ == "__main__":
    main()
