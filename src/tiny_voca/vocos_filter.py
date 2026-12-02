"""Two-stage ONNX post-filter: TTS waveform -> Vocos -> waveform.

The apptor Vocos export takes the waveform and the fixed STFT/ISTFT kernels as
inputs. The kernels stay out of the int8 weights and out of the model file.
This module mirrors ``site/public/runtime/worker.js``; keep the two alike.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULT_N_FFT = 1024


def stft_kernels(n_fft: int = DEFAULT_N_FFT) -> dict[str, np.ndarray]:
    """The three constant kernels the Vocos ONNX graph expects.

    Shapes: ``a_real``/``a_imag`` [bins, 1, n_fft], ``synth`` [2 * bins, 1, n_fft].
    """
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


def load(path: str | Path, threads: int = 0) -> "onnxruntime.InferenceSession":
    """Open the Vocos ONNX file on the CPU. ``threads=0`` leaves the default."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    if threads:
        options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def filter_wave(session, wave: np.ndarray, kernels: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """Filter one mono waveform. The output has the input length; the level is untouched."""
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim != 1:
        raise ValueError("expected one mono waveform")
    kernels = stft_kernels() if kernels is None else kernels
    output = session.run(None, {"audio": wave[None], **kernels})[0][0]
    # The centred STFT can return a few samples more or fewer than the input. Keep
    # the input length: the site adds the clause pause after this stage.
    output = np.asarray(output, dtype=np.float32)
    if output.size >= wave.size:
        return output[:wave.size]
    return np.pad(output, (0, wave.size - output.size))


def filter_file(session, source: str | Path, target: str | Path,
                kernels: dict[str, np.ndarray] | None = None) -> None:
    """Read ``source``, filter it, and write ``target`` as float WAV (no clipping)."""
    import soundfile as sf

    wave, rate = sf.read(str(source), dtype="float32", always_2d=False)
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(target), filter_wave(session, wave, kernels), rate, subtype="FLOAT")
