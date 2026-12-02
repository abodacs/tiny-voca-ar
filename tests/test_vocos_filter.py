import unittest
from pathlib import Path

import numpy as np

from tiny_voca.vocos_filter import filter_wave, load, stft_kernels

ROOT = Path(__file__).resolve().parents[1]
PHASE0 = ROOT / "site" / "public" / "runtime" / "assets" / "vocos.onnx"


class TestStftKernels(unittest.TestCase):
    def test_shapes_and_values(self):
        kernels = stft_kernels(1024)
        self.assertEqual(kernels["a_real"].shape, (513, 1, 1024))
        self.assertEqual(kernels["a_imag"].shape, (513, 1, 1024))
        self.assertEqual(kernels["synth"].shape, (1026, 1, 1024))
        for value in kernels.values():
            self.assertEqual(value.dtype, np.float32)
            self.assertTrue(np.isfinite(value).all())


@unittest.skipUnless(PHASE0.exists(), "Phase 0 Vocos ONNX is not present")
class TestPhase0Filter(unittest.TestCase):
    def test_length_is_preserved_and_audio_changes(self):
        rate = 24000
        time = np.arange(rate // 2) / rate
        wave = (0.1 * np.sin(2 * np.pi * 220 * time)
                + 0.02 * np.sin(2 * np.pi * 3100 * time)).astype(np.float32)
        session = load(PHASE0, threads=1)
        output = filter_wave(session, wave)
        self.assertEqual(output.shape, wave.shape)
        self.assertEqual(output.dtype, np.float32)
        self.assertTrue(np.isfinite(output).all())
        self.assertGreater(float(np.abs(output - wave).max()), 1e-6)


if __name__ == "__main__":
    unittest.main()
