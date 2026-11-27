"""The batched teacher must never spend GPU time on a take the student will drop.

Long E23 passages reach 341 phones; at the round-2 PACE_SANITY floor of 6 ph/s they
would need ~58 s, but prepare.py drops anything above max_frames (32 s). The cap and
the per-request pace floor are checked here without a GPU, a teacher or a Modal call.
"""

import asyncio
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402

from teacher_nano import MAX_SECONDS, MAX_STEPS, NanoTeacher, max_steps, min_pace  # noqa: E402


class FakeTeacher(NanoTeacher):
    """Returns a silent wave of a fixed length; no VoxCPM, no imports from nanovllm."""

    def __init__(self, seconds):
        super().__init__()
        self.sample_rate = 24000
        self.seconds = seconds
        self.calls = []

    async def _take(self, text, voice_id, seed, steps, cfg_value):
        self.calls.append((seed, steps))
        return np.zeros(int(self.seconds * self.sample_rate), dtype=np.float32)


def take(n_phones, seconds, seed=7):
    teacher = FakeTeacher(seconds)
    result = asyncio.run(teacher.speak(dict(key="k", text="t", voice_id="v", seed=seed,
                                            n_phones=n_phones)))
    return teacher, result


class TestBatchTeacherCap(unittest.TestCase):
    def test_cap_matches_the_student_frame_limit(self):
        self.assertEqual(MAX_SECONDS, 32.0)
        self.assertEqual(MAX_STEPS, 200)

    def test_long_row_is_capped_but_short_row_is_not(self):
        self.assertEqual(max_steps(341), MAX_STEPS)
        self.assertLess(max_steps(65), MAX_STEPS)

    def test_pace_floor_scales_with_length(self):
        self.assertEqual(min_pace(65), 6.0)
        self.assertAlmostEqual(min_pace(341), 341 / 32, places=4)

    def test_long_take_that_fits_is_kept(self):
        teacher, result = take(341, 30.0)
        self.assertTrue(result["usable"])
        self.assertIsNone(result["reject_reason"])
        self.assertEqual(result["steps"], MAX_STEPS)
        self.assertTrue(all(steps <= MAX_STEPS for _, steps in teacher.calls))

    def test_take_that_hits_the_frame_cap_is_dropped(self):
        _, result = take(341, 32.0)
        self.assertFalse(result["usable"])
        self.assertEqual(result["reject_reason"], "pace_cap")

    def test_slow_short_take_retries_once_then_is_dropped(self):
        teacher, result = take(65, 11.0)      # 65 / 11 = 5.9 phones/s, below the 6.0 floor
        self.assertFalse(result["usable"])
        self.assertEqual(result["reject_reason"], "pace_out_of_band")
        self.assertEqual([seed for seed, _ in teacher.calls], [7, 8])


if __name__ == "__main__":
    unittest.main()
