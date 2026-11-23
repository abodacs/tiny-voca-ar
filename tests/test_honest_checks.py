"""Fail-first tests for the text quality scanner's verdict.

scan_text_quality.py was report-only and always exited 0, so it could be
mistaken for a gate. The fix keeps the report default but adds an explicit
--strict mode for the hard classes (typo, haraka) and says in its own output
what its exit status means.
"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from scan_text_quality import main  # noqa: E402
import run_evals  # noqa: E402
from tiny_voca.harakat import DEFAULT_VOWEL_FLOOR, DIGIT_VOWEL_FLOOR  # noqa: E402

BAD_LINES = ["هذة كلمة فيها خطأ.", "اَخَذَ الْكِتَابَ."]
INFO_ONLY = ["اِجْتَمَعَ الطُّلَّابُ فِي الْقَاعَةِ."]


class QualityScanVerdict(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, name, lines):
        path = Path(self.tmp.name) / name
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def run_scan(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(list(args))
        return code, out.getvalue()

    def test_report_default_still_exits_zero_on_bad_lines(self):
        path = self.write("bad.txt", BAD_LINES)
        code, text = self.run_scan(str(path))
        self.assertEqual(code, 0)
        self.assertIn("REPORT ONLY", text)

    def test_strict_exits_one_on_typo_and_haraka(self):
        path = self.write("bad.txt", BAD_LINES)
        code, _ = self.run_scan("--strict", str(path))
        self.assertEqual(code, 1)

    def test_strict_ignores_informational_hits(self):
        path = self.write("info.txt", INFO_ONLY)
        code, _ = self.run_scan("--strict", str(path))
        self.assertEqual(code, 0)

    def test_no_files_is_a_usage_error(self):
        code, _ = self.run_scan()
        self.assertEqual(code, 2)


class TrackioStatus(unittest.TestCase):
    """A failed log must leave a verdict in summary.json, not only on stdout."""

    def setUp(self):
        self.args = SimpleNamespace(trackio_space=None, min_vowel_margin=-1.0, asr_model="large-v3-turbo",
                                    kinds=["short"])
        self.summary = {"source": "checkpoint", "voice": "7001", "kinds": {"short": {"cases": 3}}}

    def test_failure_is_recorded(self):
        hub = MagicMock()
        hub.init.side_effect = RuntimeError("402 payment required")
        with patch.dict(sys.modules, {"trackio": hub}):
            status = run_evals.log_trackio(self.summary, self.args)
        self.assertEqual(status["status"], "failed")
        self.assertIn("402", status["detail"])

    def test_missing_package_is_recorded(self):
        with patch.dict(sys.modules, {"trackio": None}):
            status = run_evals.log_trackio(self.summary, self.args)
        self.assertEqual(status["status"], "unavailable")

    def test_success_is_recorded(self):
        with patch.dict(sys.modules, {"trackio": MagicMock()}):
            status = run_evals.log_trackio(self.summary, self.args)
        self.assertEqual(status["status"], "logged")


class VowelFloorSingleSource(unittest.TestCase):
    """The frozen sheet and the code must name the same floor."""

    def test_sheet_v3_matches_the_shared_constants(self):
        sheet = json.loads((ROOT / "scripts" / "score_sheet_v3.json").read_text(encoding="utf-8"))
        floors = sheet["haraka_floor"]
        self.assertEqual(floors["default"], DEFAULT_VOWEL_FLOOR)
        self.assertEqual(floors["course"], DIGIT_VOWEL_FLOOR)
        self.assertEqual(floors["digits"], DIGIT_VOWEL_FLOOR)

    def test_eval_default_uses_the_shared_constant(self):
        self.assertEqual(run_evals.DEFAULT_VOWEL_FLOOR, DEFAULT_VOWEL_FLOOR)


if __name__ == "__main__":
    unittest.main()
