"""Every gate in the frozen sheet must fail at least one known-bad clip.

Fixtures live in tests/known_bad/gate_cases.json and carry measured features,
not audio, so this runs on a laptop in milliseconds. Fixing a gate means adding
or updating its fixture here first (plan-round3.md, measurement rule 1).
"""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "src"))
from tiny_voca.gate_decisions import review_reasons  # noqa: E402

CASES = json.loads((ROOT / "tests" / "known_bad" / "gate_cases.json").read_text(encoding="utf-8"))
SHEET = json.loads((ROOT / "scripts" / "score_sheet_v3.json").read_text(encoding="utf-8"))

ALL_REASONS = {
    "asr_mismatch", "cer_flag", "haraka_mismatch", "digit_mismatch", "pace_slow", "pace_fast",
    "latin_term_missed", "label_misfit", "word_dropped", "mid_silence", "clipping", "buzz", "f0_off",
}


class GateSelfTest(unittest.TestCase):
    def decide(self, case):
        sheet = dict(SHEET)
        sheet.update(case.get("sheet_override") or {})
        return review_reasons(case["features"], sheet)[0]

    def test_every_gate_has_a_bad_fixture(self):
        self.assertEqual({case["expect"] for case in CASES["bad"]}, ALL_REASONS)

    def test_bad_fixtures_are_rejected_by_their_gate(self):
        for case in CASES["bad"]:
            with self.subTest(name=case["name"]):
                reasons = self.decide(case)
                self.assertIn(case["expect"], reasons, (case["name"], reasons))

    def test_good_fixtures_are_accepted(self):
        for case in CASES["good"]:
            with self.subTest(name=case["name"]):
                self.assertEqual(self.decide(case), [], (case["name"], self.decide(case)))

    def test_fixture_count_is_not_trivially_small(self):
        self.assertGreaterEqual(len(CASES["bad"]), 11)


if __name__ == "__main__":
    unittest.main()
