"""Fail-first tests for the release upload gate.

upload() trusted a staged directory without re-checking its own verdict, so a
build staged with --allow-failed-gates (or a hand-edited evaluation.json) could
still be published. Each test below fails on the code as it was.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import release  # noqa: E402

ARTIFACTS = ("README.md", "evaluation.json", "onnx/model.onnx", "tiny-voca-ar.pt", "config.json")


def staged(root, gates=(True,), override=False, missing=None):
    build = Path(root) / "hf-model"
    for name in ARTIFACTS:
        if name == missing:
            continue
        path = build / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("stub", encoding="utf-8")
    if missing != "evaluation.json":
        evidence = {"gates": [{"gate": f"gate-{i}", "passed": ok, "detail": ""}
                              for i, ok in enumerate(gates)]}
        if override:
            evidence["gate_override"] = True
        (build / "evaluation.json").write_text(json.dumps(evidence), encoding="utf-8")
    return build


class GateConfig(unittest.TestCase):
    """Release thresholds must come from one frozen file, not Python literals."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def config(self, **overrides):
        source = json.loads((Path(__file__).resolve().parents[1] / "scripts" / "release_gates.json").read_text())
        source.update(overrides)
        path = Path(self.tmp.name) / "gates.json"
        path.write_text(json.dumps(source), encoding="utf-8")
        return path

    def test_loads_expected_values(self):
        cfg = release.release_config()
        self.assertEqual(cfg["pace_bands"]["default"], [11.0, 15.0])
        self.assertEqual(cfg["pace_bands"]["7003"], [13.0, 20.5])
        self.assertEqual(cfg["wer_margin"], 0.02)
        self.assertEqual(cfg["h3_min_share"], 0.98)
        self.assertEqual(cfg["lead_seconds"], 0.05)

    def test_missing_key_fails_loud(self):
        cfg = json.loads((Path(__file__).resolve().parents[1] / "scripts" / "release_gates.json").read_text())
        del cfg["lead_seconds"]
        path = Path(self.tmp.name) / "broken.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        with self.assertRaises(ValueError):
            release.release_config(path)

    def test_gates_follow_the_config(self):
        student = {"digit_accuracy": 1.0, "digits_correct": 10, "digits_expected": 10, "mean_wer": 0.06}
        teacher = {"mean_wer": 0.07}
        h3 = {"share": 0.99, "passed": 99, "failed": 1}
        lenient = release.gates(student, teacher, h3, cfg=release.release_config())[0]
        strict = release.release_config(self.config(wer_margin=0.0, h3_min_share=1.0))
        self.assertTrue(lenient)
        self.assertFalse(release.gates(student, teacher, h3, cfg=strict)[0])


class UploadPreflight(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def build(self, **kwargs):
        return staged(self.tmp.name, **kwargs)

    def test_all_gates_pass_is_uploadable(self):
        self.assertEqual(release.preflight_upload(self.build(gates=(True, True))), [])

    def test_failed_gate_blocks_upload(self):
        problems = release.preflight_upload(self.build(gates=(True, False)))
        self.assertTrue(problems)
        self.assertTrue(any("gate-1" in p or "fail" in p for p in problems), problems)

    def test_gate_override_blocks_upload_even_when_gates_pass(self):
        problems = release.preflight_upload(self.build(gates=(True,), override=True))
        self.assertTrue(problems)
        self.assertTrue(any("allow-failed-gates" in p for p in problems), problems)

    def test_missing_gate_record_blocks_upload(self):
        self.assertTrue(release.preflight_upload(self.build(gates=())))

    def test_missing_artifact_blocks_upload(self):
        problems = release.preflight_upload(self.build(missing="onnx/model.onnx"))
        self.assertTrue(any("onnx/model.onnx" in p for p in problems), problems)

    def test_upload_refuses_before_any_hub_call(self):
        build = self.build(gates=(False,))
        hub = MagicMock()
        with patch.object(release, "BUILD", build), patch.dict(sys.modules, {"huggingface_hub": hub}):
            with self.assertRaises(SystemExit):
                release.upload(SimpleNamespace(repo="test/repo", tag="test"))
        hub.HfApi.assert_not_called()


if __name__ == "__main__":
    unittest.main()
