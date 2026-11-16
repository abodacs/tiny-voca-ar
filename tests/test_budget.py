import contextlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("budget", Path(__file__).resolve().parents[1] / "scripts" / "budget.py")
budget = importlib.util.module_from_spec(spec)
spec.loader.exec_module(budget)


class BudgetTests(unittest.TestCase):
    def run_command(self, ledger, *argv):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return budget.main(list(argv), ledger=ledger, budget=20.0)

    def test_a_run_that_could_pass_the_budget_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "ledger.jsonl"
            self.assertEqual(self.run_command(ledger, "check", "E3", "--cap", "5"), 0)
            self.assertEqual(self.run_command(ledger, "check", "E5", "--cap", "10"), 0)
            self.assertEqual(self.run_command(ledger, "check", "E9", "--cap", "5.01"), 1)      # 5 + 10 held, 5.01 more is too much
            self.assertEqual(budget.committed(budget.read(ledger)), (0.0, 15.0))
            self.assertEqual(self.run_command(ledger, "done", "E3", "--gpu", "L4", "--seconds", "3600"), 0)
            spent, reserved = budget.committed(budget.read(ledger))
            self.assertEqual((spent, reserved), (0.88, 10.0))                                  # 0.80 an hour plus 10% for CPU and memory
            self.assertEqual(self.run_command(ledger, "check", "E9", "--cap", "9.12"), 0)      # the unused part of E3's cap is free again
            self.assertEqual(self.run_command(ledger, "check", "E10", "--cap", "0.01"), 1)
            self.assertEqual(self.run_command(ledger, "check", "E11", "--cap", "0"), 1)
            self.assertEqual(self.run_command(ledger, "status"), 0)

    def test_costs(self):
        self.assertEqual(budget.cost("local", 10 ** 6), 0.0)
        self.assertEqual(budget.cost("A10G", 7200), 2.42)


if __name__ == "__main__":
    unittest.main()
