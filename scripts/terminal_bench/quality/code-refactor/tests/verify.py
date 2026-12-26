"""Hidden checks: same results as before on many orders, with less code."""

from __future__ import annotations

import ast
from datetime import date, timedelta
import importlib.util
import os
from pathlib import Path
import random
import subprocess
import sys
import unittest

APP = Path(os.environ.get("APP_DIR", "/app"))
ORIGINAL = Path(__file__).parent / "original/sales/reports.py"
sys.path.insert(0, str(APP))

from sales import reports

_spec = importlib.util.spec_from_file_location("original_reports", ORIGINAL)
original = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(original)


def statements(*files: Path) -> int:
    trees = [ast.parse(file.read_text()) for file in files]
    return sum(isinstance(node, ast.stmt) for t in trees for node in ast.walk(t))


class Verify(unittest.TestCase):
    def test_same_results(self) -> None:
        draw = random.Random(20)
        for size in [0, 1, 2, 5, 40] * 20:
            orders = [
                {
                    "day": date(2024, 12, 20) + timedelta(days=draw.randrange(90)),
                    "cents": draw.randrange(1, 90000),
                    "status": draw.choice(["paid", "paid", "refunded", "cancelled"]),
                }
                for _ in range(size)
            ]
            for name in ("daily", "weekly", "monthly"):
                with self.subTest(name, orders=size):
                    expected = getattr(original, name)(orders)
                    self.assertEqual(getattr(reports, name)(orders), expected)

    def test_the_repetition_is_gone(self) -> None:
        after = statements(*(APP / "sales").rglob("*.py"))
        self.assertLessEqual(after, 0.75 * statements(ORIGINAL))

    def test_the_existing_tests_pass(self) -> None:
        run = subprocess.run(
            [sys.executable, "-B", "-m", "unittest"], cwd=APP, capture_output=True
        )
        self.assertEqual(run.returncode, 0, run.stderr.decode())


if __name__ == "__main__":
    unittest.main()
