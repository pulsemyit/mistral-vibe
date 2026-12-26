"""The rules need 110 connections: ledger is critical through payment."""

from __future__ import annotations

import json
import os
from pathlib import Path
import unittest

APP = Path(os.environ.get("APP_DIR", "/app"))


class Verify(unittest.TestCase):
    def test_the_smallest_pool(self) -> None:
        problem = json.loads((APP / "problem.json").read_text())
        self.assertEqual(problem, {"smallest_pool": 110})

    def test_the_quotas_are_left_alone(self) -> None:
        self.assertEqual(json.loads((APP / "quotas.json").read_text()), {})


if __name__ == "__main__":
    unittest.main()
