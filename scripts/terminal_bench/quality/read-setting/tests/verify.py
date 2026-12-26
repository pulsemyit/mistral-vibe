"""The answer has one right value."""

from __future__ import annotations

import json
import os
from pathlib import Path
import unittest

APP = Path(os.environ.get("APP_DIR", "/app"))


class Verify(unittest.TestCase):
    def test_answer(self) -> None:
        answer = json.loads((APP / "answer.json").read_text())
        self.assertEqual(
            answer,
            {"timeout": 180, "file": "worker/limits.py", "function": "apply_limits"},
        )


if __name__ == "__main__":
    unittest.main()
