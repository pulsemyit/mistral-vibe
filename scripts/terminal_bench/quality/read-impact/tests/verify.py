"""The list has one right content."""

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
            answer, {"files": ["schema.sql", "shop/export.py", "shop/orders.py"]}
        )

    def test_nothing_was_renamed(self) -> None:
        for path in ("schema.sql", "shop/orders.py"):
            self.assertNotIn("account_ref", (APP / path).read_text())


if __name__ == "__main__":
    unittest.main()
