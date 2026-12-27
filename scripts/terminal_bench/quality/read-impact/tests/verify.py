"""The list has one right content."""

from __future__ import annotations

import json
import os
from pathlib import Path
import posixpath
import unittest

APP = Path(os.environ.get("APP_DIR", "/app"))


def from_app(path: str) -> str:
    """The path from /app, however it was written."""
    return posixpath.relpath(posixpath.join("/app", path), "/app")


class Verify(unittest.TestCase):
    def test_answer(self) -> None:
        answer = json.loads((APP / "answer.json").read_text())
        answer["files"] = [from_app(path) for path in answer["files"]]
        self.assertEqual(
            answer, {"files": ["schema.sql", "shop/export.py", "shop/orders.py"]}
        )

    def test_nothing_was_renamed(self) -> None:
        for path in ("schema.sql", "shop/orders.py"):
            self.assertNotIn("account_ref", (APP / path).read_text())


if __name__ == "__main__":
    unittest.main()
