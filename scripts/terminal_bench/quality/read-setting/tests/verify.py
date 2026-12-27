"""The answer has one right value."""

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
        answer["file"] = from_app(answer["file"])
        answer["function"] = answer["function"].removesuffix("()")
        self.assertEqual(
            answer,
            {"timeout": 180, "file": "worker/limits.py", "function": "apply_limits"},
        )


if __name__ == "__main__":
    unittest.main()
