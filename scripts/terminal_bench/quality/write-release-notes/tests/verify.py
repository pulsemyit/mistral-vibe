"""Every change users notice is there, and nothing else."""

from __future__ import annotations

import os
from pathlib import Path
import re
import unittest

APP = Path(os.environ.get("APP_DIR", "/app"))


def words(text: str) -> int:
    return sum(any(c.isalnum() for c in word) for word in text.split())


SECTIONS = ["## Breaking changes", "## New", "## Fixed"]


class Verify(unittest.TestCase):
    def setUp(self) -> None:
        self.text = (APP / "release-notes.md").read_text()
        titles = [line.strip() for line in self.text.splitlines()]
        self.titles = [line for line in titles if line.startswith("## ")]
        parts = re.split(r"(?m)^## .*$", self.text)
        self.parts = parts[1:]

    def test_form(self) -> None:
        self.assertEqual(self.titles, SECTIONS)
        self.assertLessEqual(words(self.text), 140)
        self.assertNotRegex(self.text, r"\b[0-9a-f]{7}\b")

    def test_breaking_changes_say_what_to_do(self) -> None:
        breaking = self.parts[0]
        self.assertRegex(breaking, r"--out\b(?!put)")
        self.assertIn("--output", breaking)
        self.assertRegex(breaking, r"3\.11")

    def test_new_and_fixed(self) -> None:
        self.assertRegex(self.parts[1], r"(?i)parquet")
        self.assertIn("1970", self.parts[2])
        self.assertRegex(self.parts[2], r"(?i)space")

    def test_nothing_that_users_do_not_get(self) -> None:
        self.assertNotRegex(self.text, r"(?i)--watch|refactor|linter|parser|csv writer")


if __name__ == "__main__":
    unittest.main()
