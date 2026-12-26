"""The facts are the right ones, and nothing internal is told."""

from __future__ import annotations

import os
from pathlib import Path
import unittest

APP = Path(os.environ.get("APP_DIR", "/app"))


def words(text: str) -> int:
    return sum(any(c.isalnum() for c in word) for word in text.split())


class Verify(unittest.TestCase):
    def setUp(self) -> None:
        self.text = (APP / "message.md").read_text().replace("\u00a0", " ")
        self.text = self.text.replace("\u202f", " ")

    def test_length(self) -> None:
        self.assertTrue(110 <= words(self.text) <= 170, words(self.text))

    def test_facts(self) -> None:
        for fact in (
            r"\b0?9 ?(h|:|heures) ?40\b",
            r"\b11 ?(h|:|heures) ?25\b",
            r"\b312\b",
            r"(?i)d[ée]bit|pay|pr[ée]l[èe]v",
            r"(?i)livraison|frais de port",
            r"(?i)\b30 avril\b",
            r"aide@boutique\.example",
        ):
            self.assertRegex(self.text, fact)

    def test_no_figure_that_was_corrected(self) -> None:
        self.assertNotRegex(self.text, r"\b340\b|\b9 ?(h|:) ?52\b")

    def test_nothing_internal(self) -> None:
        self.assertNotRegex(self.text, r"(?i)karim|h[ée]l[èe]ne|stockeo|pg-boutique")

    def test_speaks_politely(self) -> None:
        self.assertRegex(self.text, r"(?i)\bvo(us|tre|s)\b")
        self.assertNotRegex(self.text, r"(?i)\b(tu|toi|ton|tes)\b")


if __name__ == "__main__":
    unittest.main()
