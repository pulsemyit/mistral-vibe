"""The facts are the right ones, and nothing internal is told.

A message may also say when the alert came (9:52) or that a first count was
wrong (340), so only the right figures are asked for here.
"""

from __future__ import annotations

import os
from pathlib import Path
import unittest

APP = Path(os.environ.get("APP_DIR", "/app"))


def words(text: str) -> int:
    return sum(any(c.isalnum() for c in word) for word in text.split())


class Verify(unittest.TestCase):
    def setUp(self) -> None:
        # Also joins the lines, and makes every kind of space a plain one.
        self.text = " ".join((APP / "message.md").read_text().split())

    def test_length(self) -> None:
        self.assertTrue(110 <= words(self.text) <= 170, words(self.text))

    def test_facts(self) -> None:
        for fact in (
            r"(?i)\b0?9 ?(h|:|heures) ?40\b",
            r"(?i)\b11 ?(h|:|heures) ?25\b",
            r"\b312\b",
            r"(?i)d[ée]bit|pay|pr[ée]l[èe]v",
            r"(?i)livraison|frais (de port|d.(envoi|exp[ée]dition))|port offert",
            r"(?i)\b30 avril\b|\b30/0?4\b",
            r"aide@boutique\.example",
        ):
            self.assertRegex(self.text, fact)

    def test_nothing_internal(self) -> None:
        self.assertNotRegex(self.text, r"(?i)karim|h[ée]l[èe]ne|stockeo|pg-boutique")

    def test_speaks_politely(self) -> None:
        self.assertRegex(self.text, r"(?i)\bvo(us|tre|s)\b")
        self.assertNotRegex(self.text, r"(?i)\b(tu|toi|ton|tes)\b")


if __name__ == "__main__":
    unittest.main()
