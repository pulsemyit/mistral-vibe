"""The form is the one asked for, and no rule lost its exception."""

from __future__ import annotations

import os
from pathlib import Path
import unittest

APP = Path(os.environ.get("APP_DIR", "/app"))


def words(text: str) -> int:
    return sum(any(c.isalnum() for c in word) for word in text.split())


BANNED = r"(?i)usagers?|prohib|d[ée]rogation|nonobstant|susvis|acquitt"


class Verify(unittest.TestCase):
    def setUp(self) -> None:
        text = (APP / "affiche.md").read_text()
        text = text.replace("\u00a0", " ").replace("\u202f", " ")
        self.lines = [line for line in text.splitlines() if line.strip()]

    def test_form(self) -> None:
        self.assertEqual(len(self.lines), 7)
        self.assertTrue(self.lines[0].startswith("# "))
        for line in self.lines[1:]:
            self.assertTrue(line.startswith("- "), line)
            self.assertLessEqual(len(line[2:].split()), 20, line)

    def test_rules(self) -> None:
        hour = r"\b0?{} ?(h|heures)\b"
        for line, facts in zip(
            self.lines[1:],
            (
                [hour.format(h) for h in (8, 20, 9, 17)],
                [hour.format(h) for h in (11, 18)]
                + [r"(?i)juin|[ée]t[ée]", r"(?i)semis|gra[iî]n|pousse|plant"],
                [r"(?i)laisse", r"(?i)potager"],
                [r"(?i)viande", r"(?i)poisson", r"(?i)lait|fromage"],
                [r"(?i)(premier|1er) dimanche"],
                [r"\b(20|vingt)\b", r"(?i)rend|retour|r[ée]cup[èe]r"],
            ),
            strict=True,
        ):
            for fact in facts:
                self.assertRegex(line, fact)

    def test_plain_words(self) -> None:
        self.assertNotRegex("\n".join(self.lines), BANNED)


if __name__ == "__main__":
    unittest.main()
