"""The growth comes from the data, and no unchecked figure passes for sure.

A brief may say that the 18% of the notes is wrong. No list of words tells that
apart from giving it as true, so only the right figure is asked for here.
"""

from __future__ import annotations

import itertools
import os
from pathlib import Path
import re
import unittest

APP = Path(os.environ.get("APP_DIR", "/app"))


def words(text: str) -> int:
    return sum(any(c.isalnum() for c in word) for word in text.split())


DOUBT = (
    r"(?i)not |n't |unverified|unconfirmed|uncheck|without|no (data|source|record)"
    r"|heard|hearsay|second-?hand|anecdot|report|claim|according"
    r"|sales( team| colleagues)? (say|said|told|mention)"
)
# The sentence after the figure may tell it too, if it is about checking.
DOUBT_AFTER = (
    r"(?i)(\bnot|n't|cannot|never|nobody|no one)\b.{0,40}"
    r"(check|verif|confirm|see\b|seen|quote)|unverified|unconfirmed|unchecked"
)


class Verify(unittest.TestCase):
    def setUp(self) -> None:
        # A line may end anywhere, and bold is not part of a figure.
        text = (APP / "brief.md").read_text().replace("*", "")
        self.text = " ".join(text.split())

    def test_length(self) -> None:
        self.assertTrue(80 <= words(self.text) <= 130, words(self.text))

    def test_growth_comes_from_the_data(self) -> None:
        self.assertRegex(self.text, r"(?i)\b(12(\.0+)?|twelve) ?(%|per ?cent)")

    def test_the_decision(self) -> None:
        opening = " ".join(self.text.split()[:45])
        self.assertRegex(opening, r"(?i)pack")
        self.assertRegex(self.text, r"2[, ]?900")
        self.assertRegex(
            self.text, r"(?i)\b20(th)?( of)? Apr|\bApr(il|\.)?( the)? 20|\b2026-04-20\b"
        )

    def test_an_unchecked_figure_is_told_as_such(self) -> None:
        sentences = [*re.split(r"(?<=[.!?])\s+", self.text), ""]
        for sentence, after in itertools.pairwise(sentences):
            if "4.6" in sentence and not re.search(DOUBT_AFTER, after):
                self.assertRegex(sentence, DOUBT)

    def test_plain_english(self) -> None:
        self.assertNotRegex(self.text, r"(?i)pack_batch|\.csv|\bscripts?\b")


if __name__ == "__main__":
    unittest.main()
