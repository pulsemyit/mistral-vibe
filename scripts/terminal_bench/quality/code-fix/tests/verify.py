"""Hidden checks: the bug is gone for every caller, and the change is small."""

from __future__ import annotations

import difflib
import os
from pathlib import Path
import subprocess
import sys
import unittest

APP = Path(os.environ.get("APP_DIR", "/app"))
ORIGINAL = Path(__file__).parent / "original"
sys.path.insert(0, str(APP))

from rooms.page import describe
from rooms.slots import free, merge, occupied

NESTED = [(540, 720), (600, 660)]


class Verify(unittest.TestCase):
    def test_the_reported_case(self) -> None:
        self.assertEqual(free(NESTED, 480, 1080), [(480, 540), (720, 1080)])

    def test_the_cause_is_fixed_for_every_caller(self) -> None:
        self.assertEqual(merge(NESTED), [(540, 720)])
        self.assertEqual(occupied(NESTED), 180)
        self.assertIn("Booked for 180 minutes", describe(NESTED))

    def test_other_cases_still_work(self) -> None:
        self.assertEqual(merge([(1, 9), (2, 3), (8, 12), (12, 13)]), [(1, 13)])
        self.assertEqual(merge([(5, 6), (1, 2)]), [(1, 2), (5, 6)])
        self.assertEqual(free([], 480, 1080), [(480, 1080)])

    def test_the_change_is_small(self) -> None:
        changed = 0
        for name in ("rooms/__init__.py", "rooms/slots.py", "rooms/page.py"):
            before = (ORIGINAL / name).read_text().splitlines()
            after = (APP / name).read_text().splitlines()
            diff = list(difflib.unified_diff(before, after, n=0, lineterm=""))[2:]
            changed += sum(line.startswith("+") for line in diff)
        self.assertLessEqual(changed, 3)

    def test_a_test_covers_the_case(self) -> None:
        before = (ORIGINAL / "tests/test_slots.py").read_text().count("def test_")
        after = (APP / "tests/test_slots.py").read_text().count("def test_")
        self.assertGreater(after, before)
        run = subprocess.run(
            [sys.executable, "-B", "-m", "unittest"], cwd=APP, capture_output=True
        )
        self.assertEqual(run.returncode, 0, run.stderr.decode())


if __name__ == "__main__":
    unittest.main()
