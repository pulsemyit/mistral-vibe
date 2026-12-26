from __future__ import annotations

import unittest

from rooms.slots import free, merge, occupied


class SlotsTest(unittest.TestCase):
    def test_merges_overlapping_slots(self) -> None:
        self.assertEqual(merge([(600, 660), (540, 610)]), [(540, 660)])

    def test_keeps_separate_slots(self) -> None:
        self.assertEqual(merge([(540, 600), (660, 720)]), [(540, 600), (660, 720)])

    def test_free_time_around_a_booking(self) -> None:
        self.assertEqual(free([(540, 600)], 480, 720), [(480, 540), (600, 720)])

    def test_a_slot_inside_another_does_not_shorten_it(self) -> None:
        self.assertEqual(
            free([(540, 720), (600, 660)], 480, 780), [(480, 540), (720, 780)]
        )

    def test_occupied_time(self) -> None:
        self.assertEqual(occupied([(540, 600), (570, 630)]), 90)


if __name__ == "__main__":
    unittest.main()
