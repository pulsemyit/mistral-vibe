from __future__ import annotations

from datetime import date
import unittest

from sales.reports import daily, monthly, weekly


class ReportsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.orders = [
            {"day": date(2026, 3, 3), "cents": 1250, "status": "paid"},
            {"day": date(2026, 3, 2), "cents": 500, "status": "paid"},
            {"day": date(2026, 3, 3), "cents": 900, "status": "cancelled"},
        ]

    def test_daily(self) -> None:
        self.assertEqual(
            daily(self.orders),
            "Daily sales\n2026-03-02: 1 orders, 5.00\n2026-03-03: 1 orders, 12.50",
        )

    def test_weekly(self) -> None:
        self.assertEqual(weekly(self.orders), "Weekly sales\n2026-W10: 2 orders, 17.50")

    def test_monthly(self) -> None:
        self.assertEqual(
            monthly(self.orders), "Monthly sales\n2026-03: 2 orders, 17.50"
        )


if __name__ == "__main__":
    unittest.main()
