from __future__ import annotations

from decimal import Decimal
import unittest

from billing.errors import InvoiceError
from billing.invoice import Invoice, Line


class InvoiceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.lines = (
            Line("Chair", 2, Decimal("49.90")),
            Line("Desk", 1, Decimal("120")),
        )

    def test_totals(self) -> None:
        invoice = Invoice(self.lines, Decimal(20))
        self.assertEqual(invoice.net(), Decimal("219.80"))
        self.assertEqual(invoice.vat(), Decimal("43.96"))
        self.assertEqual(invoice.total(), Decimal("263.76"))

    def test_refuses_an_empty_invoice(self) -> None:
        with self.assertRaises(InvoiceError):
            Invoice((), Decimal(20))


if __name__ == "__main__":
    unittest.main()
