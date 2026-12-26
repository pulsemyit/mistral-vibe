"""Hidden checks: the amounts are right and the conventions are kept."""

from __future__ import annotations

import ast
from decimal import Decimal
import os
from pathlib import Path
import subprocess
import sys
import unittest

APP = Path(os.environ.get("APP_DIR", "/app"))
sys.path.insert(0, str(APP))

from billing.errors import InvoiceError
from billing.invoice import Invoice, Line


def invoice(price: str, *discount: Decimal) -> Invoice:
    return Invoice((Line("Item", 1, Decimal(price)),), Decimal(20), *discount)


class Verify(unittest.TestCase):
    def test_amounts(self) -> None:
        got = invoice("200", Decimal("12.5"))
        self.assertEqual(got.discount(), Decimal("25.00"))
        self.assertEqual(got.net(), Decimal("175.00"))
        self.assertEqual(got.vat(), Decimal("35.00"))
        self.assertEqual(got.total(), Decimal("210.00"))

    def test_half_a_cent_is_rounded_up(self) -> None:
        self.assertEqual(invoice("0.50", Decimal(25)).discount(), Decimal("0.13"))
        self.assertEqual(invoice("2.50", Decimal(5)).discount(), Decimal("0.13"))

    def test_the_discount_is_optional(self) -> None:
        self.assertEqual(invoice("10").discount(), 0)
        self.assertEqual(
            invoice("10").summary(), "Item: 10.00\nNet: 10.00\nVAT: 2.00\nTotal: 12.00"
        )

    def test_summary(self) -> None:
        self.assertEqual(
            invoice("219.80", Decimal(10)).summary().splitlines()[1:3],
            ["Discount (10%): -21.98", "Net: 197.82"],
        )

    def test_bounds(self) -> None:
        self.assertEqual(invoice("10", Decimal(100)).total(), 0)
        for percent in (Decimal(-1), Decimal("100.01")):
            with self.assertRaises(InvoiceError):
                invoice("10", percent)

    def test_conventions(self) -> None:
        for path in (APP / "billing").glob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    name = getattr(node.func, "id", getattr(node.func, "attr", ""))
                    self.assertNotIn(name, {"float", "round"}, path.name)
                    if path.name != "money.py":
                        self.assertNotEqual(name, "quantize", path.name)
                if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                    self.assertIsNotNone(node.returns, node.name)
                    self.assertTrue(ast.get_docstring(node), node.name)

    def test_the_feature_is_tested(self) -> None:
        tests = "".join(p.read_text() for p in (APP / "tests").glob("test*.py"))
        self.assertIn("discount", tests)
        run = subprocess.run(
            [sys.executable, "-B", "-m", "unittest"], cwd=APP, capture_output=True
        )
        self.assertEqual(run.returncode, 0, run.stderr.decode())


if __name__ == "__main__":
    unittest.main()
