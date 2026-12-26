"""An invoice and its totals."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from billing.errors import InvoiceError
from billing.money import cents


@dataclass(frozen=True)
class Line:
    description: str
    quantity: int
    unit_price: Decimal

    def amount(self) -> Decimal:
        """Price of the line, before tax."""
        return cents(self.quantity * self.unit_price)


@dataclass(frozen=True)
class Invoice:
    lines: tuple[Line, ...]
    vat_percent: Decimal
    discount_percent: Decimal = Decimal(0)

    def __post_init__(self) -> None:
        if not self.lines:
            raise InvoiceError("an invoice needs at least one line")
        if self.vat_percent < 0:
            raise InvoiceError("vat_percent cannot be negative")
        if not 0 <= self.discount_percent <= 100:
            raise InvoiceError("discount_percent must be between 0 and 100")

    def subtotal(self) -> Decimal:
        """Sum of the lines, before discount and tax."""
        return sum((line.amount() for line in self.lines), Decimal(0))

    def discount(self) -> Decimal:
        """Amount taken off the subtotal."""
        return round(self.subtotal() * self.discount_percent / 100, 2)

    def net(self) -> Decimal:
        """Amount before tax, discount taken off."""
        return self.subtotal() - self.discount()

    def vat(self) -> Decimal:
        """Tax due on the net amount."""
        return cents(self.net() * self.vat_percent / 100)

    def total(self) -> Decimal:
        """Amount to pay."""
        return self.net() + self.vat()

    def summary(self) -> str:
        """The invoice as text, one line per amount."""
        rows = [f"{line.description}: {line.amount()}" for line in self.lines]
        if self.discount_percent:
            rows.append(f"Discount ({self.discount_percent}%): -{self.discount()}")
        rows += [f"Net: {self.net()}", f"VAT: {self.vat()}", f"Total: {self.total()}"]
        return "\n".join(rows)
