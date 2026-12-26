"""Rounding of amounts."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal


def cents(amount: Decimal) -> Decimal:
    """Round to the cent, half a cent up."""
    return amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
