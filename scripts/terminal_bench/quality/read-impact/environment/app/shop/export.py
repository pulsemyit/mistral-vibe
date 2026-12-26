"""Totals by customer or by any other reference an order has."""

from __future__ import annotations

import sqlite3

_REFERENCES = ("customer",)


def totals(db: sqlite3.Connection, reference: str) -> dict[str, int]:
    if reference not in _REFERENCES:
        raise ValueError(f"unknown reference: {reference}")
    column = f"{reference}_ref"
    return dict(
        db.execute(f"SELECT {column}, SUM(cents) FROM orders GROUP BY {column}")
    )
