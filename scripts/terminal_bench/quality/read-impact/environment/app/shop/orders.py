"""Orders in the database."""

from __future__ import annotations

from dataclasses import dataclass
import sqlite3


@dataclass(frozen=True)
class Order:
    id: int
    customer: str
    cents: int


def orders_of(db: sqlite3.Connection, customer: str) -> list[Order]:
    rows = db.execute(
        "SELECT id, customer_ref, cents FROM orders WHERE customer_ref = ?", (customer,)
    )
    return [Order(*row) for row in rows]
