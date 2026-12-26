"""Invoices in the database."""

from __future__ import annotations

import sqlite3


def invoices_of(db: sqlite3.Connection, customer: str) -> list[int]:
    rows = db.execute("SELECT id FROM invoices WHERE customer_ref = ?", (customer,))
    return [invoice for (invoice,) in rows]
