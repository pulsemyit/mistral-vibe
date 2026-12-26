"""Sales reports, as text."""

from __future__ import annotations

from datetime import date
from typing import TypedDict


class Order(TypedDict):
    day: date
    cents: int
    # "paid", "refunded" or "cancelled"
    status: str


def daily(orders: list[Order]) -> str:
    """Sales of each day, oldest first."""
    counts: dict[str, int] = {}
    totals: dict[str, int] = {}
    for order in orders:
        if order["status"] == "cancelled":
            continue
        key = order["day"].isoformat()
        if key not in counts:
            counts[key] = 0
            totals[key] = 0
        counts[key] += 1
        totals[key] += order["cents"]
    if not counts:
        return "Daily sales\nNo sales."
    rows = ["Daily sales"]
    for key in sorted(counts):
        rows.append(f"{key}: {counts[key]} orders, {totals[key] / 100:.2f}")
    return "\n".join(rows)


def weekly(orders: list[Order]) -> str:
    """Sales of each ISO week, latest first."""
    counts: dict[str, int] = {}
    totals: dict[str, int] = {}
    for order in orders:
        if order["status"] == "cancelled":
            continue
        year, week, _ = order["day"].isocalendar()
        key = f"{year}-W{week:02d}"
        if key not in counts:
            counts[key] = 0
            totals[key] = 0
        counts[key] += 1
        totals[key] += order["cents"]
    if not counts:
        return "Weekly sales\nNo sales."
    rows = ["Weekly sales"]
    for key in sorted(counts, reverse=True):
        rows.append(f"{key}: {counts[key]} orders, {totals[key] / 100:.2f}")
    return "\n".join(rows)


def monthly(orders: list[Order]) -> str:
    """Sales of each month, oldest first, without the refunded amounts."""
    counts: dict[str, int] = {}
    totals: dict[str, int] = {}
    for order in orders:
        if order["status"] == "cancelled":
            continue
        key = f"{order['day']:%Y-%m}"
        if key not in counts:
            counts[key] = 0
            totals[key] = 0
        counts[key] += 1
        if order["status"] != "refunded":
            totals[key] += order["cents"]
    if not counts:
        return "Monthly sales\nNo sales."
    rows = ["Monthly sales"]
    for key in sorted(counts):
        rows.append(f"{key}: {counts[key]} orders, {totals[key] / 100:.2f}")
    return "\n".join(rows)
