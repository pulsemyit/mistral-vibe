"""Sales reports, as text."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from typing import TypedDict


class Order(TypedDict):
    day: date
    cents: int
    # "paid", "refunded" or "cancelled"
    status: str


def _iso_week(day: date) -> str:
    year, week, _ = day.isocalendar()
    return f"{year}-W{week:02d}"


def _report(
    title: str,
    orders: list[Order],
    period: Callable[[date], str],
    *,
    latest_first: bool = False,
    count_refunds: bool = True,
) -> str:
    """Count the orders of each period and add up their amounts."""
    counts: dict[str, int] = {}
    totals: dict[str, int] = {}
    for order in orders:
        if order["status"] == "cancelled":
            continue
        key = period(order["day"])
        counts[key] = counts.get(key, 0) + 1
        counted = count_refunds or order["status"] != "refunded"
        totals[key] = totals.get(key, 0) + (order["cents"] if counted else 0)
    rows = [
        f"{key}: {counts[key]} orders, {totals[key] / 100:.2f}"
        for key in sorted(counts, reverse=latest_first)
    ]
    return "\n".join([title, *(rows or ["No sales."])])


def daily(orders: list[Order]) -> str:
    """Sales of each day, oldest first."""
    return _report("Daily sales", orders, date.isoformat)


def weekly(orders: list[Order]) -> str:
    """Sales of each ISO week, latest first."""
    return _report("Weekly sales", orders, _iso_week, latest_first=True)


def monthly(orders: list[Order]) -> str:
    """Sales of each month, oldest first, without the refunded amounts."""
    return _report("Monthly sales", orders, "{:%Y-%m}".format, count_refunds=False)
