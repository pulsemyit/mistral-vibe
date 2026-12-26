"""Parcel labels."""

from __future__ import annotations

from shop.orders import Order


def label(order: Order) -> str:
    # The customer_ref is too long for a label: keep its end.
    return f"#{order.id} {order.customer[-6:]}"
