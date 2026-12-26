"""What our clients receive."""

from __future__ import annotations

from shop.orders import Order


def order_document(order: Order) -> dict[str, object]:
    return {"id": order.id, "customer_ref": order.customer, "cents": order.cents}
