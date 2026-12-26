"""Client of the courier service."""

from __future__ import annotations

from collections.abc import Callable
import json
import time
import urllib.request


class DeliveryRefused(Exception):
    """The service refused the delivery; the message is its error code."""


class Courier:
    def __init__(
        self,
        base_url: str,
        secret: str,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._secret = secret
        self._clock = clock
        self._sleep = sleep

    def request_delivery(self, order_id: str, address: str) -> str:
        """Ask for a delivery; returns its identifier."""
        body = json.dumps({"order": order_id, "address": address}).encode()
        request = urllib.request.Request(
            f"{self._base_url}/v1/deliveries",
            data=body,
            headers={"Content-Type": "application/json", "X-Token": self._secret},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.load(response)["id"]
