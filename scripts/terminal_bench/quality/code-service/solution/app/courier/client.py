"""Client of the courier service."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import hmac
import json
import time
import urllib.error
import urllib.request
import uuid

_ATTEMPTS = 3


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
        body = json.dumps({"order_id": order_id, "address": address}).encode()
        key = str(uuid.uuid4())
        for attempt in range(1, _ATTEMPTS + 1):
            request = urllib.request.Request(
                f"{self._base_url}/v2/deliveries",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Idempotency-Key": key,
                    "X-Signature": self._signature(body),
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=10) as response:
                    return json.load(response)["delivery"]["id"]
            except urllib.error.HTTPError as error:
                with error:
                    if error.code != 503:
                        raise DeliveryRefused(json.load(error)["code"]) from error
                    if attempt == _ATTEMPTS:
                        raise
                    self._sleep(float(error.headers["Retry-After"]))
        raise AssertionError("unreachable")

    def _signature(self, body: bytes) -> str:
        timestamp = str(int(self._clock()))
        signed = timestamp.encode() + b"." + body
        digest = hmac.new(self._secret.encode(), signed, hashlib.sha256).hexdigest()
        return f"t={timestamp},v2={digest}"
