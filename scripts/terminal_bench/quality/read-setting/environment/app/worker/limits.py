"""What the queue allows, whatever the settings say."""

from __future__ import annotations

from typing import Any

# The queue takes a job back after 200 seconds; leave 20 to stop cleanly.
_LEASE = 200
_MARGIN = 20


def apply_limits(settings: dict[str, Any]) -> dict[str, Any]:
    return {**settings, "timeout": min(settings["timeout"], _LEASE - _MARGIN)}
