"""Booked and free time of a meeting room, in minutes since midnight."""

from __future__ import annotations

Slot = tuple[int, int]


def merge(slots: list[Slot]) -> list[Slot]:
    """Join the slots that overlap or touch, in time order."""
    merged: list[Slot] = []
    for start, end in sorted(slots):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def free(slots: list[Slot], opening: int, closing: int) -> list[Slot]:
    """The slots left between opening and closing time."""
    left: list[Slot] = []
    cursor = opening
    for start, end in merge(slots):
        if start > cursor:
            left.append((cursor, start))
        cursor = end
    if cursor < closing:
        left.append((cursor, closing))
    return left


def occupied(slots: list[Slot]) -> int:
    """Minutes during which the room is booked at least once."""
    return sum(end - start for start, end in merge(slots))
