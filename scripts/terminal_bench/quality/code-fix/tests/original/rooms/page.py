"""The text shown for a room."""

from __future__ import annotations

from rooms.slots import Slot, free, occupied


def clock(minutes: int) -> str:
    return f"{minutes // 60}:{minutes % 60:02d}"


def describe(slots: list[Slot], opening: int = 480, closing: int = 1080) -> str:
    left = ", ".join(f"{clock(a)}-{clock(b)}" for a, b in free(slots, opening, closing))
    return f"Free: {left or 'no'}. Booked for {occupied(slots)} minutes."
