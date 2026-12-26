"""Vibe settings given as ``key=value``, to compare a version with itself."""

from __future__ import annotations

from collections.abc import Sequence
import tomllib
from typing import Any


def parse_settings(assignments: Sequence[str]) -> dict[str, Any]:
    """Settings from ``key=value`` lines of TOML; ``a.b=1`` sets ``b`` in ``a``."""
    try:
        return tomllib.loads("\n".join(assignments))
    except tomllib.TOMLDecodeError as error:
        raise ValueError(
            f"Settings must be TOML, with strings in double quotes: {error}"
        ) from error


def merge_settings(config: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    """``config`` with ``settings`` over it, table by table."""
    merged = dict(config)
    for key, value in settings.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = merge_settings(current, value)
        else:
            merged[key] = value
    return merged
