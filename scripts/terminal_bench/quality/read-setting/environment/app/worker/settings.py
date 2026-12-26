"""Settings of a worker."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import tomllib
from typing import Any

from worker.limits import apply_limits

_CONFIG = Path(__file__).parent.parent / "config"


def _read(name: str) -> dict[str, Any]:
    return tomllib.loads((_CONFIG / name).read_text())


def load_settings(profile: str | None, environ: Mapping[str, str]) -> dict[str, Any]:
    settings = _read("defaults.toml")
    for name in settings:
        if value := environ.get(f"WORKER_{name.upper()}"):
            settings[name] = int(value)
    if profile is not None:
        settings |= _read(f"profiles/{profile}.toml")
    return apply_limits(settings)
