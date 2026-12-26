"""The two fixed task lists, and how they were drawn.

Tasks are ordered by a hash of the seed and their name: the draw does not
depend on the Python version, and nobody picked a task by hand.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tomllib
from typing import Any

LISTS_FILE = Path(__file__).with_name("task_lists.json")
# Short tasks of our own, kept in this repository.
QUALITY_DIR = Path(__file__).parent.resolve() / "quality"
LIST_SIZES = {"pilot": 5, "quick": 15}
_MEMORY_MB = 4096


def eligible_tasks(tasks_dir: Path) -> list[str]:
    """Names of the tasks that ask for 4 GB and no GPU."""
    names = []
    for path in sorted(tasks_dir.glob("*/task.toml")):
        environment = tomllib.loads(path.read_text(encoding="utf-8"))["environment"]
        if environment["memory_mb"] == _MEMORY_MB and not environment.get("gpus"):
            names.append(path.parent.name)
    return names


def draw(names: list[str], seed: int) -> dict[str, list[str]]:
    """Disjoint lists, so that their results can be added up."""
    order = sorted(
        names, key=lambda name: hashlib.sha256(f"{seed}:{name}".encode()).digest()
    )
    lists = {}
    for list_name, size in LIST_SIZES.items():
        lists[list_name], order = sorted(order[:size]), order[size:]
    return lists


def load_lists() -> dict[str, Any]:
    return json.loads(LISTS_FILE.read_text(encoding="utf-8"))


def resolve_tasks(selection: str, tasks_dir: Path | None) -> list[Path]:
    """Directories of a named list, or of comma-separated task names."""
    if selection == "quality":
        return sorted(path.parent for path in QUALITY_DIR.glob("*/task.toml"))
    if tasks_dir is None:
        raise ValueError(f"--tasks {selection} needs --tasks-dir")
    if selection in LIST_SIZES:
        names = load_lists()[selection]
    else:
        names = list(dict.fromkeys(filter(None, selection.split(","))))
    if not names:
        raise ValueError("No task selected")
    paths = [(tasks_dir / name).resolve() for name in names]
    if missing := [p.name for p in paths if not (p / "task.toml").is_file()]:
        raise ValueError(f"No such task in {tasks_dir}: {', '.join(missing)}")
    return paths
