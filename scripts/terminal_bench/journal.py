"""Read what Vibe records of a run's model calls and tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def agents(export: dict[str, Any]) -> list[dict[str, Any]]:
    """The root agent and its subagents, as the export describes them."""
    return [export, *(export.get("subagents") or [])]


def results(export_dir: Path, agent: dict[str, Any]) -> list[dict[str, Any]]:
    """The results of an agent's actions, in order; none if it cannot be read.

    Only the end of a long session is left: Vibe folds the older part away.
    """
    if not (journal_dir := agent.get("journal_dir")):
        return []
    found: dict[str, dict[str, Any]] = {}
    try:
        for segment in sorted((export_dir / journal_dir / "journal").glob("*.jsonl")):
            for line in segment.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                if record["type"] == "action_result":
                    payload = record["payload"]
                    found[payload["action_id"]] = payload["result"] or {}
    except (OSError, ValueError, LookupError, TypeError):
        return []
    return list(found.values())
