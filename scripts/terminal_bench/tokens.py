"""Tokens and model calls of a run, its subagents and result reviews included."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

# In Vibe's export and in its journal; reasoning is only in the journal.
_EXPORTED = ("input_tokens", "cached_input_tokens", "output_tokens")
_REASONING = "reasoning_tokens"


@dataclass(frozen=True)
class RunCost:
    """What a run took; None for what is not known in full, never a part of it."""

    steps: int | None = None
    input_tokens: int | None = None
    # Part of the input tokens.
    cached_input_tokens: int | None = None
    output_tokens: int | None = None
    # Part of the output tokens.
    reasoning_tokens: int | None = None


def read_cost(export_dir: Path, export: dict[str, Any]) -> RunCost:
    # The export counts the root agent, each subagent and the reviewers apart.
    agents = [export, *(export.get("subagents") or [])]
    if review := export.get("result_review"):
        agents.append(review)
    return RunCost(
        _total([agent.get("steps") for agent in agents]),
        *(_total([_usage(agent).get(name) for agent in agents]) for name in _EXPORTED),
        # Vibe records 0 when the provider does not report its reasoning.
        reasoning_tokens=_total([_reasoning(export_dir, agent) for agent in agents])
        or None,
    )


def _reasoning(export_dir: Path, agent: dict[str, Any]) -> int | None:
    """An agent's reasoning tokens, if its journal holds every one of its calls.

    Vibe folds the older part of a long journal away, and keeps none for its
    reviewers. The journal is whole when it adds up to the exported usage.
    """
    exported = _usage(agent)
    if exported.get("output_tokens") == 0:
        return 0
    if not (journal_dir := agent.get("journal_dir")):
        return None
    calls = list(_journal_usage(export_dir / journal_dir / "journal"))
    if any(
        sum(c.get(name, 0) for c in calls) != exported.get(name) for name in _EXPORTED
    ):
        return None
    return sum(call.get(_REASONING, 0) for call in calls)


def _journal_usage(journal: Path) -> Iterator[dict[str, int]]:
    """The usage of each model call in a journal; nothing of one it cannot read."""
    calls: dict[str, dict[str, int]] = {}
    try:
        for segment in sorted(journal.glob("*.jsonl")):
            for line in segment.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                if record.get("type") != "action_result":
                    continue
                payload = record["payload"]
                result = (payload["result"] or {}).get("result")
                if isinstance(result, dict) and result.get("usage"):
                    calls[payload["action_id"]] = result["usage"]
    except (OSError, ValueError, LookupError, AttributeError):
        return
    yield from calls.values()


def _usage(agent: dict[str, Any]) -> dict[str, Any]:
    return agent.get("usage") or {}


def _total(values: list[int | None]) -> int | None:
    known = [value for value in values if value is not None]
    return sum(known) if len(known) == len(values) else None
