"""Tokens and model calls of a run, its subagents and result reviews included."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.terminal_bench.journal import agents, results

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
    parts = agents(export)
    if review := export.get("result_review"):
        parts.append(review)
    return RunCost(
        _total([agent.get("steps") for agent in parts]),
        *(_total([_usage(agent).get(name) for agent in parts]) for name in _EXPORTED),
        # Vibe records 0 when the provider does not report its reasoning.
        reasoning_tokens=_total([_reasoning(export_dir, agent) for agent in parts])
        or None,
    )


def whole_journal(export_dir: Path, agent: dict[str, Any]) -> list[dict[str, Any]]:
    """The results of an agent's actions if they are all there, else none.

    Vibe folds the older part of a long journal away, and keeps none for its
    reviewers. The journal is whole when it adds up to the exported usage.
    """
    found = results(export_dir, agent)
    calls, exported = _calls(found), _usage(agent)
    if any(
        sum(c.get(name, 0) for c in calls) != exported.get(name) for name in _EXPORTED
    ):
        return []
    return found


def _reasoning(export_dir: Path, agent: dict[str, Any]) -> int | None:
    if _usage(agent).get("output_tokens") == 0:
        return 0
    if not (whole := whole_journal(export_dir, agent)):
        return None
    return sum(call.get(_REASONING, 0) for call in _calls(whole))


def _calls(found: list[dict[str, Any]]) -> list[dict[str, int]]:
    """The usage of each model call."""
    events = [event.get("result") for event in found]
    return [e["usage"] for e in events if isinstance(e, dict) and e.get("usage")]


def _usage(agent: dict[str, Any]) -> dict[str, Any]:
    return agent.get("usage") or {}


def _total(values: list[int | None]) -> int | None:
    known = [value for value in values if value is not None]
    return sum(known) if len(known) == len(values) else None
