from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scripts.terminal_bench.tokens import read_cost


def _usage(calls: int) -> dict[str, int]:
    return {
        "input_tokens": 100 * calls,
        "cached_input_tokens": 40 * calls,
        "output_tokens": 10 * calls,
    }


def _agent(export_dir: Path, name: str, *, calls: int, kept: int) -> dict[str, Any]:
    """An agent that made ``calls`` calls, whose journal has the last ``kept``."""
    journal = export_dir / name / "journal"
    journal.mkdir(parents=True)
    records: list[dict[str, Any]] = [
        {"type": "core_input", "payload": {}},
        {"type": "action_result", "payload": {"action_id": "tool", "result": None}},
    ]
    for call in range(calls - kept, calls):
        usage = {**_usage(1), "reasoning_tokens": 6}
        event = {"type": "completion_succeeded", "result": {"usage": usage}}
        payload = {"action_id": f"call-{call}", "result": event}
        records.append({"type": "action_result", "payload": payload})
    lines = "".join(json.dumps(record) + "\n" for record in records)
    (journal / "0000000000000001.jsonl").write_text(lines)
    return {"usage": _usage(calls), "steps": calls, "journal_dir": name}


def test_adds_the_reasoning_of_every_agent(tmp_path: Path) -> None:
    export = _agent(tmp_path, "session", calls=3, kept=3)
    export["subagents"] = [_agent(tmp_path, "subagents/one", calls=2, kept=2)]

    cost = read_cost(tmp_path, export)

    assert (cost.steps, cost.input_tokens, cost.output_tokens) == (5, 500, 50)
    assert cost.reasoning_tokens == 30


def test_a_journal_without_its_beginning_gives_no_reasoning(tmp_path: Path) -> None:
    export = _agent(tmp_path, "session", calls=3, kept=2)

    cost = read_cost(tmp_path, export)

    assert (cost.output_tokens, cost.reasoning_tokens) == (30, None)


def test_a_damaged_journal_gives_no_reasoning(tmp_path: Path) -> None:
    export = _agent(tmp_path, "session", calls=1, kept=1)
    with (tmp_path / "session/journal/0000000000000001.jsonl").open("a") as journal:
        journal.write("{")

    assert read_cost(tmp_path, export).reasoning_tokens is None


def test_counts_the_reviewers_whose_reasoning_is_not_kept(tmp_path: Path) -> None:
    export = _agent(tmp_path, "session", calls=3, kept=3)
    export["result_review"] = {"usage": _usage(2), "steps": 2}

    cost = read_cost(tmp_path, export)

    assert (cost.steps, cost.output_tokens, cost.reasoning_tokens) == (5, 50, None)


def test_a_subagent_that_did_not_answer_leaves_the_totals_unknown(
    tmp_path: Path,
) -> None:
    export = _agent(tmp_path, "session", calls=1, kept=1)
    export["subagents"] = [{"usage": None, "steps": None}]

    cost = read_cost(tmp_path, export)

    assert (cost.steps, cost.input_tokens, cost.reasoning_tokens) == (None, None, None)
