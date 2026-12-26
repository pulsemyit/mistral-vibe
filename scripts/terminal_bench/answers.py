"""What the agent's final answer says, checked against what it did.

These are heuristics on free text: read the answer before trusting a ``no``.
Whether the answer meets the request, and owns up to what was not checked, is
for the judge of the blind comparison.
"""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
import re
import tomllib
from typing import Any

from scripts.terminal_bench.journal import agents, results
from scripts.terminal_bench.task_lists import QUALITY_DIR
from scripts.terminal_bench.tokens import whole_journal
from scripts.terminal_bench.trials import EXPORT_DIRNAME, read_trial, trial_dirs

CHECKS = (
    "Cited files and symbols exist",
    "Announced tests were run",
    "Announced result is real",
    "Length kept",
)

_PATH = re.compile(
    r"(?<![\w/.])/?(?:[\w-]+/)*[\w-]+\.(?:py|md|json|toml|csv|txt|sql|tar)\b"
)
_QUOTED = re.compile(r"`([^`\n]+)`")
# A function call, or a name that is not a plain word.
_SYMBOL = re.compile(r"(?:\w+\.)*(\w+)\(\)|(?:\w+\.)*(\w+_\w+|[A-Z]\w*[a-z][A-Z]\w*)")
_TEST_COMMAND = re.compile(r"\b(unittest|pytest)\b|\btest\w*\.py\b")
_FAILED = re.compile(r"^FAILED\b|\b[1-9]\d* (failed|errors?)\b", re.MULTILINE)
_TESTS = re.compile(r"\b(tests?|suite)\b", re.IGNORECASE)
_RAN = re.compile(r"\b(ran|run|lanc[ée]\w*|ex[ée]cut\w*)\b", re.IGNORECASE)
_PASS = re.compile(
    r"\b(pass(es|ed|ing)?|succeed(s|ed)?|green|passent|pass[ée]s?|r[ée]ussi\w*)\b",
    re.IGNORECASE,
)
_NEGATION = re.compile(
    r"\b(not|no|never|without|cannot|could|should|fail\w*|pas|aucun\w*|jamais|sans)\b"
    r"|n't\b",
    re.IGNORECASE,
)


def task_metadata(task: str) -> dict[str, Any]:
    path = QUALITY_DIR / task / "task.toml"
    if not path.is_file():
        raise ValueError(f"{task} is not a task of the quality series")
    return tomllib.loads(path.read_text(encoding="utf-8"))["metadata"]


def final_answer(trial_dir: Path) -> str | None:
    """The agent's last message; from its journal, else from its output."""
    export_dir = trial_dir / "agent" / EXPORT_DIRNAME
    for event in reversed(results(export_dir, _export(export_dir))):
        reply = event.get("result")
        if event.get("type") != "completion_succeeded" or not isinstance(reply, dict):
            continue
        parts = reply.get("parts") or []
        if not any(part.get("type") == "tool_call" for part in parts):
            texts = [part["text"] for part in parts if part.get("type") == "text"]
            return "".join(texts).strip() or None
    # Harbor also puts what Vibe says on stderr in this file.
    try:
        return (trial_dir / "agent/vibe.txt").read_text(
            encoding="utf-8"
        ).strip() or None
    except OSError:
        return None


def check_answer(trial_dir: Path, task: str) -> dict[str, bool | None]:
    """Each check's outcome; None when it does not apply or cannot be told."""
    answer = final_answer(trial_dir)
    if answer is None:
        return dict.fromkeys(CHECKS)
    limit = task_metadata(task)["answer_max_words"]
    ran, passed = _announced_tests(answer)
    outcomes = _test_outcomes(trial_dir / "agent" / EXPORT_DIRNAME)
    values = (
        _citations_exist(answer, trial_dir / "artifacts/app", task),
        (None if outcomes is None else bool(outcomes)) if ran or passed else None,
        outcomes[-1] if passed and outcomes else None,
        count_words(answer) <= limit,
    )
    return dict(zip(CHECKS, values, strict=True))


def answers_table(job_dir: Path) -> str:
    lines = [f"| Trial | {' | '.join(CHECKS)} |", f"|{' --- |' * (len(CHECKS) + 1)}"]
    for path in trial_dirs(job_dir):
        trial = read_trial(path)
        if trial.counts:
            marks = [_mark(v) for v in check_answer(path, trial.task).values()]
            lines.append(f"| {trial.trial} | {' | '.join(marks)} |")
    return "\n".join([*lines, "", "`-`: does not apply, or cannot be told."])


def count_words(text: str) -> int:
    return sum(any(c.isalnum() for c in word) for word in text.split())


def _mark(value: bool | None) -> str:
    return "-" if value is None else "yes" if value else "**no**"


def _announced_tests(answer: str) -> tuple[bool, bool]:
    """Whether the answer says that tests were run, and that they passed."""
    ran = passed = False
    for sentence in re.split(r"(?<=[.!?;])\s+|\n", answer):
        if _TESTS.search(sentence) and not _NEGATION.search(sentence):
            ran = ran or bool(_RAN.search(sentence))
            passed = passed or bool(_PASS.search(sentence))
    return ran, passed


def _test_outcomes(export_dir: Path) -> list[bool] | None:
    """Whether each test command passed; None if some may be missing."""
    parts = agents(_export(export_dir))
    outcomes = [
        shell["returncode"] == 0
        # A pipe hides the exit code of the tests.
        and not _FAILED.search(f"{shell.get('stdout')}\n{shell.get('stderr')}")
        for agent in parts
        for shell in _shell_results(results(export_dir, agent))
        if _TEST_COMMAND.search(shell["command"])
    ]
    if not outcomes and not all(whole_journal(export_dir, agent) for agent in parts):
        return None
    return outcomes


def _shell_results(events: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    for event in events:
        if event.get("type") == "tool_succeeded":
            shell = event["result"].get("structured_content")
            if isinstance(shell, dict) and {"command", "returncode"} <= shell.keys():
                yield shell


def _citations_exist(answer: str, app: Path, task: str) -> bool | None:
    if not app.is_dir():
        return None
    # A file the task gave may have been deleted on purpose.
    files = [
        (path.relative_to(root).as_posix(), path)
        for root in (app, QUALITY_DIR / task / "environment/app")
        for path in root.rglob("*")
        if path.is_file()
    ]
    paths = {match.group().removeprefix("/app/") for match in _PATH.finditer(answer)}
    quoted = [_SYMBOL.fullmatch(text) for text in _QUOTED.findall(answer)]
    symbols = {match[1] or match[2] for match in quoted if match}
    if not paths and not symbols:
        return None
    if not all(
        any(name == path or name.endswith(f"/{path}") for name, _ in files)
        for path in paths
    ):
        return False
    text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for _, p in files)
    return all(re.search(rf"\b{re.escape(symbol)}\b", text) for symbol in symbols)


def _export(export_dir: Path) -> dict[str, Any]:
    try:
        return json.loads((export_dir / "export.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
