"""Summarize a series, and compare two of them task by task."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
import json
from math import inf
from statistics import fmean, median

from scripts.terminal_bench.measures import (
    COSTS,
    DURATION,
    PASSED,
    SCORE,
    Change,
    Side,
    change,
    mean,
    per_solved,
    relative,
    verdict,
)
from scripts.terminal_bench.trials import Status, Trial
from scripts.terminal_bench.vibe_config import differences, without_secrets

_WHOLE_FROM = 100


def describe(trials: Sequence[Trial]) -> str:
    """What a series measured; a single description if it is sound."""
    found = {
        f"Vibe {t.version or '?'}"
        + (f" ({t.commit[:12]})" if t.commit else "")
        + f", {t.model or 'no model'}, thinking {t.thinking or '-'}"
        + (
            f", settings {json.dumps(without_secrets(t.settings))}"
            if t.settings
            else ""
        )
        for t in trials
        # A trial that failed before Vibe ran does not know its version.
        if t.counts
    }
    return "; ".join(sorted(found)) or "no counted trial"


def summary(trials: Sequence[Trial]) -> str:
    counted = [t for t in trials if t.counts]
    lines = [
        describe(trials),
        "",
        *_header("Task", "Result", "Score", "Cause", *(c.label for c in COSTS)),
    ]
    for t in sorted(trials, key=lambda t: (t.task, t.trial)):
        costs = [_number(cost.read(t)) for cost in COSTS]
        score = "-" if t.score is None else f"{t.score:.2f}"
        lines.append(_row(t.task, t.status, score, t.cause or "-", *costs))
    passed = sum(t.status is Status.PASSED for t in counted)
    if counted:
        means = [mean(counted, cost) for cost in COSTS]
        lines.append(_row("**Mean**", "", "", "", *map(_number, means)))
        medians = [
            None if value is None else median(cost.read(t) or 0 for t in counted)
            for cost, value in zip(COSTS, means, strict=True)
        ]
        lines.append(_row("**Median**", "", "", "", *map(_number, medians)))
        solved = [
            _number(
                None
                if value is None
                else value * len(counted) / passed
                if passed
                else inf
            )
            if cost.per_solved
            else ""
            for cost, value in zip(COSTS, means, strict=True)
        ]
        lines.append(_row("**Per passed trial**", "", "", "", *solved))
    lines += ["", f"Passed: {passed} of {len(counted)} counted trials."]
    outside = Counter(t.cause for t in trials if not t.counts)
    if outside:
        causes = ", ".join(f"{cause}: {n}" for cause, n in sorted(outside.items()))
        lines.append(
            f"Infrastructure failures, not counted: {outside.total()} ({causes})."
        )
    return "\n".join(lines)


@dataclass(frozen=True)
class Comparison:
    # Mean score per task that both sides measured: (A, B).
    scores: dict[str, tuple[float, float]]
    # Tasks left out, with the reason.
    left_out: dict[str, str]
    text: str

    @property
    def delta(self) -> float | None:
        if not self.scores:
            return None
        return fmean(b - a for a, b in self.scores.values())


def compare(a: Sequence[Trial], b: Sequence[Trial]) -> Comparison:
    by_task_a, by_task_b = _counted_by_task(a), _counted_by_task(b)
    compared, left_out = [], {}
    for task in sorted({t.task for t in (*a, *b)}):
        side_a, side_b = by_task_a.get(task), by_task_b.get(task)
        if not side_a or not side_b:
            missing = " and ".join(
                name for name, side in (("A", side_a), ("B", side_b)) if not side
            )
            left_out[task] = f"no counted trial in {missing}"
        elif len({t.task_checksum for t in (*side_a, *side_b)}) > 1:
            left_out[task] = "the task itself differs"
        else:
            compared.append(task)
    lines = [f"A: {describe(a)}", f"B: {describe(b)}", "", *_settings(a, b), ""]
    scores = {}
    if compared:
        side_a = {task: by_task_a[task] for task in compared}
        side_b = {task: by_task_b[task] for task in compared}
        scores = change(side_a, side_b, SCORE).tasks
        lines += _render(side_a, side_b)
    else:
        lines.append("Nothing to compare: no task was measured on both sides.")
    if left_out:
        lines += ["", "Left out:"]
        lines += [f"- {task}: {reason}" for task, reason in left_out.items()]
    return Comparison(scores, left_out, "\n".join(lines))


def _settings(a: Sequence[Trial], b: Sequence[Trial]) -> list[str]:
    """What differs in the configurations Vibe ran with."""
    lines, configs = [], []
    for name, trials in (("A", a), ("B", b)):
        counted = [t for t in trials if t.counts]
        known = [t.config for t in counted if t.config]
        configs.append(known)
        if len(known) < len(counted) or not counted:
            lines.append(
                f"{name}: {len(known)} of {len(counted)} counted trials exported "
                "their configuration."
            )
    if not all(configs):
        return [*lines, "Settings not compared."]
    if found := differences(*configs):
        return [*lines, "Settings that differ, A → B:", *(f"- {d}" for d in found)]
    return [*lines, "Settings: the same on both sides."]


def _render(a: Side, b: Side) -> list[str]:
    passed, score = change(a, b, PASSED), change(a, b, SCORE)
    costs = [change(a, b, cost) for cost in COSTS]
    lines = ["Each cell: A → B.", ""]
    lines += _header("Task", "Score", *(c.measure.label for c in costs))
    for task, (x, y) in score.tasks.items():
        cells = [
            f"{_number(mean(a[task], c.measure))} → {_number(mean(b[task], c.measure))}"
            for c in costs
        ]
        lines.append(_row(task, f"{x:.2f} → {y:.2f}", *cells))

    lines += ["", f"Mean over the {len(a)} tasks measured on both sides:", ""]
    lines += _header(
        "", "A", "B", "B vs A", "Median task", "B better / worse on", "Sign test p"
    )
    for c in (passed, score):
        lines.append(
            _row(
                c.measure.label,
                f"{c.a:.1%}",
                f"{c.b:.1%}",
                f"{(c.b - c.a) * 100:+.1f} points",
                "",
                f"{c.better} / {c.worse}",
                f"{c.chance:.2f}",
            )
        )
    lines += [_cost_row(c, len(a)) for c in costs]
    for c in costs:
        if c.measure.per_solved:
            label = f"{c.measure.label} per solved task{_coverage(c, len(a))}"
            lines.append(_row(label, *_versus(*per_solved(c, passed)), "", "", ""))
    duration = next(c for c in costs if c.measure is DURATION)
    if duration.tasks:
        a_side, b_side = zip(*duration.tasks.values(), strict=True)
        label = f"Median duration (s){_coverage(duration, len(a))}"
        lines.append(_row(label, *_versus(median(a_side), median(b_side)), "", "", ""))

    trials = min(sum(map(len, side.values())) for side in (a, b))
    return [*lines, "", verdict([passed, score, *costs], trials)]


def _cost_row(c: Change, tasks: int) -> str:
    label = f"{c.measure.label}{_coverage(c, tasks)}"
    if not c.tasks:
        return _row(label, *_versus(None, None), "", "", "")
    return _row(
        label,
        *_versus(c.a, c.b),
        _percent(c.typical),
        f"{c.better} / {c.worse}",
        f"{c.chance:.2f}",
    )


def _coverage(c: Change, tasks: int) -> str:
    """Says when a figure leaves out the tasks where a side does not know it."""
    known = len(c.tasks)
    return f" ({known} of {tasks} tasks)" if 0 < known < tasks else ""


def _versus(a: float | None, b: float | None) -> tuple[str, str, str]:
    return _number(a), _number(b), _percent(relative(a, b))


def _percent(ratio: float | None) -> str:
    return "-" if ratio is None or ratio == inf else f"{ratio:+.0%}"


def _counted_by_task(trials: Sequence[Trial]) -> dict[str, list[Trial]]:
    tasks: dict[str, list[Trial]] = defaultdict(list)
    for trial in trials:
        if trial.counts:
            tasks[trial.task].append(trial)
    return tasks


def _header(*names: str) -> list[str]:
    return [_row(*names), _row(*("---" for _ in names))]


def _row(*cells: str) -> str:
    return f"| {' | '.join(cells)} |"


def _number(value: float | None) -> str:
    if value is None:
        return "unknown"
    if value == inf:
        return "none solved"
    # One decimal only where it says something: small means, such as steps.
    decimals = 1 if value < _WHOLE_FROM and value != int(value) else 0
    return f"{value:,.{decimals}f}"
