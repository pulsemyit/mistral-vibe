"""Summarize a series, and compare two of them task by task."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from math import comb
from statistics import fmean

from scripts.terminal_bench.trials import Status, Trial


def describe(trials: Sequence[Trial]) -> str:
    """What a series measured; a single description if it is sound."""
    found = {
        f"Vibe {t.version or '?'}"
        + (f" ({t.commit[:12]})" if t.commit else "")
        + f", {t.model or 'no model'}, thinking {t.thinking or '-'}"
        + (f", settings {json.dumps(t.settings)}" if t.settings else "")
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
        "| Task | Result | Score | Cause | Duration (s) | Steps | Tokens in / out |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for t in sorted(trials, key=lambda t: (t.task, t.trial)):
        cells = (t.task, t.status, t.score, t.cause, t.duration_s, t.steps)
        tokens = f"{_cell(t.input_tokens)} / {_cell(t.output_tokens)}"
        lines.append(f"| {' | '.join(map(_cell, cells))} | {tokens} |")
    passed = sum(t.status is Status.PASSED for t in counted)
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
    scores, left_out = {}, {}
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
            scores[task] = (_mean_score(side_a), _mean_score(side_b))
    return Comparison(scores, left_out, _render(a, b, scores, left_out))


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact probability of a split at least this uneven by chance."""
    n = wins + losses
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


def _render(
    a: Sequence[Trial],
    b: Sequence[Trial],
    scores: dict[str, tuple[float, float]],
    left_out: dict[str, str],
) -> str:
    lines = [f"A: {describe(a)}", f"B: {describe(b)}", ""]
    if not scores:
        lines.append("Nothing to compare: no task was measured on both sides.")
    else:
        lines += ["| Task | A | B | B - A |", "| --- | --- | --- | --- |"]
        lines += [
            f"| {task} | {x:.2f} | {y:.2f} | {y - x:+.2f} |"
            for task, (x, y) in scores.items()
        ]
        mean_a = fmean(x for x, _ in scores.values())
        mean_b = fmean(y for _, y in scores.values())
        wins = sum(y > x for x, y in scores.values())
        losses = sum(y < x for x, y in scores.values())
        lines += [
            "",
            f"Mean score over {len(scores)} tasks: A {mean_a:.3f}, B {mean_b:.3f}, "
            f"difference {mean_b - mean_a:+.3f}.",
            f"B better on {wins}, worse on {losses}, equal on "
            f"{len(scores) - wins - losses} (sign test p = "
            f"{sign_test(wins, losses):.2f}).",
        ]
        in_a = [t for t in a if t.counts and t.task in scores]
        in_b = [t for t in b if t.counts and t.task in scores]
        measures: list[tuple[str, Callable[[Trial], float | None]]] = [
            ("Duration (s)", lambda t: t.duration_s),
            ("Steps", lambda t: t.steps),
            ("Input tokens", lambda t: t.input_tokens),
            ("Output tokens", lambda t: t.output_tokens),
        ]
        for label, measure in measures:
            lines.append(
                f"{label}, mean per trial: A {_mean(in_a, measure)}, "
                f"B {_mean(in_b, measure)}."
            )
    if left_out:
        lines += ["", "Left out:"]
        lines += [f"- {task}: {reason}" for task, reason in left_out.items()]
    return "\n".join(lines)


def _counted_by_task(trials: Sequence[Trial]) -> dict[str, list[Trial]]:
    tasks: dict[str, list[Trial]] = defaultdict(list)
    for trial in trials:
        if trial.counts:
            tasks[trial.task].append(trial)
    return tasks


def _mean_score(trials: Sequence[Trial]) -> float:
    return fmean(t.score for t in trials if t.score is not None)


def _mean(trials: Sequence[Trial], measure: Callable[[Trial], float | None]) -> str:
    values = [value for t in trials if (value := measure(t)) is not None]
    return f"{fmean(values):.0f}" if values else "-"


def _cell(value: object) -> str:
    return "-" if value is None else str(value)
