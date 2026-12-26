from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from scripts.terminal_bench.measures import sign_test
from scripts.terminal_bench.report import compare, summary
from scripts.terminal_bench.trials import Status, Trial


def _trial(
    task: str,
    score: float | None,
    *,
    version: str = "3.2.9",
    cause: str | None = None,
    checksum: str = "sum",
    settings: dict[str, Any] | None = None,
    duration_s: float = 10.0,
    input_tokens: int = 100,
    cached_input_tokens: int = 40,
    output_tokens: int = 20,
    reasoning_tokens: int | None = 5,
) -> Trial:
    if score is None:
        status = Status.INFRASTRUCTURE
    else:
        status = Status.PASSED if score == 1 else Status.FAILED
    return Trial(
        task=task,
        trial=f"{task}__x",
        status=status,
        score=score,
        cause=cause,
        message=None,
        version=version,
        commit=None,
        model="m",
        thinking="max",
        settings=settings or {},
        duration_s=duration_s,
        steps=4,
        input_tokens=input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        task_checksum=checksum,
    )


def test_summary_keeps_infrastructure_failures_out_of_the_score() -> None:
    text = summary([
        _trial("a", 1.0),
        _trial("b", 0.0, cause="wrong_result"),
        _trial("c", None, cause="usage_limit"),
    ])

    assert "Passed: 1 of 2 counted trials." in text
    assert "not counted: 1 (usage_limit: 1)" in text


def test_summary_spreads_every_trial_over_the_passed_ones() -> None:
    text = summary([
        _trial("a", 1.0, duration_s=10, output_tokens=1000, reasoning_tokens=None),
        _trial("b", 0.0, duration_s=30, output_tokens=3000),
        _trial("c", None, duration_s=500, output_tokens=9000),
    ])

    assert "| a | passed | 1.00 | - | 10 | 4 | 60 | 40 | 1,000 | unknown |" in text
    assert "| **Mean** |  |  |  | 20 | 4 | 60 | 40 | 2,000 | unknown |" in text
    assert "| **Per passed trial** |  |  |  | 40 |  | 120 | 80 | 4,000 |  |" in text
    assert "| **Median** |  |  |  | 20 | 4 | 60 | 40 | 2,000 | unknown |" in text
    assert "none solved" in summary([_trial("a", 0.0)])


def test_compares_only_the_tasks_measured_on_both_sides() -> None:
    a = [_trial("one", 0.0), _trial("one", 1.0), _trial("two", 1.0), _trial("three", 1)]
    b = [
        _trial("one", 1.0, version="3.3.0"),
        _trial("two", None, cause="usage_limit"),
        _trial("three", 1.0, version="3.3.0", checksum="other"),
    ]

    result = compare(a, b)

    assert result.scores == {"one": (0.5, 1.0)}
    assert result.delta == 0.5
    assert result.left_out == {
        "two": "no counted trial in B",
        "three": "the task itself differs",
    }
    assert "A: Vibe 3.2.9" in result.text
    assert "B: Vibe 3.3.0" in result.text
    assert "| Score | 50.0% | 100.0% | +50.0 points |  | 1 / 0 | 1.00 |" in result.text


def test_a_comparison_names_the_setting_that_differs() -> None:
    result = compare([_trial("one", 0.0)], [_trial("one", 1.0, settings={"x": True})])

    first, second = result.text.splitlines()[:2]
    assert "settings" not in first
    assert second.endswith('settings {"x": true}')


def test_comparing_nothing_says_so() -> None:
    result = compare([_trial("one", 1.0)], [_trial("two", 1.0)])

    assert result.delta is None
    assert "Nothing to compare" in result.text


@pytest.mark.parametrize(
    ("wins", "losses", "expected"), [(0, 0, 1.0), (3, 3, 1.0), (5, 0, 0.0625)]
)
def test_sign_test(wins: int, losses: int, expected: float) -> None:
    assert sign_test(wins, losses) == pytest.approx(expected)


def _verdict(a: list[Trial], b: list[Trial]) -> list[str]:
    text = compare(a, b).text
    return text[text.index("Verdict") :].splitlines()


def _tasks(count: int, score: float = 1.0, **measures: Any) -> list[Trial]:
    return [_trial(f"t{i}", score, **measures) for i in range(count)]


def test_costs_are_compared_on_the_same_tasks() -> None:
    a = [_trial("one", 1.0), _trial("two", 0.0), _trial("only-a", 1.0, duration_s=900)]
    b = [
        # Two attempts weigh as one task.
        _trial("one", 1.0, duration_s=4, reasoning_tokens=None),
        _trial("one", 1.0, duration_s=6),
        _trial("two", 1.0, duration_s=5, reasoning_tokens=10),
    ]

    text = compare(a, b).text

    assert "| Duration (s) | 10 | 5 | -50% | -50% | 2 / 0 | 0.50 |" in text
    assert "| Duration (s) per solved task | 20 | 5 | -75% |  |  |  |" in text
    assert (
        "| of which reasoning (1 of 2 tasks) | 5 | 10 | +100% | +100% | 0 / 1 | 1.00 |"
        in text
    )


def test_a_clear_gain() -> None:
    assert _verdict(_tasks(30), _tasks(30, duration_s=5)) == [
        "Verdict: gain: better duration, nothing worse."
    ]


def test_a_gain_over_few_trials_is_not_conclusive() -> None:
    gain, doubt = _verdict(_tasks(4), _tasks(4, output_tokens=10))

    assert gain == "Verdict: gain: better output tokens, nothing worse."
    assert doubt == (
        "Too few trials to conclude (4 trials per side, 30 wanted; "
        "could be chance: output tokens)."
    )


def test_a_faster_version_that_uses_more_tokens_is_a_trade_off() -> None:
    [line] = _verdict(_tasks(30), _tasks(30, duration_s=5, output_tokens=40))

    assert line == "Verdict: trade-off: better duration; worse output tokens."


def test_a_speed_up_paid_for_by_failures_stands_out() -> None:
    b = [*_tasks(24, duration_s=5), *_tasks(30, 0.0, duration_s=5)[24:]]

    [line] = _verdict(_tasks(30), b)

    assert "B SUCCEEDS LESS: better duration; worse passed, score" in line


def test_a_difference_within_the_margin_is_none() -> None:
    [line] = _verdict(_tasks(30), _tasks(30, duration_s=10.4))

    assert line == "Verdict: no difference."


def test_a_cost_is_judged_task_by_task() -> None:
    b = [*_tasks(29, duration_s=8), _trial("t29", 1.0, duration_s=900)]

    result = compare(_tasks(30), b)

    verdict, total = _verdict(_tasks(30), b)
    assert "| Duration (s) | 10 | 37.7 | +277% | -20% | 29 / 1 | 0.00 |" in result.text
    assert "| Median duration (s) | 10 | 8 | -20% |  |  |  |" in result.text
    assert verdict == "Verdict: gain: better duration, nothing worse."
    assert total == "The total says otherwise, because of a few tasks: duration."


def test_an_unknown_measure_stays_out_of_the_verdict() -> None:
    a = [replace(t, input_tokens=None) for t in _tasks(30)]

    lines = _verdict(a, _tasks(30, duration_s=5))

    assert lines[1] == "Unknown, left out of the verdict: new input tokens."
