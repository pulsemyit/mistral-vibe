from __future__ import annotations

from typing import Any

import pytest

from scripts.terminal_bench.report import compare, sign_test, summary
from scripts.terminal_bench.trials import Status, Trial


def _trial(
    task: str,
    score: float | None,
    *,
    version: str = "3.2.9",
    cause: str | None = None,
    checksum: str = "sum",
    settings: dict[str, Any] | None = None,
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
        duration_s=10.0,
        steps=4,
        input_tokens=100,
        cached_input_tokens=0,
        output_tokens=20,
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
    assert "B better on 1, worse on 0, equal on 0" in result.text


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
