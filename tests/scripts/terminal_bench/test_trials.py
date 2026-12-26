from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.terminal_bench.trials import EXPORT_DIRNAME, Status, read_trials


def _write_trial(
    job_dir: Path,
    *,
    score: float | None = 1.0,
    exception: str | None = None,
    export: dict[str, Any] | None = None,
) -> None:
    trial_dir = job_dir / "wal-recovery__abc"
    trial_dir.mkdir(parents=True)
    result = {
        "task_name": "terminal-bench/wal-recovery",
        "trial_name": trial_dir.name,
        "task_checksum": "sum",
        "config": {
            "agent": {
                "model_name": "mistral/some-model",
                "kwargs": {"thinking": "max", "commit": "c0ffee"},
            }
        },
        "agent_info": {"name": "vibe", "version": "3.0.0"},
        "agent_result": {
            "n_input_tokens": 7,
            "n_cache_tokens": None,
            "n_output_tokens": 3,
        },
        "verifier_result": None if score is None else {"rewards": {"reward": score}},
        "exception_info": exception
        and {"exception_type": exception, "exception_message": "from Harbor"},
        "agent_execution": {
            "started_at": "2026-01-01T00:00:00Z",
            "finished_at": "2026-01-01T00:01:30.500000Z",
        },
    }
    (trial_dir / "result.json").write_text(json.dumps(result))
    if export is not None:
        folder = trial_dir / "agent" / EXPORT_DIRNAME
        folder.mkdir(parents=True)
        (folder / "export.json").write_text(json.dumps(export))


def test_reads_every_measure_from_the_export(tmp_path: Path) -> None:
    usage = {"input_tokens": 100, "cached_input_tokens": 40, "output_tokens": 10}
    _write_trial(
        tmp_path,
        export={
            "vibe_version": "3.2.9",
            "outcome": "finished",
            "steps": 12,
            "usage": usage,
            "subagents": [{"usage": usage, "steps": 3}],
            "result_review": {"usage": usage, "steps": 2},
        },
    )

    [trial] = read_trials(tmp_path)

    assert trial.task == "wal-recovery"
    assert (trial.status, trial.score, trial.cause) == (Status.PASSED, 1.0, None)
    assert (trial.version, trial.commit) == ("3.2.9", "c0ffee")
    assert (trial.model, trial.thinking) == ("mistral/some-model", "max")
    assert (trial.duration_s, trial.steps) == (90.5, 17)
    assert trial.input_tokens == 300
    assert (trial.new_input_tokens, trial.cached_input_tokens) == (180, 120)
    assert (trial.output_tokens, trial.reasoning_tokens) == (30, None)
    assert json.loads(trial.to_json())["status"] == "passed"


def test_reads_harbor_alone_without_an_export(tmp_path: Path) -> None:
    _write_trial(tmp_path)

    [trial] = read_trials(tmp_path)

    assert trial.status is Status.PASSED
    assert (trial.version, trial.steps) == ("3.0.0", None)
    assert (trial.input_tokens, trial.output_tokens) == (7, 3)


@pytest.mark.parametrize(
    ("score", "exception", "outcome", "code", "status", "cause"),
    [
        (0.0, None, "finished", None, Status.FAILED, "wrong_result"),
        (0.0, None, None, None, Status.FAILED, "wrong_result"),
        (0.0, "AgentTimeoutError", None, None, Status.FAILED, "AgentTimeoutError"),
        (1.0, "AgentTimeoutError", None, None, Status.PASSED, None),
        # Vibe exits with 3 on its own limits; Harbor then guesses an API error.
        (0.0, "ApiUsageLimitError", "turn_limit", None, Status.FAILED, "turn_limit"),
        (
            0.0,
            "NonZeroAgentExitCodeError",
            "infrastructure_failure",
            "usage_limit",
            Status.INFRASTRUCTURE,
            "usage_limit",
        ),
        (
            0.0,
            "NonZeroAgentExitCodeError",
            "config_error",
            "some_code",
            Status.INFRASTRUCTURE,
            "config_error",
        ),
        (
            0.0,
            "NonZeroAgentExitCodeError",
            "terminated",
            None,
            Status.INFRASTRUCTURE,
            "terminated",
        ),
        (
            0.0,
            "NonZeroAgentExitCodeError",
            None,
            None,
            Status.INFRASTRUCTURE,
            "NonZeroAgentExitCodeError",
        ),
        (
            None,
            "VerifierTimeoutError",
            "finished",
            None,
            Status.INFRASTRUCTURE,
            "VerifierTimeoutError",
        ),
        (None, None, "finished", None, Status.INFRASTRUCTURE, "no_score"),
    ],
)
def test_tells_the_agent_from_what_surrounds_it(
    tmp_path: Path,
    score: float | None,
    exception: str | None,
    outcome: str | None,
    code: str | None,
    status: Status,
    cause: str | None,
) -> None:
    export = outcome and {
        "outcome": outcome,
        "error": code and {"message": "from Vibe", "code": code},
    }
    _write_trial(tmp_path, score=score, exception=exception, export=export or None)

    [trial] = read_trials(tmp_path)

    assert (trial.status, trial.cause) == (status, cause)
    assert trial.blocks_series is (cause in {"usage_limit", "config_error"})
    if status is Status.INFRASTRUCTURE:
        assert trial.score is None


def test_a_run_of_vibes_default_model_does_not_count(tmp_path: Path) -> None:
    # What Vibe exports when the model it was given is not in its catalog.
    export = {"outcome": "finished", "config": {"active_model": ""}}
    _write_trial(tmp_path, export=export)

    [trial] = read_trials(tmp_path)

    assert (trial.status, trial.cause) == (Status.INFRASTRUCTURE, "model_unavailable")
    assert trial.blocks_series


def test_an_unreadable_result_is_an_infrastructure_failure(tmp_path: Path) -> None:
    trial_dir = tmp_path / "wal-recovery__abc"
    trial_dir.mkdir()
    (trial_dir / "result.json").write_text("{")

    [trial] = read_trials(tmp_path)

    assert trial.task == "wal-recovery"
    assert trial.cause == "unreadable_result"
    assert not trial.counts


def test_a_missing_job_directory_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_trials(tmp_path / "missing")
