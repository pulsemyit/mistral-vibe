"""Read the trials of a Harbor job directory, wherever the job ran.

Harbor's ``result.json`` holds the score and the exception. The export Vibe
writes (``--output-dir``) holds how the run ended, its steps and its tokens,
which Harbor does not find by itself. A job without exports, such as one of the
reference solution, is still read.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import StrEnum, auto
import json
from pathlib import Path
from typing import Any

from scripts.terminal_bench.tokens import RunCost, read_cost

EXPORT_DIRNAME = "vibe-export"

# Harbor exception types that end a trial on the agent's own account. Any other
# exception is a failure of what surrounds the agent.
_AGENT_EXCEPTIONS = frozenset({
    "AgentTimeoutError",
    "ContextWindowExceededError",
    "OutputTokenExceededError",
    "AgentSafetyRefusalError",
})
# Exceptions Harbor raises when Vibe exits non-zero, guessing the type from its
# output. Vibe's export, when there is one, says better how the run ended.
_AGENT_EXIT_EXCEPTIONS = frozenset({
    "NonZeroAgentExitCodeError",
    "ApiConnectionError",
    "ApiConnectionClosedError",
    "ApiError",
    "ApiInternalServerError",
    "ApiOverloadedError",
    "ApiRateLimitError",
    "ApiResponseStalledError",
    "ApiUsageLimitError",
    "NetworkConnectionError",
    "UnknownApiError",
})
# Vibe run outcomes (docs/programmatic-mode.md) whose result is the agent's own.
# "terminated" is left out: something outside stopped the run before its limits.
_AGENT_OUTCOMES = frozenset({
    "finished",
    "turn_limit",
    "token_limit",
    "price_limit",
    "deadline",
    "length",
    "refusal",
})
# Vibe refused its options or its config.toml, such as an unknown setting.
_REFUSED_OUTCOMES = frozenset({"usage_error", "config_error"})
# Causes every later trial would meet too: the series stops on them.
BLOCKING_CAUSES = frozenset({
    "usage_limit",
    "rate_limit",
    "invalid_api_key",
    "sign_in_expired",
    "ApiUsageLimitError",
    "ApiRateLimitError",
    "AgentAuthenticationError",
    *_REFUSED_OUTCOMES,
    "model_unavailable",
})


class Status(StrEnum):
    PASSED = auto()
    FAILED = auto()
    # Not a measure of the agent: never counted as a zero.
    INFRASTRUCTURE = auto()


@dataclass(frozen=True)
class Trial:
    task: str
    trial: str
    status: Status
    score: float | None
    cause: str | None
    message: str | None
    version: str | None
    commit: str | None
    model: str | None
    thinking: str | None
    # Vibe settings the series changed, as in config.toml.
    settings: dict[str, Any]
    duration_s: float | None
    steps: int | None
    input_tokens: int | None
    cached_input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    task_checksum: str | None
    # What Vibe ran with, defaults included; None without an export.
    config: dict[str, Any] | None = None

    @property
    def new_input_tokens(self) -> int | None:
        """Input tokens the provider did not read from its cache."""
        if self.input_tokens is None or self.cached_input_tokens is None:
            return None
        return self.input_tokens - self.cached_input_tokens

    @property
    def counts(self) -> bool:
        return self.status is not Status.INFRASTRUCTURE

    @property
    def blocks_series(self) -> bool:
        return not self.counts and self.cause in BLOCKING_CAUSES

    def to_json(self) -> str:
        fields = {k: v for k, v in asdict(self).items() if k != "config"}
        return json.dumps(fields, indent=2, ensure_ascii=False) + "\n"


def trial_dirs(job_dir: Path) -> Iterator[Path]:
    """Directories of the job's ended trials, in name order."""
    for result in sorted(job_dir.glob("*/result.json")):
        yield result.parent


def read_trials(job_dir: Path) -> list[Trial]:
    if not job_dir.is_dir():
        raise FileNotFoundError(f"No job directory {job_dir}")
    return [read_trial(path) for path in trial_dirs(job_dir)]


def read_trial(trial_dir: Path) -> Trial:
    result = _read_object(trial_dir / "result.json")
    if result is None:
        return _unreadable(trial_dir)
    export_dir = trial_dir / "agent" / EXPORT_DIRNAME
    export = _read_object(export_dir / "export.json") or {}
    agent = (result.get("config") or {}).get("agent") or {}
    options = agent.get("kwargs") or {}
    exception = result.get("exception_info") or {}
    error = export.get("error") or {}
    score = _score(result)
    status, cause = _classify(
        exception.get("exception_type"), export.get("outcome"), error.get("code"), score
    )
    config = export.get("config")
    if status is not Status.INFRASTRUCTURE and (config or {}).get("active_model") == "":
        # Vibe did not find the model, and ran its default one instead.
        status, cause = Status.INFRASTRUCTURE, "model_unavailable"
    if export.get("usage"):
        cost = read_cost(export_dir, export)
    else:
        cost = _harbor_cost(result.get("agent_result") or {})
    return Trial(
        task=result["task_name"].rsplit("/", 1)[-1],
        trial=result["trial_name"],
        status=status,
        score=score if status is not Status.INFRASTRUCTURE else None,
        cause=cause,
        message=error.get("message") or exception.get("exception_message"),
        version=export.get("vibe_version")
        or (result.get("agent_info") or {}).get("version"),
        commit=options.get("commit"),
        model=agent.get("model_name"),
        thinking=options.get("thinking") or options.get("reasoning_effort"),
        settings=options.get("settings") or {},
        duration_s=_duration(result.get("agent_execution") or {}),
        steps=cost.steps,
        input_tokens=cost.input_tokens,
        cached_input_tokens=cost.cached_input_tokens,
        output_tokens=cost.output_tokens,
        reasoning_tokens=cost.reasoning_tokens,
        task_checksum=result.get("task_checksum"),
        config=config,
    )


def _classify(
    exception: str | None, outcome: str | None, code: str | None, score: float | None
) -> tuple[Status, str | None]:
    """Who ended the trial, and why when it did not end by itself."""
    cause = None
    if exception in _AGENT_EXCEPTIONS:
        cause = exception
    elif exception is not None and not (
        outcome and exception in _AGENT_EXIT_EXCEPTIONS
    ):
        return Status.INFRASTRUCTURE, exception
    elif outcome is not None and outcome not in _AGENT_OUTCOMES:
        refused = outcome in _REFUSED_OUTCOMES
        return Status.INFRASTRUCTURE, outcome if refused else code or outcome
    elif outcome != "finished":
        cause = outcome
    if score is None:
        return Status.INFRASTRUCTURE, cause or "no_score"
    if score >= 1:
        return Status.PASSED, None
    return Status.FAILED, cause or "wrong_result"


def _score(result: dict[str, Any]) -> float | None:
    rewards = (result.get("verifier_result") or {}).get("rewards") or {}
    value = rewards.get("reward")
    return float(value) if isinstance(value, int | float) else None


def _harbor_cost(agent_result: dict[str, Any]) -> RunCost:
    return RunCost(
        input_tokens=agent_result.get("n_input_tokens"),
        cached_input_tokens=agent_result.get("n_cache_tokens"),
        output_tokens=agent_result.get("n_output_tokens"),
    )


def _duration(timing: dict[str, Any]) -> float | None:
    started, finished = timing.get("started_at"), timing.get("finished_at")
    if not started or not finished:
        return None
    elapsed = datetime.fromisoformat(finished) - datetime.fromisoformat(started)
    return round(elapsed.total_seconds(), 1)


def _read_object(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _unreadable(trial_dir: Path) -> Trial:
    return Trial(
        task=trial_dir.name.rsplit("__", 1)[0],
        trial=trial_dir.name,
        status=Status.INFRASTRUCTURE,
        score=None,
        cause="unreadable_result",
        message=None,
        version=None,
        commit=None,
        model=None,
        thinking=None,
        settings={},
        duration_s=None,
        steps=None,
        input_tokens=None,
        cached_input_tokens=None,
        output_tokens=None,
        reasoning_tokens=None,
        task_checksum=None,
    )
