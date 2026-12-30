"""The builtin review of a Turn's result by a fresh Session."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from itertools import pairwise
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, cast

import pytest

from mistralai_vibe_local_harness.protocol import (
    RustCompletionResultToolCallPart,
    RustTextContentBlock,
)
from mistralai_vibe_local_harness.vibe import _local_actions
from mistralai_vibe_local_harness.vibe._completion import (
    report_request_sent,
    request_route,
)
from tests.app_server._session_api_harness import forwarding, model_answer
from vibe.app_server import _result_review
from vibe.app_server._admin_config import OrgConfigSource
from vibe.app_server._listed_rows import ListedRows
from vibe.app_server._process_services import ProcessServices
from vibe.app_server._result_review import (
    MAX_SEND_BACKS,
    REVIEWER_INSTRUCTIONS,
    ReportedDefect,
    ReportedPoint,
    _Documents,
    _files_changed_since,
    _keep_files,
    _restore_files,
    _verdict,
    _writes_elsewhere,
)
from vibe.app_server._runtime import HarnessProcess
from vibe.app_server._session_hosts import NO_SESSION_HOSTS
from vibe.app_server._session_lease_poll import SharedSessionLeases
from vibe.app_server._unified_harness_backend_adapter import (
    UnifiedHarnessBackendAdapter,
    UnifiedHarnessBackendHostAdapter,
    UnifiedSessionContext,
    adapt_harness_host,
)
from vibe.app_server.events import ServerWarning, TurnCompleted
from vibe.app_server.models import PublicMessageEntry, PublicTurn, TextContentBlock
from vibe.app_server.protocol import (
    EmptyResponse,
    PageRequest,
    SessionDeleteParams,
    SessionListParams,
    SessionOptions,
    SessionReadParams,
    SessionStartParams,
    SessionSubagentsReadResponse,
    TurnStartParams,
)
from vibe.core.config.harness_files import HarnessFilesManager
from vibe.core.config.layers.user import UserConfigLayer
from vibe.core.config.orchestrator import ConfigOrchestrator
from vibe.core.config.vibe_schema import VibeConfigSchema

pytestmark = pytest.mark.timeout(60)

_REQUEST = "Write the total to out.txt, rounded to 2 decimals."
_CHECK = "cat out.txt"

type _Step = tuple[str, dict[str, str]] | str | Exception


def _program(call: str) -> _Step:
    code = f"async function main() {{\n  await tools.file_system.{call};\n}}\n"
    return "run_typescript", {"code": code}


def _write(path: str, content: str) -> _Step:
    return _program(f"write_file({json.dumps({'path': path, 'content': content})})")


def _bash(command: str) -> _Step:
    return _program(f"bash({json.dumps({'command': command})})")


def _report(
    *,
    command: str = _CHECK,
    requirement: str = "rounded to 2 decimals",
    source: str | None = None,
) -> str:
    return json.dumps({
        "defects": [
            {
                "requirement": requirement,
                "command": command,
                "observed": "1.23456",
                "expected": "1.23",
            }
            | ({"source": source} if source else {})
        ],
        "remarks": [],
    })


_CLEAN = '{"defects": [], "remarks": []}'


class _Model:
    """Plays one script for the main agent and one for the reviewers."""

    def __init__(self, agent: Sequence[_Step], reviewer: Sequence[_Step] = ()) -> None:
        self._agent = iter(agent)
        self._reviewer = iter(reviewer)
        self.agent_saw: list[tuple[str, ...]] = []
        self.reviewer_saw: list[str] = []
        # The model and thinking level of each call.
        self.agent_routes: list[tuple[str, str]] = []
        self.reviewer_routes: list[tuple[str, str]] = []

    async def __call__(
        self, action: Any, messages: Any, _tools: Any, config: Any, **_kwargs: Any
    ) -> Any:
        report_request_sent(
            messages,
            config,
            request_route(action, config),
            purpose=action.purpose,
            iteration=action.iteration,
            turn_id=action.turn_id,
        )
        seen = repr(messages)
        route = config.active_model
        if REVIEWER_INSTRUCTIONS.splitlines()[0][:60] in seen:
            self.reviewer_saw.append(seen)
            self.reviewer_routes.append((route.model, route.thinking))
            step = next(self._reviewer)
        else:
            self.agent_saw.append(tuple(repr(message) for message in messages))
            self.agent_routes.append((route.model, route.thinking))
            step = next(self._agent)
        if isinstance(step, Exception):
            raise step
        if isinstance(step, str):
            return model_answer(action, [RustTextContentBlock(text=step)])
        name, arguments = step
        call_id = f"call{len(self.agent_saw):06d}{len(self.reviewer_saw):06d}"
        return model_answer(
            action,
            [
                RustCompletionResultToolCallPart(
                    id=call_id, name=name, arguments_json=json.dumps(arguments)
                )
            ],
            finish_reason="tool_call",
        )


@dataclass
class _Run:
    turn: PublicTurn
    answers: list[str]
    warnings: list[str]
    read: SessionSubagentsReadResponse
    listed: list[str]
    open_sessions: int
    running: list[int]


@asynccontextmanager
async def _session(
    tmp_path: Path, services: ProcessServices, options: SessionOptions
) -> AsyncIterator[tuple[UnifiedHarnessBackendHostAdapter, Any]]:
    """A Session on a Host that builds each Session's context from its options."""
    process = HarnessProcess(HarnessFilesManager(sources=()), services=services)

    async def build_context(
        options: SessionOptions,
        *,
        require_api_key: bool = True,
        entrypoint: Any = "cli",
        org_config: OrgConfigSource,
    ) -> UnifiedSessionContext:
        del require_api_key, entrypoint, org_config
        context = await process.build_unified_session_context(options)
        return replace(context, storage_root=str(tmp_path / "sessions"))

    host = adapt_harness_host(
        process._local_harness_host(),
        build_context,
        session_hosts=NO_SESSION_HOSTS,
        session_leases=SharedSessionLeases(),
        listed_rows=ListedRows(),
    )
    started = await host.start(SessionStartParams(agent_config=options))
    adapter = cast(UnifiedHarnessBackendAdapter, started.backend)
    subscription = await adapter.subscribe(
        SessionReadParams(session_id=adapter.session_id)
    )

    @dataclass
    class Harness:
        adapter: UnifiedHarnessBackendAdapter
        events: Any

    try:
        yield host, Harness(adapter, subscription.events)
    finally:
        await cast(Any, subscription.events).aclose()
        await host.shutdown()


async def _run_turn(
    tmp_path: Path,
    services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    model: _Model,
    *,
    enabled: bool = True,
    max_turns: int | None = None,
    before_close: Callable[[], Awaitable[object]] | None = None,
    request: str = _REQUEST,
    open_points: bool = False,
    settle: bool = False,
    neighbours: bool = False,
    settings: Mapping[str, str] | None = None,
    agent: str | None = None,
) -> _Run:
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    monkeypatch.setenv("VIBE_ENABLE_RESULT_REVIEW", str(enabled).lower())
    # Both on: the reminder must stay silent.
    monkeypatch.setenv("VIBE_ENABLE_VERIFICATION_REMINDER", "true")
    monkeypatch.setenv("VIBE_RESULT_REVIEW_OPEN_POINTS", str(open_points).lower())
    monkeypatch.setenv("VIBE_SETTLE_OPEN_CHOICES", str(settle).lower())
    monkeypatch.setenv("VIBE_TRY_NEIGHBOURING_CASES", str(neighbours).lower())
    for name, value in (settings or {}).items():
        monkeypatch.setenv(f"VIBE_{name.upper()}", value)
    monkeypatch.setattr(_local_actions, "execute_completion", model)
    options = SessionOptions(
        cwd=str(work), auto_approve=True, max_turns=max_turns, agent=agent
    )
    async with _session(tmp_path, services, options) as (host, harness):
        adapter = harness.adapter
        async with forwarding(harness) as forwarded:
            await adapter.start_turn(
                TurnStartParams(
                    session_id=adapter.session_id,
                    message=[TextContentBlock(text=request)],
                )
            )
            async with asyncio.timeout(45):
                while not any(isinstance(e.event, TurnCompleted) for e in forwarded):
                    await asyncio.sleep(0.01)
            [turn] = [
                e.event.turn for e in forwarded if isinstance(e.event, TurnCompleted)
            ]
            state = await adapter.read(
                SessionReadParams(
                    session_id=adapter.session_id, history=PageRequest(limit=100)
                )
            )
            read = await adapter._dispatch_subagents(
                "session/subagents/read", {"sessionId": adapter.session_id}
            )
            listed = await host.list(SessionListParams())
            # Read before the Host shuts down, which would stop them anyway.
            running = [pid for pid in _pids(tmp_path) if _is_running(pid)]
            open_sessions = len(host._adapters)
            if before_close is not None:
                async with asyncio.timeout(10):
                    await before_close()
    return _Run(
        turn,
        [
            entry.text
            for entry in state.state.history or []
            if isinstance(entry, PublicMessageEntry) and entry.role == "assistant"
        ],
        [
            e.event.params.warning.message
            for e in forwarded
            if isinstance(e.event, ServerWarning)
        ],
        cast(SessionSubagentsReadResponse, read),
        [session.id for session in listed.items],
        open_sessions,
        running,
    )


def _pids(tmp_path: Path) -> list[int]:
    return [int(path.read_text()) for path in tmp_path.glob("*.pid")]


def _is_running(pid: int) -> bool:
    try:
        status = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    # A stopped process nobody reaped yet is a zombie.
    return status.rpartition(")")[2].split()[0] != "Z"


@pytest.mark.asyncio
async def test_a_reproduced_defect_sends_the_work_back(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model(
        [_write("out.txt", "1.23456"), "done", _write("out.txt", "1.23"), "fixed"],
        [_bash(_CHECK), _report(), _CLEAN],
    )

    run = await _run_turn(tmp_path, process_services, monkeypatch, model)

    assert run.turn.status == "completed", run.turn.error
    assert run.answers == ["done", "fixed"]
    assert "Expected: 1.23" in model.agent_saw[2][-1]
    # The prefix the model already read is untouched.
    assert model.agent_saw[2][: len(model.agent_saw[1])] == model.agent_saw[1]
    review = run.read.result_review
    assert review is not None
    assert (review.reviews, review.sent_back, review.failed) == (2, 1, 0)
    assert review.steps == 3
    assert (review.usage.input_tokens, review.usage.output_tokens) == (30, 15)
    # No reviewer stays in the user's list.
    assert len(run.listed) <= 1


@pytest.mark.asyncio
async def test_the_reviewer_sees_the_request_and_not_the_agents_words(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model([_write("out.txt", "1.23"), "my own conclusion"], [_CLEAN])

    run = await _run_turn(tmp_path, process_services, monkeypatch, model)

    assert run.answers == ["my own conclusion"]
    [seen] = model.reviewer_saw
    assert _REQUEST in seen
    assert str(tmp_path / "work" / "out.txt") in seen
    assert "my own conclusion" not in seen


@pytest.mark.asyncio
async def test_the_reviewer_has_no_editing_tool(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model(
        [_write("out.txt", "1.23"), "done"], [_write("added.txt", "x"), _CLEAN]
    )

    run = await _run_turn(tmp_path, process_services, monkeypatch, model)

    assert not (tmp_path / "work" / "added.txt").exists()
    review = run.read.result_review
    assert review is not None
    assert (review.reviews, review.failed) == (1, 0)


@pytest.mark.asyncio
async def test_a_file_a_command_wrote_is_reviewed(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model([_bash("echo 1.23 > out.txt"), "done"], [_CLEAN])

    await _run_turn(tmp_path, process_services, monkeypatch, model)

    [seen] = model.reviewer_saw
    assert str(tmp_path / "work" / "out.txt") in seen


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "report",
    [
        pytest.param(_report(command="cat other.txt"), id="command-never-run"),
        pytest.param(_report(requirement="use three files"), id="invented-requirement"),
    ],
)
async def test_an_unproven_defect_is_only_a_remark(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    report: str,
) -> None:
    model = _Model([_write("out.txt", "1.23456"), "done"], [_bash(_CHECK), report])

    run = await _run_turn(tmp_path, process_services, monkeypatch, model)

    assert run.answers == ["done"]
    review = run.read.result_review
    assert review is not None
    assert (review.reviews, review.sent_back, review.remarks) == (1, 0, 1)
    assert any("Not reproduced" in warning for warning in run.warnings)


_RULE = "Every amount is written with exactly two decimals."


def _rules(tmp_path: Path) -> Path:
    path = tmp_path / "work" / "docs" / "rules.md"
    path.parent.mkdir(parents=True)
    path.write_text(f"# Rules\n\n- {_RULE}\n")
    # Older than the turn, whatever the clock's step.
    time.sleep(0.05)
    return path


@pytest.mark.asyncio
async def test_a_rule_of_a_named_document_sends_the_work_back(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    rules = _rules(tmp_path)
    report = _report(requirement=_RULE, source="docs/rules.md")
    model = _Model(
        [_write("out.txt", "1.23456"), "done", _write("out.txt", "1.23"), "fixed"],
        [_bash(_CHECK), report, _CLEAN],
    )

    run = await _run_turn(
        tmp_path,
        process_services,
        monkeypatch,
        model,
        request="Write the total to out.txt. Follow docs/rules.md.",
    )

    assert run.answers == ["done", "fixed"]
    assert f"Written in: {rules}" in model.agent_saw[2][-1]
    review = run.read.result_review
    assert review is not None
    assert (review.reviews, review.sent_back) == (2, 1)


@pytest.mark.asyncio
async def test_a_rule_the_agent_wrote_is_only_a_remark(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    _rules(tmp_path)
    report = _report(requirement=_RULE, source="docs/rules.md")
    model = _Model(
        [_bash("echo >> docs/rules.md; echo 1.23456 > out.txt"), "done"],
        [_bash(_CHECK), report],
    )

    run = await _run_turn(
        tmp_path,
        process_services,
        monkeypatch,
        model,
        request="Write the total to out.txt. Follow docs/rules.md.",
    )

    assert run.answers == ["done"]
    review = run.read.result_review
    assert review is not None
    assert (review.sent_back, review.remarks) == (0, 1)


@pytest.mark.asyncio
async def test_a_write_to_a_database_is_reviewed_without_a_changed_file(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No such server: the command fails, and leaves no file.
    write = "psql -h 127.0.0.1 -p 1 -c 'INSERT INTO totals VALUES (1.23)'"
    model = _Model([_bash(write), "done"], [_CLEAN])

    run = await _run_turn(tmp_path, process_services, monkeypatch, model)

    assert run.answers == ["done"]
    [seen] = model.reviewer_saw
    assert "Vibe saw no changed file." in seen
    assert "commands that write to a service or a database" in seen
    assert "INSERT INTO" not in seen


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reviewer", "seconds"),
    [
        pytest.param(["looks good to me", "it is fine"], 900.0, id="unreadable"),
        pytest.param([RuntimeError("boom")], 900.0, id="model-error"),
        pytest.param([_bash("sleep 30"), _bash("sleep 30")], 6.0, id="too-long"),
    ],
)
async def test_a_failed_review_ends_the_turn_normally(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    reviewer: list[_Step],
    seconds: float,
) -> None:
    monkeypatch.setattr(_result_review, "REVIEW_TIMEOUT_SECONDS", seconds)
    model = _Model([_write("out.txt", "1.23"), "done"], reviewer)

    run = await _run_turn(tmp_path, process_services, monkeypatch, model)

    assert run.turn.status == "completed", run.turn.error
    assert run.answers == ["done"]
    review = run.read.result_review
    assert review is not None
    assert (review.reviews, review.sent_back, review.failed) == (1, 0, 1)
    assert len(run.listed) <= 1


_RUNNING_SHORT = "are left for this review"
_ANSWER_NOW = "Answer now: end with your JSON object"


@pytest.mark.asyncio
async def test_a_reviewer_short_of_calls_is_told_after_what_it_read(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_result_review, "MAX_REVIEWER_MODEL_CALLS", 7)
    model = _Model([_write("out.txt", "1.23"), "done"], [*[_bash(_CHECK)] * 5, _CLEAN])

    run = await _run_turn(tmp_path, process_services, monkeypatch, model)

    seen = model.reviewer_saw
    assert len(seen) == 6
    assert [_RUNNING_SHORT in call for call in seen] == [False] * 2 + [True] * 4
    assert [_ANSWER_NOW in call for call in seen] == [False] * 5 + [True]
    assert "5 model calls" in seen[2]
    # Each note once, and nothing already sent changes.
    assert (seen[-1].count(_RUNNING_SHORT), seen[-1].count(_ANSWER_NOW)) == (1, 1)
    assert all(
        later.startswith(call[:-1]) for call, later in zip(seen, seen[1:], strict=False)
    )
    review = run.read.result_review
    assert review is not None
    assert (review.reviews, review.failed, review.steps) == (1, 0, 6)


@pytest.mark.asyncio
async def test_a_reviewer_cut_off_by_its_limit_is_asked_for_its_report(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_result_review, "MAX_REVIEWER_MODEL_CALLS", 3)
    model = _Model(
        [_write("out.txt", "1.23456"), "done", _write("out.txt", "1.23"), "fixed"],
        [*[_bash(_CHECK)] * 3, _report(), _CLEAN],
    )

    run = await _run_turn(tmp_path, process_services, monkeypatch, model)

    assert run.answers == ["done", "fixed"]
    assert _ANSWER_NOW in model.reviewer_saw[3]
    review = run.read.result_review
    assert review is not None
    assert (review.reviews, review.sent_back, review.failed) == (2, 1, 0)
    assert review.steps == 5


@pytest.mark.asyncio
async def test_a_report_is_asked_for_once_with_one_call(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_result_review, "MAX_REVIEWER_MODEL_CALLS", 2)
    # The call that asks for the report runs a tool too: no other follows.
    model = _Model([_write("out.txt", "1.23"), "done"], [*[_bash(_CHECK)] * 3, _CLEAN])

    run = await _run_turn(tmp_path, process_services, monkeypatch, model)

    assert run.answers == ["done"]
    assert len(model.reviewer_saw) == 3
    review = run.read.result_review
    assert review is not None
    assert (review.reviews, review.failed) == (1, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("open_points", [True, False])
async def test_a_report_asked_before_the_limit_keeps_the_open_points(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    open_points: bool,
) -> None:
    monkeypatch.setattr(_result_review, "MAX_REVIEWER_MODEL_CALLS", 3)
    model = _Model(
        [_write("out.txt", "1.23"), "done", "kept"],
        [*[_bash(_CHECK)] * 3, _answer(_POINT)],
    )

    run = await _run_turn(
        tmp_path, process_services, monkeypatch, model, open_points=open_points
    )

    # The note after a result, then the call that asks for the report.
    for seen in model.reviewer_saw[2:]:
        assert _ANSWER_NOW in seen
        assert ("open_points" in seen.split(_ANSWER_NOW)[-1]) is open_points
    assert run.answers == (["done", "kept"] if open_points else ["done"])


@pytest.mark.asyncio
async def test_an_unreadable_report_is_asked_for_again(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model([_write("out.txt", "1.23"), "done"], ["looks good to me", _CLEAN])

    run = await _run_turn(tmp_path, process_services, monkeypatch, model)

    assert len(model.reviewer_saw) == 2
    review = run.read.result_review
    assert review is not None
    assert (review.reviews, review.failed) == (1, 0)


@pytest.mark.asyncio
async def test_a_short_review_gets_no_note(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model([_write("out.txt", "1.23"), "done"], [_bash(_CHECK), _CLEAN])

    await _run_turn(tmp_path, process_services, monkeypatch, model)

    assert len(model.reviewer_saw) == 2
    assert _RUNNING_SHORT not in model.reviewer_saw[-1]
    assert _ANSWER_NOW not in model.reviewer_saw[-1]


@pytest.mark.asyncio
async def test_a_reviewer_short_of_time_is_told(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_result_review, "_ANSWER_TIME_LEFT", 1.0)
    model = _Model([_write("out.txt", "1.23"), "done"], [_bash(_CHECK), _CLEAN])

    await _run_turn(tmp_path, process_services, monkeypatch, model)

    assert _ANSWER_NOW not in model.reviewer_saw[0]
    assert _ANSWER_NOW in model.reviewer_saw[1]


@pytest.mark.asyncio
async def test_a_check_still_running_near_the_time_limit_is_interrupted(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_result_review, "REVIEW_TIMEOUT_SECONDS", 20.0)
    monkeypatch.setattr(_result_review, "_ANSWER_SECONDS", 14.0)
    model = _Model(
        [_write("out.txt", "1.23456"), "done", _write("out.txt", "1.23"), "fixed"],
        [_bash(_CHECK), _bash("sleep 30"), _report(), _CLEAN],
    )

    run = await _run_turn(tmp_path, process_services, monkeypatch, model)

    assert run.answers == ["done", "fixed"]
    assert _ANSWER_NOW in model.reviewer_saw[2]
    review = run.read.result_review
    assert review is not None
    assert (review.sent_back, review.failed) == (1, 0)


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")
@pytest.mark.parametrize("keep", ["false", "true"])
async def test_a_review_cut_off_leaves_no_session_and_no_command(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    keep: str,
) -> None:
    monkeypatch.setenv("VIBE_KEEP_TIMED_OUT_COMMANDS", keep)
    monkeypatch.setattr(_result_review, "REVIEW_TIMEOUT_SECONDS", 16.0)
    left_running = f"sleep 300 > /dev/null 2>&1 & echo $! > {tmp_path}/background.pid"
    waited_for = f"echo $$ > {tmp_path}/command.pid; sleep 300; true"
    model = _Model(
        [_write("out.txt", "1.23"), "done"], [_bash(left_running), _bash(waited_for)]
    )

    run = await _run_turn(tmp_path, process_services, monkeypatch, model)

    assert run.answers == ["done"]
    review = run.read.result_review
    assert review is not None
    assert (review.reviews, review.failed) == (1, 1)
    assert len(_pids(tmp_path)) == 2
    assert run.running == []
    assert run.open_sessions == 1


@pytest.mark.asyncio
async def test_a_slow_delete_is_finished_after_the_turn(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_result_review, "_DELETE_WAIT_SECONDS", 0.01)
    deleted = asyncio.Event()
    delete = UnifiedHarnessBackendHostAdapter.delete

    async def slow_delete(
        host: UnifiedHarnessBackendHostAdapter, params: SessionDeleteParams
    ) -> EmptyResponse:
        await asyncio.sleep(0.2)
        response = await delete(host, params)
        deleted.set()
        return response

    monkeypatch.setattr(UnifiedHarnessBackendHostAdapter, "delete", slow_delete)
    model = _Model([_write("out.txt", "1.23"), "done"], [_CLEAN])

    run = await _run_turn(
        tmp_path, process_services, monkeypatch, model, before_close=deleted.wait
    )

    assert run.answers == ["done"]
    assert deleted.is_set()


@pytest.mark.asyncio
async def test_a_dismissed_defect_is_not_reviewed_again(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model(
        [_write("out.txt", "1.23456"), "done", _bash("cat out.txt"), "it is right"],
        [_bash(_CHECK), _report()],
    )

    run = await _run_turn(tmp_path, process_services, monkeypatch, model)

    assert run.answers == ["done", "it is right"]
    review = run.read.result_review
    assert review is not None
    assert (review.reviews, review.sent_back) == (1, 1)


@pytest.mark.asyncio
async def test_the_work_is_sent_back_twice_at_most(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent: list[_Step] = []
    for attempt in range(MAX_SEND_BACKS + 1):
        agent += [_write("out.txt", f"1.23456{attempt}"), f"try {attempt}"]
    model = _Model(agent, [_bash(_CHECK), _report()] * (MAX_SEND_BACKS + 1))

    run = await _run_turn(tmp_path, process_services, monkeypatch, model)

    assert run.answers == ["try 0", "try 1", "try 2"]
    review = run.read.result_review
    assert review is not None
    assert (review.reviews, review.sent_back) == (2, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setting", "text"),
    [
        ("settle", "go back once over"),
        ("neighbours", "reach this cause in another way"),
    ],
)
async def test_a_note_is_answered_before_the_review(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
    text: str,
) -> None:
    model = _Model(
        [
            _write("total.py", "print(1.23)"),
            "done",
            _write("out.txt", "1.23"),
            "settled",
            _bash(_CHECK),
            "it is right",
        ],
        [_bash(_CHECK), _report()],
    )

    run = await _run_turn(
        tmp_path,
        process_services,
        monkeypatch,
        model,
        settle=setting == "settle",
        neighbours=setting == "neighbours",
    )

    assert run.turn.status == "completed", run.turn.error
    assert run.answers == ["done", "settled", "it is right"]
    review = run.read.result_review
    assert review is not None
    assert (review.reviews, review.sent_back) == (1, 1)
    # The reviewer read the settled work, and gave its report without a note.
    assert len(model.reviewer_saw) == 2
    assert "work/total.py" in model.reviewer_saw[0]
    assert "work/out.txt" in model.reviewer_saw[0]
    notes = [str(seen).count(text) for seen in model.agent_saw]
    assert notes == [0, 0, 1, 1, 1, 1]
    assert "no command has run since" not in str(model.agent_saw)


@pytest.mark.asyncio
async def test_a_file_the_reviewer_altered_is_put_back(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model(
        [_write("out.txt", "1.23"), "done", _write("notes.txt", "x"), "done again"],
        [_bash(_CHECK), _report(), _bash("echo broken > out.txt"), _CLEAN],
    )

    run = await _run_turn(tmp_path, process_services, monkeypatch, model)

    assert (tmp_path / "work" / "out.txt").read_text() == "1.23"
    review = run.read.result_review
    assert review is not None
    assert review.restored_files == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("agent", "enabled", "max_turns"),
    [
        pytest.param([_bash("true"), "done"], True, None, id="nothing-changed"),
        pytest.param(
            [_bash("ls; grep -rn total . | head; git log -3"), "done"],
            True,
            None,
            id="only-reads",
        ),
        pytest.param(["done"], True, None, id="no-tool"),
        pytest.param([_write("a.txt", "x"), "done"], True, 4, id="few-turns-left"),
        pytest.param([_write("a.md", "x"), "done"], False, None, id="off"),
    ],
)
async def test_no_review(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    agent: list[_Step],
    enabled: bool,
    max_turns: int | None,
) -> None:
    model = _Model(agent)

    run = await _run_turn(
        tmp_path,
        process_services,
        monkeypatch,
        model,
        enabled=enabled,
        max_turns=max_turns,
    )

    assert run.answers == ["done"]
    assert not model.reviewer_saw
    assert run.read.result_review is None


_POINT = {"quote": "Write the total", "point": "Which total is meant is open."}
_INVENTED = {"quote": "sum of all files", "point": "An invented passage."}


def _answer(*points: object, remarks: Sequence[str] = ()) -> str:
    return json.dumps({
        "defects": [],
        "remarks": list(remarks),
        "open_points": list(points),
    })


@pytest.mark.asyncio
async def test_open_points_are_neither_asked_nor_read_when_off(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model(
        [_write("out.txt", "1.23"), "done"], [_answer(_POINT, remarks=["a remark"])]
    )

    run = await _run_turn(tmp_path, process_services, monkeypatch, model)

    assert run.answers == ["done"]
    assert "Add to that object" not in model.reviewer_saw[0]
    assert "Result review remarks:\n- a remark" in run.warnings
    review = run.read.result_review
    assert review is not None
    assert (review.reviews, review.sent_back, review.remarks) == (1, 0, 1)
    [record] = review.records
    assert (record.points, record.unverified, record.sent) == ([], [], False)


@pytest.mark.asyncio
async def test_an_open_point_goes_to_the_agent_once_and_it_may_keep_its_work(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model(
        [
            _write("out.txt", "1.23\n"),
            "done",
            # The same content again: nothing changed.
            _bash("echo 1.23 > out.txt"),
            "kept: the total of the one file",
        ],
        [_answer(_POINT, remarks=["a remark"])],
    )

    run = await _run_turn(
        tmp_path, process_services, monkeypatch, model, open_points=True
    )

    assert run.answers == ["done", "kept: the total of the one file"]
    assert "Add to that object" in model.reviewer_saw[0]
    note = model.agent_saw[2][-1]
    assert "Which total is meant is open." in note
    assert "Write the total" in note
    assert "keep it as it is" in note
    assert "a remark" not in note
    assert "Result review remarks:\n- a remark" in run.warnings
    review = run.read.result_review
    assert review is not None
    assert (review.reviews, review.sent_back, review.remarks) == (1, 1, 1)
    [record] = review.records
    assert record.sent
    assert [point.point for point in record.points] == [_POINT["point"]]


@pytest.mark.asyncio
async def test_an_invented_quote_is_only_a_remark(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model([_write("out.txt", "1.23"), "done"], [_answer(_INVENTED)])

    run = await _run_turn(
        tmp_path, process_services, monkeypatch, model, open_points=True
    )

    assert run.answers == ["done"]
    assert any("Not verified" in warning for warning in run.warnings)
    review = run.read.result_review
    assert review is not None
    assert (review.sent_back, review.remarks) == (0, 1)
    [record] = review.records
    assert record.points == []
    assert [point.quote for point in record.unverified] == [_INVENTED["quote"]]


@pytest.mark.asyncio
async def test_defects_and_open_points_share_a_note_and_points_are_not_resent(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = json.loads(_report()) | {"open_points": [_POINT]}
    model = _Model(
        [_write("out.txt", "1.23456"), "done", _write("out.txt", "1.23"), "fixed"],
        [_bash(_CHECK), json.dumps(first), _answer(_POINT)],
    )

    run = await _run_turn(
        tmp_path, process_services, monkeypatch, model, open_points=True
    )

    assert run.answers == ["done", "fixed"]
    note = model.agent_saw[2][-1]
    assert "Expected: 1.23" in note
    assert "Which total is meant is open." in note
    review = run.read.result_review
    assert review is not None
    assert (review.reviews, review.sent_back) == (2, 1)
    assert [record.sent for record in review.records] == [True, False]
    # Already given to the agent, the point is not repeated to the user.
    assert not any("Which total is meant" in warning for warning in run.warnings)


@pytest.mark.asyncio
async def test_each_review_keeps_its_texts_for_the_export(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    defect = json.loads(_report())["defects"][0]
    report = {
        "defects": [
            defect,
            defect | {"requirement": "use three files"},
            defect | {"command": "cat other.txt"},
            defect | {"observed": "1.23"},
        ],
        "remarks": ["a", "b", "c", "d", "e"],
    }
    model = _Model(
        [_write("out.txt", "1.23456"), "done", "unchanged"],
        [_bash(_CHECK), json.dumps(report)],
    )

    run = await _run_turn(tmp_path, process_services, monkeypatch, model)

    review = run.read.result_review
    assert review is not None
    assert (review.reviews, review.sent_back, review.remarks) == (1, 1, 5)
    [record] = review.records
    assert record.sent
    assert [found.requirement for found in record.defects] == [defect["requirement"]]
    # Kept although the reviewer's own remarks leave them no room.
    assert [found.reason for found in record.downgraded] == [
        "quote_not_found",
        "command_not_run",
        "no_difference",
    ]
    assert record.remarks == ["a", "b", "c", "d", "e"]


@pytest.mark.asyncio
async def test_only_the_latest_reviews_keep_their_texts(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_result_review, "_MAX_KEPT_REVIEWS", 1)
    model = _Model(
        [_write("out.txt", "1.23456"), "done", _write("out.txt", "1.23"), "fixed"],
        [_bash(_CHECK), _report(), _CLEAN],
    )

    run = await _run_turn(tmp_path, process_services, monkeypatch, model)

    review = run.read.result_review
    assert review is not None
    assert review.reviews == 2
    [record] = review.records
    assert not record.sent


def test_open_points_keep_the_size_limits() -> None:
    long = "x" * 3_000
    point = {"quote": "round", "point": long}
    malformed = [{"quote": "round"}, "text", {"quote": "round", "point": " "}]

    verdict = _verdict(
        _answer(*malformed, *[point] * 5), ["Round it."], [], open_points=True
    )

    assert len(verdict.points) == 3
    assert len(verdict.points[0].point) < 2_100
    assert verdict.remarks == ()
    spoiled = json.dumps({"defects": [], "open_points": "none"})
    assert _verdict(spoiled, ["x"], [], open_points=True).points == ()


@pytest.mark.parametrize(
    ("quote", "source", "found"),
    [
        ("rate", "data/totals.csv", True),
        ("RATE", "data/totals.csv", True),
        ("rat", "data/totals.csv", False),
        ("discount", "data/totals.csv", False),
        ("rate", "data/none.csv", False),
        ("rate", "../outside.csv", False),
        ("rate", None, False),
    ],
)
def test_given_data_is_quoted_from_a_file_of_the_project(
    tmp_path: Path, quote: str, source: str | None, found: bool
) -> None:
    data = tmp_path / "work" / "data" / "totals.csv"
    data.parent.mkdir(parents=True)
    data.write_text("total,rate\n1,2\n")
    (tmp_path / "outside.csv").write_text("rate\n")
    time.sleep(0.05)
    documents = _Documents("Sum it.", tmp_path / "work", time.time(), frozenset())
    point = ReportedPoint(quote=quote, source=source, point="Unused.")

    assert documents.holder_of(point) == (str(data) if found else None)


def test_data_the_agent_wrote_is_not_given(tmp_path: Path) -> None:
    data = tmp_path / "work" / "totals.csv"
    data.parent.mkdir()
    data.write_text("total,rate\n")
    time.sleep(0.05)
    documents = _Documents("Sum it.", data.parent, time.time(), frozenset({data}))
    point = ReportedPoint(quote="rate", source="totals.csv", point="Unused.")

    assert documents.holder_of(point) is None


_MODELS = {
    "fast": {
        "name": "fast-1",
        "provider": "mistral",
        "thinking": "low",
        "thinking_levels": ["low", "high"],
        "input_price": 1.0,
        "output_price": 10.0,
    },
    "strong": {
        "name": "strong-1",
        "provider": "mistral",
        "thinking": "high",
        "thinking_levels": ["low", "high"],
        "input_price": 100.0,
        "output_price": 1000.0,
    },
    # Does not offer the session's level.
    "deep": {
        "name": "deep-1",
        "provider": "mistral",
        "thinking": "high",
        "thinking_levels": ["medium", "high"],
    },
}
_FAST = ("fast-1", "low")


def _on_fast(reviewer: str = "", **settings: str) -> dict[str, str]:
    """The settings of a session on ``fast``, reviewed by ``reviewer``."""
    return {
        "models": json.dumps(_MODELS),
        "active_model": "fast",
        "result_review_model": reviewer,
    } | settings


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reviewer", "route"),
    [
        pytest.param("", _FAST, id="unset"),
        pytest.param("fast", _FAST, id="the-session's"),
        pytest.param("strong", ("strong-1", "low"), id="takes-the-session's-level"),
        pytest.param("deep", ("deep-1", "high"), id="keeps-its-own-level"),
    ],
)
async def test_the_reviewer_runs_on_the_named_model_and_the_agent_on_its_own(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    reviewer: str,
    route: tuple[str, str],
) -> None:
    model = _Model(
        [_write("out.txt", "1.23456"), "done", _write("out.txt", "1.23"), "fixed"],
        [_bash(_CHECK), _report(), _CLEAN],
    )

    run = await _run_turn(
        tmp_path, process_services, monkeypatch, model, settings=_on_fast(reviewer)
    )

    assert run.answers == ["done", "fixed"]
    assert model.reviewer_routes == [route] * 3
    # Before and after the review, on a prefix that did not change.
    assert model.agent_routes == [_FAST] * 4
    for before, after in pairwise(model.agent_saw):
        assert after[: len(before)] == before
    review = run.read.result_review
    assert review is not None
    assert [record.model for record in review.records] == [route[0]] * 2


@pytest.mark.asyncio
async def test_each_review_has_its_own_tokens_at_its_models_prices(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model(
        [_write("out.txt", "1.23456"), "done", _write("out.txt", "1.23"), "fixed"],
        [_bash(_CHECK), _report(), _CLEAN],
    )

    run = await _run_turn(
        tmp_path, process_services, monkeypatch, model, settings=_on_fast("strong")
    )

    review = run.read.result_review
    assert review is not None
    # A call reads 10 tokens and writes 5.
    assert [
        (record.steps, record.tokens.input, record.tokens.output)
        for record in review.records
    ] == [(2, 20, 10), (1, 10, 5)]
    assert [record.cost for record in review.records] == [
        pytest.approx(0.012),
        pytest.approx(0.006),
    ]
    assert review.cost_usd == pytest.approx(0.018)
    assert (review.usage.input_tokens, review.usage.output_tokens) == (30, 15)


def _pinned_agent(tmp_path: Path) -> dict[str, str]:
    agents = tmp_path / "agents"
    agents.mkdir()
    (agents / "pinned.toml").write_text(
        'description = "Brings its model"\nactive_model = "fast"\n'
    )
    return {"agent_paths": json.dumps([str(agents)])}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reviewer", "settings", "error"),
    [
        pytest.param("missing", {}, "Unknown model: missing", id="unknown"),
        pytest.param(
            "strong",
            {"allowed_models": '["fast-1", "deep-1"]'},
            "strong cannot be picked",
            id="not-allowed",
        ),
    ],
)
async def test_a_model_that_cannot_be_picked_skips_the_review(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    reviewer: str,
    settings: dict[str, str],
    error: str,
) -> None:
    model = _Model([_write("out.txt", "1.23456"), "done"])

    run = await _run_turn(
        tmp_path,
        process_services,
        monkeypatch,
        model,
        settings=_on_fast(reviewer, **settings),
    )

    _assert_skipped(run, model, reviewer, error)
    # Not on another model either.
    assert model.reviewer_routes == []


@pytest.mark.asyncio
async def test_an_agent_that_brings_its_model_skips_the_review(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model([_write("out.txt", "1.23456"), "done"])

    run = await _run_turn(
        tmp_path,
        process_services,
        monkeypatch,
        model,
        settings=_on_fast("strong", **_pinned_agent(tmp_path)),
        agent="pinned",
    )

    _assert_skipped(run, model, "strong", "agent runs fast, not strong")
    assert model.reviewer_routes == []


@pytest.mark.asyncio
async def test_a_model_the_account_refuses_skips_the_review(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    refusal = RuntimeError("this account has no access to strong-1")
    model = _Model([_write("out.txt", "1.23456"), "done"], [refusal])

    run = await _run_turn(
        tmp_path, process_services, monkeypatch, model, settings=_on_fast("strong")
    )

    _assert_skipped(run, model, "strong", "no access to strong-1")
    assert model.reviewer_routes == [("strong-1", "low")]


def _assert_skipped(run: _Run, model: _Model, reviewer: str, error: str) -> None:
    assert run.turn.status == "completed", run.turn.error
    assert run.answers == ["done"]
    assert model.agent_routes == [_FAST] * 2
    review = run.read.result_review
    assert review is not None
    assert (review.reviews, review.sent_back, review.failed) == (1, 0, 1)
    [record] = review.records
    assert record.failed
    assert error in (record.error or "")
    assert record.tokens.input == 0
    assert any(f"No result review by {reviewer}: " in text for text in run.warnings)


@pytest.mark.asyncio
async def test_strict_config_accepts_the_setting(tmp_path: Path) -> None:
    assert not VibeConfigSchema.model_fields["enable_result_review"].default
    path = tmp_path / "config.toml"
    assert not VibeConfigSchema.model_fields["result_review_open_points"].default
    path.write_text(
        "strict_config = true\nenable_result_review = true\n"
        "result_review_open_points = true\n"
        'result_review_model = "strong"\n'
    )

    user = UserConfigLayer(path=path)
    orchestrator = await ConfigOrchestrator[VibeConfigSchema].create(
        schema=VibeConfigSchema, layers=[user], default_layer_resolver=lambda: user
    )

    assert orchestrator.config.enable_result_review
    assert orchestrator.config.result_review_open_points
    assert orchestrator.config.result_review_model == "strong"
    assert VibeConfigSchema.model_fields["result_review_model"].default == ""
    root = Path(_result_review.__file__).parents[1]
    skill = root / "plugins/builtins/vibe/skills/vibe/SKILL.md"
    documented = skill.read_text(encoding="utf-8")
    assert "\nresult_review_open_points = false" in documented
    assert '\nresult_review_model = ""' in documented


def test_a_defect_needs_a_quoted_requirement_a_run_command_and_a_difference() -> None:
    messages = ["Round to  2 decimals.\nUse “UTF-8”."]
    ran = ["cd /work && cat out.txt"]

    def defects(**changes: str) -> int:
        defect = {
            "requirement": "round to 2 decimals",
            "command": "cat  out.txt",
            "observed": "1.234",
            "expected": "1.23",
        } | changes
        answer = "```json\n" + json.dumps({"defects": [defect]}) + "\n```"
        return len(_verdict(answer, messages, ran).defects)

    assert defects() == 1
    assert defects(requirement='use "utf-8"') == 1
    assert defects(requirement="") == 0
    assert defects(requirement="round to 3 decimals") == 0
    assert defects(command="") == 0
    assert defects(command="python check.py") == 0
    assert defects(observed="1.23") == 0


def _source(
    tmp_path: Path,
    messages: str,
    source: str,
    *,
    quote: str = _RULE,
    written: Sequence[Path] = (),
) -> str | None:
    documents = _Documents(messages, tmp_path / "work", time.time(), frozenset(written))
    return documents.source_of(
        ReportedDefect(
            requirement=quote, source=source, command="c", observed="o", expected="e"
        )
    )


@pytest.mark.parametrize(
    ("messages", "named"),
    [
        ("Follow docs/rules.md.", True),
        ("Follow @docs/rules.md, then stop", True),
        ("Follow ./docs/rules.md", True),
        ("Follow {work}/docs/rules.md", True),
        ("The rules are in docs/", True),
        ("The rules are in `docs`", True),
        ("The rules are in {work}/docs", True),
        ("Follow the rules", False),
        ("Update the docs", False),
        ('They said "update the docs"', False),
        ("Follow docs/other.md", False),
        ("Follow docs/rules.md.bak", False),
        ("Follow old/docs/rules.md", False),
        ("See https://example.com/docs/rules.md", False),
        ("Work in {work}", False),
        ("Work in {work}/", False),
        ("Everything under / counts", False),
    ],
)
def test_a_document_must_be_named_by_the_user(
    tmp_path: Path, messages: str, named: bool
) -> None:
    rules = _rules(tmp_path)

    found = _source(tmp_path, messages.format(work=tmp_path / "work"), "docs/rules.md")

    assert found == (str(rules) if named else None)


def test_a_document_outside_the_project_may_be_named(tmp_path: Path) -> None:
    (tmp_path / "work").mkdir()
    rules = tmp_path / "shared" / "rules.md"
    rules.parent.mkdir()
    rules.write_text(_RULE)
    time.sleep(0.05)

    for named in ("../shared/rules.md", "../shared/", str(rules), str(rules.parent)):
        assert _source(tmp_path, f"Follow {named}", str(rules)) == str(rules)
    assert _source(tmp_path, f"Work in {tmp_path}", str(rules)) is None


def test_the_home_folder_names_no_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "work").mkdir()
    home = tmp_path / "home"
    (home / "team").mkdir(parents=True)
    rules = home / "team" / "rules.md"
    rules.write_text(_RULE)
    time.sleep(0.05)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))

    assert _source(tmp_path, f"Look in {home}/", str(rules)) is None
    assert _source(tmp_path, "Look in ~/team/", "~/team/rules.md") == str(rules)


@pytest.mark.parametrize(
    ("quote", "found"),
    [
        (_RULE, True),
        ("every  amount is WRITTEN\nwith exactly two decimals", True),
        ("Every amount is written with three decimals.", False),
        ("two decimals", False),
        ("", False),
    ],
)
def test_a_document_must_hold_the_quote(
    tmp_path: Path, quote: str, found: bool
) -> None:
    _rules(tmp_path)

    source = _source(tmp_path, "Follow docs/rules.md", "docs/rules.md", quote=quote)

    assert (source is not None) is found


def test_a_document_changed_during_the_turn_is_refused(tmp_path: Path) -> None:
    rules = _rules(tmp_path)
    follow = "Follow docs/rules.md"
    assert _source(tmp_path, follow, "docs/rules.md") is not None

    assert _source(tmp_path, follow, "docs/rules.md", written=[rules]) is None

    since = time.time()
    time.sleep(0.05)
    rules.write_text(rules.read_text())
    # A command may set the modification time back.
    os.utime(rules, (0, 0))
    documents = _Documents(follow, tmp_path / "work", since, frozenset())
    defect = ReportedDefect(
        requirement=_RULE,
        source="docs/rules.md",
        command="c",
        observed="o",
        expected="e",
    )
    assert documents.source_of(defect) is None


def test_a_huge_or_missing_document_or_a_folder_is_refused(tmp_path: Path) -> None:
    rules = _rules(tmp_path)
    with rules.open("a") as file:
        file.write("x" * _result_review._MAX_DOCUMENT_BYTES)
    time.sleep(0.05)

    assert _source(tmp_path, "Follow docs/rules.md", "docs/rules.md") is None
    assert _source(tmp_path, "Follow docs/none.md", "docs/none.md") is None
    assert _source(tmp_path, "Follow docs/", "docs") is None


@pytest.mark.skipif(sys.platform == "win32", reason="needs links")
def test_a_link_out_of_the_project_is_refused(tmp_path: Path) -> None:
    rules = _rules(tmp_path)
    outside = tmp_path / "outside.md"
    outside.write_text(_RULE)
    (rules.parent / "inside-link.md").symlink_to(rules)
    (rules.parent / "outside-link.md").symlink_to(outside)
    time.sleep(0.05)

    def source(name: str) -> str | None:
        return _source(tmp_path, f"Follow docs/ and docs/{name}", f"docs/{name}")

    assert source("inside-link.md") is not None
    assert source("outside-link.md") is None
    assert _source(tmp_path, "Follow docs/", "docs/../../outside.md") is None


@pytest.mark.parametrize(
    ("command", "writes"),
    [
        ("curl -X PUT http://localhost/items/1 -d '{}'", True),
        ("cd /tmp && curl -sSXDELETE http://localhost/items/1", True),
        ("curl --request=patch http://localhost/items/1", True),
        ("curl -sT report.csv http://localhost/files/", True),
        ("for f in *.csv; do curl -F file=@$f http://localhost/; done", True),
        ("psql -c 'insert into totals values (1)'", True),
        ("PGPASSWORD=x psql app <<'SQL'\nUPDATE totals SET v = 1;\nSQL", True),
        ("echo 'DELETE FROM totals' | mysql app", True),
        ("docker exec -i db psql -c 'CREATE TABLE t (v int)'", True),
        ("sudo -u postgres psql -c 'DROP TABLE t'", True),
        ("curl -s http://localhost/items?q=PUT", False),
        ("curl -X POST http://localhost/_search -d '{}'", False),
        ("curl -F user=a -F password=b http://localhost/token", False),
        ("curl -o File.txt -H 'X-T: PUT' http://localhost/", False),
        ("psql -c 'select * from totals'", False),
        ("grep -rn 'insert into' psql/", False),
        ("grep 'insert into' a.sql; psql -c 'select 1'", False),
        ("docker logs mysql | grep 'insert into'", False),
        ("cat a.txt | wc -l", False),
        ("echo 'unclosed", False),
        ("", False),
    ],
)
def test_only_a_plain_write_elsewhere_counts(command: str, writes: bool) -> None:
    assert _writes_elsewhere(command) is writes


@pytest.mark.parametrize("answer", ["", "fine", "{", "[]", '{"remarks": []}'])
def test_an_answer_without_a_report_is_refused(answer: str) -> None:
    with pytest.raises(ValueError):
        _verdict(answer, ["x"], [])


def test_the_scan_finds_new_files_and_skips_caches(tmp_path: Path) -> None:
    (tmp_path / "old.txt").write_text("old")
    time.sleep(0.05)
    since = time.time()
    time.sleep(0.05)
    for name in ("new.txt", "sub/deep.txt", ".git/index", "node_modules/a.js"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("new")

    found = _files_changed_since(tmp_path, since)

    assert found == [tmp_path / "new.txt", tmp_path / "sub" / "deep.txt"]


def test_a_deleted_file_is_put_back_with_its_mode(tmp_path: Path) -> None:
    script = tmp_path / "run.sh"
    script.write_text("true")
    script.chmod(0o755)
    untouched = tmp_path / "b.txt"
    untouched.write_text("b")
    kept = _keep_files([script, untouched, tmp_path / "missing"])
    script.unlink()

    assert _restore_files(kept) == [script]
    assert os.access(script, os.X_OK)
    assert script.read_text() == "true"
