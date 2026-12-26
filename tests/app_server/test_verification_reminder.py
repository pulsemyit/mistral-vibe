"""The builtin reminder to verify what a Turn changed."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, cast

import pytest

from mistralai_vibe_local_harness.protocol import (
    RustCompletionFailedEvent,
    RustCompletionResultToolCallPart,
    RustProtocolError,
    RustTextContentBlock,
)
from mistralai_vibe_local_harness.vibe import _local_actions
from tests.app_server import _session_api_harness
from tests.app_server._session_api_harness import (
    api_adapter,
    forwarding,
    model_answer,
    until,
)
from vibe.app_server._process_services import ProcessServices
from vibe.app_server._runtime import HarnessProcess
from vibe.app_server._session_commands import DirectCommands
from vibe.app_server._verification_reminder import is_documentation
from vibe.app_server.events import TurnCompleted
from vibe.app_server.models import PublicMessageEntry, PublicTurn, TextContentBlock
from vibe.app_server.protocol import (
    PageRequest,
    SessionOptions,
    SessionReadParams,
    TurnStartParams,
)
from vibe.core.config.harness_files import HarnessFilesManager

_NOTE = "no command has run since the last modification"

pytestmark = pytest.mark.timeout(60)


def _program(*calls: str) -> tuple[str, dict[str, str]]:
    """The tool call of a program making ``calls``, as the default tool mode does."""
    body = "".join(f"  await tools.file_system.{call};\n" for call in calls)
    return "run_typescript", {"code": f"async function main() {{\n{body}}}\n"}


def _write_call(path: str) -> str:
    return f"write_file({json.dumps({'path': path, 'content': 'x = 1'})})"


def _bash_call(command: str) -> str:
    return f"bash({json.dumps({'command': command})})"


def _write(path: str) -> tuple[str, dict[str, str]]:
    return _program(_write_call(path))


def _bash(command: str) -> tuple[str, dict[str, str]]:
    return _program(_bash_call(command))


class _Model:
    """Plays ``script``, one step per model call of the Turn.

    A step is a tool call, the text of an answer, or None for a failed call.
    Past the script's end it repeats the last step.
    """

    def __init__(self, script: Sequence[tuple[str, dict[str, str]] | str | None]):
        self.script = script
        self.seen: list[str] = []

    async def __call__(
        self, action: Any, messages: Any, _tools: Any, _config: Any, **_kwargs: Any
    ) -> Any:
        self.seen.append(repr(messages))
        step = self.script[min(len(self.seen), len(self.script)) - 1]
        if step is None:
            return RustCompletionFailedEvent(
                action_id=action.action_id,
                error=RustProtocolError(
                    code="completion_failed",
                    message="boom",
                    retryable=False,
                    details=None,
                ),
            )
        if isinstance(step, str):
            return model_answer(action, [RustTextContentBlock(text=step)])
        name, arguments = step
        return model_answer(
            action,
            [
                RustCompletionResultToolCallPart(
                    id=f"call{len(self.seen):012d}",
                    name=name,
                    arguments_json=json.dumps(arguments),
                )
            ],
            finish_reason="tool_call",
        )

    @property
    def reminded(self) -> bool:
        return any(_NOTE in messages for messages in self.seen)


@dataclass
class _Run:
    turn: PublicTurn
    answers: list[str]
    """The assistant texts of the Session's history, oldest first."""


async def _run_turn(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    model: _Model,
    *,
    enabled: bool = True,
    max_turns: int | None = None,
) -> _Run:
    monkeypatch.setenv("VIBE_ENABLE_VERIFICATION_REMINDER", str(enabled).lower())
    monkeypatch.setattr(_local_actions, "execute_completion", model)
    # The host as the app server builds it, with the builtin hooks registered.
    process = HarnessProcess(HarnessFilesManager(sources=()), services=process_services)
    monkeypatch.setattr(
        _session_api_harness, "create_harness_host", process._local_harness_host
    )
    options = SessionOptions(cwd=str(tmp_path), auto_approve=True, max_turns=max_turns)
    async with (
        api_adapter(
            tmp_path, process_services=process_services, options=options
        ) as harness,
        forwarding(harness) as forwarded,
    ):
        await harness.adapter.start_turn(
            TurnStartParams(
                session_id=harness.adapter.session_id,
                message=[TextContentBlock(text="change it")],
            )
        )
        await until(lambda: any(isinstance(e.event, TurnCompleted) for e in forwarded))
        [turn] = [e.event.turn for e in forwarded if isinstance(e.event, TurnCompleted)]
        read = await harness.adapter.read(
            SessionReadParams(
                session_id=harness.adapter.session_id, history=PageRequest(limit=100)
            )
        )
    return _Run(
        turn,
        [
            entry.text
            for entry in read.state.history or []
            if isinstance(entry, PublicMessageEntry) and entry.role == "assistant"
        ],
    )


@pytest.mark.asyncio
async def test_an_unverified_change_is_reminded_once(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model([_write("a.py"), "done", _write("b.py"), "still unverified"])

    run = await _run_turn(tmp_path, process_services, monkeypatch, model)

    assert run.turn.status == "completed", run.turn.error
    assert len(model.seen) == 4, model.seen[-1][-2000:]
    assert _NOTE not in model.seen[1]
    assert _NOTE in model.seen[2]
    assert run.answers == ["done", "still unverified"]


@pytest.mark.asyncio
async def test_the_direct_path_steer_extends_the_turn() -> None:
    steered: list[Any] = []

    class Session:
        async def steer_turn(self, params: Any) -> None:
            steered.append(params)

    commands = DirectCommands(cast(Any, Session()), host=None)

    await commands.steer_context("session", "turn", "note")
    await commands.steer_context("session", "turn", "note", extend_turn=True)

    assert [params.extends_turn for params in steered] == [False, True]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "script",
    [
        pytest.param([_write("a.py"), _bash("true"), "done"], id="command-after"),
        pytest.param(
            [_program(_write_call("a.py"), _bash_call("true")), "done"],
            id="same-program",
        ),
        pytest.param([_write("README.md"), "done"], id="documentation-only"),
        pytest.param([_bash("true"), "done"], id="no-change"),
        pytest.param(["done"], id="no-tool"),
    ],
)
async def test_a_turn_with_nothing_to_verify_is_not_reminded(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    script: list[Any],
) -> None:
    model = _Model(script)

    await _run_turn(tmp_path, process_services, monkeypatch, model)

    assert len(model.seen) == len(script), model.seen[-1][-2000:]
    assert not model.reminded


@pytest.mark.asyncio
async def test_the_setting_turns_the_reminder_off(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model([_write("a.py"), "done"])

    await _run_turn(tmp_path, process_services, monkeypatch, model, enabled=False)

    assert len(model.seen) == 2
    assert not model.reminded


@pytest.mark.asyncio
async def test_a_failed_reminder_call_keeps_the_first_answer(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model([_write("a.py"), "done", None])

    run = await _run_turn(tmp_path, process_services, monkeypatch, model)

    assert model.reminded
    assert run.turn.status == "completed"
    # The first answer, then the same again in place of the failed call.
    assert run.answers == ["done", "done"]


@pytest.mark.asyncio
async def test_too_few_turns_left_means_no_reminder(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model([_write("a.py"), "done"])

    run = await _run_turn(tmp_path, process_services, monkeypatch, model, max_turns=4)

    assert not model.reminded
    assert run.answers == ["done"]


@pytest.mark.asyncio
async def test_the_last_turn_of_a_reminder_keeps_the_first_answer(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model([
        _write("a.py"),
        "done",
        _bash("true 1"),
        _bash("true 2"),
        _bash("true 3"),
    ])

    run = await _run_turn(tmp_path, process_services, monkeypatch, model, max_turns=5)

    # The fifth and last call of the limit is answered without the model.
    assert len(model.seen) == 4
    assert run.turn.status == "completed"
    assert run.turn.stop_reason is None
    assert run.answers == ["done", "done"]


@pytest.mark.parametrize(
    ("path", "documentation"),
    [
        ("README.md", True),
        ("docs/guide.mdx", True),
        ("NOTES.TXT", True),
        ("requirements-dev.txt", False),
        ("CMakeLists.txt", False),
        ("docs/conf.py", False),
        ("Makefile", False),
    ],
)
def test_is_documentation(path: str, documentation: bool) -> None:
    assert is_documentation(path) is documentation
