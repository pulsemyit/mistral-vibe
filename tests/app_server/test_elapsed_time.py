"""The ``show_elapsed_time`` setting: the model is told how long a turn has run."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, cast

import pytest

pytest.importorskip("mistralai_vibe_local_harness.vibe")

from mistralai_vibe_local_harness.protocol import (
    RustCompletionResultToolCallPart,
    RustTextContentBlock,
    RustTokenUsage,
    RustUserMessage,
)
from mistralai_vibe_local_harness.vibe import HookContext, _local_actions
from tests.app_server import _session_api_harness
from tests.app_server._session_api_harness import (
    api_adapter,
    forwarding,
    model_answer,
    until,
)
from tests.conftest import build_test_vibe_config
from vibe.app_server import _elapsed_time
from vibe.app_server._elapsed_time import (
    ELAPSED_TIME_START_HOOK_BINDING_ID,
    ELAPSED_TIME_TOOL_HOOK_BINDING_ID,
    elapsed_time_hook_handlers,
    format_duration,
    register_clock,
)
from vibe.app_server._process_services import ProcessServices
from vibe.app_server._runtime import HarnessProcess
from vibe.app_server.events import TurnCompleted
from vibe.app_server.models import TextContentBlock
from vibe.app_server.protocol import (
    PageRequest,
    SessionOptions,
    SessionReadParams,
    TurnStartParams,
)
from vibe.core.config.harness_files import HarnessFilesManager

pytestmark = pytest.mark.timeout(60)

_NOTE = "Clock, for information"
_MINUTE = 60.0


class _Clock:
    """The real monotonic clock, plus what a test adds to it."""

    def __init__(self) -> None:
        self.added = 0.0

    def __call__(self) -> float:
        return time.monotonic() + self.added


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(_elapsed_time, "monotonic", clock)
    return clock


@dataclass
class _Step:
    """One reply of the model: ``commands`` in one program, or a final answer.

    ``after`` minutes pass before the reply, which reports ``context_tokens``.
    """

    commands: Sequence[str] = ()
    after: float = 0
    context_tokens: int = 15


class _Model:
    def __init__(self, clock: _Clock, steps: Sequence[_Step]) -> None:
        self.clock = clock
        self.steps = list(steps)
        self.seen: list[list[str]] = []
        self.compactions = 0

    async def __call__(
        self, action: Any, messages: Any, _tools: Any, _config: Any, **_kwargs: Any
    ) -> Any:
        if action.purpose == "compaction":
            self.compactions += 1
            return model_answer(action, [RustTextContentBlock(text="summary")])
        self.seen.append([repr(message) for message in messages])
        step = self.steps[len(self.seen) - 1]
        self.clock.added += step.after * _MINUTE
        if not step.commands:
            return model_answer(action, [RustTextContentBlock(text="done")])
        body = "".join(
            f"  await tools.file_system.bash({json.dumps({'command': command})});\n"
            for command in step.commands
        )
        call = RustCompletionResultToolCallPart(
            id=f"call{len(self.seen):012d}",
            name="run_typescript",
            arguments_json=json.dumps({
                "code": f"async function main() {{\n{body}}}\n"
            }),
        )
        answer = model_answer(action, [call], finish_reason="tool_call")
        usage = RustTokenUsage(
            input_tokens=10,
            output_tokens=step.context_tokens - 10,
            total_tokens=step.context_tokens,
        )
        return answer.model_copy(
            update={"result": answer.result.model_copy(update={"usage": usage})}
        )

    @property
    def notes(self) -> list[int]:
        """How many notes each request carried."""
        return ["".join(messages).count(_NOTE) for messages in self.seen]


async def _run(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    model: _Model,
    *,
    enabled: bool | None = True,
    time_limit: float | None = None,
    turns: int = 1,
) -> str:
    """Run ``turns`` turns of a real session; return its public history."""
    if enabled is not None:
        monkeypatch.setenv("VIBE_SHOW_ELAPSED_TIME", str(enabled).lower())
    monkeypatch.setattr(_local_actions, "execute_completion", model)
    process = HarnessProcess(HarnessFilesManager(sources=()), services=process_services)
    monkeypatch.setattr(
        _session_api_harness, "create_harness_host", process._local_harness_host
    )
    options = SessionOptions(
        cwd=str(tmp_path), auto_approve=True, time_limit=time_limit
    )
    async with (
        api_adapter(
            tmp_path, process_services=process_services, options=options
        ) as harness,
        forwarding(harness) as forwarded,
    ):
        session_id = harness.adapter.session_id

        def completed() -> list[Any]:
            return [
                e.event.turn for e in forwarded if isinstance(e.event, TurnCompleted)
            ]

        for turn in range(turns):
            await harness.adapter.start_turn(
                TurnStartParams(
                    session_id=session_id, message=[TextContentBlock(text="go")]
                )
            )
            await until(lambda expected=turn + 1: len(completed()) == expected)
        assert [turn.status for turn in completed()] == ["completed"] * turns
        read = await harness.adapter.read(
            SessionReadParams(session_id=session_id, history=PageRequest(limit=100))
        )
    return repr(read.state.history)


def _done() -> _Step:
    return _Step()


def test_the_setting_is_off_by_default_and_accepted() -> None:
    assert build_test_vibe_config().show_elapsed_time is False
    config = build_test_vibe_config(show_elapsed_time=True, strict_config=True)
    assert config.show_elapsed_time is True


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [None, False])
async def test_off_the_model_reads_nothing_new(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    clock: _Clock,
    enabled: bool | None,
) -> None:
    steps = [_Step(["true"], after=60), _Step(["true"], after=60), _done()]
    model = _Model(clock, steps)

    await _run(
        tmp_path,
        process_services,
        monkeypatch,
        model,
        enabled=enabled,
        time_limit=36_000,
    )

    assert model.notes == [0, 0, 0]
    # The user's message, then a reply and its result per step: nothing else.
    first = len(model.seen[0])
    assert [len(messages) for messages in model.seen] == [first, first + 2, first + 4]


@pytest.mark.asyncio
async def test_a_note_comes_every_ten_minutes_after_what_was_sent(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    clock: _Clock,
) -> None:
    model = _Model(
        clock,
        [
            _Step(["true"], after=5),
            _Step(["true"], after=6),
            _Step(["true"], after=5),
            _Step(["true", "true"], after=60),
            _done(),
        ],
    )

    history = await _run(tmp_path, process_services, monkeypatch, model)

    assert model.notes == [0, 0, 1, 1, 2]
    for sent, following in zip(model.seen, model.seen[1:], strict=False):
        assert following[: len(sent)] == sent
    assert "started this turn: 11 min. No time limit was given." in model.seen[2][-1]
    assert "started this turn: 1 h 16 min." in model.seen[4][-1]
    # Hidden from the user, and the answer that follows a note ends the turn.
    assert _NOTE not in history
    assert len(model.seen) == len(model.steps)


@pytest.mark.asyncio
async def test_the_time_left_is_told_when_the_run_has_a_limit(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    clock: _Clock,
) -> None:
    model = _Model(
        clock, [_Step(["true"], after=11), _Step(["true"], after=80), _done()]
    )

    await _run(tmp_path, process_services, monkeypatch, model, time_limit=5400)

    assert "Time left before the run's limit: 1 h 18 min." in model.seen[1][-1]
    # Past the limit, as the client is about to stop the run.
    assert "Time left before the run's limit: less than 1 min." in model.seen[2][-1]


@pytest.mark.asyncio
async def test_each_turn_is_timed_from_its_own_message(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    clock: _Clock,
) -> None:
    model = _Model(
        clock,
        [
            _Step(["true"], after=30),
            _done(),
            _Step(["true"], after=2),
            _Step(["true"], after=10),
            _done(),
        ],
    )

    await _run(tmp_path, process_services, monkeypatch, model, turns=2)

    assert model.notes == [0, 1, 1, 1, 2]
    assert "started this turn: 12 min." in model.seen[4][-1]


@pytest.mark.asyncio
async def test_a_compaction_that_drops_the_note_brings_a_new_one(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    clock: _Clock,
) -> None:
    model = _Model(
        clock,
        [
            _Step(["true"], after=11),
            _Step(["true"], after=1, context_tokens=500_000),
            _Step(["true"], after=1),
            _done(),
        ],
    )

    await _run(tmp_path, process_services, monkeypatch, model)

    assert model.compactions == 1
    assert model.notes == [0, 1, 0, 1]
    assert "started this turn: 13 min." in model.seen[3][-1]


class _Session:
    """A session that takes notes, and the hooks as its runtime calls them."""

    def __init__(self, session_id: str = "root", *, root: bool = True) -> None:
        self.session_id = session_id
        self.told: list[str] = []
        self.messages: tuple[Any, ...] = ()
        handlers = elapsed_time_hook_handlers()
        self._start = cast(
            Any, handlers.pre_agent_turn[ELAPSED_TIME_START_HOOK_BINDING_ID]
        )
        self._tool = cast(
            Any, handlers.post_tool_call[ELAPSED_TIME_TOOL_HOOK_BINDING_ID]
        )
        if root:
            register_clock(session_id, self.tell)

    async def tell(self, turn_id: str, elapsed: str) -> str | None:
        self.told.append(elapsed)
        return f"{turn_id} {len(self.told)}"

    def _context(self) -> HookContext:
        return HookContext(
            config=cast(Any, None),
            messages=self.messages,
            session_id=self.session_id,
            turn_id="turn",
        )

    async def start(self) -> None:
        await self._start(SimpleNamespace(user_content=[]), self._context())

    async def tool(self) -> None:
        result = _elapsed_time.RustPostToolCallHookInput.model_validate({
            "tool_call": {
                "action_id": "action",
                "call_id": "call",
                "call": {
                    "type": "runtime_builtin",
                    "name": "file_system.bash",
                    "arguments": {"command": "true"},
                },
            },
            "tool_result": {"type": "success", "content": []},
        })
        output = await self._tool(result, self._context())
        assert output.output.tool_result == result.tool_result

    def read(self, *notes: str) -> None:
        """The model's context now holds ``notes``."""
        self.messages = tuple(
            RustUserMessage(content=[RustTextContentBlock(text=note)]) for note in notes
        )


@pytest.mark.asyncio
async def test_a_note_still_on_its_way_is_not_doubled(clock: _Clock) -> None:
    session = _Session()
    await session.start()
    clock.added += 11 * _MINUTE
    await session.tool()
    clock.added += 11 * _MINUTE
    await session.tool()
    assert session.told == ["11 min"]

    session.read("turn 1")
    await session.tool()
    assert session.told == ["11 min", "22 min"]


@pytest.mark.asyncio
async def test_a_turn_carried_on_after_a_restart_is_timed_from_there(
    clock: _Clock,
) -> None:
    session = _Session()

    await session.tool()
    clock.added += 11 * _MINUTE
    await session.tool()

    assert session.told == ["at least 11 min"]


@pytest.mark.asyncio
async def test_a_subagent_takes_no_note(clock: _Clock) -> None:
    session = _Session("child", root=False)

    await session.start()
    clock.added += 60 * _MINUTE
    await session.tool()

    assert session.told == []


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (-5, "less than 1 min"),
        (59, "less than 1 min"),
        (60, "1 min"),
        (3599, "59 min"),
        (4140, "1 h 9 min"),
        (36_000, "10 h 0 min"),
    ],
)
def test_format_duration(seconds: float, text: str) -> None:
    assert format_duration(seconds) == text


@pytest.mark.parametrize("seconds", [0, -1, float("inf"), float("nan")])
def test_a_time_limit_is_a_positive_number(seconds: float) -> None:
    with pytest.raises(ValueError, match="time_limit"):
        SessionOptions(time_limit=seconds)
