"""The builtin reminders to verify a Turn's changes and settle its open choices."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from mistralai_vibe_local_harness.protocol import (
    RustCompletionFailedEvent,
    RustCompletionResultToolCallPart,
    RustPostToolCallHookInput,
    RustProtocolError,
    RustTextContentBlock,
)
from mistralai_vibe_local_harness.vibe import HookContext, _local_actions
from tests.app_server import _session_api_harness
from tests.app_server._session_api_harness import (
    api_adapter,
    forwarding,
    model_answer,
    until,
)
from vibe.app_server import _verification_reminder
from vibe.app_server._process_services import ProcessServices
from vibe.app_server._runtime import HarnessProcess
from vibe.app_server._session_commands import DirectCommands
from vibe.app_server._verification_reminder import (
    VERIFICATION_ANSWER_HOOK_BINDING_ID,
    VERIFICATION_TOOL_HOOK_BINDING_ID,
    Reminders,
    is_documentation,
    register_session,
    verification_hook_handlers,
)
from vibe.app_server.events import TurnCompleted
from vibe.app_server.models import PublicMessageEntry, PublicTurn, TextContentBlock
from vibe.app_server.protocol import (
    PageRequest,
    SessionOptions,
    SessionReadParams,
    TurnStartParams,
)
from vibe.core.config.harness_files import HarnessFilesManager
from vibe.core.config.layers.user import UserConfigLayer
from vibe.core.config.orchestrator import ConfigOrchestrator
from vibe.core.config.vibe_schema import VibeConfigSchema

_NOTE = "no command has run since the last modification"
_SETTLE = "go back once over the choices you made"
_NEIGHBOURS = "at least two cases that reach this cause in another way"
_ENDING = "Then give your complete final answer"
_REPLY = "nobody can reply: no one attends this run"
_QUESTION = "Please confirm which of the two date formats I should use."
_SECOND_QUESTION = "Which time zone should the report use?"
_RISKY_QUESTION = "Should I delete the old records?"
_NO_TEXT = SimpleNamespace(content=[])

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
    settle: bool | None = None,
    neighbours: bool | None = None,
    max_turns: int | None = None,
    max_tokens: int | None = None,
    max_price: float | None = None,
    reply: bool | None = None,
    headless: bool = False,
    permissions: list[Any] | None = None,
) -> _Run:
    monkeypatch.setenv("VIBE_ENABLE_VERIFICATION_REMINDER", str(enabled).lower())
    if settle is not None:
        monkeypatch.setenv("VIBE_SETTLE_OPEN_CHOICES", str(settle).lower())
    if neighbours is not None:
        monkeypatch.setenv("VIBE_TRY_NEIGHBOURING_CASES", str(neighbours).lower())
    if reply is not None:
        monkeypatch.setenv("VIBE_ANSWER_UNATTENDED_QUESTION", str(reply).lower())
    monkeypatch.setattr(_local_actions, "execute_completion", model)
    # The host as the app server builds it, with the builtin hooks registered.
    process = HarnessProcess(HarnessFilesManager(sources=()), services=process_services)
    monkeypatch.setattr(
        _session_api_harness, "create_harness_host", process._local_harness_host
    )
    options = SessionOptions(
        cwd=str(tmp_path),
        auto_approve=True,
        max_turns=max_turns,
        max_session_tokens=max_tokens,
        max_price=max_price,
        headless=headless,
    )
    async with (
        api_adapter(
            tmp_path, process_services=process_services, options=options
        ) as harness,
        forwarding(harness) as forwarded,
    ):
        _note_permissions(harness.adapter, permissions)
        await harness.adapter.start_turn(
            TurnStartParams(
                session_id=harness.adapter.session_id,
                message=[TextContentBlock(text="change it")],
            )
        )
        await until(lambda: any(isinstance(e.event, TurnCompleted) for e in forwarded))
        [turn] = [e.event.turn for e in forwarded if isinstance(e.event, TurnCompleted)]
        _note_permissions(harness.adapter, permissions)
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


def _note_permissions(adapter: Any, into: list[Any] | None) -> None:
    if into is not None:
        config = adapter._context.config_orchestrator.config
        into.append((config.bypass_tool_permissions, repr(config.tools)))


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
    assert _SETTLE not in model.seen[-1]
    assert _NEIGHBOURS not in model.seen[-1]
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


def _replies(model: _Model) -> int:
    """How many reply notes the last model call read."""
    return model.seen[-1].count(_REPLY)


@pytest.mark.asyncio
async def test_an_unattended_question_is_answered_once(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    """*Prepare*: A headless run with the setting on, whose model asks twice.

    *Do*: Run the turn.

    *Assert*: One reply, which approves nothing; the second question ends the run,
    and the permissions are those the run started with.
    """
    model = _Model([_QUESTION, _SECOND_QUESTION])
    permissions: list[Any] = []

    run = await _run_turn(
        tmp_path,
        process_services,
        monkeypatch,
        model,
        enabled=False,
        reply=True,
        headless=True,
        permissions=permissions,
    )

    assert run.turn.status == "completed", run.turn.error
    assert len(model.seen) == 2, model.seen[-1][-2000:]
    assert _replies(model) == 1
    assert "This reply is not an approval" in model.seen[-1]
    assert run.answers == [_QUESTION, _SECOND_QUESTION]
    before, after = permissions
    assert before == after


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "headless", "answer"),
    [
        pytest.param(False, True, _QUESTION, id="setting-off"),
        pytest.param(None, True, _QUESTION, id="setting-default"),
        pytest.param(True, False, _QUESTION, id="interactive"),
        pytest.param(True, True, "The report is in out/report.md.", id="no-question"),
        pytest.param(True, True, _RISKY_QUESTION, id="risky"),
    ],
)
async def test_no_reply_is_sent(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    reply: bool | None,
    headless: bool,
    answer: str,
) -> None:
    model = _Model([answer])

    run = await _run_turn(
        tmp_path, process_services, monkeypatch, model, reply=reply, headless=headless
    )

    assert len(model.seen) == 1, model.seen[-1][-2000:]
    assert run.answers == [answer]


@pytest.mark.asyncio
async def test_the_reply_shares_the_note_of_the_reminders_due(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model([_write("a.py"), _QUESTION])

    run = await _run_turn(
        tmp_path, process_services, monkeypatch, model, reply=True, headless=True
    )

    assert run.turn.status == "completed", run.turn.error
    assert len(model.seen) == 3, model.seen[-1][-2000:]
    assert _replies(model) == 1
    assert model.seen[-1].count(_NOTE) == 1
    assert model.seen[-1].count(_ENDING) == 1


def _settle_counts(model: _Model) -> list[int]:
    """How many notes on open choices each request carried."""
    return [messages.count(_SETTLE) for messages in model.seen]


_WORK = [
    pytest.param(_write("a.py"), id="file"),
    pytest.param(_write("report.md"), id="document"),
    pytest.param(_bash("true"), id="command"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("work", _WORK)
async def test_open_choices_are_settled_once_after_work(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    work: tuple[str, dict[str, str]],
) -> None:
    model = _Model([work, "done", _write("b.py"), "complete answer"])

    run = await _run_turn(
        tmp_path, process_services, monkeypatch, model, enabled=False, settle=True
    )

    assert run.turn.status == "completed", run.turn.error
    assert _settle_counts(model) == [0, 0, 1, 1]
    assert not model.reminded
    assert "Then give your complete final answer again" in model.seen[2]
    assert run.answers == ["done", "complete answer"]
    # What was sent stays as it was: only new messages follow it.
    for sent, following in zip(model.seen, model.seen[1:], strict=False):
        assert following.startswith(sent[:-1])


def test_an_open_choice_goes_to_the_reading_that_gives_everything_an_effect() -> None:
    note = Reminders(open_choices=True).note

    # The words first, then the reading, and the work is kept only after both.
    steps = [
        "follow the exact words that settle it",
        "If no words do, prefer the reading under which every given rule and value"
        " has an effect",
        "needs words that support it",
        "What the text itself sets aside stays aside",
        "If the choice is still open, keep your work and state the assumption",
        "Change your work, and check it again, only where this calls for",
        "do not add anything that was not asked for",
    ]
    places = [note.find(step) for step in steps]
    assert -1 not in places
    assert places == sorted(places)
    assert "every given rule" not in Reminders(verification=True).note


@pytest.mark.asyncio
@pytest.mark.parametrize("settle", [None, False])
@pytest.mark.parametrize("work", _WORK)
async def test_open_choices_are_left_alone_when_off(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    work: tuple[str, dict[str, str]],
    settle: bool | None,
) -> None:
    model = _Model([work, "done"])

    run = await _run_turn(
        tmp_path, process_services, monkeypatch, model, enabled=False, settle=settle
    )

    assert _settle_counts(model) == [0, 0]
    assert run.answers == ["done"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("script", "limits"),
    [
        pytest.param(["my assumption is X"], {}, id="question"),
        pytest.param([_program(), "done"], {}, id="no-command"),
        pytest.param([_write("a.py"), "done"], {"max_turns": 4}, id="few-turns-left"),
        pytest.param([_write("a.py"), "done"], {"max_tokens": 10**6}, id="tokens"),
        pytest.param([_write("a.py"), "done"], {"max_price": 100.0}, id="price"),
    ],
)
async def test_no_open_choices_note(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    script: list[Any],
    limits: dict[str, Any],
) -> None:
    model = _Model(script)

    run = await _run_turn(
        tmp_path,
        process_services,
        monkeypatch,
        model,
        enabled=False,
        settle=True,
        **limits,
    )

    assert _settle_counts(model) == [0] * len(script)
    assert run.answers == [script[-1]]


@pytest.mark.asyncio
async def test_two_reminders_due_together_share_a_note(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model([_write("a.py"), "done", "complete answer"])

    run = await _run_turn(tmp_path, process_services, monkeypatch, model, settle=True)

    assert _settle_counts(model) == [0, 0, 1]
    assert _NOTE in model.seen[2]
    assert model.seen[2].count("Then give your complete final answer") == 1
    assert run.answers == ["done", "complete answer"]


@pytest.mark.asyncio
async def test_a_change_made_to_settle_a_choice_is_still_to_verify(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model([_bash("true"), "done", _write("a.py"), "fixed", "complete answer"])

    run = await _run_turn(tmp_path, process_services, monkeypatch, model, settle=True)

    assert _settle_counts(model) == [0, 0, 1, 1, 1]
    assert [_NOTE in messages for messages in model.seen] == [False] * 4 + [True]
    assert run.answers == ["done", "fixed", "complete answer"]


@pytest.mark.asyncio
async def test_a_failed_call_after_the_open_choices_note_keeps_the_answer(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model([_bash("true"), "done", None])

    run = await _run_turn(
        tmp_path, process_services, monkeypatch, model, enabled=False, settle=True
    )

    assert run.turn.status == "completed"
    assert run.answers == ["done", "done"]


def _counts(model: _Model, text: str) -> list[int]:
    return [messages.count(text) for messages in model.seen]


@pytest.mark.asyncio
async def test_neighbouring_cases_are_asked_for_once_after_a_code_change(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model([
        _write("a.py"),
        _bash("true"),
        "done",
        _write("b.py"),
        "complete answer",
    ])

    run = await _run_turn(
        tmp_path, process_services, monkeypatch, model, enabled=False, neighbours=True
    )

    assert run.turn.status == "completed", run.turn.error
    assert _counts(model, _NEIGHBOURS) == [0, 0, 0, 1, 1]
    assert _counts(model, f"{_ENDING} again") == [0, 0, 0, 1, 1]
    assert not model.reminded
    assert _SETTLE not in model.seen[-1]
    assert run.answers == ["done", "complete answer"]
    # What was sent stays as it was: only new messages follow it.
    for sent, following in zip(model.seen, model.seen[1:], strict=False):
        assert following.startswith(sent[:-1])


def test_the_neighbouring_cases_note_leaves_other_work_alone() -> None:
    note = Reminders(neighbouring_cases=True).note

    assert "If the work of this turn corrects a defect" in note
    assert "Name the general cause, not the example" in note
    assert "If one fails, correct the cause" in note
    assert "Do not add anything that was not asked for" in note
    assert "If this work corrects no defect, change nothing here" in note
    others = Reminders(verification=True, open_choices=True).note
    assert "defect" not in others


@pytest.mark.asyncio
@pytest.mark.parametrize("neighbours", [None, False])
async def test_neighbouring_cases_are_left_alone_when_off(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    neighbours: bool | None,
) -> None:
    # The hooks run for the other settings: only this one is off.
    model = _Model([_write("a.py"), "done", "complete answer"])

    run = await _run_turn(
        tmp_path,
        process_services,
        monkeypatch,
        model,
        settle=True,
        neighbours=neighbours,
    )

    assert _counts(model, _NEIGHBOURS) == [0, 0, 0]
    assert run.answers == ["done", "complete answer"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("script", "limits"),
    [
        pytest.param(["the defect is fixed"], {}, id="question"),
        pytest.param([_bash("true"), "done"], {}, id="command"),
        pytest.param([_write("README.md"), "done"], {}, id="documentation"),
        pytest.param([_write("a.py"), "done"], {"max_turns": 4}, id="few-turns-left"),
        pytest.param([_write("a.py"), "done"], {"max_tokens": 10**6}, id="tokens"),
        pytest.param([_write("a.py"), "done"], {"max_price": 100.0}, id="price"),
    ],
)
async def test_no_neighbouring_cases_note(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    script: list[Any],
    limits: dict[str, Any],
) -> None:
    model = _Model(script)

    run = await _run_turn(
        tmp_path,
        process_services,
        monkeypatch,
        model,
        enabled=False,
        neighbours=True,
        **limits,
    )

    assert _counts(model, _NEIGHBOURS) == [0] * len(script)
    assert run.answers == [script[-1]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("enabled", "settle"), [(True, False), (False, True), (True, True)]
)
async def test_neighbouring_cases_share_the_note_of_the_other_reminders(
    tmp_path: Path,
    process_services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    settle: bool,
) -> None:
    model = _Model([_write("a.py"), "done", "complete answer"])

    run = await _run_turn(
        tmp_path,
        process_services,
        monkeypatch,
        model,
        enabled=enabled,
        settle=settle,
        neighbours=True,
    )

    assert _counts(model, _NEIGHBOURS) == [0, 0, 1]
    assert _counts(model, _NOTE) == [0, 0, int(enabled)]
    assert _counts(model, _SETTLE) == [0, 0, int(settle)]
    assert _counts(model, _ENDING) == [0, 0, 1]
    assert run.answers == ["done", "complete answer"]


@pytest.mark.asyncio
async def test_a_fix_made_to_settle_a_choice_gets_its_neighbouring_cases(
    tmp_path: Path, process_services: ProcessServices, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _Model([_bash("true"), "done", _write("a.py"), "fixed", "complete answer"])

    run = await _run_turn(
        tmp_path,
        process_services,
        monkeypatch,
        model,
        enabled=False,
        settle=True,
        neighbours=True,
    )

    assert _counts(model, _SETTLE) == [0, 0, 1, 1, 1]
    assert _counts(model, _NEIGHBOURS) == [0, 0, 0, 0, 1]
    assert run.answers == ["done", "fixed", "complete answer"]


@pytest.mark.asyncio
@pytest.mark.parametrize("root", [True, False])
async def test_only_a_root_session_is_reminded(root: bool) -> None:
    sent: list[Reminders] = []

    class Session:
        async def remind(self, _turn_id: str, due: Reminders) -> Reminders:
            sent.append(due)
            return due

    session = Session()
    register_session("root", session.remind)
    handlers = verification_hook_handlers()
    context = HookContext(
        config=cast(Any, SimpleNamespace(completion_budget=None)),
        messages=(),
        session_id="root" if root else "child",
        parent_session_id=None if root else "root",
        turn_id="turn",
        keep_answer=lambda: None,
    )
    call = RustPostToolCallHookInput.model_validate({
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
    record = cast(Any, handlers.post_tool_call[VERIFICATION_TOOL_HOOK_BINDING_ID])
    review = cast(Any, handlers.post_agent_turn[VERIFICATION_ANSWER_HOOK_BINDING_ID])

    await record(call, context)
    answer = SimpleNamespace(candidate=SimpleNamespace(message=_NO_TEXT))
    await review(cast(Any, answer), context)

    assert sent == ([Reminders(open_choices=True)] if root else [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name",
    ["settle_open_choices", "try_neighbouring_cases", "answer_unattended_question"],
)
async def test_strict_config_accepts_the_settings(tmp_path: Path, name: str) -> None:
    assert not VibeConfigSchema.model_fields[name].default
    path = tmp_path / "config.toml"
    path.write_text(f"strict_config = true\n{name} = true\n")

    user = UserConfigLayer(path=path)
    orchestrator = await ConfigOrchestrator[VibeConfigSchema].create(
        schema=VibeConfigSchema, layers=[user], default_layer_resolver=lambda: user
    )

    assert getattr(orchestrator.config, name)
    root = Path(_verification_reminder.__file__).parents[1]
    skill = root / "plugins/builtins/vibe/skills/vibe/SKILL.md"
    assert f"\n{name} = false" in skill.read_text(encoding="utf-8")
