"""The `keep_timed_out_commands` setting: a bash command that outlives its call
goes on as a background process of the session instead of being killed.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import contextlib
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
from typing import Any, cast

import pytest
import tomli_w

pytest.importorskip("mistralai_vibe_local_harness.vibe")
if sys.platform == "win32":
    pytest.skip("commands are kept on POSIX hosts only", allow_module_level=True)

from mistralai_vibe_local_harness.protocol import (
    RustCompletionResult,
    RustCompletionResultPart,
    RustCompletionResultToolCallPart,
    RustCompletionSucceededEvent,
    RustLLMCallAction,
    RustTextContentBlock,
    RustTokenUsage,
)
from mistralai_vibe_local_harness.vibe import _runtime, create_harness_host
from mistralai_vibe_local_harness.vibe._fork import processes_started_before
from mistralai_vibe_local_harness.vibe._processes._command_terminal import (
    MAX_BUFFERED_BYTES,
    CommandTerminal,
)
from mistralai_vibe_local_harness.vibe._runtime_config import LocalRuntimeAdapterConfig
from mistralai_vibe_local_harness.vibe._shell_tools import BashArgs, run_bash
from mistralai_vibe_local_harness.vibe._storage import (
    ManagedProcessV1,
    UnifiedSessionStore,
)
from tests.conftest import get_base_config
from vibe.app_server._listed_rows import ListedRows
from vibe.app_server._process_services import ProcessServices
from vibe.app_server._runtime import HarnessProcess
from vibe.app_server._session_backend_port import SessionBackend, SessionBackendHost
from vibe.app_server._session_hosts import NO_SESSION_HOSTS
from vibe.app_server._session_lease_poll import SharedSessionLeases
from vibe.app_server._unified_harness_backend_adapter import (
    UnifiedSessionContext,
    UnifiedSessionSettings,
    adapt_harness_host,
)
from vibe.app_server.events import TurnCompleted
from vibe.app_server.models import TextContentBlock
from vibe.app_server.protocol import (
    PageRequest,
    SessionOptions,
    SessionReadParams,
    SessionStartParams,
    TurnInterruptParams,
    TurnStartParams,
)
from vibe.core.config.harness_files import HarnessFilesManager

pytestmark = [pytest.mark.asyncio, pytest.mark.timeout(60)]

type _Call = tuple[str, dict[str, object]]
type _Step = _Call | Callable[[str], _Call]


def _config(tmp_path: Path) -> LocalRuntimeAdapterConfig:
    return LocalRuntimeAdapterConfig.at(cwd=tmp_path, shell="/bin/sh")


def _is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A test container's init may not reap what the command left.
    with contextlib.suppress(OSError):
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        return stat.rpartition(")")[2].split()[0] not in {"Z", "X"}
    return True


async def _until(condition: Callable[[], bool], *, seconds: float = 10) -> None:
    async with asyncio.timeout(seconds):
        while not condition():
            await asyncio.sleep(0.02)


async def _refuse(_command: str, _terminal: CommandTerminal) -> str | None:
    return None


async def test_a_command_that_ends_in_time_is_never_offered(tmp_path: Path) -> None:
    async def keep(_command: str, _terminal: CommandTerminal) -> str | None:
        raise AssertionError("offered a command that ended")

    shown: list[str] = []
    result = await run_bash(
        BashArgs(command="echo out; echo err >&2; exit 3"),
        _config(tmp_path),
        on_output=shown.append,
        keep=keep,
    )

    assert (result.stdout, result.stderr) == ("out\n", "err\n")
    assert (result.returncode, result.timed_out) == (3, False)
    assert "out\n" in "".join(shown)


async def test_a_refused_command_is_killed_with_its_children(tmp_path: Path) -> None:
    result = await run_bash(
        BashArgs(
            command="sleep 60 & echo $! > child; echo partial; wait", timeout_seconds=1
        ),
        _config(tmp_path),
        keep=_refuse,
    )

    assert result.timed_out
    assert result.stdout == "partial\n"
    assert "timed out after 1s and was stopped" in result.stderr
    await _until(lambda: not _is_running(int((tmp_path / "child").read_text())))


async def test_a_detached_server_neither_blocks_the_call_nor_is_stopped(
    tmp_path: Path,
) -> None:
    """A process that left the command's group is the agent's own choice."""
    program = (
        "import os, pathlib, time; os.setsid();"
        " pathlib.Path('server').write_text(str(os.getpid())); time.sleep(60)"
    )
    command = (
        f'{sys.executable} -c "{program}" &'
        " while ! test -s server; do sleep 0.05; done; echo started"
    )
    started = time.monotonic()
    result = await run_bash(
        BashArgs(command=command, timeout_seconds=30), _config(tmp_path), keep=_refuse
    )
    server = int((tmp_path / "server").read_text())

    try:
        assert time.monotonic() - started < 15
        assert (result.returncode, result.timed_out) == (0, False)
        assert result.stdout == "started\n"
        assert "detached" in result.stderr
        assert _is_running(server)
    finally:
        os.kill(server, signal.SIGKILL)


async def test_a_terminal_holds_back_a_command_its_reader_does_not_follow(
    tmp_path: Path,
) -> None:
    held: list[CommandTerminal] = []

    async def keep(_command: str, terminal: CommandTerminal) -> str | None:
        held.append(terminal)
        await asyncio.sleep(0.5)
        return "process-1"

    result = await run_bash(
        BashArgs(command="echo first; sleep 1.5; yes", timeout_seconds=1),
        _config(tmp_path),
        keep=keep,
    )
    [terminal] = held
    try:
        await asyncio.sleep(1)
        assert result.stdout == "first\n"
        size = 0
        while terminal._chunks:
            size += len(terminal.read(65_536))
        assert MAX_BUFFERED_BYTES <= size < 2 * MAX_BUFFERED_BYTES
        # Reading made room: the command goes on.
        await _until(lambda: terminal.wait_readable(0))
    finally:
        terminal.tree.signal(signal.SIGKILL)
        terminal.close()


class _Model:
    """Calls each tool of a script in turn, then answers."""

    def __init__(self, *steps: _Step) -> None:
        self._steps = list(steps)
        self.inputs: list[str] = []

    async def __call__(
        self, action: RustLLMCallAction, messages: list[Any], *_: object, **__: object
    ) -> RustCompletionSucceededEvent:
        self.inputs.append(
            json.dumps([
                item.model_dump(mode="json", by_alias=True) for item in messages
            ])
        )
        parts: list[RustCompletionResultPart] = [RustTextContentBlock(text="done")]
        if self._steps:
            step = self._steps.pop(0)
            name, arguments = step(self.inputs[-1]) if callable(step) else step
            parts = [
                RustCompletionResultToolCallPart(
                    id=f"call-{len(self.inputs)}",
                    name=name,
                    arguments_json=json.dumps(arguments),
                )
            ]
        return RustCompletionSucceededEvent(
            action_id=action.action_id,
            result=RustCompletionResult(
                parts=parts,
                finish_reason="stop" if parts[0].type == "text" else "tool_call",
                usage=RustTokenUsage(input_tokens=1, output_tokens=1, total_tokens=2),
            ),
        )


def _process_id(model_input: str) -> str:
    match = re.search(r"background process `(process-[0-9a-f-]+)`", model_input)
    assert match is not None, model_input[-2_000:]
    return match[1]


class _Session:
    def __init__(
        self, host: SessionBackendHost, backend: SessionBackend, storage_root: Path
    ) -> None:
        self.host = host
        self.backend = backend
        self._storage_root = storage_root

    def processes(self) -> list[ManagedProcessV1]:
        store = UnifiedSessionStore(self._storage_root, self.backend.session_id)
        return store.load().runtime_state.processes

    def public_entries(self) -> list[dict[str, Any]]:
        store = UnifiedSessionStore(self._storage_root, self.backend.session_id)
        entries = store.load().projection_state.snapshot.history.entries
        return cast(list[dict[str, Any]], list(entries))

    async def start_turn(self) -> str:
        result = await self.backend.start_turn(
            TurnStartParams(
                session_id=self.backend.session_id,
                message=[TextContentBlock(text="go")],
            )
        )
        assert result.after_response is not None
        result.after_response()
        return result.response.turn.id

    async def run_turn(self) -> None:
        subscription = await self.backend.subscribe(
            SessionReadParams(
                session_id=self.backend.session_id, history=PageRequest(limit=100)
            )
        )
        await self.start_turn()
        async with asyncio.timeout(30):
            async for envelope in subscription.events:
                if isinstance(envelope.event, TurnCompleted):
                    break
        await cast(Any, subscription.events).aclose()


async def _context(
    tmp_path: Path, config_dir: Path, services: ProcessServices, **settings: object
) -> UnifiedSessionContext:
    (config_dir / "config.toml").write_text(
        tomli_w.dumps({**get_base_config(), "strict_config": True, **settings}),
        encoding="utf-8",
    )
    process = HarnessProcess(HarnessFilesManager(sources=("user",)), services=services)
    return await process.build_unified_session_context(
        SessionOptions(cwd=str(tmp_path), auto_approve=True)
    )


async def _session(
    tmp_path: Path,
    config_dir: Path,
    services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    model: _Model,
    *,
    keep: bool = True,
) -> _Session:
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    monkeypatch.setattr(
        "mistralai_vibe_local_harness.vibe._local_actions.execute_completion", model
    )
    storage_root = tmp_path / "sessions"
    context = replace(
        await _context(tmp_path, config_dir, services, keep_timed_out_commands=keep),
        storage_root=str(storage_root),
    )

    async def build_context(*_: object, **__: object) -> UnifiedSessionContext:
        return context

    host = adapt_harness_host(
        create_harness_host(),
        build_context,
        session_hosts=NO_SESSION_HOSTS,
        session_leases=SharedSessionLeases(),
        listed_rows=ListedRows(),
    )
    started = await host.start(
        SessionStartParams(
            agent_config=SessionOptions(cwd=str(tmp_path), auto_approve=True),
            history_limit=100,
        )
    )
    return _Session(host, started.backend, storage_root)


async def test_the_setting_is_off_by_default_and_changes_nothing_then(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")

    async def derive(**settings: object) -> tuple[bool, str]:
        context = await _context(tmp_path, config_dir, process_services, **settings)
        derived = context.derive(UnifiedSessionSettings())
        return (
            derived.adapter_config.keep_timed_out_commands,
            derived.core_config.system_instructions,
        )

    default_keeps, default_prompt = await derive()
    off_keeps, off_prompt = await derive(keep_timed_out_commands=False)
    on_keeps, on_prompt = await derive(keep_timed_out_commands=True)
    without_processes, _ = await derive(
        keep_timed_out_commands=True, enable_background_processes=False
    )

    assert (default_keeps, off_keeps, on_keeps, without_processes) == (
        False,
        False,
        True,
        False,
    )
    assert default_prompt == off_prompt
    heading = "## Commands that outlive their call"
    assert heading not in default_prompt
    assert heading in on_prompt


async def test_off_a_timed_out_command_is_stopped(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
) -> None:
    model = _Model((
        "bash",
        {"command": "echo $$ > pid; sleep 60", "timeout_seconds": 1},
    ))
    session = await _session(
        tmp_path, config_dir, process_services, monkeypatch, model, keep=False
    )
    try:
        await session.run_turn()

        assert "timed out after 1s and was stopped" in model.inputs[1]
        assert session.processes() == []
        assert not _is_running(int((tmp_path / "pid").read_text()))
    finally:
        await session.host.shutdown()


async def test_a_timed_out_command_goes_on_and_wait_returns_at_its_end(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
) -> None:
    """The model gets the partial output, waits for the end and reads the rest."""

    def read_the_rest(model_input: str) -> _Call:
        identifier = json.dumps(_process_id(model_input))
        code = (
            "async function main() {"
            f" return tools.process.output({{processId: {identifier}}}); }}"
        )
        return "run_typescript", {"code": code}

    command = "echo before; sleep 4; echo after; exit 7"
    model = _Model(
        ("bash", {"command": command, "timeout_seconds": 1}),
        ("wait", {"timeout_ms": 50_000}),
        read_the_rest,
    )
    session = await _session(tmp_path, config_dir, process_services, monkeypatch, model)
    try:
        started = time.monotonic()
        await session.run_turn()

        assert time.monotonic() - started < 25
        assert "before" in model.inputs[1]
        assert "after 1s and was not stopped" in model.inputs[1]
        assert "input_available" in model.inputs[2]
        # What was already sent is sent again unchanged.
        assert model.inputs[2].startswith(model.inputs[1][:-1])
        assert "after\\\\n" in model.inputs[3] or "after\\n" in model.inputs[3]
        [process] = session.processes()
        assert (process.status, process.exit_code) == ("completed", 7)
        assert process.command == command
    finally:
        await session.host.shutdown()


async def test_a_rewind_past_its_bash_call_drops_a_kept_command(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
) -> None:
    model = _Model(("bash", {"command": "sleep 60", "timeout_seconds": 1}))
    session = await _session(tmp_path, config_dir, process_services, monkeypatch, model)
    try:
        await session.run_turn()

        processes = session.processes()
        entries = session.public_entries()
        [call] = [i for i, entry in enumerate(entries) if entry["type"] == "effect"]
        assert processes_started_before(processes, entries, call) == []
        assert processes_started_before(processes, entries, call + 1) == processes
    finally:
        await session.host.shutdown()


@pytest.mark.parametrize("redirect", ["", " > log 2>&1"])
async def test_what_a_command_leaves_running_does_not_block_and_ends_with_the_session(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
    redirect: str,
) -> None:
    child = "sh -c 'sleep 60 & echo $! > grandchild; wait'"
    model = _Model((
        "bash",
        {
            "command": f"nohup {child}{redirect} & echo $! > child; echo started",
            "timeout_seconds": 30,
        },
    ))
    session = await _session(tmp_path, config_dir, process_services, monkeypatch, model)
    started = time.monotonic()
    try:
        await session.run_turn()

        assert time.monotonic() - started < 20
        assert "what it started still runs" in model.inputs[1]
        pids = [int((tmp_path / name).read_text()) for name in ("child", "grandchild")]
        assert all(map(_is_running, pids))
    finally:
        await session.host.shutdown()

    assert not any(map(_is_running, pids))
    [process] = session.processes()
    assert process.status == "stopped"


async def test_past_the_limit_a_command_is_stopped(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
) -> None:
    monkeypatch.setattr(_runtime, "MAX_KEPT_COMMANDS", 1)
    call = ("bash", {"command": "echo $$ >> pids; sleep 60", "timeout_seconds": 1})
    model = _Model(call, call)
    session = await _session(tmp_path, config_dir, process_services, monkeypatch, model)
    try:
        await session.run_turn()

        first, second = map(int, (tmp_path / "pids").read_text().split())
        assert "could not go on in the background" in model.inputs[2]
        assert _is_running(first)
        assert not _is_running(second)
        assert len(session.processes()) == 1
    finally:
        await session.host.shutdown()


async def test_an_interrupted_turn_kills_the_command_it_waits_for(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
) -> None:
    pids = tmp_path / "pids"
    model = _Model((
        "bash",
        {"command": "sleep 60 & echo $$ $! > pids; wait", "timeout_seconds": 60},
    ))
    session = await _session(tmp_path, config_dir, process_services, monkeypatch, model)
    try:
        turn_id = await session.start_turn()
        await _until(lambda: pids.exists() and pids.read_text().endswith("\n"))

        interrupted = await session.backend.interrupt_turn(
            TurnInterruptParams(
                session_id=session.backend.session_id, expected_turn_id=turn_id
            )
        )
        if interrupted.after_response is not None:
            interrupted.after_response()

        await _until(
            lambda: not any(_is_running(int(pid)) for pid in pids.read_text().split())
        )
        assert session.processes() == []
    finally:
        await session.host.shutdown()


async def test_a_command_cancelled_while_it_is_being_kept_is_stopped(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
) -> None:
    recording = asyncio.Event()
    record = _runtime.DurableSessionRuntime._record_kept_command

    async def slow_record(self: Any, process: ManagedProcessV1) -> bool:
        recorded = await record(self, process)
        recording.set()
        await asyncio.sleep(1)
        return recorded

    monkeypatch.setattr(
        _runtime.DurableSessionRuntime, "_record_kept_command", slow_record
    )
    model = _Model((
        "bash",
        {"command": "echo $$ > pid; sleep 60", "timeout_seconds": 1},
    ))
    session = await _session(tmp_path, config_dir, process_services, monkeypatch, model)
    try:
        turn_id = await session.start_turn()
        async with asyncio.timeout(15):
            await recording.wait()

        interrupted = await session.backend.interrupt_turn(
            TurnInterruptParams(
                session_id=session.backend.session_id, expected_turn_id=turn_id
            )
        )
        if interrupted.after_response is not None:
            interrupted.after_response()

        pid = int((tmp_path / "pid").read_text())
        await _until(lambda: not _is_running(pid))
        await _until(lambda: session.processes()[0].status == "stopped")
    finally:
        await session.host.shutdown()


async def test_the_file_encoding_setting_reaches_the_runtime(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")

    async def derive(**settings: object) -> bool:
        context = await _context(tmp_path, config_dir, process_services, **settings)
        derived = context.derive(UnifiedSessionSettings())
        return derived.adapter_config.keep_file_encoding

    assert await derive() is False
    assert await derive(keep_file_encoding=True) is True
