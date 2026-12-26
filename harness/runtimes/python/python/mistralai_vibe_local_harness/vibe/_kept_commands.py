"""Runs a bash command that may outlive its call as a background process.

A Session opts in (``LocalRuntimeAdapterConfig.keep_timed_out_commands``).
A command still running at its timeout, or what a command left running with
``&``, is then handed to the Session's process manager instead of being
killed. Without the opt-in, ``_sandbox_helper.collect_bash`` runs the command.
"""

from __future__ import annotations

import asyncio
import codecs
from collections.abc import Awaitable, Callable
import contextlib
from typing import Any

from mistralai_vibe_local_harness.protocol import RustRuntimeBuiltinToolCallAction
from mistralai_vibe_local_harness.vibe import _sandbox_helper
from mistralai_vibe_local_harness.vibe._processes._command_terminal import (
    CommandTerminal,
)

MAX_KEPT_COMMANDS = 8
"""Commands of one Session kept running at once; one more is stopped at its timeout."""
KEPT_COMMAND_ACTION_PREFIX = "kept-command:"
"""Starts the ``start_action_id`` of a process kept from a bash call. The rest is
the bash Action's id: the journal takes a bare Action id for a ``process.start``."""

LEFTOVER_GRACE_SECONDS = 1.0
"""How long a command that exited gets to finish its output and for what it
started to end, before the call returns without them."""

type KeepCommand = Callable[[str, CommandTerminal], Awaitable[str | None]]
"""Makes a running command a background process of the Session and returns its
process ID, or None when the Session cannot keep it. Cancelled, it stops the
command before it raises."""
type CommandKeeper = Callable[
    [RustRuntimeBuiltinToolCallAction, str, CommandTerminal], Awaitable[str | None]
]
"""``KeepCommand`` for the bash Action given first."""


class _Output:
    """One command's output: captured for the result, then fed to a terminal."""

    def __init__(self, encoding: str, on_output: Callable[[str], None] | None) -> None:
        self.stdout = _sandbox_helper._OutputCapture("stdout")
        self.stderr = _sandbox_helper._OutputCapture("stderr")
        self.kept_by: CommandTerminal | None = None
        self._encoding = encoding
        self._joined = (
            None if on_output is None else _sandbox_helper._JoinedOutput(on_output)
        )

    async def read(self, process: _sandbox_helper.ShellProcess) -> None:
        joined = self._joined
        await asyncio.gather(
            self._pump(process.stdout, self.stdout, joined and joined.stdout),
            self._pump(process.stderr, self.stderr, joined and joined.stderr),
        )
        if self.kept_by is not None:
            self.kept_by.end_output()

    async def _pump(
        self,
        reader: asyncio.StreamReader | None,
        capture: _sandbox_helper._OutputCapture,
        show: Callable[[str], None] | None,
    ) -> None:
        if reader is None:
            return
        decoder = codecs.getincrementaldecoder(self._encoding)(errors="replace")
        while chunk := await reader.read(65_536):
            if self.kept_by is not None:
                await self.kept_by.feed(chunk)
                continue
            capture.feed(chunk)
            if show is not None and (text := decoder.decode(chunk)):
                show(text)
        if (
            show is not None
            and self.kept_by is None
            and (text := decoder.decode(b"", final=True))
        ):
            show(text)


async def collect_or_keep(
    process: _sandbox_helper.ShellProcess,
    *,
    command: str,
    timeout_seconds: int,
    keep: KeepCommand,
    output_encoding: str = "utf-8",
    timeout_advice: str = "",
    on_output: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """``_sandbox_helper.collect_bash`` that offers what still runs to ``keep``.

    The call ends when the shell exits, not when its output closes: what the
    command started with ``&`` and still runs ``LEFTOVER_GRACE_SECONDS`` later
    is kept too. The result's note names the process and says how to follow it.
    What ``keep`` refuses is killed, and so is everything on a cancellation.
    """
    output = _Output(output_encoding, on_output)
    terminal = CommandTerminal(process)
    exited = asyncio.ensure_future(_wait_for_exit(process))
    pumps = asyncio.ensure_future(output.read(process))
    terminal.pumps = pumps
    process_id: str | None = None
    try:
        await asyncio.wait({exited}, timeout=timeout_seconds)
        timed_out = not exited.done()
        if not timed_out:
            exited.result()
            await asyncio.wait({pumps}, timeout=LEFTOVER_GRACE_SECONDS)
        still_runs = timed_out or await _outlives_grace(terminal)
        if still_runs:
            output.kept_by = terminal
            process_id = await keep(command, terminal)
            if process_id is None:
                output.kept_by = None
                while held := terminal.read(65_536):
                    output.stdout.feed(held)
                await _sandbox_helper.kill(process)
                await asyncio.wait({pumps}, timeout=LEFTOVER_GRACE_SECONDS)
        stderr = output.stderr.render(output_encoding)
        note = _note(
            process_id,
            timed_out=timed_out,
            still_runs=still_runs,
            output_open=not pumps.done(),
            timeout_seconds=timeout_seconds,
            timeout_advice=timeout_advice,
        )
        returncode = None if timed_out else process.returncode
        return {
            "command": command,
            "stdout": output.stdout.render(output_encoding),
            "stderr": f"{stderr}\n[{note}]" if note else stderr,
            "returncode": -1 if returncode is None else returncode,
            "was_truncated": output.stdout.truncated or output.stderr.truncated,
            "timed_out": timed_out,
        }
    finally:
        unfinished: list[asyncio.Future[Any]] = [exited]
        if process_id is None:
            await _sandbox_helper.kill(process)
            unfinished.append(pumps)
        for task in unfinished:
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task


async def _wait_for_exit(process: _sandbox_helper.ShellProcess) -> None:
    # Up to Python 3.13 an asyncio process's ``wait`` also waits for its output
    # pipes, which what the command left running may hold open.
    waiter = asyncio.ensure_future(process.wait())
    try:
        while process.returncode is None and not waiter.done():
            await asyncio.wait({waiter}, timeout=0.2)
        if waiter.done():
            waiter.result()
    finally:
        waiter.cancel()


async def _outlives_grace(terminal: CommandTerminal) -> bool:
    """Whether a process of an exited command's group is there to stay."""
    deadline = asyncio.get_running_loop().time() + LEFTOVER_GRACE_SECONDS
    while await asyncio.to_thread(terminal.group_is_alive):
        if asyncio.get_running_loop().time() >= deadline:
            return True
        await asyncio.sleep(0.05)
    return False


def _note(
    process_id: str | None,
    *,
    timed_out: bool,
    still_runs: bool,
    output_open: bool,
    timeout_seconds: int,
    timeout_advice: str,
) -> str | None:
    if process_id is not None:
        subject = (
            f"The command still runs after {timeout_seconds}s and was not stopped:"
            " it goes on"
            if timed_out
            else "The command exited, but what it started still runs: it goes on"
        )
        argument = f'{{processId: "{process_id}"}}'
        return (
            f"{subject} as background process `{process_id}`. The output above is"
            " what it printed until now. Read what it prints next with"
            f" `tools.process.output({argument})`, and stop it with"
            f" `tools.process.stop({argument})`. Do not start it again. When you"
            " have nothing else to do until it ends, call `wait`, which returns as"
            " soon as it ends, instead of sleeping. It is stopped when the session"
            " ends."
        )
    refused = (
        " It could not go on in the background, where at most"
        f" {MAX_KEPT_COMMANDS} commands run at once."
    )
    if timed_out:
        advice = f" {timeout_advice}" if timeout_advice else ""
        return (
            f"The command timed out after {timeout_seconds}s and was stopped."
            f" The output above is what it printed until then.{refused}{advice}"
        )
    if still_runs:
        return f"The command exited, and what it left running was stopped.{refused}"
    if output_open:
        return (
            "The command exited, but a process that it detached still holds its"
            " output and was not stopped. What that process prints from now on is"
            " not read: send its output to a file."
        )
    return None


__all__ = [
    "KEPT_COMMAND_ACTION_PREFIX",
    "MAX_KEPT_COMMANDS",
    "CommandKeeper",
    "KeepCommand",
    "collect_or_keep",
]
