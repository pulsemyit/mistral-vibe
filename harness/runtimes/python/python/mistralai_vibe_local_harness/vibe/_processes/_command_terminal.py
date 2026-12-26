"""A bash command that already runs, as a terminal the process manager can own."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable
import contextlib
import subprocess
import threading
import time
from typing import cast

from mistralai_vibe_local_harness.vibe._processes._backend import PtyBackend
from mistralai_vibe_local_harness.vibe._sandbox_helper import (
    ProcessTree,
    ShellProcess,
    read_process_table,
)

MAX_BUFFERED_BYTES = 1024 * 1024
"""Output held for the manager's reader; past it the command's pipe is not read,
so a command that prints faster than its output is stored waits."""
_ZOMBIE_CHECK_SECONDS = 1.0
_DETACHED_WRITER_GRACE_SECONDS = 1.0


class _Root:
    """What ``ProcessTree`` uses of a ``Popen``, for a command asyncio watches."""

    def __init__(self, process: ShellProcess) -> None:
        self._process = process
        self.pid = process.pid

    def poll(self) -> int | None:
        return self._process.returncode


class _CommandTree(ProcessTree):
    """The command's process group, gone for good once found empty.

    The shell is reaped as soon as it exits, so once its group is empty the
    group's id can go to an unrelated process: it is never signalled again.
    """

    def __init__(self, process: ShellProcess) -> None:
        super().__init__(cast("subprocess.Popen[bytes]", _Root(process)))
        self._gone = False
        self._zombies_checked_at = float("-inf")

    def group_is_alive(self) -> bool:
        if self._gone:
            return False
        exited = self.process.poll() is not None
        if super().group_is_alive() and not (exited and self._holds_only_zombies()):
            return True
        # Until its exit code is known, the shell counts as running.
        self._gone = exited
        return not exited

    def _holds_only_zombies(self) -> bool:
        # Some containers have an init that never reaps: what the shell left
        # with ``&`` then stays in the group after it exited.
        now = time.monotonic()
        if now - self._zombies_checked_at < _ZOMBIE_CHECK_SECONDS:
            return False
        self._zombies_checked_at = now
        table = read_process_table()
        return bool(table) and not any(
            group == self.process.pid and not exited
            for _, group, exited in table.values()
        )


class CommandTerminal:
    """Implements ``ManagedTerminal`` over a command's pipes.

    The event loop reads the pipes and hands the output over with ``feed``;
    the manager's reader thread takes it with ``read``. The command has no
    input, so ``write`` always fails.
    """

    def __init__(self, process: ShellProcess) -> None:
        self._process = process
        self.tree = _CommandTree(process)
        self._loop = asyncio.get_running_loop()
        self._chunks: deque[bytes] = deque()
        self._buffered = 0
        self._changed = threading.Condition()
        self._room = asyncio.Event()
        self._room.set()
        self._output_ended = False
        self._closed = False
        self._quiet_since: float | None = None
        self.pumps: asyncio.Future[None] | None = None
        """What reads the pipes; cancelled when the terminal closes."""

    async def feed(self, data: bytes) -> None:
        with self._changed:
            if self._closed:
                return
            self._chunks.append(data)
            self._buffered += len(data)
            full = self._buffered >= MAX_BUFFERED_BYTES
            if full:
                self._room.clear()
            self._changed.notify_all()
        if full:
            await self._room.wait()

    def end_output(self) -> None:
        with self._changed:
            self._output_ended = True
            self._changed.notify_all()

    @property
    def pid(self) -> int:
        return self._process.pid

    @property
    def pty_backend(self) -> PtyBackend:
        # It has pipes, not a pseudo-terminal, but the journal only knows this
        # name for a process of a POSIX host.
        return "posix"

    @property
    def returncode(self) -> int | None:
        return self._process.returncode

    def poll(self) -> int | None:
        return self._process.returncode

    def wait(self, timeout: float | None = None) -> int | None:
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.poll() is None:
            if deadline is not None and time.monotonic() >= deadline:
                break
            time.sleep(0.02)
        return self.poll()

    def group_is_alive(self) -> bool:
        return self.tree.group_is_alive()

    def wait_for_group_exit(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while self.group_is_alive():
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)
        return True

    def wait_readable(self, timeout_seconds: float) -> bool:
        with self._changed:
            if not self._chunks and not (
                self._output_ended and self.poll() is not None
            ):
                self._changed.wait(timeout_seconds)
            if self._chunks or self._output_ended:
                return True
        self._end_output_of_detached_writer()
        return False

    def _end_output_of_detached_writer(self) -> None:
        # A process that left the group, such as a server started with
        # ``setsid``, may hold the output open for good. It is not this
        # command's any more, so the output ends without it.
        if self.poll() is None or self.group_is_alive():
            self._quiet_since = None
            return
        now = time.monotonic()
        if self._quiet_since is None:
            self._quiet_since = now
        elif now - self._quiet_since >= _DETACHED_WRITER_GRACE_SECONDS:
            self.end_output()

    def read(self, size: int) -> bytes:
        with self._changed:
            if not self._chunks:
                return b""
            data = self._chunks.popleft()
            if len(data) > size:
                self._chunks.appendleft(data[size:])
                data = data[:size]
            self._buffered -= len(data)
            resume = self._buffered < MAX_BUFFERED_BYTES
        if resume:
            self._on_loop(self._room.set)
        return data

    def write(self, data: bytes) -> int:
        raise EOFError("a command kept from bash has no input")

    def close(self) -> None:
        with self._changed:
            if self._closed:
                return
            self._closed = True
            self._output_ended = True
            self._changed.notify_all()
        self._on_loop(self._stop_pumps)

    def _stop_pumps(self) -> None:
        self._room.set()
        if self.pumps is not None:
            self.pumps.cancel()

    def _on_loop(self, call: Callable[[], None]) -> None:
        with contextlib.suppress(RuntimeError):  # the loop closed meanwhile
            self._loop.call_soon_threadsafe(call)


__all__ = ["CommandTerminal"]
