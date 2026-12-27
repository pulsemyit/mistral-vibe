"""When a model call is retried, for replies shorter and longer than the retry budget."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
import json
from types import SimpleNamespace

import httpx2
import pytest

pytest.importorskip("mistralai_vibe_local_harness.vibe")

from mistralai_vibe_local_harness.protocol import (
    RustCompletionResult,
    RustTextContentBlock,
    RustUserMessage,
)
from mistralai_vibe_local_harness.vibe import (
    LocalModelRoute,
    LocalRuntimeAdapterConfig,
    ProviderCredentialSnapshot,
)
from mistralai_vibe_local_harness.vibe.adapters import _retry
from mistralai_vibe_local_harness.vibe.adapters._provider_failure import (
    EmptyProviderResponse,
    UnusableToolCalls,
)
from mistralai_vibe_local_harness.vibe.adapters._retry import (
    ProviderAttempt,
    RetryNotices,
    call_with_retries,
)
from mistralai_vibe_local_harness.vibe.adapters.generic import (
    execute_generic_completion,
)
from mistralai_vibe_local_harness.vibe.adapters.mistral import (
    execute_mistral_completion,
)
from mistralai_vibe_local_harness.vibe.completion_profile import StreamStalledError

_BUDGET_S = 300.0
_LONG_REPLY_S = 42 * 60.0


class _Clock:
    """The awake time and the time asleep, moved by the test and by the waits."""

    def __init__(self) -> None:
        self.now = 1_000.0
        self.asleep = 0.0

    async def sleep(self, delay_s: float) -> None:
        self.now += delay_s


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(_retry, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(
        _retry,
        "asyncio",
        SimpleNamespace(sleep=clock.sleep, CancelledError=asyncio.CancelledError),
    )
    monkeypatch.setattr(_retry, "_seconds_asleep", lambda: clock.asleep)
    return clock


def _cut_off() -> Exception:
    return httpx2.RemoteProtocolError(
        "peer closed connection without sending complete message body "
        "(incomplete chunked read)"
    )


type _Attempt = Callable[[ProviderAttempt], Awaitable[str]]


class _Call:
    """A model call that plays ``steps``, repeating the last one, and counts attempts."""

    def __init__(self, *steps: _Attempt) -> None:
        self._steps = steps
        self.attempts = 0

    async def run(
        self, *, retry_long_replies: bool, budget_s: float = _BUDGET_S
    ) -> str:
        async def attempt(provider_attempt: ProviderAttempt) -> str:
            step = self._steps[min(self.attempts, len(self._steps) - 1)]
            self.attempts += 1
            return await step(provider_attempt)

        return await call_with_retries(
            attempt,
            max_elapsed_time_s=budget_s,
            max_time_with_sleep_s=86_400.0,
            notices=RetryNotices(None),
            retry_long_replies=retry_long_replies,
        )


def _reply(
    clock: _Clock,
    received_s: float,
    error: Exception | None = None,
    *,
    slept_s: float = 0.0,
) -> _Attempt:
    """A reply the provider accepted, received for ``received_s``, then ``error``."""

    async def attempt(provider_attempt: ProviderAttempt) -> str:
        provider_attempt.accept()
        clock.now += received_s
        clock.asleep += slept_s
        if error is not None:
            raise error
        return "answer"

    return attempt


def _refused_connection(clock: _Clock) -> _Attempt:
    async def attempt(_: ProviderAttempt) -> str:
        clock.now += 1.0
        raise httpx2.ConnectError("connection refused")

    return attempt


@pytest.mark.asyncio
async def test_a_long_reply_cut_off_is_not_retried_by_default(clock: _Clock) -> None:
    call = _Call(_reply(clock, _LONG_REPLY_S, _cut_off()), _reply(clock, 1.0))

    with pytest.raises(httpx2.RemoteProtocolError):
        await call.run(retry_long_replies=False)

    assert call.attempts == 1


@pytest.mark.asyncio
async def test_a_long_reply_cut_off_is_retried_with_the_setting(clock: _Clock) -> None:
    call = _Call(_reply(clock, _LONG_REPLY_S, _cut_off()), _reply(clock, 1.0))

    assert await call.run(retry_long_replies=True) == "answer"
    assert call.attempts == 2


@pytest.mark.asyncio
async def test_long_replies_cut_off_every_time_end_the_call(clock: _Clock) -> None:
    call = _Call(_reply(clock, _LONG_REPLY_S, _cut_off()))

    with pytest.raises(httpx2.RemoteProtocolError):
        await call.run(retry_long_replies=True)

    assert call.attempts == 3


@pytest.mark.asyncio
async def test_replies_just_under_the_budget_are_bounded_too(clock: _Clock) -> None:
    """Each reply fits the budget alone: only the time they take together ends the call."""
    call = _Call(_reply(clock, _BUDGET_S - 10.0, _cut_off()))

    with pytest.raises(httpx2.RemoteProtocolError):
        await call.run(retry_long_replies=True)

    assert call.attempts == 4


@pytest.mark.asyncio
async def test_an_outage_after_a_long_reply_gets_the_whole_budget(
    clock: _Clock,
) -> None:
    """*Prepare*: A long reply is cut off, then the provider refuses connections.
    *Do*: Run the call.
    *Assert*: It retries for about the budget, counted from the cut, then fails.
    """
    call = _Call(_reply(clock, _LONG_REPLY_S, _cut_off()), _refused_connection(clock))
    started = clock.now

    with pytest.raises(httpx2.ConnectError):
        await call.run(retry_long_replies=True)

    since_cut_s = clock.now - started - _LONG_REPLY_S
    assert _BUDGET_S - 32.0 <= since_cut_s <= _BUDGET_S + 1.0
    assert call.attempts > 3


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_long_replies", [False, True])
async def test_short_failures_are_retried_the_same_with_and_without_the_setting(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch, retry_long_replies: bool
) -> None:
    monkeypatch.setattr(_retry, "random", SimpleNamespace(uniform=lambda _a, _b: 0.5))
    call = _Call(*[_reply(clock, 0.0, _cut_off())] * 6, _reply(clock, 1.0))

    assert await call.run(retry_long_replies=retry_long_replies) == "answer"
    assert call.attempts == 7


@pytest.mark.asyncio
async def test_a_budget_of_zero_still_disables_retries(clock: _Clock) -> None:
    call = _Call(_reply(clock, _LONG_REPLY_S, _cut_off()), _reply(clock, 1.0))

    with pytest.raises(httpx2.RemoteProtocolError):
        await call.run(retry_long_replies=True, budget_s=0.0)

    assert call.attempts == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_long_replies", [False, True])
@pytest.mark.parametrize(
    ("error", "attempts"),
    [
        (StreamStalledError("first_output", 1.0), 2),
        (UnusableToolCalls("no name"), 2),
        (EmptyProviderResponse("empty"), 3),
    ],
    ids=["stalled", "unusable-tool-calls", "empty"],
)
async def test_other_limits_are_unchanged(
    clock: _Clock, error: Exception, attempts: int, retry_long_replies: bool
) -> None:
    call = _Call(_reply(clock, 1.0, error))

    with pytest.raises(type(error)):
        await call.run(retry_long_replies=retry_long_replies)

    assert call.attempts == attempts


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_long_replies", [False, True])
async def test_a_sleep_restarts_the_budget(
    clock: _Clock, retry_long_replies: bool
) -> None:
    """*Prepare*: Five long replies, each cut off by a sleep of the machine.
    *Do*: Run the call, with and without the setting.
    *Assert*: Every sleep restarts the budget, so the call reaches its answer
      without spending the retries kept for long replies.
    """
    cut_by_sleep = _reply(clock, _LONG_REPLY_S, _cut_off(), slept_s=60.0)
    call = _Call(*[cut_by_sleep] * 5, _reply(clock, 1.0))

    assert await call.run(retry_long_replies=retry_long_replies) == "answer"
    assert call.attempts == 6


@asynccontextmanager
async def _server_that_cuts_the_first_reply() -> AsyncIterator[tuple[str, list[int]]]:
    """A chat completions endpoint that closes its first stream part way through."""
    requests: list[int] = []

    def event(delta: dict[str, str], finish: str | None = None) -> bytes:
        chunk = {
            "id": "1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        if finish is not None:
            chunk["usage"] = {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
            }
        data = f"data: {json.dumps(chunk)}\n\n".encode()
        return f"{len(data):x}\r\n".encode() + data + b"\r\n"

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = await reader.readuntil(b"\r\n\r\n")
        length = next(
            int(line.split(b":")[1])
            for line in head.split(b"\r\n")
            if line.lower().startswith(b"content-length")
        )
        await reader.readexactly(length)
        requests.append(length)
        writer.write(
            b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n"
            b"transfer-encoding: chunked\r\nconnection: close\r\n\r\n"
        )
        writer.write(event({"role": "assistant", "content": "hello"}))
        if len(requests) > 1:
            writer.write(event({"content": " again"}, "stop"))
            done = b"data: [DONE]\n\n"
            writer.write(f"{len(done):x}\r\n".encode() + done + b"\r\n0\r\n\r\n")
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    try:
        port = server.sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}/v1", requests
    finally:
        server.close()


async def _complete(
    clock: _Clock, backend: str, base_url: str, *, retry_long_replies: bool
) -> RustCompletionResult:
    async def receive_slowly(_: object) -> None:
        clock.now += _LONG_REPLY_S

    execute = (
        execute_mistral_completion
        if backend == "mistral"
        else execute_generic_completion
    )
    return await execute(
        [RustUserMessage(content=[RustTextContentBlock(text="hi")])],
        [],
        LocalRuntimeAdapterConfig(
            provider="test",
            backend=backend,
            base_url=base_url,
            retry_long_replies=retry_long_replies,
        ),
        ProviderCredentialSnapshot(token="key", headers={}, revision="1"),
        LocalModelRoute(model="m"),
        on_delta=receive_slowly,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["mistral", "generic"])
async def test_a_connection_dropped_late_in_a_stream(
    clock: _Clock, backend: str
) -> None:
    """*Prepare*: A server that drops its first stream after 42 minutes.
    *Do*: Run a completion without the setting, then with it.
    *Assert*: Without it the drop fails the call; with it a second request answers.
    """
    async with _server_that_cuts_the_first_reply() as (base_url, requests):
        with pytest.raises(httpx2.RemoteProtocolError, match="incomplete chunked read"):
            await _complete(clock, backend, base_url, retry_long_replies=False)
        assert len(requests) == 1

    async with _server_that_cuts_the_first_reply() as (base_url, requests):
        result = await _complete(clock, backend, base_url, retry_long_replies=True)
        assert len(requests) == 2

    assert result.parts == [RustTextContentBlock(text="hello again")]
