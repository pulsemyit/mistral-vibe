"""When a model call is retried, for replies shorter and longer than the retry budget."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
import errno
import json
import logging
import socket
import ssl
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
    ProviderRetry,
)
from mistralai_vibe_local_harness.vibe.adapters import _retry
from mistralai_vibe_local_harness.vibe.adapters._provider_failure import (
    EmptyProviderResponse,
    UnusableToolCalls,
    read_provider_failure,
)
from mistralai_vibe_local_harness.vibe.adapters._retry import (
    NETWORK_WAIT_DETAIL,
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
_OUTAGE_S = 15 * 60.0
_OUTAGE_WAIT_S = 30 * 60.0


class _Clock:
    """The awake time and the time asleep, moved by the test and by the waits."""

    def __init__(self) -> None:
        self.now = 1_000.0
        self.asleep = 0.0
        self.after_sleep: Callable[[], Awaitable[None]] | None = None

    async def sleep(self, delay_s: float) -> None:
        self.now += delay_s
        if self.after_sleep is not None:
            await self.after_sleep()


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
        self.notices: list[ProviderRetry] = []

    async def run(
        self,
        *,
        retry_long_replies: bool = False,
        budget_s: float = _BUDGET_S,
        network_outage_wait_s: float = 0.0,
    ) -> str:
        async def notice(retry: ProviderRetry | None) -> None:
            if retry is not None:
                self.notices.append(retry)

        async def attempt(provider_attempt: ProviderAttempt) -> str:
            step = self._steps[min(self.attempts, len(self._steps) - 1)]
            self.attempts += 1
            return await step(provider_attempt)

        return await call_with_retries(
            attempt,
            max_elapsed_time_s=budget_s,
            max_time_with_sleep_s=86_400.0,
            notices=RetryNotices(notice),
            retry_long_replies=retry_long_replies,
            network_outage_wait_s=network_outage_wait_s,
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
async def _server(
    *, cut_replies: int, port: int = 0
) -> AsyncIterator[tuple[str, list[int]]]:
    """A chat completions endpoint that closes its first streams part way through."""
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
        if len(requests) > cut_replies:
            writer.write(event({"content": " again"}, "stop"))
            done = b"data: [DONE]\n\n"
            writer.write(f"{len(done):x}\r\n".encode() + done + b"\r\n0\r\n\r\n")
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", port)
    try:
        port = server.sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}/v1", requests
    finally:
        server.close()


async def _complete(
    clock: _Clock,
    backend: str,
    base_url: str,
    *,
    retry_long_replies: bool = False,
    network_outage_wait_s: float = 0.0,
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
            network_outage_wait_s=network_outage_wait_s,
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
    async with _server(cut_replies=1) as (base_url, requests):
        with pytest.raises(httpx2.RemoteProtocolError, match="incomplete chunked read"):
            await _complete(clock, backend, base_url, retry_long_replies=False)
        assert len(requests) == 1

    async with _server(cut_replies=1) as (base_url, requests):
        result = await _complete(clock, backend, base_url, retry_long_replies=True)
        assert len(requests) == 2

    assert result.parts == [RustTextContentBlock(text="hello again")]


def _connect_error(*system_errors: OSError) -> httpx2.ConnectError:
    """A failed connection as HTTPX2 raises it: the system's errors are at the chain's end."""
    cause: BaseException = (
        system_errors[0]
        if len(system_errors) == 1
        else ExceptionGroup("multiple connection attempts failed", system_errors)
    )
    all_failed = OSError("All connection attempts failed")
    all_failed.__cause__ = cause
    error = httpx2.ConnectError("All connection attempts failed")
    error.__cause__ = all_failed
    return error


def _no_name() -> httpx2.ConnectError:
    return _connect_error(
        socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")
    )


def _outage(clock: _Clock, *, until_s: float) -> _Attempt:
    """No name resolves before ``until_s`` on the clock; then the provider answers."""

    async def attempt(provider_attempt: ProviderAttempt) -> str:
        if clock.now < until_s:
            raise _no_name()
        provider_attempt.accept()
        return "answer"

    return attempt


@pytest.mark.parametrize(
    ("error", "unconnected"),
    [
        (_no_name(), True),
        (_connect_error(OSError(errno.ECONNREFUSED, "refused")), True),
        (_connect_error(OSError(errno.ENETUNREACH, "unreachable")), True),
        (_connect_error(OSError(errno.ETIMEDOUT, "timed out")), True),
        (
            _connect_error(
                OSError(errno.ENETUNREACH, "IPv6"), OSError(errno.ECONNREFUSED, "IPv4")
            ),
            True,
        ),
        (
            _connect_error(
                OSError(errno.ENETUNREACH, "IPv6"), OSError(errno.EACCES, "IPv4")
            ),
            False,
        ),
        (_connect_error(ssl.SSLError(1, "handshake failure")), False),
        (httpx2.ConnectError("no cause"), False),
        (_cut_off(), False),
        (StreamStalledError("first_output", 1.0), False),
    ],
    ids=[
        "name",
        "refused",
        "unreachable",
        "timed-out",
        "every-address",
        "one-address-denied",
        "tls",
        "no-cause",
        "cut-off",
        "stalled",
    ],
)
def test_only_a_connection_never_made_counts_as_unconnected(
    error: Exception, unconnected: bool
) -> None:
    assert read_provider_failure(error).unconnected is unconnected


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_long_replies", [False, True])
async def test_an_outage_after_a_stall_is_waited_out(
    clock: _Clock, retry_long_replies: bool
) -> None:
    """*Prepare*: A stall that takes the whole default budget, then no name lookup for 15 min.
    *Do*: Run the call with the outage wait.
    *Assert*: The stall did not spend the wait, so the call reaches its answer.
    """
    stall = _reply(clock, _BUDGET_S, StreamStalledError("first_output", _BUDGET_S))
    back_at = clock.now + _BUDGET_S + _OUTAGE_S
    call = _Call(stall, _outage(clock, until_s=back_at))

    answer = await call.run(
        retry_long_replies=retry_long_replies, network_outage_wait_s=_OUTAGE_WAIT_S
    )

    assert answer == "answer"
    assert back_at <= clock.now <= back_at + 31.0


@pytest.mark.asyncio
async def test_without_the_setting_an_outage_after_a_stall_ends_the_call(
    clock: _Clock,
) -> None:
    stall = _reply(clock, _BUDGET_S, StreamStalledError("first_output", _BUDGET_S))
    call = _Call(stall, _outage(clock, until_s=clock.now + _BUDGET_S + _OUTAGE_S))

    with pytest.raises(httpx2.ConnectError):
        await call.run()

    assert call.attempts == 2


@pytest.mark.asyncio
async def test_without_the_setting_an_outage_keeps_the_default_budget(
    clock: _Clock,
) -> None:
    started = clock.now
    call = _Call(_outage(clock, until_s=started + _OUTAGE_S))

    with pytest.raises(httpx2.ConnectError):
        await call.run()

    assert _BUDGET_S - 31.0 <= clock.now - started <= _BUDGET_S
    assert {notice.detail for notice in call.notices} == {"ConnectError"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("wait_s", "bound_s"),
    [(_OUTAGE_WAIT_S, _OUTAGE_WAIT_S), (10.0, _BUDGET_S)],
    ids=["longer", "never-below-the-default"],
)
async def test_the_wait_for_the_network_is_bounded(
    clock: _Clock, wait_s: float, bound_s: float
) -> None:
    started = clock.now
    call = _Call(_refused_by_the_system(clock))

    with pytest.raises(httpx2.ConnectError):
        await call.run(network_outage_wait_s=wait_s)

    assert bound_s - 31.0 <= clock.now - started <= bound_s + 2.0


def _refused_by_the_system(clock: _Clock) -> _Attempt:
    async def attempt(_: ProviderAttempt) -> str:
        clock.now += 1.0
        raise _connect_error(OSError(errno.ECONNREFUSED, "refused"))

    return attempt


@pytest.mark.asyncio
async def test_a_budget_of_zero_disables_the_outage_wait_too(clock: _Clock) -> None:
    call = _Call(_refused_by_the_system(clock))

    with pytest.raises(httpx2.ConnectError):
        await call.run(budget_s=0.0, network_outage_wait_s=_OUTAGE_WAIT_S)

    assert call.attempts == 1


@pytest.mark.asyncio
async def test_a_failure_after_an_outage_keeps_its_own_budget(clock: _Clock) -> None:
    """*Prepare*: A 15 min outage, then replies the provider starts and cuts off at once.
    *Do*: Run the call with the outage wait.
    *Assert*: The cut-off replies get the default budget, no less and no more.
    """
    back_at = clock.now + _OUTAGE_S

    async def attempt(provider_attempt: ProviderAttempt) -> str:
        if clock.now < back_at:
            raise _no_name()
        provider_attempt.accept()
        raise _cut_off()

    with pytest.raises(httpx2.RemoteProtocolError):
        await _Call(attempt).run(network_outage_wait_s=_OUTAGE_WAIT_S)

    assert _BUDGET_S - 31.0 <= clock.now - back_at <= _BUDGET_S + 31.0


@pytest.mark.asyncio
async def test_the_outage_wait_leaves_started_replies_and_refusals_alone(
    clock: _Clock,
) -> None:
    cut_off = _Call(_reply(clock, _LONG_REPLY_S, _cut_off()), _reply(clock, 1.0))
    with pytest.raises(httpx2.RemoteProtocolError):
        await cut_off.run(network_outage_wait_s=_OUTAGE_WAIT_S)
    assert cut_off.attempts == 1

    request = httpx2.Request("POST", "http://provider.test")
    refusal = httpx2.HTTPStatusError(
        "unauthorized", request=request, response=httpx2.Response(401, request=request)
    )

    async def refuse(_: ProviderAttempt) -> str:
        raise refusal

    refused = _Call(_refused_by_the_system(clock), refuse)
    with pytest.raises(httpx2.HTTPStatusError):
        await refused.run(network_outage_wait_s=_OUTAGE_WAIT_S)
    assert refused.attempts == 2


@pytest.mark.asyncio
async def test_long_replies_and_outages_in_the_same_call(clock: _Clock) -> None:
    """*Prepare*: A long reply cut off, an outage of 15 min, and the same again.
    *Do*: Run the call with both settings.
    *Assert*: The outages cost none of the retries kept for long replies.
    """
    cut_off = _reply(clock, _LONG_REPLY_S, _cut_off())
    steps: list[_Attempt] = []
    for _ in range(2):
        steps += [cut_off, *[_refused_by_the_system(clock)] * 35]
    call = _Call(*steps, _reply(clock, 1.0))

    answer = await call.run(
        retry_long_replies=True, network_outage_wait_s=2 * _OUTAGE_WAIT_S
    )

    assert answer == "answer"
    assert call.attempts == len(steps) + 1


@pytest.mark.asyncio
async def test_a_sleep_restarts_the_outage_wait(clock: _Clock) -> None:
    async def slept_through(_: ProviderAttempt) -> str:
        clock.asleep += 60.0
        raise _no_name()

    refused = _refused_by_the_system(clock)
    call = _Call(*[refused] * 40, slept_through, *[refused] * 40, _reply(clock, 1.0))

    assert await call.run(network_outage_wait_s=_OUTAGE_WAIT_S) == "answer"
    assert clock.now - 1_000.0 > _OUTAGE_WAIT_S


@pytest.mark.asyncio
async def test_the_wait_is_shown_each_time_and_logged_once(
    clock: _Clock, caplog: pytest.LogCaptureFixture
) -> None:
    call = _Call(_outage(clock, until_s=clock.now + _OUTAGE_S))

    with caplog.at_level(logging.INFO, logger=_retry.__name__):
        await call.run(network_outage_wait_s=_OUTAGE_WAIT_S)

    assert len(call.notices) == call.attempts - 1 > 10
    assert {(notice.category, notice.detail) for notice in call.notices} == {
        ("connection", NETWORK_WAIT_DETAIL)
    }
    started, ended = [record.getMessage() for record in caplog.records]
    assert "waiting up to 1800s for the network" in started
    assert "Temporary failure in name resolution" not in ended
    assert ended.startswith("Reached the model provider again after ")


@pytest.mark.asyncio
async def test_a_wait_for_the_network_can_be_cancelled() -> None:
    """On the real clock: the wait ends at once, and no other attempt is made."""
    waiting = asyncio.Event()
    attempts = 0

    async def attempt(_: ProviderAttempt) -> str:
        nonlocal attempts
        attempts += 1
        raise _no_name()

    async def notice(_: ProviderRetry | None) -> None:
        waiting.set()

    call = asyncio.create_task(
        call_with_retries(
            attempt,
            max_elapsed_time_s=_BUDGET_S,
            max_time_with_sleep_s=86_400.0,
            notices=RetryNotices(notice),
            network_outage_wait_s=_OUTAGE_WAIT_S,
        )
    )
    await waiting.wait()
    call.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(call, timeout=0.4)
    assert attempts == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["mistral", "generic"])
@pytest.mark.parametrize("lost", ["name", "port"])
async def test_a_provider_that_comes_back_gets_the_request_once(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch, backend: str, lost: str
) -> None:
    """*Prepare*: A provider whose name or port is out of reach for 15 min.
    *Do*: Run a completion without the setting, then with it.
    *Assert*: Without it the call fails; with it the provider gets one request and answers.
    """
    resolve = socket.getaddrinfo

    def no_name(*args: object, **kwargs: object) -> object:
        raise socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")

    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    host = "localhost" if lost == "name" else "127.0.0.1"
    base_url = f"http://{host}:{port}/v1"
    if lost == "name":
        monkeypatch.setattr(socket, "getaddrinfo", no_name)

    with pytest.raises(httpx2.ConnectError):
        await _complete(clock, backend, base_url)

    async with AsyncExitStack() as stack:
        back_at = clock.now + _OUTAGE_S
        served: list[list[int]] = []

        async def network_comes_back() -> None:
            if clock.now >= back_at and not served:
                monkeypatch.setattr(socket, "getaddrinfo", resolve)
                server = _server(cut_replies=0, port=port)
                served.append((await stack.enter_async_context(server))[1])

        clock.after_sleep = network_comes_back
        result = await _complete(
            clock, backend, base_url, network_outage_wait_s=_OUTAGE_WAIT_S
        )

    assert result.parts == [RustTextContentBlock(text="hello again")]
    assert [len(requests) for requests in served] == [1]
