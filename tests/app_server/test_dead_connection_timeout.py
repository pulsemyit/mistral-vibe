"""When a model connection whose network is gone is noticed, over real TCP connections.

The scenarios that take the network away run in a child process with a network of
its own, where they can turn the loopback interface off without any privilege.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, suppress
import fcntl
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time
from typing import Any

import httpx2
import pytest

pytest.importorskip("mistralai_vibe_local_harness.vibe")

from mistralai_vibe_local_harness.protocol import (
    RustCompletionResult,
    RustTextContentBlock,
    RustUserMessage,
)
from mistralai_vibe_local_harness.vibe import (
    HttpTransportPool,
    LocalModelRoute,
    LocalRuntimeAdapterConfig,
    ProviderCredentialSnapshot,
)
from mistralai_vibe_local_harness.vibe._http_transport import keepalive_socket_options
from mistralai_vibe_local_harness.vibe.adapters._provider_failure import (
    read_provider_failure,
)
from mistralai_vibe_local_harness.vibe.adapters.generic import (
    execute_generic_completion,
)
from mistralai_vibe_local_harness.vibe.adapters.mistral import (
    execute_mistral_completion,
)

_TIMEOUT_S = 2.0
_LONGER_THAN_THE_TIMEOUT_S = 3 * _TIMEOUT_S
_SIOCSIFFLAGS = 0x8914
_IFF_UP = 1
_NO_NAMESPACE = 77

_linux_only = pytest.mark.skipif(
    sys.platform != "linux", reason="The option and the namespaces are Linux ones"
)


@pytest.fixture(autouse=True)
def _fresh_socket_options() -> Iterator[None]:
    keepalive_socket_options.cache_clear()
    yield
    keepalive_socket_options.cache_clear()


class _Provider:
    """A chat completions endpoint that keeps its connections open."""

    def __init__(self) -> None:
        self.connections = 0
        self.requests = 0
        self.silence_s = 0.0
        self.read_pause_s = 0.0
        self.on_request: Callable[[], None] = lambda: None

    async def serve(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self.connections += 1
        with suppress(asyncio.IncompleteReadError, ConnectionError):
            while True:
                await self._answer(reader, writer)
        writer.close()

    async def _answer(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        head = await reader.readuntil(b"\r\n\r\n")
        left = next(
            int(line.split(b":")[1])
            for line in head.split(b"\r\n")
            if line.lower().startswith(b"content-length")
        )
        while left:
            await asyncio.sleep(self.read_pause_s)
            left -= len(await reader.readexactly(min(left, 100_000)))
        self.requests += 1
        self.on_request()
        await asyncio.sleep(self.silence_s)
        chunk = {
            "id": "1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "hello"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
        writer.write(
            b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n"
            b"content-length: %d\r\n\r\n" % len(body) + body
        )
        await writer.drain()


@asynccontextmanager
async def _provider() -> AsyncIterator[tuple[_Provider, str]]:
    provider = _Provider()
    with socket.socket() as listener:
        # Small, so that a large request waits for the provider to read it.
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65_536)
        listener.bind(("127.0.0.1", 0))
        server = await asyncio.start_server(provider.serve, sock=listener)
        try:
            port = listener.getsockname()[1]
            yield provider, f"http://127.0.0.1:{port}/v1"
        finally:
            server.close()


async def _complete(
    backend: str,
    base_url: str,
    pool: HttpTransportPool | None,
    timeout_s: float,
    *,
    text: str = "hi",
    retries: bool = True,
    network_outage_wait_s: float = 0.0,
) -> RustCompletionResult:
    execute = (
        execute_mistral_completion
        if backend == "mistral"
        else execute_generic_completion
    )
    return await execute(
        [RustUserMessage(content=[RustTextContentBlock(text=text)])],
        [],
        LocalRuntimeAdapterConfig(
            provider="test",
            backend=backend,
            base_url=base_url,
            http_transport_pool=pool,
            retry_max_elapsed_time_s=60.0 if retries else 0.0,
            network_outage_wait_s=network_outage_wait_s,
            dead_connection_timeout_s=timeout_s,
        ),
        ProviderCredentialSnapshot(token="key", headers={}, revision="1"),
        LocalModelRoute(model="m"),
    )


def _set_network(*, up: bool) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as control:
        request = struct.pack("16sh14x", b"lo", _IFF_UP if up else 0)
        fcntl.ioctl(control, _SIOCSIFFLAGS, request)


async def _a_dead_connection_is_noticed(backend: str) -> None:
    """*Prepare*: A connection kept open by a first call, whose network then goes away.
    *Do*: Make a second call, and bring the network back once the timeout is over.
    *Assert*: The connection was given up on time, and a new one got the answer.
    """
    pool = HttpTransportPool()
    async with _provider() as (provider, base_url):
        await _complete(backend, base_url, pool, _TIMEOUT_S)
        _set_network(up=False)
        started = time.monotonic()
        with pytest.raises(httpx2.ReadError) as raised:
            await _complete(backend, base_url, pool, _TIMEOUT_S, retries=False)
        assert _TIMEOUT_S * 0.9 <= time.monotonic() - started < _TIMEOUT_S * 1.5
        failure = read_provider_failure(raised.value)
        assert (failure.retryable, failure.stalled) == (True, False)
        assert failure.category == "connection"


async def _the_call_goes_on_when_the_network_is_back(backend: str) -> None:
    """*Prepare*: A kept connection whose network goes away for longer than the timeout.
    *Do*: Make a call, with the wait for the network on.
    *Assert*: The provider gets the request once, on a new connection, and answers.
    """
    pool = HttpTransportPool()
    async with _provider() as (provider, base_url):
        await _complete(backend, base_url, pool, _TIMEOUT_S)
        _set_network(up=False)
        asyncio.get_running_loop().call_later(
            _TIMEOUT_S + 1, lambda: _set_network(up=True)
        )
        result = await _complete(
            backend, base_url, pool, _TIMEOUT_S, network_outage_wait_s=60.0
        )

    assert result.parts == [RustTextContentBlock(text="hello")]
    assert (provider.connections, provider.requests) == (2, 2)


async def _without_the_setting_nothing_is_noticed(backend: str) -> None:
    pool = HttpTransportPool()
    async with _provider() as (_, base_url):
        await _complete(backend, base_url, pool, 0.0)
        _set_network(up=False)
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(_LONGER_THAN_THE_TIMEOUT_S):
                await _complete(backend, base_url, pool, 0.0, retries=False)


async def _a_brief_loss_is_spared(backend: str) -> None:
    pool = HttpTransportPool()
    async with _provider() as (provider, base_url):
        await _complete(backend, base_url, pool, _TIMEOUT_S)
        _set_network(up=False)
        asyncio.get_running_loop().call_later(
            _TIMEOUT_S / 4, lambda: _set_network(up=True)
        )
        await _complete(backend, base_url, pool, _TIMEOUT_S, retries=False)

    assert (provider.connections, provider.requests) == (1, 2)


_SCENARIOS = {
    scenario.__name__.strip("_"): scenario
    for scenario in (
        _a_dead_connection_is_noticed,
        _the_call_goes_on_when_the_network_is_back,
        _without_the_setting_nothing_is_noticed,
        _a_brief_loss_is_spared,
    )
}


@_linux_only
@pytest.mark.parametrize("backend", ["mistral", "generic"])
@pytest.mark.parametrize("scenario", _SCENARIOS)
def test_when_the_network_goes_away(scenario: str, backend: str) -> None:
    child = subprocess.run(
        [sys.executable, str(Path(__file__)), scenario, backend],
        capture_output=True,
        text=True,
        timeout=50,
        check=False,
    )
    if child.returncode == _NO_NAMESPACE:
        pytest.skip("This system refuses a network namespace")
    assert child.returncode == 0, child.stderr


@_linux_only
@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["thinks", "reads slowly"])
async def test_a_live_provider_is_not_cut(case: str) -> None:
    """*Prepare*: A provider that thinks silently, or reads a large request slowly,
    for longer than the timeout.
    *Do*: Make a call on a kept connection.
    *Assert*: The same connection gives the answer.
    """
    pool = HttpTransportPool()
    text = "hi"
    async with _provider() as (provider, base_url):
        await _complete("generic", base_url, pool, _TIMEOUT_S)
        started = time.monotonic()
        if case == "thinks":
            provider.silence_s = _LONGER_THAN_THE_TIMEOUT_S
        else:
            text = "x" * 6_000_000
            provider.read_pause_s = _LONGER_THAN_THE_TIMEOUT_S / 60
        await _complete("generic", base_url, pool, _TIMEOUT_S, text=text, retries=False)
        elapsed_s = time.monotonic() - started
        await pool.aclose()

    assert (provider.connections, provider.requests) == (1, 2)
    assert elapsed_s >= _LONGER_THAN_THE_TIMEOUT_S


def test_the_option_is_set_only_with_the_setting() -> None:
    unset = keepalive_socket_options()
    assert keepalive_socket_options(dead_connection_timeout_s=0.0) == unset
    if (option := getattr(socket, "TCP_USER_TIMEOUT", None)) is None:
        assert keepalive_socket_options(dead_connection_timeout_s=60.0) == unset
        return
    assert option not in {name for _, name, _ in unset}
    assert keepalive_socket_options(dead_connection_timeout_s=60.0) == (
        *unset,
        (socket.IPPROTO_TCP, option, 60_000),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("option", [None, 9999])
async def test_an_option_the_system_lacks_is_left_out(
    monkeypatch: pytest.MonkeyPatch, option: int | None
) -> None:
    unset = keepalive_socket_options()
    if option is None:
        monkeypatch.delattr(socket, "TCP_USER_TIMEOUT", raising=False)
    else:
        monkeypatch.setattr(socket, "TCP_USER_TIMEOUT", option, raising=False)

    assert keepalive_socket_options(dead_connection_timeout_s=60.0) == unset
    async with _provider() as (provider, base_url):
        await _complete("generic", base_url, None, 60.0)
    assert provider.requests == 1


@_linux_only
@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["mistral", "generic"])
@pytest.mark.parametrize("pooled", [True, False])
async def test_each_connection_gets_the_timeout_of_its_own_call(
    monkeypatch: pytest.MonkeyPatch, backend: str, pooled: bool
) -> None:
    """Sessions share the pool, and each may have its own setting."""
    opened: list[socket.socket] = []
    timeouts: list[int] = []
    connect = asyncio.BaseEventLoop.create_connection

    async def record(
        self: asyncio.BaseEventLoop, *args: Any, **kwargs: Any
    ) -> tuple[asyncio.BaseTransport, asyncio.BaseProtocol]:
        connected = await connect(self, *args, **kwargs)
        opened.append(connected[0].get_extra_info("socket"))
        return connected

    def note_the_timeout() -> None:
        option = socket.TCP_USER_TIMEOUT
        timeouts.append(opened[-1].getsockopt(socket.IPPROTO_TCP, option))

    monkeypatch.setattr(asyncio.BaseEventLoop, "create_connection", record)
    pool = HttpTransportPool() if pooled else None
    async with _provider() as (provider, base_url):
        provider.on_request = note_the_timeout
        for timeout_s in (0.0, 60.0, 90.0):
            await _complete(backend, base_url, pool, timeout_s)
        if pool is not None:
            await pool.aclose()

    assert len(opened) == 3
    assert timeouts == [0, 60_000, 90_000]


def _run_in_a_network_of_its_own(scenario: str, backend: str) -> None:
    try:
        os.unshare(os.CLONE_NEWUSER | os.CLONE_NEWNET)
        _set_network(up=True)
    except OSError:
        sys.exit(_NO_NAMESPACE)
    asyncio.run(_SCENARIOS[scenario](backend))


if __name__ == "__main__":
    _run_in_a_network_of_its_own(*sys.argv[1:])
