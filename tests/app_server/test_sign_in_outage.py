"""How long a model call waits for a sign-in that cannot be renewed without network.

The scenarios that take the network away run in a child process with a network of
its own, where they can take the loopback address away without any privilege.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager, suppress
import fcntl
import json
import logging
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock
from urllib.parse import parse_qs

import httpx2
from joserfc import jwt
from joserfc.jwk import RSAKey
from pydantic import SecretStr
import pytest

pytest.importorskip("mistralai_vibe_local_harness.vibe")

from mistralai_vibe_local_harness.protocol import (
    RustCompletionFailedEvent,
    RustLLMCallAction,
    RustModelInputUpdate,
    RustModelMessageReplace,
    RustModelToolCatalogReplace,
)
from mistralai_vibe_local_harness.vibe import (
    LocalModelRoute,
    LocalRuntimeAdapterConfig,
    ProviderAuthRequired,
    ProviderCredentialResult,
    ProviderCredentialSnapshot,
    ProviderRetry,
    _completion,
    _credential_wait,
)
from mistralai_vibe_local_harness.vibe._credential_wait import (
    CREDENTIAL_WAIT_DETAIL,
    resolve_credential,
)
from mistralai_vibe_local_harness.vibe.adapters._retry import NETWORK_WAIT_DETAIL
from tests.conftest import build_test_vibe_config
from tests.stubs.fake_config_orchestrator import FakeConfigOrchestrator
from vibe.app_server._provider_credentials import ProviderCredentialService
from vibe.core.config import VibeConfigSchema
from vibe.core.config.harness_files import init_harness_files_manager
from vibe.core.config.orchestrator import ConfigOrchestrator
from vibe.core.platform_auth import (
    PlatformCredentialRequired,
    PlatformCredentialSnapshot,
    PlatformCredentialTarget,
)
from vibe.setup.auth._cli_oidc_platform_credentials import (
    CliOidcPlatformCredentialProvider,
)
from vibe.setup.auth._oidc_config import OidcConfig, OidcError
from vibe.setup.auth._oidc_credentials import OidcCredentialStore, OidcTokens
from vibe.setup.auth._oidc_tenant import (
    OidcDiscoveryFailed,
    OidcTenant,
    OidcTenantResolver,
    TenantSelection,
    is_unconnected_oidc_error,
)

_WAIT_S = 120.0
_OUTAGE_S = 15 * 60.0
_OUTAGE_WAIT_S = 30 * 60.0
_READY = ProviderCredentialSnapshot(token="secret", headers={}, revision="1")
_OFFLINE = ProviderAuthRequired(
    reason="unavailable", provider="mistral", message="offline", unconnected=True
)
_NO_ANSWER = ProviderAuthRequired(
    reason="unavailable", provider="mistral", message="no answer"
)
_REVOKED = ProviderAuthRequired(
    reason="expired", provider="mistral", message="sign in again"
)


class _Host:
    """Answers each check with ``answer``, on a clock the waits move."""

    def __init__(self, answer: Callable[[float], ProviderCredentialResult]) -> None:
        self.now = 0.0
        self.checks = 0
        self.details: list[str] = []
        self._answer = answer

    async def sleep(self, delay_s: float) -> None:
        self.now += delay_s

    async def resolve(self) -> ProviderCredentialResult:
        self.checks += 1
        return self._answer(self.now)

    async def reject(self, *, observed_revision: str, reason: Any) -> None:
        raise AssertionError("Nothing was sent")

    async def wait(self, outage_wait_s: float) -> ProviderCredentialResult:
        async def notice(retry: ProviderRetry | None) -> None:
            if retry is not None:
                self.details.append(retry.detail)

        with pytest.MonkeyPatch.context() as patch:
            clock = SimpleNamespace(monotonic=lambda: self.now)
            patch.setattr(_credential_wait, "time", clock)
            patch.setattr(_credential_wait, "sleep", self.sleep)
            return await resolve_credential(
                self,
                wait_s=_WAIT_S,
                network_outage_wait_s=outage_wait_s,
                notices=notice,
            )


@pytest.mark.asyncio
async def test_an_outage_is_waited_out_only_with_the_setting() -> None:
    def answer(now: float) -> ProviderCredentialResult:
        return _READY if now >= _OUTAGE_S else _OFFLINE

    without, waited = _Host(answer), _Host(answer)

    assert await without.wait(0.0) == _OFFLINE
    assert without.now <= _WAIT_S
    assert set(without.details) == {CREDENTIAL_WAIT_DETAIL}

    assert await waited.wait(_OUTAGE_WAIT_S) == _READY
    assert _OUTAGE_S <= waited.now <= _OUTAGE_S + 31.0
    assert set(waited.details) == {NETWORK_WAIT_DETAIL}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outage_wait_s", "bound_s"),
    [(_OUTAGE_WAIT_S, _OUTAGE_WAIT_S), (10.0, _WAIT_S)],
    ids=["longer", "never-below-the-default"],
)
async def test_the_wait_is_bounded(outage_wait_s: float, bound_s: float) -> None:
    host = _Host(lambda _: _OFFLINE)

    assert await host.wait(outage_wait_s) == _OFFLINE
    assert bound_s - 6.0 <= host.now <= bound_s


@pytest.mark.asyncio
async def test_a_revoked_sign_in_stops_the_call_at_once() -> None:
    refused = _Host(lambda _: _REVOKED)
    assert await refused.wait(_OUTAGE_WAIT_S) == _REVOKED
    assert (refused.checks, refused.now) == (1, 0.0)

    after_outage = _Host(lambda now: _REVOKED if now >= _OUTAGE_S else _OFFLINE)
    assert await after_outage.wait(_OUTAGE_WAIT_S) == _REVOKED
    assert after_outage.now <= _OUTAGE_S + 31.0


@pytest.mark.asyncio
async def test_only_the_lack_of_network_gets_the_longer_wait() -> None:
    """An owner that does not answer keeps the default wait, whole, even after an outage."""
    silent = _Host(lambda _: _NO_ANSWER)
    assert await silent.wait(_OUTAGE_WAIT_S) == _NO_ANSWER
    assert silent.now <= _WAIT_S
    assert set(silent.details) == {CREDENTIAL_WAIT_DETAIL}

    after_outage = _Host(lambda now: _NO_ANSWER if now >= _OUTAGE_S else _OFFLINE)
    assert await after_outage.wait(_OUTAGE_WAIT_S) == _NO_ANSWER
    assert _WAIT_S - 6.0 <= after_outage.now - _OUTAGE_S <= _WAIT_S + 31.0


@pytest.mark.asyncio
async def test_a_wait_for_the_network_can_be_cancelled() -> None:
    waiting = asyncio.Event()
    host = _Host(lambda _: _OFFLINE)

    async def notice(_: ProviderRetry | None) -> None:
        waiting.set()

    call = asyncio.create_task(
        resolve_credential(
            host, wait_s=_WAIT_S, network_outage_wait_s=_OUTAGE_WAIT_S, notices=notice
        )
    )
    await waiting.wait()
    call.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(call, timeout=0.4)
    assert host.checks == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("retry_budget_s", "expected"), [(300.0, 1800.0), (0.0, 0.0)])
async def test_a_retry_budget_of_zero_turns_the_wait_off(
    monkeypatch: pytest.MonkeyPatch, retry_budget_s: float, expected: float
) -> None:
    resolve = AsyncMock(return_value=_REVOKED)
    monkeypatch.setattr(_completion, "resolve_credential", resolve)

    await _completion.execute_completion(
        _action(),
        [],
        [],
        LocalRuntimeAdapterConfig(
            retry_max_elapsed_time_s=retry_budget_s, network_outage_wait_s=1800.0
        ),
    )

    assert resolve.await_args is not None
    assert resolve.await_args.kwargs["network_outage_wait_s"] == expected


def _no_route() -> httpx2.ConnectError:
    error = httpx2.ConnectError("All connection attempts failed")
    error.__cause__ = socket.gaierror(socket.EAI_AGAIN, "Temporary failure")
    return error


@pytest.mark.parametrize(
    ("error", "unconnected"),
    [
        (_no_route(), True),
        (httpx2.ConnectTimeout("no answer to the connection"), True),
        (httpx2.ConnectError("a TLS fault"), False),
        (httpx2.ReadTimeout("connected, then silent"), False),
        (httpx2.RemoteProtocolError("cut off"), False),
        (TimeoutError(), False),
    ],
    ids=["name", "connect-timeout", "no-cause", "read-timeout", "cut-off", "timeout"],
)
def test_what_counts_as_no_network(error: Exception, unconnected: bool) -> None:
    assert is_unconnected_oidc_error(error) is unconnected


@pytest.mark.asyncio
async def test_a_workspace_lookup_without_network_says_so() -> None:
    resolver = OidcTenantResolver(AsyncMock(side_effect=_no_route()))

    with pytest.raises(OidcDiscoveryFailed) as raised:
        await resolver.resolve("https://api.test", "user", "token", TenantSelection())

    assert raised.value.unconnected


@pytest.mark.asyncio
async def test_a_refused_token_waits_for_the_network_to_be_renewed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """*Prepare*: A token the platform refuses, whose renewal finds no network.
    *Do*: Report the refusal, then resolve again within the cooldown.
    *Assert*: Both answers say the network is missing, so the call keeps waiting.
    """
    for name in list(os.environ):
        if name.startswith("VIBE_CLI_OIDC_"):
            monkeypatch.delenv(name)
    config = OidcConfig.from_env()

    def refresh(_: str) -> str:
        raise OidcError("later", reason="network_error", unconnected=True)

    tokens = _tokens(config, "token", time.time() + 3600)
    provider = CliOidcPlatformCredentialProvider(
        OidcTenantResolver(AsyncMock(return_value=OidcTenant("org", "ws"))),
        id_token=lambda: "token",
        refresh_id_token=refresh,
        stored_tokens=lambda: tokens,
    )
    target = PlatformCredentialTarget(f"{config.audience}/v1")
    sent = await provider.resolve(target)
    assert isinstance(sent, PlatformCredentialSnapshot)

    refused = await provider.reject(
        target, observed=sent.identity, reason="http_unauthorized"
    )

    assert refused == PlatformCredentialRequired(
        reason="transient", observed_revision=sent.revision, unconnected=True
    )
    assert await provider.resolve(target) == refused


# The real scenarios.

_SIOCSIFFLAGS = 0x8914
_SIOCSIFADDR = 0x8916
_IFF_UP = 1
_NO_NAMESPACE = 77
_CUT_S = 6.0
# The last 5 s are kept for the last check, so this waits for about 2 s.
_SHORT_WAIT_S = 7.0
_REFRESH_TOKEN = "refresh-secret"
_ACCESS_TOKEN = "access-secret"


def _tokens(config: OidcConfig, id_token: str, expires_at: float) -> OidcTokens:
    return OidcTokens(
        issuer=config.issuer,
        client_id=config.client_id,
        audience=config.audience,
        subject="user",
        access_token=SecretStr(_ACCESS_TOKEN),
        refresh_token=SecretStr(_REFRESH_TOKEN),
        id_token=SecretStr(id_token),
        id_token_expires_at=expires_at,
        expires_at=expires_at,
    )


def _action() -> RustLLMCallAction:
    return RustLLMCallAction(
        action_id="completion-1",
        turn_id="turn-1",
        purpose="agent",
        iteration=0,
        max_iterations=1,
        model_input=RustModelInputUpdate(
            messages=RustModelMessageReplace(messages=[]),
            tool_catalog=RustModelToolCatalogReplace(tools=[]),
        ),
    )


class _Platform:
    """The sign-in service and the model, on one address."""

    def __init__(self) -> None:
        self.url = ""
        self.revoked = False
        self.renewals = 0
        self.key = RSAKey.generate_key(2048, parameters={"kid": "key"})
        self.model_tokens: list[str] = []

    def id_token(self, expires_at: float) -> str:
        claims = {
            "iss": self.url,
            "aud": "client",
            "sub": "user",
            "iat": int(time.time()),
            "exp": int(expires_at),
        }
        return jwt.encode({"alg": "RS256", "kid": "key"}, claims, self.key)

    def _reply(self, path: str, headers: dict[str, str], body: bytes) -> Any:
        match path:
            case "/.well-known/openid-configuration":
                return {
                    "issuer": self.url,
                    "authorization_endpoint": f"{self.url}/authorize",
                    "token_endpoint": f"{self.url}/token",
                    "jwks_uri": f"{self.url}/jwks",
                }
            case "/jwks":
                return {"keys": [self.key.as_dict(private=False)]}
            case "/token":
                assert parse_qs(body.decode())["refresh_token"] == [_REFRESH_TOKEN]
                self.renewals += 1
                if self.revoked:
                    return None
                return {
                    "access_token": _ACCESS_TOKEN,
                    "refresh_token": _REFRESH_TOKEN,
                    "id_token": self.id_token(time.time() + 3600),
                    "token_type": "Bearer",
                    "expires_in": 3600,
                }
        self.model_tokens.append(headers["authorization"].removeprefix("Bearer "))
        return {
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

    async def serve(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        with suppress(asyncio.IncompleteReadError, ConnectionError):
            head = (await reader.readuntil(b"\r\n\r\n")).decode().split("\r\n")
            headers = {
                name.lower(): value.strip()
                for name, _, value in (line.partition(":") for line in head[1:])
            }
            body = await reader.readexactly(int(headers.get("content-length", "0")))
            path = head[0].split(" ")[1]
            reply = self._reply(path, headers, body)
            status, kind = "200 OK", "application/json"
            content = json.dumps(reply)
            if reply is None:
                status, content = "400 Bad Request", '{"error": "invalid_grant"}'
            elif path.startswith("/v1/"):
                kind = "text/event-stream"
                content = f"data: {content}\n\ndata: [DONE]\n\n"
            writer.write(
                f"HTTP/1.1 {status}\r\ncontent-type: {kind}\r\nconnection: close\r\n"
                f"content-length: {len(content)}\r\n\r\n{content}".encode()
            )
            await writer.drain()
        writer.close()


@asynccontextmanager
async def _signed_in_with_a_token_to_renew() -> AsyncIterator[_Platform]:
    platform = _Platform()
    server = await asyncio.start_server(platform.serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    platform.url = f"http://127.0.0.1:{port}"
    os.environ.update({
        "VIBE_CLI_OIDC_ISSUER": platform.url,
        "VIBE_CLI_OIDC_CLIENT_ID": "client",
        "VIBE_CLI_OIDC_AUDIENCE": platform.url,
        "VIBE_CLI_OIDC_ORGANIZATION_ID": "org",
    })
    expired = time.time() - 60
    await OidcCredentialStore().save(
        _tokens(OidcConfig.from_env(), platform.id_token(expired), expired)
    )
    try:
        yield platform
    finally:
        server.close()


async def _call_the_model(platform: _Platform, *, outage_wait_s: float) -> Any:
    service = ProviderCredentialService(
        cast(
            "ConfigOrchestrator[VibeConfigSchema]",
            FakeConfigOrchestrator(
                build_test_vibe_config(
                    providers=[
                        {
                            "name": "mistral",
                            "api_base": f"{platform.url}/v1",
                            "api_key_env_var": "MISTRAL_API_KEY",
                            "backend": "mistral",
                        }
                    ]
                )
            ),
        ),
        platform_credentials=lambda _: CliOidcPlatformCredentialProvider(
            OidcTenantResolver()
        ),
    )
    return await _completion.execute_completion(
        _action(),
        [],
        [],
        LocalRuntimeAdapterConfig(
            provider="mistral",
            backend="mistral",
            base_url=f"{platform.url}/v1",
            credentials=service,
            active_model=LocalModelRoute(model="m"),
            credential_wait_s=_SHORT_WAIT_S,
            network_outage_wait_s=outage_wait_s,
        ),
    )


def _set_loopback(request: int, value: bytes) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as control:
        fcntl.ioctl(control, request, struct.pack("16s16s", b"lo", value))


def _set_network(*, up: bool) -> None:
    """Without its address the loopback has no route: connecting fails at once as
    unreachable. Turned off, it would drop the packets and report no error.
    """
    address = socket.inet_aton("127.0.0.1" if up else "0.0.0.0")
    _set_loopback(_SIOCSIFADDR, struct.pack("H2x4s", socket.AF_INET, address))


def _cut_the_network() -> None:
    _set_network(up=False)
    asyncio.get_running_loop().call_later(_CUT_S, lambda: _set_network(up=True))


async def _the_sign_in_is_renewed_once_the_network_is_back() -> None:
    async with _signed_in_with_a_token_to_renew() as platform:
        started = time.monotonic()
        _cut_the_network()
        event = await _call_the_model(platform, outage_wait_s=60.0)

        assert not isinstance(event, RustCompletionFailedEvent), event
        assert time.monotonic() - started >= _CUT_S
        assert platform.renewals == 1
        renewed = await OidcCredentialStore().load()
        assert renewed is not None
        assert platform.model_tokens == [renewed.id_token.get_secret_value()]


async def _without_the_setting_the_call_fails_as_before() -> None:
    async with _signed_in_with_a_token_to_renew() as platform:
        started = time.monotonic()
        _cut_the_network()
        event = await _call_the_model(platform, outage_wait_s=0.0)

        assert isinstance(event, RustCompletionFailedEvent)
        assert event.error.code == _completion.CREDENTIAL_UNAVAILABLE_CODE
        assert time.monotonic() - started < _CUT_S
        assert (platform.renewals, platform.model_tokens) == (0, [])


async def _a_revoked_sign_in_fails_at_once() -> None:
    async with _signed_in_with_a_token_to_renew() as platform:
        platform.revoked = True
        started = time.monotonic()
        event = await _call_the_model(platform, outage_wait_s=60.0)

        assert time.monotonic() - started < 2.0
        _assert_revoked(event, platform)


async def _a_sign_in_revoked_during_the_outage_fails_after_it() -> None:
    async with _signed_in_with_a_token_to_renew() as platform:
        platform.revoked = True
        _cut_the_network()
        event = await _call_the_model(platform, outage_wait_s=60.0)
        _assert_revoked(event, platform)


def _assert_revoked(event: Any, platform: _Platform) -> None:
    assert isinstance(event, RustCompletionFailedEvent)
    assert event.error.code == "model_unauthorized"
    assert event.error.retryable is False
    assert isinstance(event.error.details, dict)
    assert event.error.details["reason"] == "expired"
    assert (platform.renewals, platform.model_tokens) == (1, [])


_SCENARIOS: dict[str, Callable[[], Coroutine[Any, Any, None]]] = {
    scenario.__name__.strip("_"): scenario
    for scenario in (
        _the_sign_in_is_renewed_once_the_network_is_back,
        _without_the_setting_the_call_fails_as_before,
        _a_revoked_sign_in_fails_at_once,
        _a_sign_in_revoked_during_the_outage_fails_after_it,
    )
}


@pytest.mark.skipif(sys.platform != "linux", reason="Namespaces are Linux ones")
@pytest.mark.parametrize("scenario", _SCENARIOS)
def test_a_renewal_over_a_real_network(scenario: str, tmp_path: Path) -> None:
    root = Path(__file__).parents[2]
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("VIBE_", "MISTRAL_"))
    }
    child = subprocess.run(
        [sys.executable, str(Path(__file__)), scenario],
        cwd=root,
        env=env
        | {
            "PYTHONPATH": str(root),
            "VIBE_HOME": str(tmp_path),
            "VIBE_TOKEN_STORE": "file",
        },
        capture_output=True,
        text=True,
        timeout=50,
        check=False,
    )
    if child.returncode == _NO_NAMESPACE:
        pytest.skip("This system refuses a network namespace")
    assert child.returncode == 0, child.stderr


def _run_in_a_network_of_its_own(scenario: str) -> int:
    uid, gid = os.getuid(), os.getgid()
    try:
        os.unshare(os.CLONE_NEWUSER | os.CLONE_NEWNET)
        Path("/proc/self/setgroups").write_text("deny")
        Path("/proc/self/uid_map").write_text(f"{uid} {uid} 1")
        Path("/proc/self/gid_map").write_text(f"{gid} {gid} 1")
        _set_loopback(_SIOCSIFFLAGS, struct.pack("h", _IFF_UP))
    except OSError:
        return _NO_NAMESPACE

    init_harness_files_manager("user")
    with tempfile.TemporaryFile("w+") as log:
        logging.basicConfig(stream=log, level=logging.DEBUG, force=True)
        asyncio.run(_SCENARIOS[scenario]())
        log.seek(0)
        logged = log.read()
    waited = "credential" in logged
    assert waited or scenario == "a_revoked_sign_in_fails_at_once", logged
    # Every ID token starts with the same header.
    for secret in (_REFRESH_TOKEN, _ACCESS_TOKEN, "eyJ"):
        assert secret not in logged
    return 0


if __name__ == "__main__":
    sys.exit(_run_in_a_network_of_its_own(sys.argv[1]))
