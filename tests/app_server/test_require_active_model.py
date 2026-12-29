"""``require_active_model``: a non-interactive run stops rather than run another
model than the one it was asked to use.

Each test reads the model of the request really sent to the provider.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock

import httpx
import pytest
import respx
import tomli_w

pytest.importorskip("mistralai_vibe_local_harness.vibe")

from tests.conftest import get_base_config
from tests.constants import CHAT_COMPLETIONS_PATH, MISTRAL_BASE_URL
from tests.stubs.app_server import FakeSessionBackendServices
from tests.stubs.fake_platform_credentials import FakePlatformCredentials
from tests.stubs.process_services import FakeModelCatalogServer, runnable_catalog
from vibe.app_server import _unified_harness_backend_adapter as adapter_module
from vibe.app_server._process_services import ProcessServices
from vibe.app_server._runtime import HarnessProcess
from vibe.app_server._session_backend_port import SessionBackendError
from vibe.app_server.models import TextContentBlock
from vibe.app_server.protocol import SessionOptions, SessionStartParams, TurnStartParams
from vibe.core.model_catalog import parse_model_catalog_response, wait
from vibe.core.model_catalog.client import fetch_model_catalog
from vibe.core.platform_auth import PlatformCredentialRequired

_CHOSEN = "chosen-model"
_LOCAL = "devstral-latest"
_LOCAL_WIRE_NAME = "mistral-vibe-cli-latest"
_REFETCHES = len(adapter_module._REQUIRED_MODEL_REFETCH_DELAYS_S)


@pytest.fixture(autouse=True)
def _short_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wait, "MODEL_CATALOG_WAIT_CAP_SECONDS", 0.05)
    monkeypatch.setattr(
        adapter_module, "_REQUIRED_MODEL_REFETCH_DELAYS_S", (0.0,) * _REFETCHES
    )


class _Run:
    """One session on the user config, and the models its requests name."""

    def __init__(self, backend: Any, completions: respx.Route) -> None:
        self._backend = backend
        self._completions = completions

    async def requested_model(self) -> str:
        """Send the prompt as a client does, and read its first request."""
        await self._backend.start_turn(
            TurnStartParams(
                session_id=self._backend.session_id,
                message=[TextContentBlock(text="hello")],
            )
        )
        async with asyncio.timeout(10):
            while not self._completions.called:
                await asyncio.sleep(0.01)
        return json.loads(self._completions.calls[0].request.content)["model"]

    async def refusal(self) -> SessionBackendError:
        with pytest.raises(SessionBackendError) as refused:
            await self.requested_model()
        assert not self._completions.called
        return refused.value


@asynccontextmanager
async def _run(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
    *,
    headless: bool = True,
    credentials: FakePlatformCredentials | None = None,
    **settings: object,
) -> AsyncIterator[_Run]:
    config = {
        **get_base_config(),
        "active_model": _CHOSEN,
        "enable_model_catalog": True,
        "require_active_model": True,
        **settings,
    }
    (config_dir / "config.toml").write_text(tomli_w.dumps(config), encoding="utf-8")
    process = HarnessProcess(services=process_services)
    if credentials is not None:
        process.credentials.bind(credentials)
    monkeypatch.setattr(
        process.connector_catalog, "resolve_catalog", AsyncMock(return_value=None)
    )
    host = process.create_session_backend_host(cast(Any, FakeSessionBackendServices()))
    chunk = {
        "id": "completion",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "any",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": "Done"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    with respx.mock(assert_all_called=False) as router:
        completions = router.post(f"{MISTRAL_BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(
            return_value=httpx.Response(
                200,
                content=b"data: " + json.dumps(chunk).encode() + b"\n\ndata: [DONE]",
                headers={"Content-Type": "text/event-stream"},
            )
        )
        # Everything else a session asks for at its start is offline.
        router.route().mock(return_value=httpx.Response(503))
        try:
            started = await host.start(
                SessionStartParams(
                    agent_config=SessionOptions(cwd=str(tmp_path), headless=headless)
                )
            )
            assert started.after_response is not None
            started.after_response()
            yield _Run(started.backend, completions)
        finally:
            await host.shutdown()
            await process.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("headless", "required"),
    [(True, False), (False, True)],
    ids=["setting-off", "interactive"],
)
async def test_otherwise_a_missing_model_is_replaced_with_no_other_fetch(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
    model_catalog_server: FakeModelCatalogServer,
    headless: bool,
    required: bool,
) -> None:
    # The second answer has the model: a fetch too many would bring it.
    model_catalog_server.serve(None, runnable_catalog(_CHOSEN))

    async with _run(
        tmp_path,
        config_dir,
        monkeypatch,
        process_services,
        headless=headless,
        require_active_model=required,
    ) as run:
        assert await run.requested_model() != _CHOSEN

    assert model_catalog_server.fetches == 1


@pytest.mark.asyncio
async def test_with_the_setting_off_a_late_list_is_not_waited_for(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
    model_catalog_server: FakeModelCatalogServer,
) -> None:
    model_catalog_server.serve(runnable_catalog(_CHOSEN))
    model_catalog_server.release = asyncio.Event()

    async with _run(
        tmp_path, config_dir, monkeypatch, process_services, require_active_model=False
    ) as run:
        # The list never arrives before the request is sent.
        assert await run.requested_model() != _CHOSEN
        model_catalog_server.release.set()


@pytest.mark.asyncio
async def test_a_late_list_is_waited_for_and_not_fetched_twice(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
    model_catalog_server: FakeModelCatalogServer,
) -> None:
    model_catalog_server.serve(runnable_catalog(_CHOSEN))
    model_catalog_server.release = release = asyncio.Event()

    async with _run(tmp_path, config_dir, monkeypatch, process_services) as run:
        # Well past the 0.05 s that hold the start.
        asyncio.get_running_loop().call_later(0.5, release.set)

        assert await run.requested_model() == _CHOSEN

    assert model_catalog_server.fetches == 1


@pytest.mark.asyncio
async def test_a_list_that_failed_first_is_fetched_again(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
    model_catalog_server: FakeModelCatalogServer,
) -> None:
    model_catalog_server.serve(None, None, runnable_catalog(_CHOSEN))

    async with _run(tmp_path, config_dir, monkeypatch, process_services) as run:
        assert await run.requested_model() == _CHOSEN

    assert model_catalog_server.fetches == 3


@pytest.mark.asyncio
async def test_a_list_never_received_stops_the_run_before_any_request(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
    model_catalog_server: FakeModelCatalogServer,
) -> None:
    async with _run(tmp_path, config_dir, monkeypatch, process_services) as run:
        error = await run.refusal()

    assert error.data == {"reason": "active_model_missing", "model": _CHOSEN}
    assert f"'{_CHOSEN}'" in str(error)
    assert "the model list could not be loaded" in str(error)
    assert model_catalog_server.fetches == 1 + _REFETCHES


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "principal", ["oidc:v1:user-a", None], ids=["known-account", "unknown-account"]
)
async def test_a_sign_in_that_cannot_be_refreshed_stops_the_run(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
    principal: str | None,
) -> None:
    # The real client: it finds no credential to send, so it sends nothing.
    monkeypatch.setattr(
        process_services.model_catalog, "_fetch_catalog", fetch_model_catalog
    )
    credentials = FakePlatformCredentials(
        principal, unavailable=PlatformCredentialRequired(reason="transient")
    )

    async with _run(
        tmp_path, config_dir, monkeypatch, process_services, credentials=credentials
    ) as run:
        error = await run.refusal()

    assert "the model list could not be loaded" in str(error)


@pytest.mark.asyncio
async def test_a_sign_in_refreshed_late_runs_the_chosen_model(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
    model_catalog_server: FakeModelCatalogServer,
) -> None:
    model_catalog_server.serve(runnable_catalog(_CHOSEN))
    credentials = FakePlatformCredentials(
        None, unavailable=PlatformCredentialRequired(reason="transient")
    )

    async with _run(
        tmp_path, config_dir, monkeypatch, process_services, credentials=credentials
    ) as run:
        assert model_catalog_server.fetches == 0
        credentials.principal = "oidc:v1:user-a"
        credentials.unavailable = None

        assert await run.requested_model() == _CHOSEN

    assert model_catalog_server.fetches == 1


@pytest.mark.asyncio
async def test_a_fetch_that_never_answers_does_not_hold_the_run(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
    model_catalog_server: FakeModelCatalogServer,
) -> None:
    monkeypatch.setattr(adapter_module, "MODEL_CATALOG_FETCH_TIMEOUT_S", 0.05)
    model_catalog_server.release = release = asyncio.Event()

    async with _run(tmp_path, config_dir, monkeypatch, process_services) as run:
        async with asyncio.timeout(10):
            error = await run.refusal()
        release.set()

    assert "the model list could not be loaded" in str(error)


@pytest.mark.asyncio
async def test_a_list_without_the_model_stops_the_run_after_one_more_fetch(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
    model_catalog_server: FakeModelCatalogServer,
) -> None:
    # One more: the list held can be days old.
    model_catalog_server.serve(runnable_catalog("another-model"))

    async with _run(tmp_path, config_dir, monkeypatch, process_services) as run:
        error = await run.refusal()

    assert f"'{_CHOSEN}'" in str(error)
    assert "the model list does not offer it" in str(error)
    assert model_catalog_server.fetches == 2


@pytest.mark.asyncio
async def test_a_list_turned_off_stops_the_run_with_no_fetch(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
    model_catalog_server: FakeModelCatalogServer,
) -> None:
    async with _run(
        tmp_path, config_dir, monkeypatch, process_services, enable_model_catalog=False
    ) as run:
        error = await run.refusal()

    assert "the model list is off" in str(error)
    assert model_catalog_server.fetches == 0


@pytest.mark.asyncio
async def test_a_list_with_the_model_runs_it_with_no_other_fetch(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
    model_catalog_server: FakeModelCatalogServer,
) -> None:
    model_catalog_server.serve(runnable_catalog(_CHOSEN))

    async with _run(tmp_path, config_dir, monkeypatch, process_services) as run:
        assert await run.requested_model() == _CHOSEN

    assert model_catalog_server.fetches == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("active_model", [_LOCAL, ""], ids=["local-model", "no-choice"])
async def test_a_local_model_or_no_choice_never_stops_a_run(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
    model_catalog_server: FakeModelCatalogServer,
    active_model: str,
) -> None:
    async with _run(
        tmp_path, config_dir, monkeypatch, process_services, active_model=active_model
    ) as run:
        requested = await run.requested_model()

    if active_model:
        assert requested == _LOCAL_WIRE_NAME
    assert model_catalog_server.fetches == 1


@pytest.mark.asyncio
async def test_a_model_replaced_by_a_known_alias_never_stops_a_run(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
    model_catalog_server: FakeModelCatalogServer,
) -> None:
    catalog = parse_model_catalog_response({
        "models": [
            {
                "id": "newer-model",
                "label": "newer-model",
                "aliases": [_CHOSEN],
                "capabilities": {"function_calling": True},
            }
        ]
    })
    model_catalog_server.serve(catalog)

    async with _run(tmp_path, config_dir, monkeypatch, process_services) as run:
        assert await run.requested_model() == "newer-model"

    assert model_catalog_server.fetches == 1
