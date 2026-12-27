"""The ``protect_running_services`` setting: the agent is asked to keep trials off
the services it did not start.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import tomli_w

pytest.importorskip("mistralai_vibe_local_harness.vibe")

from tests.conftest import build_test_vibe_config, get_base_config
from vibe.app_server._process_services import ProcessServices
from vibe.app_server._runtime import (
    _RUNNING_SERVICES_INSTRUCTIONS,
    HarnessProcess,
    _build_unified_system_instructions,
)
from vibe.app_server._unified_harness_backend_adapter import (
    UnifiedSessionContext,
    UnifiedSessionSettings,
)
from vibe.app_server._workspace_assets import WorkspaceAssetsCache
from vibe.app_server.protocol import SessionOptions
from vibe.core.config.harness_files import HarnessFilesManager

_ADDED = f"\n\n{_RUNNING_SERVICES_INSTRUCTIONS}"


async def _context(
    tmp_path: Path,
    config_dir: Path,
    services: ProcessServices,
    *,
    system_prompt: str | None = None,
    todo_plan: bool = False,
    **settings: object,
) -> UnifiedSessionContext:
    (config_dir / "config.toml").write_text(
        tomli_w.dumps({**get_base_config(), "strict_config": True, **settings}),
        encoding="utf-8",
    )
    process = HarnessProcess(HarnessFilesManager(sources=("user",)), services=services)
    return await process.build_unified_session_context(
        SessionOptions(cwd=str(tmp_path), system_prompt=system_prompt),
        todo_plan=todo_plan,
    )


def _system_message(context: UnifiedSessionContext) -> str:
    return context.derive(UnifiedSessionSettings()).core_config.system_instructions


@pytest.mark.asyncio
@pytest.mark.parametrize("system_prompt", [None, "Custom base prompt."])
async def test_only_the_setting_changes_the_system_message(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
    system_prompt: str | None,
) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")

    async def message(**settings: bool) -> str:
        context = await _context(
            tmp_path,
            config_dir,
            process_services,
            system_prompt=system_prompt,
            **settings,
        )
        first = _system_message(context)
        # The model's cache holds only while the message stays the same.
        assert _system_message(context) == first
        return first

    default = await message()
    off = await message(protect_running_services=False)
    on = await message(protect_running_services=True)

    assert _RUNNING_SERVICES_INSTRUCTIONS not in default
    assert off == default
    assert on.count(_ADDED) == 1
    assert on.replace(_ADDED, "") == default


def test_sessions_that_share_a_prompt_cache_keep_their_own_setting(
    tmp_path: Path,
) -> None:
    harness_files = HarnessFilesManager(sources=("user",)).for_session(tmp_path)
    cache = WorkspaceAssetsCache()

    def message(*, protect: bool) -> str:
        return _build_unified_system_instructions(
            build_test_vibe_config(protect_running_services=protect),
            harness_files,
            cwd=tmp_path,
            surface="cli",
            workspace_assets=cache,
        )

    assert _ADDED in message(protect=True)
    assert _ADDED not in message(protect=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("todo_plan", [False, True])
async def test_a_subagent_gets_it_unless_it_has_its_own_prompt(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
    todo_plan: bool,
) -> None:
    """With ``todo_plan`` the subagent's prompt is built apart from its parent's."""
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    agents_dir = config_dir / "agents"
    agents_dir.mkdir(exist_ok=True)
    header = 'agent_type = "subagent"\ndescription = "Helper"\n'
    (agents_dir / "helper.toml").write_text(header, encoding="utf-8")
    (agents_dir / "own.toml").write_text(
        f'{header}instructions = "Do this."\n', encoding="utf-8"
    )
    context = await _context(
        tmp_path,
        config_dir,
        process_services,
        todo_plan=todo_plan,
        protect_running_services=True,
    )
    parent = _system_message(context)
    assert context.plugin_provider is not None
    instructions = {
        profile.agent_type: profile.instructions
        for profile in context.plugin_provider._project(context.plugins).agent_profiles
    }

    # None: it runs on its parent's.
    assert (instructions["helper"] is None) is not todo_plan
    assert (instructions["helper"] or parent).count(_ADDED) == 1
    assert instructions["own"] == "Do this."
