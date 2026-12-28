"""The settings that each add one section to the system message:
``protect_running_services``, ``follow_written_rules``,
``prefer_effective_readings``, ``keep_reasoning_short`` and
``unattended_guidance``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import tomli_w

pytest.importorskip("mistralai_vibe_local_harness.vibe")

from tests.conftest import build_test_vibe_config, get_base_config
from vibe.app_server import _runtime
from vibe.app_server._process_services import ProcessServices
from vibe.app_server._runtime import (
    _EFFECTIVE_READINGS_INSTRUCTIONS,
    _RUNNING_SERVICES_INSTRUCTIONS,
    _SHORT_REASONING,
    _SHORT_REASONING_INSTRUCTIONS,
    _UNATTENDED_INSTRUCTIONS,
    _WRITTEN_RULES_INSTRUCTIONS,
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
from vibe.core.config.vibe_schema import VibeConfigSchema

_SECTIONS = {
    "protect_running_services": f"\n\n{_RUNNING_SERVICES_INSTRUCTIONS}",
    "follow_written_rules": f"\n\n{_WRITTEN_RULES_INSTRUCTIONS}",
    "prefer_effective_readings": f"\n\n{_EFFECTIVE_READINGS_INSTRUCTIONS}",
    "keep_reasoning_short": f"\n\n{_SHORT_REASONING_INSTRUCTIONS}",
    "unattended_guidance": f"\n\n{_UNATTENDED_INSTRUCTIONS}",
}
_each_setting = pytest.mark.parametrize("setting", _SECTIONS)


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
@_each_setting
@pytest.mark.parametrize("system_prompt", [None, "Custom base prompt."])
async def test_only_the_setting_changes_the_system_message(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
    system_prompt: str | None,
    setting: str,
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
    off = await message(**{setting: False})
    on = await message(**{setting: True})

    added = _SECTIONS[setting]
    assert added not in default
    assert off == default
    assert on.count(added) == 1
    assert on.replace(added, "") == default


def test_sessions_that_share_a_prompt_cache_keep_their_own_setting(
    tmp_path: Path,
) -> None:
    harness_files = HarnessFilesManager(sources=("user",)).for_session(tmp_path)
    cache = WorkspaceAssetsCache()

    def message(**settings: Any) -> str:
        return _build_unified_system_instructions(
            build_test_vibe_config(**settings),
            harness_files,
            cwd=tmp_path,
            surface="cli",
            workspace_assets=cache,
        )

    def added(**settings: bool) -> list[str]:
        text = message(**settings)
        return [name for name, section in _SECTIONS.items() if section in text]

    assert added(**dict.fromkeys(_SECTIONS, True)) == list(_SECTIONS)
    both = ["follow_written_rules", "prefer_effective_readings"]
    assert added(**dict.fromkeys(both, True)) == both
    for name in _SECTIONS:
        assert added(**{name: True}) == [name]
    assert added() == []


@_each_setting
def test_the_setting_is_off_by_default_and_documented(setting: str) -> None:
    assert VibeConfigSchema.model_fields[setting].default is False
    root = Path(_runtime.__file__).parents[1]
    skill = root / "plugins/builtins/vibe/skills/vibe/SKILL.md"
    assert f"\n{setting} = false " in skill.read_text(encoding="utf-8")


@pytest.mark.parametrize("shared_cache", [False, True])
def test_a_prompt_that_asks_for_short_reasoning_is_not_asked_again(
    tmp_path: Path, shared_cache: bool
) -> None:
    harness_files = HarnessFilesManager(sources=("user",)).for_session(tmp_path)
    cache = WorkspaceAssetsCache() if shared_cache else None

    def message(prompt: str, **settings: Any) -> str:
        return _build_unified_system_instructions(
            build_test_vibe_config(system_prompt_id=prompt, **settings),
            harness_files,
            cwd=tmp_path,
            surface="cli",
            workspace_assets=cache,
        )

    short = "cli_ml4_2026-10_v2"
    default = message(short)
    assert default.count(_SHORT_REASONING) == 1
    assert message(short, keep_reasoning_short=True) == default
    # The other sections still come, and another prompt gets the request.
    all_on = message(short, **dict.fromkeys(_SECTIONS, True))
    assert [name for name, section in _SECTIONS.items() if section in all_on] == [
        name for name in _SECTIONS if name != "keep_reasoning_short"
    ]
    assert message("cli", keep_reasoning_short=True).count(_SHORT_REASONING) == 1


@pytest.mark.parametrize("prompt", ["cli", "cli_ml4_2026-10_v2"])
def test_unattended_guidance_only_adds_its_section_to_a_shipped_prompt(
    tmp_path: Path, prompt: str
) -> None:
    harness_files = HarnessFilesManager(sources=("user",)).for_session(tmp_path)

    def message(**settings: Any) -> str:
        return _build_unified_system_instructions(
            build_test_vibe_config(system_prompt_id=prompt, **settings),
            harness_files,
            cwd=tmp_path,
            surface="cli",
        )

    default = message()
    added = _SECTIONS["unattended_guidance"]
    on = message(unattended_guidance=True)

    assert "Nobody will answer" not in default
    assert message(unattended_guidance=False) == default
    assert on.count(added) == 1
    # So the prompt's own rules on risky actions are all still there.
    assert on.replace(added, "") == default


def test_unattended_guidance_is_short_and_grants_no_permission() -> None:
    assert len(_UNATTENDED_INSTRUCTIONS.split()) <= 120
    section = " ".join(_UNATTENDED_INSTRUCTIONS.split())
    steps = [
        "take the most likely reading, deliver the work, and state the assumption",
        "This grants no permission",
        "every rule on destructive actions and shared systems still applies",
        "an approval you do not have stays undone, which you then report",
        "is a requirement, not a speculative case",
        "even if the data you were given never triggers it",
        "go through the requirements one by one",
    ]
    places = [section.find(step) for step in steps]
    assert -1 not in places
    assert places == sorted(places)


def test_a_reading_that_leaves_something_unused_bears_the_burden_of_proof() -> None:
    section = " ".join(_EFFECTIVE_READINGS_INSTRUCTIONS.split())
    steps = [
        "first look for the words that settle it",
        "every given rule and value has an effect",
        "the burden of proof is on the reading that leaves one without effect",
        "finding no words that ask to use it is not enough",
        "What the text itself sets aside stays aside",
        # So that ``follow_written_rules`` agrees: a data field is not a rule.
        "neither makes it a rule nor calls for an output that was not requested",
        "state the assumption you made",
    ]
    places = [section.find(step) for step in steps]
    assert -1 not in places
    assert places == sorted(places)


@pytest.mark.asyncio
@_each_setting
@pytest.mark.parametrize("todo_plan", [False, True])
async def test_a_subagent_gets_it_unless_it_has_its_own_prompt(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
    todo_plan: bool,
    setting: str,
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
        system_prompt=None,
        todo_plan=todo_plan,
        **{setting: True},
    )
    parent = _system_message(context)
    assert context.plugin_provider is not None
    instructions = {
        profile.agent_type: profile.instructions
        for profile in context.plugin_provider._project(context.plugins).agent_profiles
    }

    # None: it runs on its parent's.
    assert (instructions["helper"] is None) is not todo_plan
    assert (instructions["helper"] or parent).count(_SECTIONS[setting]) == 1
    assert instructions["own"] == "Do this."
