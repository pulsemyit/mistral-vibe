from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tomllib
from typing import Any

import pytest
import tomli_w

from scripts.terminal_bench.report import compare
from scripts.terminal_bench.trials import Status, Trial
from scripts.terminal_bench.vibe_config import differences, without_harbor_choices
from vibe.core.config import VibeConfigSchema, build_default_orchestrator
from vibe.core.config.layers.model_catalog import apply_model_catalog
from vibe.core.model_catalog import parse_model_catalog_response

MODEL = "mistral-5-0-nano"
# What Harbor 0.25.0 writes; test_harbor_writes_this checks it where it is installed.
HARBOR_CONFIG: dict[str, Any] = {
    "active_model": MODEL,
    "enable_telemetry": False,
    "enable_update_checks": False,
    "enable_auto_update": False,
    "enable_notifications": False,
    "providers": [
        {
            "name": "mistral",
            "api_base": "https://api.mistral.ai/v1",
            "api_key_env_var": "MISTRAL_API_KEY",
            "backend": "mistral",
        }
    ],
    "models": [
        {
            "name": MODEL,
            "provider": "mistral",
            "alias": MODEL,
            "temperature": 0.2,
            "thinking": "max",
        }
    ],
}


def _agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **options: Any) -> Any:
    pytest.importorskip("harbor")
    from scripts.terminal_bench.vibe_agent import MeasuredVibe

    monkeypatch.setenv("MISTRAL_API_KEY", "unused")
    return MeasuredVibe(
        logs_dir=tmp_path, model_name=f"mistral/{MODEL}", thinking="max", **options
    )


def test_harbor_writes_this(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent = _agent(tmp_path, monkeypatch)
    harbor_agent = type(agent).__mro__[1]

    written = tomllib.loads(harbor_agent._build_config_toml(agent))
    for price in ("input_price", "output_price"):
        written["models"][0].pop(price, None)

    assert written == HARBOR_CONFIG


def test_the_agent_writes_only_what_was_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    written = _agent(tmp_path, monkeypatch)._build_config_toml()

    assert "temperature" not in written
    config = tomllib.loads(written)
    assert config["models"] == {MODEL: {"thinking": "max"}}
    assert "providers" not in config
    assert config["enable_telemetry"] is False


def test_the_agent_writes_a_temperature_that_was_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = {"models": {MODEL: {"temperature": 0.5}}}

    written = _agent(tmp_path, monkeypatch, settings=settings)._build_config_toml()

    models = tomllib.loads(written)["models"]
    assert models == {MODEL: {"thinking": "max", "temperature": 0.5}}


def test_another_endpoint_keeps_its_provider_and_model() -> None:
    [provider] = HARBOR_CONFIG["providers"]
    provider = provider | {"api_base": "http://127.0.0.1:1/v1"}

    config = without_harbor_choices(
        HARBOR_CONFIG | {"providers": [provider]}, ["thinking"]
    )

    assert config["providers"] == [provider]
    [model] = config["models"].values()
    assert model == {
        "name": MODEL,
        "provider": "mistral",
        "alias": MODEL,
        "thinking": "max",
    }


async def _loaded(config_dir: Path, config: dict[str, Any]) -> VibeConfigSchema:
    """What Vibe makes of a config.toml, once it has its catalog."""
    (config_dir / "config.toml").write_text(tomli_w.dumps(config))
    catalog = parse_model_catalog_response({
        "models": [
            {
                "id": MODEL,
                "label": "Nano",
                "max_context_length": 262144,
                "capabilities": {"function_calling": True, "vision": True},
                "parameters": {
                    "temperature": 0.7,
                    "reasoning": ["none", "high", "max"],
                    "auto_compact_threshold": 200000,
                },
            }
        ]
    })
    assert catalog is not None
    orchestrator = await build_default_orchestrator()
    await apply_model_catalog(orchestrator, catalog)
    return orchestrator.config


@pytest.mark.asyncio
async def test_vibe_runs_its_own_model_but_for_the_thinking(config_dir: Path) -> None:
    own = await _loaded(config_dir, {"active_model": MODEL})
    measured = await _loaded(
        config_dir, without_harbor_choices(HARBOR_CONFIG, ["thinking"])
    )

    model = own.get_active_model()
    assert (model.name, model.temperature) == (MODEL, 0.7)
    assert measured.get_active_model() == model.model_copy(update={"thinking": "max"})
    changed = differences(
        [own.model_dump(mode="json")], [measured.model_dump(mode="json")]
    )
    turned_off = {key for key, value in HARBOR_CONFIG.items() if value is False}
    assert {line.split(":")[0] for line in changed} - turned_off == {
        f"models.{MODEL}.thinking"
    }


def _trial(config: dict[str, Any] | None) -> Trial:
    return Trial(
        task="one",
        trial="one__x",
        status=Status.PASSED,
        score=1.0,
        cause=None,
        message=None,
        version="1",
        commit=None,
        model="m",
        thinking="max",
        settings={},
        duration_s=1.0,
        steps=1,
        input_tokens=1,
        cached_input_tokens=0,
        output_tokens=1,
        reasoning_tokens=None,
        task_checksum="sum",
        config=config,
    )


def test_compare_lists_the_settings_that_differ() -> None:
    a = {
        "models": {"m": {"temperature": 0.2, "thinking": "max"}},
        "providers": [{"name": "p", "api_base": "https://me:pw-a@host/v1"}],
        "tools": {"x": {"api_key": "secret-a"}},
        "strict_config": False,
    }
    b = {
        "models": {"m": {"temperature": 1.0, "thinking": "max"}},
        "providers": [{"name": "p", "api_base": "https://me:pw-b@host/v1"}],
        "tools": {"x": {"api_key": "secret-b"}},
        "strict_config": True,
        "new": [1],
    }

    text = compare([_trial(a)], [_trial(b)]).text

    listed = [line for line in text.splitlines() if line.startswith("- ")]
    assert listed == [
        "- models.m.temperature: 0.2 → 1.0",
        "- new: unset → [1]",
        '- providers.p.api_base: "https://(hidden)@host/v1" → "https://(hidden)@host/v1"',
        '- tools.x.api_key: "(hidden)" → "(hidden)"',
    ]
    assert "secret-" not in text and "pw-" not in text


def test_compare_says_when_the_settings_are_the_same() -> None:
    config = {"models": {"m": {"temperature": 1.0}}}

    text = compare([_trial(config)], [_trial(dict(config))]).text

    assert "Settings: the same on both sides." in text


def test_compare_does_without_an_exported_configuration() -> None:
    result = compare([_trial(None)], [_trial({"a": 1})])

    assert "A: 0 of 1 counted trials exported their configuration." in result.text
    assert "Settings not compared." in result.text
    assert result.scores == {"one": (1.0, 1.0)}


def test_compare_shows_a_setting_that_varies_within_a_series() -> None:
    a = [_trial({"a": 1}), _trial({"a": 2})]
    b = [_trial({"a": 1})]

    assert "- a: 1 or 2 → 1" in compare(a, b).text


def test_a_secret_given_as_a_setting_is_not_shown() -> None:
    trial = replace(_trial(None), settings={"tools": {"x": {"api_key": "secret-a"}}})

    assert "secret-a" not in compare([trial], [trial]).text
