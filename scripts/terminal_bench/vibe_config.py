"""Vibe's configuration: what a series writes, and what it ran with."""

from __future__ import annotations

from collections.abc import Collection, Iterator
import json
import re
from typing import Any

# How Harbor writes Vibe's own Mistral provider.
_BUILT_IN_PROVIDER = {
    "name": "mistral",
    "api_base": "https://api.mistral.ai/v1",
    "api_key_env_var": "MISTRAL_API_KEY",
    "backend": "mistral",
}
_HIDDEN = "(hidden)"
_SECRET = re.compile(
    r"key|token|secret|passw|passphrase|credential|auth|header|cookie"
    r"|(^|_)(env|args|command)($|_)",
    re.IGNORECASE,
)
_LONGEST_VALUE = 80
# Turned on by --set, whatever the setting.
_SET_BY_THE_TOOL = {"strict_config"}


def without_harbor_choices(
    config: dict[str, Any], asked: Collection[str]
) -> dict[str, Any]:
    """Harbor's config.toml, with only the model settings in ``asked``.

    Harbor redefines the model and its provider. The model then has Harbor's
    temperature, and loses what Vibe's catalog knows of it: Vibe does not wait for
    the catalog when the file already defines the model. Here the file adjusts
    the catalog's model instead, as a user's does.
    """
    [provider], [model] = config["providers"], config["models"]
    kept = {name: model[name] for name in asked if name in model}
    config = {k: v for k, v in config.items() if k not in {"providers", "models"}}
    if provider != _BUILT_IN_PROVIDER:
        # Another endpoint was asked for: Vibe may know nothing of its models.
        config["providers"] = [provider]
        kept = {name: model[name] for name in ("name", "provider", "alias")} | kept
    return config | {"models": {model["alias"]: kept}}


def differences(
    a: Collection[dict[str, Any]], b: Collection[dict[str, Any]]
) -> list[str]:
    """The settings whose values differ between two sets of configurations."""
    values_a, values_b = _values(a), _values(b)
    lines = []
    for path in sorted((values_a.keys() | values_b.keys()) - _SET_BY_THE_TOOL):
        x, y = (values.get(path, {"unset"}) for values in (values_a, values_b))
        if x != y:
            lines.append(f"{path}: {_shown(path, x)} → {_shown(path, y)}")
    return lines


def without_secrets(value: Any, name: str = "") -> Any:
    """``value`` with what may be a credential hidden, whatever Vibe did of it."""
    if isinstance(value, dict):
        return {k: without_secrets(v, f"{name}.{k}") for k, v in value.items()}
    # A number or a switch is no credential, such as a limit of tokens.
    if isinstance(value, bool | int | float) or value is None:
        return value
    if any(_SECRET.search(part) for part in name.split(".")):
        return _HIDDEN
    if isinstance(value, list):
        return [without_secrets(item, name) for item in value]
    return re.sub(r"(://)[^/@\s]*@", rf"\1{_HIDDEN}@", value)


def _values(configs: Collection[dict[str, Any]]) -> dict[str, set[str]]:
    """Every value of each setting; "unset" stands for a trial without it."""
    settings = [
        {path: json.dumps(value) for path, value in _flat(config)} for config in configs
    ]
    paths = {path for one in settings for path in one}
    return {path: {one.get(path, "unset") for one in settings} for path in paths}


def _flat(value: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    """Each setting by its dotted path; an entry of a list goes by its name."""
    if isinstance(value, list) and value and all(_name(item) for item in value):
        value = {_name(item): item for item in value}
    if isinstance(value, dict) and value:
        for key, item in value.items():
            yield from _flat(item, f"{path}.{key}" if path else key)
    else:
        yield path, value


def _name(item: Any) -> str | None:
    return (item.get("alias") or item.get("name")) if isinstance(item, dict) else None


def _shown(path: str, values: set[str]) -> str:
    texts = set()
    for value in values:
        if value == "unset":
            texts.add(value)
            continue
        text = json.dumps(without_secrets(json.loads(value), path), ensure_ascii=False)
        texts.add(
            text if len(text) <= _LONGEST_VALUE else f"{text[:_LONGEST_VALUE]}..."
        )
    return " or ".join(sorted(texts))
