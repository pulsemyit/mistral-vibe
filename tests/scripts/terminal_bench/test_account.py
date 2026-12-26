from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

import pytest

from scripts.terminal_bench.account import reset_script
from scripts.terminal_bench.settings import merge_settings


@pytest.mark.skipif(sys.platform == "win32", reason="runs in Linux containers")
def test_the_reset_leaves_only_the_sign_in(tmp_path: Path) -> None:
    home, logs = tmp_path / "vibe auth", tmp_path / "agent" / "logs"
    previous_logs = tmp_path / "previous"
    for folder in (home / "memories", previous_logs):
        folder.mkdir(parents=True)
        (folder / "kept.txt").touch()
    for name in ("oidc_tokens.json", "auth_mechanism.json", "config.toml", ".env"):
        (home / name).write_text(name)
    (home / "logs").symlink_to(previous_logs)
    script = reset_script(
        PurePosixPath(home), PurePosixPath(logs), owner=str(os.getuid())
    )

    # Twice: the second trial meets what the first one left.
    for _ in range(2):
        subprocess.run(["sh", "-c", script], check=True)

    assert sorted(p.name for p in home.iterdir()) == [
        "auth_mechanism.json",
        "logs",
        "oidc_tokens.json",
    ]
    assert (home / "oidc_tokens.json").read_text() == "oidc_tokens.json"
    assert (home / "logs").resolve() == logs.resolve()
    # The link went, not the logs of the trial before.
    assert (previous_logs / "kept.txt").exists()


def test_settings_merge_into_tables() -> None:
    config = {"a": 1, "tools": {"x": 1, "y": 2}}

    merged = merge_settings(config, {"b": 2, "tools": {"y": 3}})

    assert merged == {"a": 1, "b": 2, "tools": {"x": 1, "y": 3}}
    assert config["tools"] == {"x": 1, "y": 2}
