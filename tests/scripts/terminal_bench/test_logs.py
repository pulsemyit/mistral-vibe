from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from scripts.terminal_bench.logs import copyable_script

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="Needs Linux permissions, which do not stop root",
)

PACKAGE = "vibe-home/logs/session/plugins/packages/6c/digest"


def _write_logs(logs: Path) -> None:
    """What Vibe leaves, with the plugin folders as read-only as it makes them."""
    package = logs / PACKAGE
    (package / "ai.mistral.vibe").mkdir(parents=True)
    (package / "ai.mistral.vibe/plugin.json").write_text("{}")
    (logs / "vibe.txt").write_text("done")
    (package / "ai.mistral.vibe").chmod(0o500)
    package.chmod(0o500)


def _copy_as_docker_does(source: Path, target: Path) -> None:
    """In name order, each folder made with its mode before it is filled."""
    for path in sorted(source.iterdir()):
        copy = target / path.name
        if path.is_dir() and not path.is_symlink():
            copy.mkdir(mode=path.stat().st_mode & 0o777)
            _copy_as_docker_does(path, copy)
        elif path.is_file():
            copy.write_bytes(path.read_bytes())


def test_the_copy_reaches_what_comes_after_the_plugins(tmp_path: Path) -> None:
    logs = tmp_path / "agent"
    before, after = tmp_path / "before", tmp_path / "after"
    for folder in (logs, before, after):
        folder.mkdir()
    _write_logs(logs)

    with pytest.raises(PermissionError):
        _copy_as_docker_does(logs, before)
    assert not (before / "vibe.txt").exists()

    subprocess.run(["sh", "-c", copyable_script(PurePosixPath(logs))], check=True)
    _copy_as_docker_does(logs, after)

    assert (after / "vibe.txt").read_text() == "done"
    assert (after / PACKAGE / "ai.mistral.vibe/plugin.json").exists()


def test_nothing_outside_of_the_logs_changes(tmp_path: Path) -> None:
    logs, outside = tmp_path / "agent", tmp_path / "volume"
    for folder in (logs, outside):
        folder.mkdir()
    (logs / "link").symlink_to(outside)
    outside.chmod(0o500)

    subprocess.run(["sh", "-c", copyable_script(PurePosixPath(logs))], check=True)

    assert outside.stat().st_mode & 0o777 == 0o500


class _Container:
    """Runs the last step on real files; answers for every other command."""

    default_user = None

    def __init__(self, logs: Path, vibe_code: int, broken: bool) -> None:
        self.logs, self.vibe_code, self.broken = logs, vibe_code, broken
        self.commands: list[str] = []

    async def exec(self, command: str, **_: Any) -> Any:
        self.commands.append(command)
        code = 0
        if "vibe --auto-approve" in command:
            _write_logs(self.logs)
            code = self.vibe_code
        elif command.startswith("chmod -R"):
            if self.broken:
                raise RuntimeError("the container is gone")
            local = command.replace("/logs/agent", str(self.logs))
            code = subprocess.run(["sh", "-c", local]).returncode
        return SimpleNamespace(return_code=code, stdout="0", stderr="")


@pytest.mark.parametrize("account", [False, True])
@pytest.mark.parametrize("vibe_code", [0, 1])
@pytest.mark.parametrize("broken", [False, True])
@pytest.mark.asyncio
async def test_the_agent_leaves_logs_that_can_be_copied(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    account: bool,
    vibe_code: int,
    broken: bool,
) -> None:
    harbor = pytest.importorskip("harbor.agents.installed.base")
    from scripts.terminal_bench.vibe_agent import MeasuredVibe

    monkeypatch.setenv("MISTRAL_API_KEY", "unused")
    logs, copy = tmp_path / "agent", tmp_path / "copy"
    logs.mkdir()
    copy.mkdir()
    container: Any = _Container(logs, vibe_code, broken)
    context: Any = SimpleNamespace()
    agent = MeasuredVibe(
        logs_dir=tmp_path, model_name="mistral/m", thinking="max", account=account
    )

    # The run ends as Vibe did, whatever becomes of the last step.
    if vibe_code:
        with pytest.raises(harbor.NonZeroAgentExitCodeError):
            await agent.run("task", container, context)
    else:
        await agent.run("task", container, context)

    if not broken:
        _copy_as_docker_does(logs, copy)
        assert (copy / "vibe.txt").exists()
    [vibe] = [i for i, c in enumerate(container.commands) if "--auto-approve" in c]
    [last] = [i for i, c in enumerate(container.commands) if c.startswith("chmod -R")]
    assert vibe < last == len(container.commands) - 1
