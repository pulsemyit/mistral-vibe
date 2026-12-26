from __future__ import annotations

from pathlib import Path, PurePosixPath
import subprocess
import sys

import pytest

from scripts.terminal_bench.install import install_script


@pytest.mark.skipif(sys.platform == "win32", reason="The script runs in Linux images")
@pytest.mark.parametrize(
    ("version", "wheel", "package"),
    [
        ("3.2.9", None, "mistral-vibe==3.2.9"),
        (None, None, "mistral-vibe"),
        (None, PurePosixPath("/agent/vibe.whl"), "/agent/vibe.whl"),
    ],
)
def test_installs_with_python_3_12(
    tmp_path: Path, version: str | None, wheel: PurePosixPath | None, package: str
) -> None:
    bin_dir = tmp_path / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    calls = tmp_path / "calls.txt"
    for name in ("uv", "vibe"):
        command = bin_dir / name
        command.write_text(f'#!/bin/sh\necho "{name} $*" >> "{calls}"\n')
        command.chmod(0o755)

    subprocess.run(
        ["bash", "-c", install_script(version, wheel)],
        env={"HOME": str(tmp_path), "PATH": f"{bin_dir}:/usr/bin:/bin"},
        check=True,
    )

    assert calls.read_text().splitlines() == [
        f"uv tool install --python 3.12 {package}",
        "vibe --version",
    ]
