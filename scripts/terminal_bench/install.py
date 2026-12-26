"""The command that installs Vibe in a task's container."""

from __future__ import annotations

from pathlib import PurePosixPath
import shlex


def install_script(version: str | None, wheel: PurePosixPath | None = None) -> str:
    """Install a wheel, or else the published version (the latest one for None)."""
    if wheel is not None:
        package = str(wheel)
    else:
        package = f"mistral-vibe=={version}" if version else "mistral-vibe"
    # Without --python, uv takes the image's own Python. When Vibe's wheel does
    # not support it, uv builds the sources instead, which fails.
    return (
        "set -euo pipefail; "
        "command -v uv > /dev/null || "
        "curl -LsSf https://astral.sh/uv/install.sh | sh; "
        'export PATH="$HOME/.local/bin:$PATH"; '
        f"uv tool install --python 3.12 {shlex.quote(package)}; "
        "vibe --version"
    )
