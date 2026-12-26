"""The command that lets Harbor copy a trial's logs out of its container."""

from __future__ import annotations

from pathlib import PurePosixPath
import shlex


def copyable_script(logs: PurePosixPath) -> str:
    """Make every folder in ``logs`` writable by its owner.

    Vibe keeps its plugins in read-only folders. The copy gives a folder its mode
    before it fills it, so it stops at the first one and loses all that follows.
    Links are not followed: nothing outside of ``logs`` changes.
    """
    return f"chmod -R u+rwX {shlex.quote(str(logs))}"
