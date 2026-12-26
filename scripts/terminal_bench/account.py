"""Run Vibe signed in with a Mistral account instead of an API key.

The sign-in lives in a Docker volume of its own, mounted in the agent's
container only. Vibe renews it in place, so a copy of it would stop working.
"""

from __future__ import annotations

from pathlib import PurePosixPath
import re
import shlex
from typing import Any

ACCOUNT_HOME = PurePosixPath("/vibe-auth")
TOKENS_FILENAME = "oidc_tokens.json"
# All that a trial may find of the ones before it.
_SIGN_IN_FILENAMES = (TOKENS_FILENAME, "auth_mechanism.json")


def compose_overlay(volume: str) -> dict[str, Any]:
    """Docker Compose overlay that mounts the volume in the agent's container.

    Harbor leaves overlays out of a separate verifier's container.
    """
    # A path or a "name:path" would mount something else than a volume.
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", volume):
        raise ValueError(f"Not a Docker volume name: {volume!r}")
    return {
        "services": {"main": {"volumes": [f"vibe-auth:{ACCOUNT_HOME}"]}},
        "volumes": {"vibe-auth": {"external": True, "name": volume}},
    }


def reset_script(home: PurePosixPath, logs: PurePosixPath, owner: str) -> str:
    """Leave only the sign-in in ``home``, and send Vibe's logs to ``logs``.

    History, memory, settings and trusted folders of a trial must not reach the
    next one. ``owner`` runs Vibe, which refuses a home that is not its own.
    """
    quoted_home, quoted_logs = shlex.quote(str(home)), shlex.quote(str(logs))
    kept = " ".join(f"! -name {name}" for name in _SIGN_IN_FILENAMES)
    return (
        "set -e; "
        f"test -d {quoted_home}; "
        f"find {quoted_home} -mindepth 1 -maxdepth 1 {kept} -exec rm -rf {{}} +; "
        f"mkdir -p {quoted_logs}; "
        f"ln -s {quoted_logs} {quoted_home}/logs; "
        f"chown -R {shlex.quote(owner)} {quoted_home} {quoted_logs}"
    )
