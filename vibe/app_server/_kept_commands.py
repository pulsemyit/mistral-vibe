"""Tells the model that commands outlive their timeout, when a session keeps them.

The Runtime does the keeping (``keep_timed_out_commands`` in its adapter config).
The bash tool's own description says that a command is stopped at its timeout.
"""

from __future__ import annotations

from vibe.core.config.vibe_schema import VibeConfigSchema

_INSTRUCTIONS = (
    "## Commands that outlive their call\n\n"
    "In this session, a `bash` command still running after `timeout_seconds` is not"
    " stopped, whatever the tool's description says. It goes on as a background"
    " process, and so does what a command leaves running with `&`. The result names"
    " the process: follow it with `tools.process.output`, wait for its end with"
    " `wait`, stop it with `tools.process.stop`. So run a long command directly:"
    " do not wrap it in `timeout` or `nohup`, do not hide its output behind `tail`,"
    " do not poll with `sleep`, and do not start it again."
)


def keeps_commands(
    config: VibeConfigSchema, *, command_environment: str, sandboxed: bool
) -> bool:
    return (
        config.keep_timed_out_commands
        and config.enable_background_processes
        and command_environment == "unix"
        and not sandboxed
    )


def with_kept_command_guidance(text: str, *, keeps: bool) -> str:
    return f"{text}\n\n{_INSTRUCTIONS}" if keeps else text


__all__ = ["keeps_commands", "with_kept_command_guidance"]
