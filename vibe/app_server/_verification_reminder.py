"""Builtin hooks that remind the model once to verify what it changed.

A ``post_tool_call`` hook records, per Turn, whether a file that is not
documentation was modified after the last shell command. When the model then
gives its final answer, a ``post_agent_turn`` hook asks the Session to add one
model-only note to the Turn: the Core keeps the answer and the Turn goes on.
The decision rests on the Turn's tool calls only, never on the words of the
answer or of the user.

Only ``file_system.write_file`` and ``file_system.edit`` count as
modifications, and only ``file_system.bash`` as a command: a file a command or
a subagent changes is not seen.

The handlers are Host-global, like the AGENTS.md builtin, and a Session binds
them when ``enable_verification_reminder`` is on as its context is built.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from pathlib import PurePath
import weakref

from mistralai_vibe_local_harness.protocol import (
    RustAcceptCandidate,
    RustAlwaysHookSelector,
    RustCompletionHookAccept,
    RustCompletionHookInput,
    RustHarnessHookBinding,
    RustPostAgentTurnHookResult,
    RustPostToolCallHookInput,
    RustPostToolCallHookResult,
    RustPostToolCallOutput,
    RustRuntimeBuiltinToolCall,
    RustToolSuccessResult,
)
from mistralai_vibe_local_harness.vibe import (
    AcceptOrRetryPostAgentHandler,
    CompiledHooks,
    HookContext,
    HookHandlers,
)
from vibe.utils import VIBE_WARNING_TAG

VERIFICATION_TOOL_HOOK_BINDING_ID = "builtin:verification_facts"
VERIFICATION_ANSWER_HOOK_BINDING_ID = "builtin:verification_reminder"

# A command, its result and the answer.
_MIN_MODEL_CALLS_LEFT = 3

_BASH_TOOL_NAME = "file_system.bash"
_WRITE_TOOL_PATH_ARGUMENTS = {
    "file_system.write_file": "path",
    "file_system.edit": "file_path",
}
_DOCUMENTATION_SUFFIXES = frozenset({
    ".adoc",
    ".markdown",
    ".md",
    ".mdx",
    ".rst",
    ".txt",
})
# Build inputs that carry a documentation suffix.
_CODE_NAME_PREFIXES = ("cmakelists", "constraints", "requirements")

REMINDER = (
    f"<{VIBE_WARNING_TAG}>Files were modified in this turn and no command has run"
    " since the last modification. Before you finish, either run the check that"
    " fits the change (tests, type check, build, linter) and report what it"
    " actually printed, or say plainly what you did not verify. If the user asked"
    " you not to run tests or commands, do not run them: only say what is"
    f" unverified. Then give your complete final answer.</{VIBE_WARNING_TAG}>"
)

# Sends the note into the running Turn; False when this Session takes none.
type Remind = Callable[[str, str], Awaitable[bool]]

_SESSIONS: dict[str, weakref.WeakMethod[Remind]] = {}


def register_session(session_id: str, remind: Remind) -> None:
    """Remind the root Session ``session_id`` through its bound method ``remind``."""
    _SESSIONS[session_id] = weakref.WeakMethod(
        remind, lambda ref: _forget_session(session_id, ref)
    )


def _forget_session(session_id: str, ref: weakref.WeakMethod[Remind]) -> None:
    if _SESSIONS.get(session_id) is ref:
        del _SESSIONS[session_id]


def is_documentation(path: str) -> bool:
    name = PurePath(path).name.lower()
    return PurePath(name).suffix in _DOCUMENTATION_SUFFIXES and not name.startswith(
        _CODE_NAME_PREFIXES
    )


@dataclass(slots=True)
class _TurnFacts:
    turn_id: str
    unverified: bool = False
    reminded: bool = False


def _affordable(context: HookContext) -> bool:
    """Whether the run's limits leave room to remind and get an answer.

    What a reminder spends cannot be predicted, so a token or price limit rules
    it out.
    """
    calls_left = context.model_calls_left
    return context.config.completion_budget is None and (
        calls_left is None or calls_left >= _MIN_MODEL_CALLS_LEFT
    )


def verification_hook_handlers() -> HookHandlers:
    """The Host-global builtin registry payload for ``configure_hook_handlers``."""
    facts: dict[str, _TurnFacts] = {}

    def turn_facts(context: HookContext) -> _TurnFacts:
        turn_id = context.turn_id or ""
        current = facts.get(context.session_id)
        if current is None or current.turn_id != turn_id:
            current = facts[context.session_id] = _TurnFacts(turn_id)
        return current

    async def record(
        hook_input: RustPostToolCallHookInput, context: HookContext
    ) -> RustPostToolCallHookResult:
        call = hook_input.tool_call.call
        if isinstance(call, RustRuntimeBuiltinToolCall):
            if call.name == _BASH_TOOL_NAME:
                turn_facts(context).unverified = False
            elif (argument := _WRITE_TOOL_PATH_ARGUMENTS.get(call.name)) and (
                isinstance(hook_input.tool_result, RustToolSuccessResult)
            ):
                path = call.arguments.get(argument)
                if isinstance(path, str) and not is_documentation(path.strip()):
                    turn_facts(context).unverified = True
        return RustPostToolCallHookResult(
            output=RustPostToolCallOutput(tool_result=hook_input.tool_result)
        )

    async def review(
        hook_input: RustCompletionHookInput, context: HookContext
    ) -> RustPostAgentTurnHookResult:
        current = turn_facts(context)
        ref = _SESSIONS.get(context.session_id)
        remind = None if ref is None else ref()
        if (
            current.unverified
            and not current.reminded
            and remind is not None
            and context.keep_answer is not None
            and _affordable(context)
        ):
            current.reminded = True
            if await remind(current.turn_id, REMINDER):
                context.keep_answer()
        return RustPostAgentTurnHookResult(
            output=RustCompletionHookAccept(acceptance=RustAcceptCandidate())
        )

    return HookHandlers(
        post_tool_call={VERIFICATION_TOOL_HOOK_BINDING_ID: record},
        post_agent_turn={
            VERIFICATION_ANSWER_HOOK_BINDING_ID: AcceptOrRetryPostAgentHandler(review)
        },
    )


def merge_verification_hooks(hooks: CompiledHooks) -> CompiledHooks:
    """Bind both builtin hook points after every existing binding."""
    order = max((binding.order for binding in hooks.bindings), default=-1) + 1
    bindings = (
        RustHarnessHookBinding(
            id=VERIFICATION_TOOL_HOOK_BINDING_ID,
            point="post_tool_call",
            order=order,
            selector=RustAlwaysHookSelector(),
        ),
        RustHarnessHookBinding(
            id=VERIFICATION_ANSWER_HOOK_BINDING_ID,
            point="post_agent_turn",
            order=order + 1,
            selector=RustAlwaysHookSelector(),
        ),
    )
    return replace(hooks, bindings=(*hooks.bindings, *bindings))


__all__ = [
    "REMINDER",
    "VERIFICATION_ANSWER_HOOK_BINDING_ID",
    "VERIFICATION_TOOL_HOOK_BINDING_ID",
    "is_documentation",
    "merge_verification_hooks",
    "register_session",
    "verification_hook_handlers",
]
