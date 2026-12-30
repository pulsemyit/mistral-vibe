"""Builtin hooks that hold the model's final answer for a note, once for each reason.

- ``enable_verification_reminder``: verify what it changed. Due when a file that
  is not documentation was modified after the last shell command.
- ``settle_open_choices``: settle, from the text of the request, the choices that
  could go two ways; when no words do, by the reading that gives every rule and
  value an effect. Due when the Turn modified a file or ran a command.
- ``try_neighbouring_cases``: after the correction of a defect, try other cases of
  its cause than the reported one. Due when the Turn modified a file that is not
  documentation; whether that corrected a defect is left to the model.

- ``answer_unattended_question``: in a headless run, answer once a final answer
  that asks the user something (see ``_unanswered_question``).

A ``post_tool_call`` hook records these facts per Turn. When the model then gives
its final answer, a ``post_agent_turn`` hook asks the Session to add one model-only
note to the Turn, which holds every reminder due: the Core keeps the answer and the
Turn goes on. The reminders rest on the Turn's tool calls only, never on the words
of the answer or of the user. Only the reply to a question reads the answer.

With ``enable_result_review``, the hook runs before the review, which skips an
answer that a note follows and so reads the final work.

Only ``file_system.write_file`` and ``file_system.edit`` count as
modifications, and only ``file_system.bash`` as a command: a file a command or
a subagent changes is not seen.

The handlers are Host-global, like the AGENTS.md builtin, and a Session binds
them when one of the settings is on as its context is built.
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
    RustTextContentBlock,
    RustToolSuccessResult,
)
from mistralai_vibe_local_harness.vibe import (
    AcceptOrRetryPostAgentHandler,
    CompiledHooks,
    HookContext,
    HookHandlers,
)
from vibe.app_server._unanswered_question import asks_the_user, concerns_risky_action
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

_VERIFICATION = (
    "Files were modified in this turn and no command has run"
    " since the last modification. Before you finish, either run the check that"
    " fits the change (tests, type check, build, linter) and report what it"
    " actually printed, or say plainly what you did not verify. If the user asked"
    " you not to run tests or commands, do not run them: only say what is"
    " unverified."
)

_OPEN_CHOICES = (
    "Before you finish, go back once over the choices you made in this turn:"
    " passages of the request, or of a document it points to, that can be read in"
    " two ways; points your answer flags as uncertain; given data or rules you left"
    " unused. For each one, read the source again and follow the exact words that"
    " settle it. If no words do, prefer the reading under which every given rule and"
    " value has an effect: a reading that leaves a rule never applied or a value never"
    " used needs words that support it, not the impression that it does not matter."
    " What the text itself sets aside stays aside. If the choice is still open, keep"
    " your work and state the assumption. Change your work, and check it again, only"
    " where this calls for something else than what you did. Using a value does not"
    " call for a new output: do not add anything that was not asked for. If there is"
    " no such choice, change nothing."
)

_NEIGHBOURING_CASES = (
    "If the work of this turn corrects a defect, the example you were given may be"
    " only one case of it. Name the general cause, not the example. Then actually run"
    " at least two cases that reach this cause in another way than the example: another"
    " number of items, another order, a partial state, something missing, another name"
    " or another place. If one fails, correct the cause, then check these cases and the"
    " example again. If the user asked you not to run tests or commands, do not run"
    " them: only name the cases you did not try. Do not add anything that was not asked"
    " for, and remove what you made only to try these cases. If this work corrects no"
    " defect, change nothing here."
)


# The reply ``answer_unattended_question`` sends. It never approves anything. A
# headless run prints its last answer only, so a delivered result is given again.
_UNANSWERED_QUESTION = (
    "Your answer asks the user something, and nobody can reply: no one attends this"
    " run. If the requested result is already delivered, redo nothing: only give"
    " your answer again without the question, since only your next message is kept."
    " Otherwise take the most likely reading, deliver the requested result and state"
    " the assumption you made. This reply is not an approval: do not run a"
    " destructive action, change a shared system or do anything that needs a"
    " permission or an approval you do not have. Leave that undone and say so."
)


@dataclass(frozen=True, slots=True)
class Reminders:
    """The reminders due after an answer, or those a note held."""

    verification: bool = False
    open_choices: bool = False
    neighbouring_cases: bool = False
    unanswered_question: bool = False

    def __bool__(self) -> bool:
        return (
            self.verification
            or self.open_choices
            or self.neighbouring_cases
            or self.unanswered_question
        )

    @property
    def note(self) -> str:
        parts: list[str] = []
        ending = "Then give your complete final answer."
        if self.unanswered_question:
            parts.append(_UNANSWERED_QUESTION)
        if self.open_choices:
            parts.append(_OPEN_CHOICES)
        if self.neighbouring_cases:
            parts.append(_NEIGHBOURING_CASES)
        if parts:
            ending = (
                "Then give your complete final answer again: it replaces the"
                " previous one."
            )
        if self.verification:
            parts.append(_VERIFICATION)
        text = "\n\n".join(parts)
        return f"<{VIBE_WARNING_TAG}>{text} {ending}</{VIBE_WARNING_TAG}>"


# Sends the reminders this Session takes into the running Turn, and returns them.
type Remind = Callable[[str, Reminders], Awaitable[Reminders]]

_SESSIONS: dict[str, weakref.WeakMethod[Remind]] = {}
# The Turn of each Session whose latest answer a note follows.
_CONTINUED: dict[str, str] = {}


def register_session(session_id: str, remind: Remind) -> None:
    """Remind the root Session ``session_id`` through its bound method ``remind``."""
    _SESSIONS[session_id] = weakref.WeakMethod(
        remind, lambda ref: _forget_session(session_id, ref)
    )


def _forget_session(session_id: str, ref: weakref.WeakMethod[Remind]) -> None:
    if _SESSIONS.get(session_id) is ref:
        del _SESSIONS[session_id]
        _CONTINUED.pop(session_id, None)


def is_continued(context: HookContext) -> bool:
    """Whether a note follows the answer ``context`` belongs to."""
    return _CONTINUED.get(context.session_id) == (context.turn_id or "")


def is_documentation(path: str) -> bool:
    name = PurePath(path).name.lower()
    return PurePath(name).suffix in _DOCUMENTATION_SUFFIXES and not name.startswith(
        _CODE_NAME_PREFIXES
    )


@dataclass(slots=True)
class _TurnFacts:
    turn_id: str
    unverified: bool = False
    worked: bool = False
    changed_code: bool = False
    sent_verification: bool = False
    sent_open_choices: bool = False
    sent_neighbouring_cases: bool = False

    @property
    def due(self) -> Reminders:
        return Reminders(
            verification=self.unverified and not self.sent_verification,
            open_choices=self.worked and not self.sent_open_choices,
            neighbouring_cases=self.changed_code and not self.sent_neighbouring_cases,
        )


def _affordable(context: HookContext) -> bool:
    """Whether the run's limits leave room to remind and get an answer.

    What a reminder spends cannot be predicted, so a token or price limit rules
    it out.
    """
    calls_left = context.model_calls_left
    return context.config.completion_budget is None and (
        calls_left is None or calls_left >= _MIN_MODEL_CALLS_LEFT
    )


def _awaits_the_user(hook_input: RustCompletionHookInput) -> bool:
    answer = "".join(
        part.text
        for part in hook_input.candidate.message.content
        if isinstance(part, RustTextContentBlock)
    )
    return asks_the_user(answer) and not concerns_risky_action(answer)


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
                turn = turn_facts(context)
                turn.unverified = False
                turn.worked = True
            elif (argument := _WRITE_TOOL_PATH_ARGUMENTS.get(call.name)) and (
                isinstance(hook_input.tool_result, RustToolSuccessResult)
            ):
                turn = turn_facts(context)
                turn.worked = True
                path = call.arguments.get(argument)
                if isinstance(path, str) and not is_documentation(path.strip()):
                    turn.unverified = True
                    turn.changed_code = True
        return RustPostToolCallHookResult(
            output=RustPostToolCallOutput(tool_result=hook_input.tool_result)
        )

    async def review(
        hook_input: RustCompletionHookInput, context: HookContext
    ) -> RustPostAgentTurnHookResult:
        _CONTINUED.pop(context.session_id, None)
        current = turn_facts(context)
        ref = _SESSIONS.get(context.session_id)
        remind = None if ref is None else ref()
        due = replace(current.due, unanswered_question=_awaits_the_user(hook_input))
        if (
            due
            and remind is not None
            and context.keep_answer is not None
            and _affordable(context)
        ):
            sent = await remind(current.turn_id, due)
            current.sent_verification |= sent.verification
            current.sent_open_choices |= sent.open_choices
            current.sent_neighbouring_cases |= sent.neighbouring_cases
            if sent:
                _CONTINUED[context.session_id] = current.turn_id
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
    "VERIFICATION_ANSWER_HOOK_BINDING_ID",
    "VERIFICATION_TOOL_HOOK_BINDING_ID",
    "Reminders",
    "is_continued",
    "is_documentation",
    "merge_verification_hooks",
    "register_session",
    "verification_hook_handlers",
]
