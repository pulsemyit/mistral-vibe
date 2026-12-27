"""Builtin hooks that tell the model, now and then, how long a Turn has run.

A model has no clock: left to guess, it can believe it has worked for hours after
one. A ``pre_agent_turn`` hook notes when a Turn starts. A ``post_tool_call`` hook
then gives the running Turn one model-only note once ``NOTE_INTERVAL_SECONDS`` have
passed since the Turn started or since the last note, and again after a compaction
dropped the note the model had read.

The note is new context at the model's next call. It is not part of a tool result,
which a ``run_typescript`` program would keep to itself, and it changes nothing the
model was already sent, so the cached prefix stays valid. It never extends a Turn.

Durations come from the monotonic clock: a changed system clock cannot make one
negative and, on Linux and macOS, a sleeping machine does not count. A Turn carried
on after a restart is timed from there, and its note says "at least".

The handlers are Host-global, like the AGENTS.md builtin, and a Session binds them
when ``show_elapsed_time`` is on as its context is built. Only root Sessions take
notes: a subagent runs without them.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from time import monotonic
import weakref

from mistralai_vibe_local_harness.protocol import (
    RustAlwaysHookSelector,
    RustHarnessHookBinding,
    RustMessage,
    RustPostToolCallHookInput,
    RustPostToolCallHookResult,
    RustPostToolCallOutput,
    RustPreAgentTurnContinue,
    RustPreAgentTurnHookInput,
    RustPreAgentTurnHookResult,
    RustTextContentBlock,
    RustUserMessage,
)
from mistralai_vibe_local_harness.vibe import CompiledHooks, HookContext, HookHandlers
from vibe.utils import VIBE_WARNING_TAG

ELAPSED_TIME_START_HOOK_BINDING_ID = "builtin:elapsed_time_start"
ELAPSED_TIME_TOOL_HOOK_BINDING_ID = "builtin:elapsed_time"

NOTE_INTERVAL_SECONDS = 600.0

# Sends a note about the Turn to its model: the Turn's id, then what is known of
# its duration. Returns the text sent, None when the Session takes none.
type Tell = Callable[[str, str], Awaitable[str | None]]

_SESSIONS: dict[str, weakref.WeakMethod[Tell]] = {}


def register_clock(session_id: str, tell: Tell) -> None:
    """Tell the root Session ``session_id`` the time through its bound method ``tell``."""
    _SESSIONS[session_id] = weakref.WeakMethod(
        tell, lambda ref: _forget_session(session_id, ref)
    )


def _forget_session(session_id: str, ref: weakref.WeakMethod[Tell]) -> None:
    if _SESSIONS.get(session_id) is ref:
        del _SESSIONS[session_id]


def format_duration(seconds: float) -> str:
    minutes = int(max(seconds, 0) // 60)
    if minutes == 0:
        return "less than 1 min"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min" if hours else f"{minutes} min"


def elapsed_time_note(elapsed: str, *, stops_at: float | None) -> str:
    """The note's text. ``stops_at`` is the run's time limit on the monotonic clock."""
    now = datetime.now().astimezone().isoformat(sep=" ", timespec="minutes")
    limit = (
        "No time limit was given."
        if stops_at is None
        else f"Time left before the run's limit: {format_duration(stops_at - monotonic())}."
    )
    return (
        f"<{VIBE_WARNING_TAG}>Clock, for information: it is {now}. Time since the"
        f" message that started this turn: {elapsed}. {limit}</{VIBE_WARNING_TAG}>"
    )


@dataclass(slots=True)
class _TurnClock:
    turn_id: str
    started: float
    from_start: bool
    told_at: float
    note: str | None = None
    """The last note sent, and whether a model call has carried it since."""
    read: bool = False

    def is_due(self, messages: Sequence[RustMessage]) -> bool:
        if self.note is not None:
            in_context = _holds(messages, self.note)
            if in_context:
                self.read = True
            else:
                # Read and gone: a compaction dropped it. Not read yet: still on
                # its way, so a second one would only pile up.
                return self.read
        return monotonic() - self.told_at >= NOTE_INTERVAL_SECONDS

    @property
    def elapsed(self) -> str:
        duration = format_duration(monotonic() - self.started)
        return duration if self.from_start else f"at least {duration}"


def _holds(messages: Sequence[RustMessage], note: str) -> bool:
    return any(
        isinstance(block, RustTextContentBlock) and note in block.text
        for message in reversed(messages)
        if isinstance(message, RustUserMessage)
        for block in message.content
    )


def elapsed_time_hook_handlers() -> HookHandlers:
    """The Host-global builtin registry payload for ``configure_hook_handlers``."""
    clocks: dict[str, _TurnClock] = {}

    def start_clock(context: HookContext, *, from_start: bool) -> _TurnClock:
        now = monotonic()
        clock = clocks[context.session_id] = _TurnClock(
            context.turn_id or "", now, from_start, told_at=now
        )
        return clock

    async def start(
        hook_input: RustPreAgentTurnHookInput, context: HookContext
    ) -> RustPreAgentTurnHookResult:
        if context.session_id in _SESSIONS:
            start_clock(context, from_start=True)
        return RustPreAgentTurnHookResult(
            output=RustPreAgentTurnContinue(user_content=list(hook_input.user_content))
        )

    async def tell_time(session_id: str, clock: _TurnClock) -> None:
        ref = _SESSIONS.get(session_id)
        tell = None if ref is None else ref()
        if tell is None:
            return
        # Before the wait: calls that end together get one note between them.
        clock.told_at = monotonic()
        clock.read = False
        clock.note = await tell(clock.turn_id, clock.elapsed)

    async def after_tool(
        hook_input: RustPostToolCallHookInput, context: HookContext
    ) -> RustPostToolCallHookResult:
        if context.session_id in _SESSIONS:
            clock = clocks.get(context.session_id)
            if clock is None or clock.turn_id != (context.turn_id or ""):
                clock = start_clock(context, from_start=False)
            if clock.is_due(context.messages):
                await tell_time(context.session_id, clock)
        return RustPostToolCallHookResult(
            output=RustPostToolCallOutput(tool_result=hook_input.tool_result)
        )

    return HookHandlers(
        pre_agent_turn={ELAPSED_TIME_START_HOOK_BINDING_ID: start},
        post_tool_call={ELAPSED_TIME_TOOL_HOOK_BINDING_ID: after_tool},
    )


def merge_elapsed_time_hooks(hooks: CompiledHooks) -> CompiledHooks:
    """Bind both builtin hook points after every existing binding."""
    order = max((binding.order for binding in hooks.bindings), default=-1) + 1
    bindings = (
        RustHarnessHookBinding(
            id=ELAPSED_TIME_START_HOOK_BINDING_ID,
            point="pre_agent_turn",
            order=order,
            selector=RustAlwaysHookSelector(),
        ),
        RustHarnessHookBinding(
            id=ELAPSED_TIME_TOOL_HOOK_BINDING_ID,
            point="post_tool_call",
            order=order + 1,
            selector=RustAlwaysHookSelector(),
        ),
    )
    return replace(hooks, bindings=(*hooks.bindings, *bindings))


__all__ = [
    "ELAPSED_TIME_START_HOOK_BINDING_ID",
    "ELAPSED_TIME_TOOL_HOOK_BINDING_ID",
    "NOTE_INTERVAL_SECONDS",
    "elapsed_time_hook_handlers",
    "elapsed_time_note",
    "format_duration",
    "merge_elapsed_time_hooks",
    "register_clock",
]
