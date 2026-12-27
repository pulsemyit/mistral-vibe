"""``stop_repeated_reasoning``: a reply whose reasoning repeats itself is stopped."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from dataclasses import replace
import json
from pathlib import Path
import random
from typing import Any, cast

import pytest
import tomli_w

pytest.importorskip("mistralai_vibe_local_harness.vibe")

from mistralai_vibe_local_harness.protocol import (
    RustCompletionResult,
    RustCompletionSucceededEvent,
    RustLLMCallAction,
    RustModelInputUpdate,
    RustModelMessageReplace,
    RustModelToolCatalogKeep,
    RustTextContentBlock,
    RustTokenUsage,
    RustUserMessage,
)
from mistralai_vibe_local_harness.vibe import (
    LocalRuntimeAdapterConfig,
    _completion,
    create_harness_host,
)
from mistralai_vibe_local_harness.vibe._completion import (
    REPEATED_REASONING_MESSAGE,
    RepeatedReasoning,
)
from mistralai_vibe_local_harness.vibe._runtime_config import ProviderStreamDelta
from tests.conftest import get_base_config
from vibe.app_server._listed_rows import ListedRows
from vibe.app_server._process_services import ProcessServices
from vibe.app_server._runtime import HarnessProcess
from vibe.app_server._session_hosts import NO_SESSION_HOSTS
from vibe.app_server._session_lease_poll import SharedSessionLeases
from vibe.app_server._unified_harness_backend_adapter import (
    UnifiedSessionContext,
    adapt_harness_host,
)
from vibe.app_server.events import TurnCompleted
from vibe.app_server.models import PublicMessageEntry, PublicTurn, TextContentBlock
from vibe.app_server.protocol import (
    PageRequest,
    SessionOptions,
    SessionReadParams,
    SessionStartParams,
    TurnStartParams,
)
from vibe.core.config.harness_files import HarnessFilesManager

pytestmark = [pytest.mark.asyncio, pytest.mark.timeout(60)]

_FEEDBACK = "it kept repeating the same passage word for word"


def _prose(length: int, *, seed: int = 0) -> str:
    """Text without a repeated passage, though its few words come back all the time."""
    words = ["the", "file", "reads", "a", "value", "then", "test", "is", "not", "done"]
    draw = random.Random(seed)
    text = ""
    while len(text) < length:
        text += " ".join(draw.choices(words, k=2_000)) + ".\n"
    return text[:length]


_PASSAGE = _prose(7_200, seed=1)
_LOOP = _PASSAGE * 40


async def _stopped_after(text: str, chunk_sizes: Iterable[int] = (700,)) -> int | None:
    """How much of ``text``, streamed as reasoning, was read before it was stopped."""
    watch = _completion._RepetitionWatch()
    sizes = list(chunk_sizes)
    read = index = 0
    while read < len(text):
        chunk = text[read : read + sizes[index % len(sizes)]]
        read += len(chunk)
        index += 1
        try:
            await watch.observe(ProviderStreamDelta(reasoning=chunk))
        except RepeatedReasoning:
            return read
    return None


async def test_a_passage_repeated_word_for_word_is_stopped_early() -> None:
    stopped = await _stopped_after(_LOOP)

    assert stopped is not None
    assert stopped < 7 * len(_PASSAGE)


async def test_a_loop_after_a_long_normal_start_is_stopped() -> None:
    start = _prose(300_000, seed=2)

    stopped = await _stopped_after(start + _LOOP)

    assert stopped is not None
    assert len(start) < stopped < len(start) + 7 * len(_PASSAGE)


async def test_a_short_passage_repeated_many_times_is_stopped() -> None:
    assert await _stopped_after("Wait, let me check the file again. " * 1_000)


def _long_reasoning() -> str:
    return _prose(600_000, seed=3)


def _numbered_table() -> str:
    return "".join(f"| {row} | ok | 0.00 | 0.00 | none |\n" for row in range(5_000))


def _equal_rows() -> str:
    """A table of 300 equal rows, about 9,000 characters, inside normal reasoning."""
    return (
        _prose(40_000, seed=4)
        + "| 0 | 0 | 0 | 0 | 0 | 0 | 0 |\n" * 300
        + _prose(40_000, seed=5)
    )


def _quoted_code() -> str:
    """The same 1,500 characters of code quoted 12 times, between new remarks."""
    code = _prose(1_500, seed=6)
    return "".join(code + _prose(2_500, seed=100 + turn) for turn in range(12))


@pytest.mark.parametrize(
    "text",
    [_long_reasoning(), _numbered_table(), _equal_rows(), _quoted_code()],
    ids=["long-reasoning", "numbered-table", "equal-rows", "quoted-code"],
)
async def test_reasoning_that_is_not_in_a_loop_is_never_stopped(text: str) -> None:
    assert await _stopped_after(text) is None


async def test_the_way_the_stream_is_cut_does_not_matter() -> None:
    text = _prose(12_345, seed=7) + _LOOP
    one_by_one = await _stopped_after(text, [1])
    assert one_by_one is not None
    draw = random.Random(8)
    uneven = [draw.randint(1, 3_000) for _ in range(200)]

    for sizes in ([3], [999], [1_000], [4_096], uneven):
        stopped = await _stopped_after(text, sizes)
        assert stopped is not None
        assert one_by_one <= stopped < one_by_one + max(sizes)

    # Even in one piece.
    assert await _stopped_after(text, [len(text)]) == len(text)


async def test_the_watch_keeps_only_the_recent_text() -> None:
    watch = _completion._RepetitionWatch()
    text = _prose(500_000, seed=9)

    for start in range(0, len(text), 777):
        await watch.observe(ProviderStreamDelta(reasoning=text[start : start + 777]))

    assert len(watch._recent) + len(watch._unchecked) <= 61_000


async def test_a_retried_stream_starts_afresh() -> None:
    watch = _completion._RepetitionWatch()
    almost = _LOOP[: 5 * len(_PASSAGE)]

    for _ in range(4):
        await watch.observe(ProviderStreamDelta(reasoning=almost))
        watch.restart()


def _action() -> RustLLMCallAction:
    return RustLLMCallAction(
        action_id="action",
        turn_id="turn",
        iteration=0,
        max_iterations=1,
        model_input=RustModelInputUpdate(
            messages=RustModelMessageReplace(
                revision=1,
                messages=[RustUserMessage(content=[RustTextContentBlock(text="go")])],
            ),
            tool_catalog=RustModelToolCatalogKeep(revision=0),
        ),
    )


class _Provider:
    """Streams one reply per call, its last one again past the end."""

    def __init__(self, *replies: list[ProviderStreamDelta]) -> None:
        self._replies = replies
        self.inputs: list[str] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in ("execute_mistral_completion", "execute_generic_completion"):
            monkeypatch.setattr(_completion, name, self)

    async def __call__(
        self, messages: list[Any], *_: object, on_delta: Any = None, **__: object
    ) -> RustCompletionResult:
        self.inputs.append(
            json.dumps([
                message.model_dump(mode="json", by_alias=True) for message in messages
            ])
        )
        for delta in self._replies[min(len(self.inputs), len(self._replies)) - 1]:
            if on_delta is not None:
                await on_delta(delta)
        return RustCompletionResult(
            parts=[RustTextContentBlock(text="done")],
            finish_reason="stop",
            usage=RustTokenUsage(input_tokens=1, output_tokens=1, total_tokens=2),
        )


_CHUNKS = [_LOOP[start : start + 700] for start in range(0, len(_LOOP), 700)]
_LOOPING_REASONING = [ProviderStreamDelta(reasoning=chunk) for chunk in _CHUNKS]
_LOOPING_ANSWER = [ProviderStreamDelta(text=chunk) for chunk in _CHUNKS]
_ANSWER = [ProviderStreamDelta(text="done")]


async def _complete(
    monkeypatch: pytest.MonkeyPatch,
    reply: list[ProviderStreamDelta],
    *,
    enabled: bool = True,
) -> RustCompletionResult:
    _Provider(reply).install(monkeypatch)
    event = await _completion.execute_completion(
        _action(),
        [RustUserMessage(content=[RustTextContentBlock(text="go")])],
        [],
        LocalRuntimeAdapterConfig(stop_repeated_reasoning=enabled),
    )
    assert isinstance(event, RustCompletionSucceededEvent)
    return event.result


async def test_a_stopped_reply_carries_a_message_and_none_of_its_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = await _complete(monkeypatch, _LOOPING_REASONING)

    assert result.parts == [RustTextContentBlock(text=REPEATED_REASONING_MESSAGE)]
    assert (result.finish_reason, result.repeated_passage) == ("length", True)
    assert 5_000 < result.usage.output_tokens < 7 * len(_PASSAGE) / 4


async def test_off_the_reply_is_read_to_its_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert LocalRuntimeAdapterConfig().stop_repeated_reasoning is False
    result = await _complete(monkeypatch, _LOOPING_REASONING, enabled=False)

    assert result.parts == [RustTextContentBlock(text="done")]
    assert "repeated_passage" not in result.model_dump(mode="json")


@pytest.mark.parametrize(
    "reply",
    [
        _LOOPING_ANSWER,
        [ProviderStreamDelta(tool_call=True)] * 1_000,
        [ProviderStreamDelta(tool_call=True), *_LOOPING_REASONING],
    ],
    ids=["answer", "tool-call", "reasoning-after-a-tool-call"],
)
async def test_answers_and_tool_calls_are_not_watched(
    monkeypatch: pytest.MonkeyPatch, reply: list[ProviderStreamDelta]
) -> None:
    result = await _complete(monkeypatch, reply)

    assert result.parts == [RustTextContentBlock(text="done")]


async def _run_turn(
    tmp_path: Path,
    config_dir: Path,
    services: ProcessServices,
    monkeypatch: pytest.MonkeyPatch,
    provider: _Provider,
    **settings: object,
) -> tuple[PublicTurn, list[str]]:
    """Run one turn of a real session; return it with the assistant's texts."""
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    provider.install(monkeypatch)
    (config_dir / "config.toml").write_text(
        tomli_w.dumps({**get_base_config(), "strict_config": True, **settings}),
        encoding="utf-8",
    )
    options = SessionOptions(cwd=str(tmp_path), auto_approve=True)
    process = HarnessProcess(HarnessFilesManager(sources=("user",)), services=services)
    context = replace(
        await process.build_unified_session_context(options),
        storage_root=str(tmp_path / "sessions"),
    )

    async def build_context(*_: object, **__: object) -> UnifiedSessionContext:
        return context

    host = adapt_harness_host(
        create_harness_host(),
        build_context,
        session_hosts=NO_SESSION_HOSTS,
        session_leases=SharedSessionLeases(),
        listed_rows=ListedRows(),
    )
    try:
        started = await host.start(
            SessionStartParams(agent_config=options, history_limit=100)
        )
        backend = started.backend
        read_params = SessionReadParams(
            session_id=backend.session_id, history=PageRequest(limit=100)
        )
        subscription = await backend.subscribe(read_params)
        result = await backend.start_turn(
            TurnStartParams(
                session_id=backend.session_id, message=[TextContentBlock(text="go")]
            )
        )
        assert result.after_response is not None
        result.after_response()
        turn: PublicTurn | None = None
        async with asyncio.timeout(30):
            async for envelope in subscription.events:
                if isinstance(envelope.event, TurnCompleted):
                    turn = envelope.event.turn
                    break
        await cast(Any, subscription.events).aclose()
        assert turn is not None
        read = await backend.read(read_params)
        return turn, [
            entry.text
            for entry in read.state.history or []
            if isinstance(entry, PublicMessageEntry) and entry.role == "assistant"
        ]
    finally:
        await host.shutdown()


async def test_the_model_is_told_why_and_answers_again(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
) -> None:
    """*Prepare*: A model that loops in its first reply, then answers.
    *Do*: Run a turn of a session with the setting on.
    *Assert*: The second request says why the first reply was discarded, without
      its text, and the turn ends on the second reply.
    """
    provider = _Provider(_LOOPING_REASONING, _ANSWER)

    turn, answers = await _run_turn(
        tmp_path,
        config_dir,
        process_services,
        monkeypatch,
        provider,
        stop_repeated_reasoning=True,
    )

    assert len(provider.inputs) == 2
    assert _FEEDBACK in provider.inputs[1]
    assert "output token limit" not in provider.inputs[1]
    assert _PASSAGE[:200] not in provider.inputs[1]
    assert REPEATED_REASONING_MESSAGE not in provider.inputs[1]
    assert (turn.status, turn.stop_reason) == ("completed", None)
    assert answers == ["done"]


async def test_a_model_that_never_stops_repeating_ends_the_turn(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
) -> None:
    """*Prepare*: A model that loops in every reply, and two retries a turn.
    *Do*: Run a turn of a session with the setting on.
    *Assert*: After three replies the turn completes, stopped at its length, with
      a message that says what happened.
    """
    provider = _Provider(_LOOPING_REASONING)

    turn, answers = await _run_turn(
        tmp_path,
        config_dir,
        process_services,
        monkeypatch,
        provider,
        stop_repeated_reasoning=True,
        output_limit_retries=2,
    )

    assert len(provider.inputs) == 3
    assert (turn.status, turn.stop_reason) == ("completed", "length")
    assert answers[-1] == REPEATED_REASONING_MESSAGE


async def test_off_a_session_reads_the_whole_reply(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_services: ProcessServices,
) -> None:
    provider = _Provider(_LOOPING_REASONING)

    turn, answers = await _run_turn(
        tmp_path, config_dir, process_services, monkeypatch, provider
    )

    assert len(provider.inputs) == 1
    assert (turn.status, turn.stop_reason) == ("completed", None)
    assert answers == ["done"]
