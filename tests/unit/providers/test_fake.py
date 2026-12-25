import asyncio
import json
from datetime import UTC, datetime

import pytest

from proyecto_y.domain.errors import ProviderUnavailable
from proyecto_y.domain.messages import Message, Role, TextPart
from proyecto_y.domain.streaming import (
    CancelToken,
    Done,
    Failed,
    ReasoningDelta,
    TextDelta,
    ToolUseDelta,
    ToolUseStart,
    Usage,
)
from proyecto_y.providers.base import KnowsIfItReasons
from proyecto_y.providers.fake import FakeProvider


def _messages(text: str = "hola") -> list[Message]:
    return [Message(role=Role.USER, content=(TextPart(text),), created_at=datetime.now(UTC))]


async def _collect(provider: FakeProvider, cancel: CancelToken | None = None) -> list[object]:
    return [e async for e in provider.stream(_messages(), cancel=cancel or CancelToken())]


async def test_emits_the_scheduled_deltas_and_ends_with_done() -> None:
    provider = FakeProvider(deltas=["ho", "la"])
    events = await _collect(provider)
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["ho", "la"]
    assert isinstance(events[-1], Done)


async def test_reported_usage_counts_egress_tokens() -> None:
    events = await _collect(FakeProvider(deltas=["a", "b", "c"]))
    final = events[-1]
    assert isinstance(final, Done)
    assert final.usage == Usage(input_tokens=1, output_tokens=3, cost_usd=None)


async def test_a_scheduled_failure_arrives_as_failed() -> None:
    events = await _collect(FakeProvider(fail_with=ProviderUnavailable("fake", "caido")))
    assert isinstance(events[0], Failed)


async def test_can_be_scheduled_to_emit_a_tool_call() -> None:
    provider = FakeProvider(deltas=[], tool_call=("t1", "buscar", '{"q":"gatos"}'))
    events = await _collect(provider)
    beginnings = [e for e in events if isinstance(e, ToolUseStart)]
    fragments = [e for e in events if isinstance(e, ToolUseDelta)]
    assert beginnings[0].name == "buscar"
    assert len(fragments) > 1, "el doble debe trocear, como hacen los proveedores reales"
    assert json.loads("".join(f.partial_json for f in fragments)) == {"q": "gatos"}


async def test_stop_reason_can_be_scheduled() -> None:
    events = await _collect(FakeProvider(deltas=["x"], stop_reason="max_tokens"))
    final = events[-1]
    assert isinstance(final, Done)
    assert final.stop_reason == "max_tokens"


async def test_cancel_halfway_short_stream() -> None:
    provider = FakeProvider(deltas=[str(i) for i in range(100)], delta_delay=0.01)
    cancel = CancelToken()
    collected: list[object] = []

    async def consume() -> None:
        async for event in provider.stream(_messages(), cancel=cancel):
            collected.append(event)

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    cancel.cancel()
    await asyncio.wait_for(task, timeout=2.0)

    assert 0 < len(collected) < 100


async def test_cancel_during_prefill_has_effect_without_waiting_for_any_delta() -> None:
    provider = FakeProvider(deltas=["nunca"], prefill_delay=30.0)
    cancel = CancelToken()

    async def consume() -> list[object]:
        return [e async for e in provider.stream(_messages(), cancel=cancel)]

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    cancel.cancel()

    events = await asyncio.wait_for(task, timeout=2.0)
    assert events == []


async def test_register_whatever_happened_to_assert_it() -> None:
    provider = FakeProvider(deltas=["x"])
    await _collect(provider)
    assert provider.calls == 1
    assert provider.last_messages is not None
    assert provider.last_messages[0].plain_text() == "hola"


def test_count_tokens_overestimates_always() -> None:
    provider = FakeProvider(deltas=[])
    messages = [Message(role=Role.USER, content=(TextPart("x" * 100),), created_at=datetime.now(UTC))]
    assert provider.count_tokens(messages) >= 40


async def test_an_unexpected_exception_exits_as_failed_and_is_not_raised() -> None:
    events = await _collect(FakeProvider(deltas=["a", "b", "c"], raise_after=2))
    assert isinstance(events[-1], Failed)
    assert len([e for e in events if isinstance(e, TextDelta)]) == 2


async def _reasoning(provider: FakeProvider, cancel: CancelToken | None = None) -> list[object]:
    return [e async for e in provider.stream(_messages(), cancel=cancel or CancelToken(), think=True)]


async def test_with_reasoning_emits_scripted_reasoning_before_text() -> None:
    events = await _reasoning(FakeProvider(reasoning=("a", "b"), deltas=("x",)))
    assert events[:3] == [ReasoningDelta("a"), ReasoningDelta("b"), TextDelta("x")]
    assert isinstance(events[3], Done)
    assert len(events) == 4


@pytest.mark.parametrize("kw", [{"think": False}, {}], ids=["razonar-false", "sin-razonar"])
async def test_without_reasoning_it_does_not_emit_reasoning(kw: dict[str, bool]) -> None:
    provider = FakeProvider(reasoning=("a", "b"), deltas=("x",))
    events = [e async for e in provider.stream(_messages(), cancel=CancelToken(), **kw)]
    assert events[0] == TextDelta("x")
    assert not any(isinstance(e, ReasoningDelta) for e in events)


async def test_registers_reasoning_of_each_call_in_order() -> None:
    provider = FakeProvider(deltas=("x",))
    for kw in ({"think": True}, {"think": False}, {}, {"think": True}):
        async for _ in provider.stream(_messages(), cancel=CancelToken(), **kw):
            pass
    assert provider.reason_per_call == [True, False, False, True]


async def test_a_scheduled_failure_also_logs_reasoning() -> None:
    provider = FakeProvider(fail_with=ProviderUnavailable("fake", "caido"))
    await _reasoning(provider)
    assert provider.reason_per_call == [True]


@pytest.mark.parametrize("reasons", [True, False, None])
async def test_reasoning_knows_returns_programmed_output(reasons: bool | None) -> None:
    assert await FakeProvider(reasons=reasons).can_reason() is reasons


async def test_by_default_the_double_does_not_reason() -> None:
    assert await FakeProvider().can_reason() is False


def test_the_double_knows_how_to_answer_if_reasoning() -> None:
    assert isinstance(FakeProvider(), KnowsIfItReasons)


async def test_cancel_between_reasoning_chunks_stops_stream() -> None:
    provider = FakeProvider(reasoning=[str(i) for i in range(100)], deltas=("nunca",), delta_delay=0.01)
    cancel = CancelToken()
    collected: list[object] = []

    async def consume() -> None:
        async for event in provider.stream(_messages(), cancel=cancel, think=True):
            collected.append(event)

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    cancel.cancel()
    await asyncio.wait_for(task, timeout=2.0)

    assert 0 < len(collected) < 100
    assert all(isinstance(e, ReasoningDelta) for e in collected)


async def test_reasoning_also_waits_for_prefill() -> None:
    provider = FakeProvider(reasoning=("a",), deltas=("x",), prefill_delay=30.0)
    cancel = CancelToken()
    task = asyncio.create_task(_reasoning(provider, cancel))
    await asyncio.sleep(0.05)
    cancel.cancel()
    assert await asyncio.wait_for(task, timeout=2.0) == []


async def test_cancelled_before_start_does_not_emit_reasoning() -> None:
    cancel = CancelToken()
    cancel.cancel()
    assert await _reasoning(FakeProvider(reasoning=("a",), deltas=("x",)), cancel) == []


async def test_raw_failure_can_crash_mid_reasoning() -> None:
    provider = FakeProvider(reasoning=("a", "b", "c"), deltas=("x",), raise_after=2)
    events = await _reasoning(provider)
    assert events[:2] == [ReasoningDelta("a"), ReasoningDelta("b")]
    assert isinstance(events[2], Failed)
    assert len(events) == 3


async def test_reasoning_counts_as_egress() -> None:
    events = await _reasoning(FakeProvider(reasoning=("a", "b"), deltas=("x",)))
    final = events[-1]
    assert isinstance(final, Done)
    assert final.usage.output_tokens == 3
