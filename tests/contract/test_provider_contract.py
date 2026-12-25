import asyncio
import json
from datetime import UTC, datetime

import pytest

from proyecto_y.domain.messages import Message, Role, TextPart
from proyecto_y.domain.streaming import (
    CancelToken,
    Done,
    Failed,
    TextDelta,
    ToolSpec,
    ToolUseDelta,
    ToolUseStart,
)
from proyecto_y.providers.base import ModelProvider

from .conftest import Factory


def _messages(text: str) -> list[Message]:
    return [Message(role=Role.USER, content=(TextPart(text),), created_at=datetime.now(UTC))]


async def test_follows_protocol(factory: Factory) -> None:
    provider = factory(deltas=["x"])
    assert isinstance(provider, ModelProvider)
    assert provider.context_limit > 0
    assert provider.name


async def test_every_stream_ends_in_done_or_failed(factory: Factory) -> None:
    provider = factory(deltas=["hola"])
    events = [e async for e in provider.stream(_messages("di hola"), cancel=CancelToken())]
    assert events, "un stream nunca puede quedar vacio sin cancelacion"
    assert isinstance(events[-1], Done | Failed)


async def test_done_reports_non_negative_tokens(factory: Factory) -> None:
    provider = factory(deltas=["a", "b"])
    events = [e async for e in provider.stream(_messages("di ab"), cancel=CancelToken())]
    final = events[-1]
    assert isinstance(final, Done), f"el proveedor no llego a Done: {final!r}"
    assert final.usage.input_tokens >= 0
    assert final.usage.output_tokens >= 0


async def test_count_tokens_does_not_underestimate_real_consumption(factory: Factory) -> None:
    provider = factory(deltas=["x"])
    messages = _messages("Escribe la palabra: listo")
    estimated_value = provider.count_tokens(messages)

    events = [e async for e in provider.stream(messages, cancel=CancelToken())]
    final = events[-1]
    assert isinstance(final, Done), f"el proveedor no llego a Done: {final!r}"
    if final.usage.input_tokens > 0:
        assert estimated_value >= final.usage.input_tokens


async def test_token_count_is_cheap(factory: Factory) -> None:
    provider = factory(deltas=[])
    beginning = asyncio.get_running_loop().time()
    provider.count_tokens(_messages("x" * 5000))
    assert asyncio.get_running_loop().time() - beginning < 0.05


async def test_cancel_before_first_token_short_without_waiting(factory: Factory) -> None:
    provider = factory(deltas=["nunca"], prefill_delay=30.0)
    cancel = CancelToken()

    async def consume() -> list[object]:
        return [e async for e in provider.stream(_messages("escribe un ensayo muy largo"), cancel=cancel)]

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    cancel.cancel()

    events = await asyncio.wait_for(task, timeout=5.0)
    assert not any(isinstance(e, TextDelta) for e in events)
    assert not any(isinstance(e, Done) for e in events)


async def test_cancel_partial_short_response(factory: Factory) -> None:
    provider = factory(deltas=[str(i) for i in range(200)], delta_delay=0.01)
    cancel = CancelToken()
    collected: list[object] = []

    async def consume() -> None:
        async for event in provider.stream(_messages("cuenta del 1 al 200 muy despacio"), cancel=cancel):
            collected.append(event)

    task = asyncio.create_task(consume())
    await asyncio.sleep(1.0)
    cancel.cancel()
    await asyncio.wait_for(task, timeout=10.0)

    assert any(isinstance(e, TextDelta) for e in collected), "no se genero nada que cortar"
    assert not any(isinstance(e, Done) for e in collected)


async def test_produces_true_text(factory: Factory) -> None:
    provider = factory(deltas=["ok"])
    events = [e async for e in provider.stream(_messages("Responde solo con la palabra: listo"), cancel=CancelToken())]
    text = "".join(e.text for e in events if isinstance(e, TextDelta))
    assert text.strip()


async def test_tool_call_fragments_reassemble_into_valid_json(factory: Factory) -> None:
    provider = factory(deltas=[], tool_call=("t1", "buscar", '{"q":"gatos"}'))
    if not provider.supports_tools:
        pytest.skip(f"{provider.name} no admite herramientas")

    tool = ToolSpec(
        name="buscar",
        description="Busca algo en la memoria del usuario",
        input_schema={
            "type": "object",
            "properties": {"q": {"type": "string"}},
            "required": ["q"],
        },
    )
    events = [
        e
        async for e in provider.stream(
            _messages("Busca 'gatos' en mi memoria. Usa la herramienta."),
            tools=[tool],
            cancel=CancelToken(),
        )
    ]

    beginnings = [e for e in events if isinstance(e, ToolUseStart)]
    if not beginnings:
        pytest.skip("el modelo decidio no llamar a la herramienta")

    by_id: dict[str, list[str]] = {}
    for event in events:
        if isinstance(event, ToolUseDelta):
            by_id.setdefault(event.id, []).append(event.partial_json)

    for identifier, fragments in by_id.items():
        assert isinstance(json.loads("".join(fragments)), dict), (
            f"los fragmentos de {identifier} no reensamblan un objeto JSON"
        )
