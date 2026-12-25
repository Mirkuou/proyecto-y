import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime

import httpx

from proyecto_y.domain.errors import AuthFailed, ContextTooLong
from proyecto_y.domain.messages import Message, Role, TextPart
from proyecto_y.domain.streaming import (
    CancelToken,
    Done,
    Failed,
    TextDelta,
    ToolUseDelta,
    ToolUseStart,
)
from proyecto_y.providers.anthropic_provider import AnthropicProvider
from proyecto_y.providers.base import KnowsIfItReasons


def _messages(text: str = "hola", rol: Role = Role.USER) -> list[Message]:
    return [Message(role=rol, content=(TextPart(text),), created_at=datetime.now(UTC))]


def _sse(*events: tuple[str, dict[str, object]]) -> bytes:
    return b"".join(f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n".encode() for name, data in events)


def _provider(handler: object, **kw: object) -> AnthropicProvider:
    return AnthropicProvider(
        model="claude-x",
        api_key="k",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),  # type: ignore[arg-type]
        **kw,  # type: ignore[arg-type]
    )


async def test_translates_text_deltas() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_sse(
                (
                    "content_block_delta",
                    {"index": 0, "delta": {"type": "text_delta", "text": "ho"}},
                ),
                (
                    "content_block_delta",
                    {"index": 0, "delta": {"type": "text_delta", "text": "la"}},
                ),
                (
                    "message_delta",
                    {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
                ),
                ("message_stop", {}),
            ),
        )

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["ho", "la"]
    assert isinstance(events[-1], Done)


async def test_the_system_prompt_goes_outside_messages() -> None:
    captured: dict[str, object] = {}

    def handler(http_request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(http_request.content))
        return httpx.Response(200, content=_sse(("message_stop", {})))

    messages = _messages("eres util", Role.SYSTEM) + _messages("hola")
    async for _ in _provider(handler).stream(messages, cancel=CancelToken()):
        pass

    assert captured["system"] == "eres util"
    assert len(captured["messages"]) == 1  # type: ignore[arg-type]


async def test_translates_tool_usage() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_sse(
                (
                    "content_block_start",
                    {
                        "index": 0,
                        "content_block": {"type": "tool_use", "id": "t1", "name": "buscar"},
                    },
                ),
                (
                    "content_block_delta",
                    {
                        "index": 0,
                        "delta": {"type": "input_json_delta", "partial_json": '{"q":"x"}'},
                    },
                ),
                ("message_stop", {}),
            ),
        )

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    beginnings = [e for e in events if isinstance(e, ToolUseStart)]
    assert beginnings and beginnings[0].id == "t1"


async def test_sum_input_tokens_of_message_start() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_sse(
                ("message_start", {"message": {"usage": {"input_tokens": 42}}}),
                (
                    "message_delta",
                    {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 7}},
                ),
                ("message_stop", {}),
            ),
        )

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    final = events[-1]
    assert isinstance(final, Done)
    assert final.usage.input_tokens == 42
    assert final.usage.output_tokens == 7


async def test_if_stream_ends_without_message_delta_it_is_estimated_and_marked() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_sse(
                (
                    "content_block_delta",
                    {"index": 0, "delta": {"type": "text_delta", "text": "una respuesta"}},
                ),
                ("message_stop", {}),
            ),
        )

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    final = events[-1]
    assert isinstance(final, Done)
    assert final.usage.estimated is True
    assert final.usage.output_tokens > 0


async def test_401_is_auth_failed() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="no autorizado")

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    assert isinstance(events[0], Failed)
    assert isinstance(events[0].error, AuthFailed)


async def test_a_400_for_context_translates_to_context_too_long() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="prompt is too long: 250000 tokens > 200000 maximum")

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    assert isinstance(events[0], Failed)
    assert isinstance(events[0].error, ContextTooLong)


async def test_entangled_blocks_do_not_confuse_their_identifiers() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_sse(
                ("content_block_start", {"index": 0, "content_block": {"type": "text"}}),
                (
                    "content_block_start",
                    {
                        "index": 1,
                        "content_block": {"type": "tool_use", "id": "toolA", "name": "buscar"},
                    },
                ),
                (
                    "content_block_delta",
                    {"index": 0, "delta": {"type": "text_delta", "text": "pensando "}},
                ),
                (
                    "content_block_delta",
                    {"index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"q":'}},
                ),
                (
                    "content_block_delta",
                    {"index": 0, "delta": {"type": "text_delta", "text": "en voz alta"}},
                ),
                (
                    "content_block_delta",
                    {
                        "index": 1,
                        "delta": {"type": "input_json_delta", "partial_json": '"gatos"}'},
                    },
                ),
                ("message_stop", {}),
            ),
        )

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    text = "".join(e.text for e in events if isinstance(e, TextDelta))
    fragments: dict[str, str] = {}
    for event in events:
        if isinstance(event, ToolUseDelta):
            fragments[event.id] = fragments.get(event.id, "") + event.partial_json

    assert text == "pensando en voz alta"
    assert fragments == {"toolA": '{"q":"gatos"}'}


async def test_a_credential_in_the_body_does_not_propagate() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="rejected: Bearer sk-abcdef0123456789xyz")

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    detail = str(events[0].error)  # type: ignore[union-attr]
    assert "sk-abcdef0123456789xyz" not in detail
    assert "<oculto>" in detail


async def test_cancel_does_not_emit_done() -> None:
    async def slow_body() -> AsyncIterator[bytes]:
        for i in range(50):
            await asyncio.sleep(0.05)
            data = {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": f"parte{i} "},
            }
            yield f"event: content_block_delta\ndata: {json.dumps(data)}\n\n".encode()

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=slow_body())

    cancel = CancelToken()
    collected: list[object] = []

    async def consume() -> list[object]:
        async for event in _provider(handler).stream(_messages(), cancel=cancel):
            collected.append(event)
        return collected

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.3)
    cancel.cancel()
    events = await asyncio.wait_for(task, timeout=5.0)

    assert any(isinstance(e, TextDelta) for e in events), "no se genero nada que cortar"
    assert not any(isinstance(e, Done) for e in events)
    assert not any(isinstance(e, Failed) for e in events)


async def test_reason_accepts_and_changes_nothing_of_what_is_sent() -> None:
    bodies: list[bytes] = []

    def handler(http_request: httpx.Request) -> httpx.Response:
        bodies.append(http_request.content)
        return httpx.Response(200, content=_sse(("message_stop", {})))

    provider = _provider(handler)
    messages = _messages("eres util", Role.SYSTEM) + _messages("hola")
    async for _ in provider.stream(messages, cancel=CancelToken()):
        pass
    async for _ in provider.stream(messages, cancel=CancelToken(), think=True):
        pass
    sin, conn = (json.loads(c) for c in bodies)
    assert conn == sin


def test_anthropic_does_not_answer_if_reasoning() -> None:
    assert not isinstance(AnthropicProvider(model="m", api_key="k"), KnowsIfItReasons)
