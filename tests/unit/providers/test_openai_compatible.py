import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime

import httpx

from proyecto_y.domain.errors import (
    AuthFailed,
    ContextTooLong,
    ProviderUnavailable,
    RateLimited,
)
from proyecto_y.domain.messages import Message, Role, TextPart
from proyecto_y.domain.streaming import CancelToken, Done, Failed, TextDelta, ToolUseDelta
from proyecto_y.providers.base import KnowsIfItReasons
from proyecto_y.providers.http_errors import looks_like_context
from proyecto_y.providers.openai_compatible import OpenAiCompatibleProvider


def _messages(text: str = "hola") -> list[Message]:
    return [Message(role=Role.USER, content=(TextPart(text),), created_at=datetime.now(UTC))]


def _sse(*objects: dict[str, object]) -> bytes:
    chunks = [f"data: {json.dumps(o)}\n\n".encode() for o in objects]
    return b"".join(chunks) + b"data: [DONE]\n\n"


def _provider(handler: object, **kw: object) -> OpenAiCompatibleProvider:
    return OpenAiCompatibleProvider(
        name="openai",
        model="gpt-x",
        base_url="https://api.ejemplo/v1",
        api_key="k",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),  # type: ignore[arg-type]
        **kw,  # type: ignore[arg-type]
    )


async def test_translate_sse_deltas() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_sse(
                {"choices": [{"delta": {"content": "ho"}}]},
                {"choices": [{"delta": {"content": "la"}}]},
                {
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                },
            ),
        )

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["ho", "la"]
    final = events[-1]
    assert isinstance(final, Done)
    assert final.usage.input_tokens == 5


async def test_requests_streaming_usage() -> None:
    captured: dict[str, object] = {}

    def handler(http_request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(http_request.content))
        return httpx.Response(200, content=_sse({"choices": [{"delta": {}}]}))

    async for _ in _provider(handler).stream(_messages(), cancel=CancelToken()):
        pass
    assert captured["stream_options"] == {"include_usage": True}


async def test_reassembles_truncated_tool_calls() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_sse(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "t1",
                                        "function": {"name": "buscar", "arguments": ""},
                                    }
                                ]
                            }
                        }
                    ]
                },
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"q":'}}]}}]},
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"gatos"}'}}]}}]},
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            ),
        )

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    fragments = "".join(e.partial_json for e in events if isinstance(e, ToolUseDelta))
    assert json.loads(fragments) == {"q": "gatos"}


async def test_401_is_auth_failed() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="no autorizado")

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    assert isinstance(events[0], Failed)
    assert isinstance(events[0].error, AuthFailed)


async def test_429_is_rate_limited_with_wait() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"retry-after": "12"}, text="calma")

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    error = events[0].error  # type: ignore[union-attr]
    assert isinstance(error, RateLimited)
    assert error.retry_after == 12.0


async def test_a_400_for_context_translates_to_context_too_long() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="This model's maximum context length is 8192 tokens")

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    assert isinstance(events[0], Failed)
    assert isinstance(events[0].error, ContextTooLong)


async def test_other_400s_remain_provider_unavailable() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="malformed request")

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    assert isinstance(events[0].error, ProviderUnavailable)


async def test_cost_is_calculated_if_there_is_a_tariff() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_sse(
                {
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000},
                }
            ),
        )

    provider = _provider(handler, cost_per_mtok_in=3.0, cost_per_mtok_out=15.0)
    events = [e async for e in provider.stream(_messages(), cancel=CancelToken())]
    final = events[-1]
    assert isinstance(final, Done)
    assert final.usage.cost_usd == 18.0


async def test_no_tariff_cost_is_unknown() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_sse(
                {
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10},
                }
            ),
        )

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    assert events[-1].usage.cost_usd is None  # type: ignore[union-attr]


async def test_if_endpoint_does_not_report_usage_it_is_estimated_and_marked() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_sse({"choices": [{"delta": {"content": "x"}}]}))

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    final = events[-1]
    assert isinstance(final, Done)
    assert final.usage.estimated is True
    assert final.usage.input_tokens > 0


async def test_recognizes_overflow_by_code_and_by_text() -> None:
    bodies = [
        '{"error": {"code": "context_length_exceeded", "message": "x"}}',
        "This model's maximum context length is 8192 tokens",
        "the prompt (including the system prompt) is too long",
        "input too large for model",
    ]
    for body in bodies:
        assert looks_like_context(body), body
    assert not looks_like_context("malformed request")


async def test_the_estimated_egress_is_not_reported_as_zero() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_sse({"choices": [{"delta": {"content": "una respuesta con varias palabras"}}]}),
        )

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    final = events[-1]
    assert isinstance(final, Done)
    assert final.usage.estimated is True
    assert final.usage.output_tokens > 0


async def test_two_tool_calls_do_not_mix_their_fragments() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        def chunk(name: str | None, arguments: str) -> dict[str, object]:
            function: dict[str, object] = {"arguments": arguments}
            if name:
                function["name"] = name
            return {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": function}]}}]}

        return httpx.Response(
            200,
            content=_sse(
                chunk("buscar", ""),
                chunk(None, '{"q":"gatos"}'),
                chunk("guardar", ""),
                chunk(None, '{"k":"v"}'),
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            ),
        )

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    by_id: dict[str, str] = {}
    for event in events:
        if isinstance(event, ToolUseDelta):
            by_id[event.id] = by_id.get(event.id, "") + event.partial_json

    assert len(by_id) == 2, f"se mezclaron las dos llamadas: {by_id}"
    for fragments in by_id.values():
        assert isinstance(json.loads(fragments), dict)


async def test_body_of_a_generic_400_is_not_lost() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="'content' must be a string, not an array")

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    assert "must be a string" in str(events[0].error)  # type: ignore[union-attr]


async def test_a_credential_in_the_body_does_not_propagate() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="rejected header: Bearer sk-abcdef0123456789xyz")

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    detail = str(events[0].error)  # type: ignore[union-attr]
    assert "sk-abcdef0123456789xyz" not in detail
    assert "<oculto>" in detail


async def test_cancel_does_not_emit_done() -> None:
    async def slow_body() -> AsyncIterator[bytes]:
        for i in range(50):
            await asyncio.sleep(0.05)
            obj = {"choices": [{"delta": {"content": f"parte{i} "}}]}
            yield f"data: {json.dumps(obj)}\n\n".encode()
        yield b"data: [DONE]\n\n"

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
        return httpx.Response(200, content=_sse({"choices": [{"delta": {}}]}))

    provider = _provider(handler, reasoning_effort="low")
    messages = _messages()
    async for _ in provider.stream(messages, cancel=CancelToken()):
        pass
    async for _ in provider.stream(messages, cancel=CancelToken(), think=True):
        pass
    sin, conn = (json.loads(c) for c in bodies)
    assert conn == sin


def test_compatible_does_not_answer_if_reasons() -> None:
    provider = OpenAiCompatibleProvider(name="x", model="m", base_url="http://x", api_key="k")
    assert not isinstance(provider, KnowsIfItReasons)
