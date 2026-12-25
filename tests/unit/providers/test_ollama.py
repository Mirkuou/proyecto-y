import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime

import httpx
import pytest

from proyecto_y.domain.errors import ProviderUnavailable, ReasoningNotSupported
from proyecto_y.domain.messages import ImagePart, Message, Role, TextPart
from proyecto_y.domain.streaming import (
    CancelToken,
    Done,
    Failed,
    ReasoningDelta,
    TextDelta,
    ToolSpec,
    ToolUseStart,
)
from proyecto_y.providers.base import KnowsIfItReasons
from proyecto_y.providers.ollama import OllamaProvider


def _messages(text: str = "hola") -> list[Message]:
    return [Message(role=Role.USER, content=(TextPart(text),), created_at=datetime.now(UTC))]


def _lines(*objects: dict[str, object]) -> bytes:
    return b"".join(json.dumps(o).encode() + b"\n" for o in objects)


def _provider(handler: object) -> OllamaProvider:
    transport = httpx.MockTransport(handler)  # type: ignore[arg-type]
    return OllamaProvider(model="qwen3.5:9b", client=httpx.AsyncClient(transport=transport))


async def test_translate_fragments_to_text_delta() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_lines(
                {"message": {"content": "ho"}, "done": False},
                {"message": {"content": "la"}, "done": False},
                {"done": True, "done_reason": "stop", "prompt_eval_count": 7, "eval_count": 2},
            ),
        )

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["ho", "la"]
    final = events[-1]
    assert isinstance(final, Done)
    assert final.usage.input_tokens == 7
    assert final.usage.output_tokens == 2
    assert final.usage.cost_usd is None


async def test_send_think_false_to_avoid_paying_reasoning() -> None:
    captured: dict[str, object] = {}

    def handler(http_request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(http_request.content))
        return httpx.Response(200, content=_lines({"done": True, "done_reason": "stop"}))

    async for _ in _provider(handler).stream(_messages(), cancel=CancelToken()):
        pass
    assert captured["think"] is False


async def test_translates_tool_calls() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_lines(
                {
                    "message": {"tool_calls": [{"function": {"name": "buscar", "arguments": {"q": "gatos"}}}]},
                    "done": False,
                },
                {"done": True, "done_reason": "stop"},
            ),
        )

    tools = [ToolSpec("buscar", "busca", {"type": "object"})]
    events = [e async for e in _provider(handler).stream(_messages(), tools=tools, cancel=CancelToken())]
    beginnings = [e for e in events if isinstance(e, ToolUseStart)]
    assert beginnings and beginnings[0].name == "buscar"


async def test_images_travel_in_base64() -> None:
    captured: dict[str, object] = {}

    def handler(http_request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(http_request.content))
        return httpx.Response(200, content=_lines({"done": True, "done_reason": "stop"}))

    messages = [
        Message(
            role=Role.USER,
            content=(TextPart("que ves?"), ImagePart(b"\x89PNG", "image/png")),
            created_at=datetime.now(UTC),
        )
    ]
    async for _ in _provider(handler).stream(messages, cancel=CancelToken()):
        pass
    assert captured["messages"][0]["images"]  # type: ignore[index]


async def test_a_downed_server_translates_to_provider_unavailable() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("conexion rechazada")

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    assert isinstance(events[0], Failed)
    assert isinstance(events[0].error, ProviderUnavailable)


@pytest.mark.parametrize("code", [404, 500])
async def test_error_codes_do_not_escape_like_httpx(code: int) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(code, text="boom")

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    assert isinstance(events[0], Failed)


async def test_an_undecipherable_line_arrives_as_failed_and_not_as_exception() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b'{"message": {"content": "ho"}}\n{ROTO\n')

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    assert any(isinstance(e, Failed) for e in events)


def test_base_url_is_public_and_without_trailing_slash() -> None:
    assert OllamaProvider(model="m").base_url == "http://127.0.0.1:11434"
    assert OllamaProvider(model="m", base_url="http://x:1/").base_url == "http://x:1"


_END = _lines({"done": True, "done_reason": "stop"})

Response = Callable[[], httpx.Response]


def _show(capabilities: object) -> Response:
    return lambda: httpx.Response(200, json={"capabilities": capabilities})


class _Ollama:
    def __init__(self, *responses: Response) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []
        self.chat_body: dict[str, object] | None = None

    def __call__(self, http_request: httpx.Request) -> httpx.Response:
        self.requests.append(http_request)
        if http_request.url.path == "/api/show":
            return self.responses.pop(0)()
        self.chat_body = json.loads(http_request.content)
        return httpx.Response(200, content=_END)


async def _sent_body(provider: OllamaProvider, server: _Ollama, **kw: bool) -> dict[str, object]:
    async for _ in provider.stream(_messages(), cancel=CancelToken(), **kw):
        pass
    assert server.chat_body is not None
    return server.chat_body


async def test_reason_without_asking_if_the_model_knows_sends_think_false() -> None:
    server = _Ollama()
    body = await _sent_body(_provider(server), server, think=True)
    assert body["think"] is False
    assert [p.url.path for p in server.requests] == ["/api/chat"]


async def test_reasoning_with_a_model_that_knows_sends_think_true() -> None:
    server = _Ollama(_show(["completion", "tools", "thinking"]))
    provider = _provider(server)
    assert await provider.can_reason() is True
    body = await _sent_body(provider, server, think=True)
    assert body["think"] is True


async def test_reasoning_with_a_model_that_doesnt_know_sends_think_false() -> None:
    server = _Ollama(_show(["completion", "tools"]))
    provider = _provider(server)
    assert await provider.can_reason() is False
    body = await _sent_body(provider, server, think=True)
    assert body["think"] is False


@pytest.mark.parametrize("kw", [{"think": False}, {}], ids=["razonar-false", "sin-razonar"])
async def test_without_requesting_reasoning_a_model_that_knows_does_not_reason(kw: dict[str, bool]) -> None:
    server = _Ollama(_show(["completion", "tools", "thinking"]))
    provider = _provider(server)
    assert await provider.can_reason() is True
    body = await _sent_body(provider, server, **kw)
    assert body["think"] is False


async def test_reason_only_changes_think_in_the_body() -> None:
    server = _Ollama(_show(["thinking"]))
    provider = _provider(server)
    await provider.can_reason()
    sin = await _sent_body(provider, server)
    conn = await _sent_body(provider, server, think=True)
    assert conn == {**sin, "think": True}


async def test_reasoning_asks_api_show_for_this_model() -> None:
    server = _Ollama(_show(["completion", "tools", "thinking"]))
    assert await _provider(server).can_reason() is True
    (http_request,) = server.requests
    assert http_request.method == "POST"
    assert str(http_request.url) == "http://127.0.0.1:11434/api/show"
    assert json.loads(http_request.content) == {"model": "qwen3.5:9b"}


@pytest.mark.parametrize(
    ("capabilities", "expected"),
    [
        (["completion", "tools", "thinking"], True),
        (["completion", "tools"], False),
        ([], False),
    ],
    ids=["con-thinking", "sin-thinking", "vacia"],
)
async def test_reasoning_checks_if_capabilities_brings_thinking(capabilities: list[str], expected: bool) -> None:
    server = _Ollama(_show(capabilities))
    assert await _provider(server).can_reason() is expected


@pytest.mark.parametrize("capabilities", [["thinking"], ["completion"]], ids=["sabe", "no-sabe"])
async def test_the_response_is_saved_and_not_asked_again(capabilities: list[str]) -> None:
    server = _Ollama(_show(capabilities))
    provider = _provider(server)
    first = await provider.can_reason()
    second = await provider.can_reason()
    assert first is second is ("thinking" in capabilities)
    assert len(server.requests) == 1


def _rejected_connection() -> httpx.Response:
    raise httpx.ConnectError("conexion rechazada")


@pytest.mark.parametrize(
    "failure",
    [
        lambda: httpx.Response(500, text="boom"),
        lambda: httpx.Response(404, json={"error": "model 'qwen3.5:9b' not found"}),
        lambda: httpx.Response(500, json={"capabilities": ["thinking"]}),
        _rejected_connection,
        lambda: httpx.Response(200, text="esto no es json"),
        _show("thinking"),
        lambda: httpx.Response(200, json={}),
        lambda: httpx.Response(200, json=["thinking"]),
    ],
    ids=[
        "http-500",
        "http-404",
        "http-500-con-cuerpo-valido",
        "conexion-rechazada",
        "json-ilegible",
        "capabilities-cadena",
        "sin-capabilities",
        "json-que-no-es-objeto",
    ],
)
async def test_no_valid_response_returns_none_and_next_asks_again(
    failure: Response,
) -> None:
    server = _Ollama(failure, _show(["thinking"]))
    provider = _provider(server)
    assert await provider.can_reason() is None
    assert await provider.can_reason() is True
    assert len(server.requests) == 2


async def test_a_base_url_that_is_not_a_url_returns_none_without_saving_it() -> None:
    server = _Ollama(_show(["thinking"]))
    provider = OllamaProvider(
        model="qwen3.5:9b",
        base_url="http://localhost:abc",
        client=httpx.AsyncClient(transport=httpx.MockTransport(server)),
    )
    assert await provider.can_reason() is None
    assert server.requests == []
    provider.base_url = "http://127.0.0.1:11434"
    assert await provider.can_reason() is True
    assert len(server.requests) == 1


async def test_cancel_question_does_not_swallow_cancellation() -> None:
    reached = asyncio.Event()
    never = asyncio.Event()
    requests: list[httpx.Request] = []

    async def handler(http_request: httpx.Request) -> httpx.Response:
        requests.append(http_request)
        if len(requests) == 1:
            reached.set()
            await never.wait()
        return httpx.Response(200, json={"capabilities": ["thinking"]})

    provider = _provider(handler)
    task = asyncio.create_task(provider.can_reason())
    await asyncio.wait_for(reached.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await provider.can_reason() is True
    assert len(requests) == 2


async def test_stream_reasoning_exits_as_delta_reasoning() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_lines(
                {"message": {"thinking": "ho", "content": ""}, "done": False},
                {"message": {"thinking": "la", "content": ""}, "done": False},
                {"message": {"content": "ok"}, "done": False},
                {"done": True, "done_reason": "stop"},
            ),
        )

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    assert events[:3] == [ReasoningDelta("ho"), ReasoningDelta("la"), TextDelta("ok")]
    assert isinstance(events[3], Done)
    assert len(events) == 4


async def test_in_a_same_fragment_reasoning_goes_before_text() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_lines(
                {"message": {"thinking": "pienso", "content": "digo"}, "done": False},
                {"done": True, "done_reason": "stop"},
            ),
        )

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    assert events[:2] == [ReasoningDelta("pienso"), TextDelta("digo")]


async def test_empty_reasoning_emits_nothing() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_lines(
                {"message": {"thinking": "", "content": "hola"}, "done": False},
                {"done": True, "done_reason": "stop"},
            ),
        )

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    assert not any(isinstance(e, ReasoningDelta) for e in events)
    assert events[0] == TextDelta("hola")


async def test_reasoning_reaches_without_chunk_by_chunk() -> None:
    chunks = ["\n", "Veamos", " el", "\n\n"]

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_lines(
                *({"message": {"thinking": t, "content": ""}, "done": False} for t in chunks),
                {"done": True, "done_reason": "stop"},
            ),
        )

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken())]
    assert events[:4] == [ReasoningDelta(t) for t in chunks]
    assert isinstance(events[4], Done)
    assert len(events) == 5


async def test_a_400_from_a_model_that_cannot_think_returns_as_reasoning_not_supported() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": '"qwen3.5:9b" does not support thinking'})

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken(), think=True)]
    (failure,) = events
    assert isinstance(failure, Failed)
    assert isinstance(failure.error, ReasoningNotSupported)
    assert failure.error.user_message() == "Este modelo no sabe pensar."
    assert failure.error.suggested_action() == "Apaga «Pensar» o pulsa «Recargar» en Ajustes."
    assert "does not support thinking" in failure.error.detail


@pytest.mark.parametrize(
    ("code", "text"),
    [(400, "malformed request"), (500, '"qwen3.5:9b" does not support thinking')],
    ids=["400-con-otro-cuerpo", "500-con-el-texto"],
)
async def test_the_other_errors_remain_provider_unavailable(code: int, text: str) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(code, text=text)

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken(), think=True)]
    (failure,) = events
    assert isinstance(failure, Failed)
    assert isinstance(failure.error, ProviderUnavailable)
    assert str(failure.error) == f"ollama: HTTP {code}"


@pytest.mark.parametrize(
    ("body", "does_not_know"),
    [
        (b'\xff\xfe{"error": "\\"qwen3.5:9b\\" does not support thinking"}', True),
        (b"\xff\xfe malformed request", False),
    ],
    ids=["no-sabe-pensar", "otro-cuerpo"],
)
async def test_a_400_that_is_not_utf8_does_not_crash_translation(body: bytes, does_not_know: bool) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(400, content=body)

    events = [e async for e in _provider(handler).stream(_messages(), cancel=CancelToken(), think=True)]
    (failure,) = events
    assert isinstance(failure, Failed)
    if does_not_know:
        assert isinstance(failure.error, ReasoningNotSupported)
        assert "does not support thinking" in failure.error.detail
    else:
        assert isinstance(failure.error, ProviderUnavailable)
        assert str(failure.error) == "ollama: HTTP 400"


def test_ollama_knows_to_answer_if_its_model_reasons() -> None:
    assert isinstance(OllamaProvider(model="m"), KnowsIfItReasons)
