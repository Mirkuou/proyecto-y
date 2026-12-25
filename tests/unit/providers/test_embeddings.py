import asyncio
import json
import math
from collections.abc import Callable

import httpx
import pytest

from proyecto_y.domain.errors import ProviderUnavailable
from proyecto_y.providers.embeddings import (
    Embedder,
    EmbeddingsError,
    MissingEmbeddingsModel,
    OllamaEmbedder,
    prefixes,
)
from proyecto_y.providers.fake import FakeEmbedder


def _embedder(model: str, handler: Callable[[httpx.Request], httpx.Response]) -> OllamaEmbedder:
    transport = httpx.MockTransport(handler)
    return OllamaEmbedder(model, client=httpx.AsyncClient(transport=transport))


async def test_a_batch_makes_a_single_request_with_the_three_texts() -> None:
    requests: list[httpx.Request] = []

    def handler(http_request: httpx.Request) -> httpx.Response:
        requests.append(http_request)
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]})

    embedder = _embedder("bge-m3", handler)
    vectors = await embedder.embed(["a", "b", "c"], consultation=False)

    assert len(requests) == 1
    assert requests[0].url.path == "/api/embed"
    body = json.loads(requests[0].content)
    assert body["model"] == "bge-m3"
    assert body["input"] == ["a", "b", "c"]
    assert body["truncate"] is True
    assert body["keep_alive"] == "30m"
    assert vectors == [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]


async def test_an_empty_batch_makes_no_request() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("no deberia llamar a la red con un lote vacio")

    embedder = _embedder("bge-m3", handler)
    assert await embedder.embed([], consultation=False) == []


async def test_qwen_3_embedding_prefaces_prefix_only_in_consultations() -> None:
    captured: dict[str, object] = {}

    def handler(http_request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(http_request.content))
        return httpx.Response(200, json={"embeddings": [[0.0]]})

    embedder = _embedder("qwen3-embedding:0.6b", handler)

    await embedder.embed(["hola"], consultation=True)
    assert captured["model"] == "qwen3-embedding:0.6b"
    assert captured["input"] == [
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: hola"
    ]

    await embedder.embed(["hola"], consultation=False)
    assert captured["input"] == ["hola"]


async def test_embedding_gemma_uses_different_prefixes_for_consultation_and_document() -> None:
    captured: dict[str, object] = {}

    def handler(http_request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(http_request.content))
        return httpx.Response(200, json={"embeddings": [[0.0]]})

    embedder = _embedder("embeddinggemma", handler)

    await embedder.embed(["hola"], consultation=True)
    assert captured["input"] == ["task: search result | query: hola"]

    await embedder.embed(["hola"], consultation=False)
    assert captured["input"] == ["title: none | text: hola"]


async def test_bge_m_3_does_not_prefer_anything_in_any_case() -> None:
    captured: dict[str, object] = {}

    def handler(http_request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(http_request.content))
        return httpx.Response(200, json={"embeddings": [[0.0]]})

    embedder = _embedder("bge-m3", handler)

    await embedder.embed(["hola"], consultation=True)
    assert captured["input"] == ["hola"]

    await embedder.embed(["hola"], consultation=False)
    assert captured["input"] == ["hola"]


def test_unknown_model_prefixes_are_empty() -> None:
    assert prefixes("otro-modelo") == ("", "")


async def test_a_404_means_the_model_is_not_downloaded() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="model not found")

    embedder = _embedder("bge-m3", handler)
    with pytest.raises(MissingEmbeddingsModel) as excinfo:
        await embedder.embed(["hola"], consultation=False)
    assert "ollama pull bge-m3" in excinfo.value.user_message()


async def test_the_404_carrys_response_body_in_detail() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="404 page not found")

    embedder = _embedder("bge-m3", handler)
    with pytest.raises(MissingEmbeddingsModel) as excinfo:
        await embedder.embed(["hola"], consultation=False)
    assert "page not found" in excinfo.value.detail


async def test_a_500_is_a_generic_embeddings_error_not_missing_model() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    embedder = _embedder("bge-m3", handler)
    with pytest.raises(EmbeddingsError) as excinfo:
        await embedder.embed(["hola"], consultation=False)
    assert not isinstance(excinfo.value, MissingEmbeddingsModel)
    assert "500" in excinfo.value.detail


async def test_a_downed_server_triggers_embeddings_error_with_detail() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("conexion rechazada")

    embedder = _embedder("bge-m3", handler)
    with pytest.raises(EmbeddingsError) as excinfo:
        await embedder.embed(["hola"], consultation=False)
    assert "no responde" in excinfo.value.detail


@pytest.mark.parametrize(
    "body",
    [
        {"otra_cosa": []},
        {"embeddings": [[0.0, 0.0]]},
        {"embeddings": [[0.0, 0.0], [0.0]]},
        {"embeddings": [[1.0, float("nan")], [1.0, 2.0]]},
        {"embeddings": [[True, False], [0.0, 1.0]]},
        {"embeddings": [[10**400, 1.0], [1.0, 2.0]]},
    ],
    ids=[
        "sin_embeddings",
        "menos_vectores_que_textos",
        "longitudes_distintas",
        "contiene_nan",
        "son_booleanos",
        "entero_json_desbordado",
    ],
)
async def test_a_broken_response_triggers_embeddings_error(body: dict[str, object]) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=json.dumps(body).encode())

    embedder = _embedder("bge-m3", handler)
    with pytest.raises(EmbeddingsError) as excinfo:
        await embedder.embed(["a", "b"], consultation=False)
    assert "respuesta rota" in excinfo.value.detail


async def test_close_closes_the_client() -> None:
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"embeddings": []})))
    embedder = OllamaEmbedder("bge-m3", client=client)
    await embedder.close()
    assert client.is_closed


async def test_the_same_text_yields_the_same_vector() -> None:
    embedder = FakeEmbedder()
    v1, v2 = await embedder.embed(["hola mundo", "hola mundo"], consultation=False)
    assert v1 == v2


async def test_texts_with_common_words_stay_closer() -> None:
    embedder = FakeEmbedder()
    a, b, c = await embedder.embed(["el gato duerme", "el gato come", "un avion vuela"], consultation=False)
    close = sum(x * y for x, y in zip(a, b, strict=True))
    distant = sum(x * y for x, y in zip(a, c, strict=True))
    assert close > distant


async def test_failing_causes_lance_to_throw_that_exception() -> None:
    error = ProviderUnavailable("falso", "boom")
    embedder = FakeEmbedder(fail=error)
    with pytest.raises(ProviderUnavailable):
        await embedder.embed(["hola"], consultation=False)


async def test_calls_registers_texts_and_if_was_consultation() -> None:
    embedder = FakeEmbedder()
    await embedder.embed(["a", "b"], consultation=True)
    assert embedder.calls == [(("a", "b"), True)]


async def test_vectors_are_unitary() -> None:
    embedder = FakeEmbedder()
    (vector,) = await embedder.embed(["cualquier texto de prueba"], consultation=False)
    norm = math.sqrt(sum(x * x for x in vector))
    assert norm == pytest.approx(1.0)


async def test_delay_yields_control_to_another_task_before_finishing() -> None:
    embedder = FakeEmbedder()
    order: list[str] = []

    async def embed_and_mark() -> None:
        await embedder.embed(["x"], consultation=False)
        order.append("embeber")

    async def another() -> None:
        order.append("otra")

    await asyncio.gather(embed_and_mark(), another())
    assert order == ["otra", "embeber"]


def test_fake_embedder_and_ollama_embedder_follow_the_protocol() -> None:
    assert isinstance(FakeEmbedder(), Embedder)
    assert isinstance(OllamaEmbedder("bge-m3"), Embedder)
    e: Embedder = FakeEmbedder()
    assert e.model == "falso"


async def test_hola_vector_is_exact_and_accents_fold() -> None:
    embedder = FakeEmbedder(dims=16)
    (vector,) = await embedder.embed(["hola"], consultation=False)
    assert vector == [1.0] + [0.0] * 15

    (with_accent,) = await embedder.embed(["El médico"], consultation=False)
    (no_accent,) = await embedder.embed(["el medico"], consultation=False)
    assert with_accent == no_accent
