"""Vectores de texto con Ollama."""

import math
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import httpx

from proyecto_y.domain.errors import ProviderError

KEEP_ALIVE = "30m"
PREFIXES: tuple[tuple[str, str, str], ...] = (
    (
        "qwen3-embedding",
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
        "",
    ),
    ("embeddinggemma", "task: search result | query: ", "title: none | text: "),
)


class EmbeddingsError(ProviderError):
    def user_message(self) -> str:
        return f"El modelo de embeddings {self.provider} no respondió bien: {self.detail}"

    def suggested_action(self) -> str:
        return "Comprueba que Ollama esté arrancado."


class MissingEmbeddingsModel(EmbeddingsError):
    def user_message(self) -> str:
        return f"El modelo de embeddings {self.provider} no está descargado: ejecuta `ollama pull {self.provider}`"

    def suggested_action(self) -> str:
        return f"Descárgalo con `ollama pull {self.provider}`."


@runtime_checkable
class Embedder(Protocol):
    model: str

    async def embed(self, texts: Sequence[str], *, consultation: bool) -> list[list[float]]: ...
    async def close(self) -> None: ...


def prefixes(model: str) -> tuple[str, str]:
    for family, from_consultation, from_document in PREFIXES:
        if model.startswith(family):
            return from_consultation, from_document
    return "", ""


def _valid_number(x: object) -> bool:
    if not isinstance(x, float | int) or isinstance(x, bool):
        return False
    try:
        return math.isfinite(x)
    except OverflowError:
        return False


class OllamaEmbedder:
    def __init__(
        self,
        model: str,
        base_url: str = "http://127.0.0.1:11434",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self._base_url = base_url.rstrip("/")
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0))
        self._consultation_prefix, self._document_prefix = prefixes(model)

    async def embed(self, texts: Sequence[str], *, consultation: bool) -> list[list[float]]:
        if not texts:
            return []
        prefix = self._consultation_prefix if consultation else self._document_prefix
        body: dict[str, Any] = {
            "model": self.model,
            "input": [prefix + t for t in texts],
            "truncate": True,
            "keep_alive": KEEP_ALIVE,
        }
        try:
            response = await self._client.post(f"{self._base_url}/api/embed", json=body)
        except httpx.HTTPError as error:
            raise EmbeddingsError(self.model, f"Ollama no responde ({error})") from error
        if response.status_code == 404:
            raise MissingEmbeddingsModel(self.model, f"404: {response.text[:200]}")
        if response.status_code >= 400:
            raise EmbeddingsError(self.model, f"HTTP {response.status_code}")
        try:
            vectors = response.json()["embeddings"]
        except (ValueError, KeyError, TypeError) as error:
            raise EmbeddingsError(self.model, "respuesta rota: sin `embeddings`") from error
        valid_forms = (
            isinstance(vectors, list)
            and len(vectors) == len(texts)
            and all(isinstance(v, list) and v and all(_valid_number(x) for x in v) for v in vectors)
            and len({len(v) for v in vectors}) == 1
        )
        if not valid_forms:
            raise EmbeddingsError(self.model, "respuesta rota: vectores de forma inesperada")
        return [[float(x) for x in v] for v in vectors]

    async def close(self) -> None:
        await self._client.aclose()
