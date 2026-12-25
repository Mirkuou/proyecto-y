"""Búsqueda por vectores y por texto."""

import asyncio
import contextlib
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from proyecto_y.domain.errors import ProviderError
from proyecto_y.domain.memory import IndexState
from proyecto_y.memory.search import fts_query, merge
from proyecto_y.providers.embeddings import Embedder
from proyecto_y.storage.repositories import MemoryMeta, VectorsView

BATCH = 16
CANDIDATES = 20
CONSULTATION_SECONDS = 4.0
DUPLICATE_DISTANCE = 0.10
RETRY_WAITS = (5.0, 30.0, 300.0)
IDLE_WAIT = 3600.0
ERROR_LIMIT = 200


@runtime_checkable
class Indexable(Protocol):
    @property
    def id(self) -> int: ...

    @property
    def moment(self) -> datetime: ...

    @property
    def text_to_vectorize(self) -> str: ...


@runtime_checkable
class IndexableOfConversation(Indexable, Protocol):
    @property
    def conv_id(self) -> int: ...

    @property
    def message_id(self) -> int: ...


class _Source[E: Indexable](Protocol):
    def transaction(self) -> AbstractContextManager[None]: ...
    def pending_ones(self, boundary_limit: int = 16) -> Sequence[E]: ...
    def by_ids(self, ids: Sequence[int]) -> Sequence[E]: ...
    def mark_vectorized(self, ids: Sequence[int]) -> None: ...
    def requeue_all(self) -> None: ...
    def count(self) -> tuple[int, int]: ...


@runtime_checkable
class IndexSource[E: Indexable](_Source[E], Protocol):
    def search_fts(self, consultation: str, *, k: int) -> list[int]: ...


@runtime_checkable
class SourceWithConversations[E: Indexable](_Source[E], Protocol):
    def search_fts(
        self, consultation: str, *, exclude_conv: int | None, exclude_from: int | None, k: int
    ) -> list[int]: ...
    def conversation_ids(self, conv_id: int) -> list[int]: ...


if TYPE_CHECKING:
    from proyecto_y.domain.documents import Chunk
    from proyecto_y.domain.memory import Fragment
    from proyecto_y.storage.repositories import ChunksRepository, FragmentsRepository

    def _conformes(fragments: FragmentsRepository, chunks: ChunksRepository) -> None:
        _history: SourceWithConversations[Fragment] = fragments
        _documents: IndexSource[Chunk] = chunks


class SharedEmbedder:
    def __init__(self, real: Embedder) -> None:
        self.model = real.model
        self._real = real
        self._parts = 0
        self._closed = False

    def part(self) -> "EmbedderPart":
        if self._closed:
            raise RuntimeError("el embebedor compartido ya se cerro: una parte nueva hablaria por un cliente muerto")
        self._parts += 1
        return EmbedderPart(self)

    async def embed(self, texts: Sequence[str], *, consultation: bool) -> list[list[float]]:
        if self._closed:
            raise RuntimeError("el embebedor compartido ya se cerro: esta parte habla por un cliente muerto")
        return await self._real.embed(texts, consultation=consultation)

    async def release(self) -> None:
        self._parts -= 1
        if self._parts <= 0:
            await self.close()

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            await self._real.close()


class EmbedderPart:
    def __init__(self, shared: SharedEmbedder) -> None:
        self.model = shared.model
        self._shared = shared
        self._opened = True

    async def embed(self, texts: Sequence[str], *, consultation: bool) -> list[list[float]]:
        return await self._shared.embed(texts, consultation=consultation)

    async def close(self) -> None:
        if self._opened:
            self._opened = False
            await self._shared.release()


def share_embedder(
    one: Embedder | None, *, memory: bool, documents: bool
) -> tuple[Embedder | None, Embedder | None, "SharedEmbedder | None"]:
    if one is None:
        return None, None, None
    if memory and documents:
        shared = SharedEmbedder(one)
        return shared.part(), shared.part(), shared
    return (one if memory else None), (one if documents else None), None


class Index[E: Indexable]:
    def __init__(
        self,
        source: IndexSource[E] | SourceWithConversations[E],
        vectors: VectorsView,
        meta: MemoryMeta,
        embedder: Embedder | None,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        excludes_conversation: bool = True,
    ) -> None:
        self._source = source
        self._vectors = vectors
        self._meta = meta
        self._embedder = embedder
        self._clock = clock
        self._error = ""
        self._wake_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        if excludes_conversation:
            if not isinstance(source, SourceWithConversations):
                raise TypeError(
                    "excluye_conversacion=True pide una fuente cuyos elementos"
                    " pertenezcan a una conversacion (SourceWithConversations)"
                )
            self._with_conversations: SourceWithConversations[E] | None = source
            self._no_conversations: IndexSource[E] | None = None
        else:
            if isinstance(source, SourceWithConversations):
                raise TypeError(
                    "esta fuente tiene conversaciones y su buscar_fts las pide:"
                    " con excluye_conversacion=False se quedarian sin excluir"
                )
            if not isinstance(source, IndexSource):
                raise TypeError(
                    "esto no cumple IndexSource: le falta alguno de los metodos que el indice le va a pedir"
                )
            self._with_conversations, self._no_conversations = None, source

    @property
    def with_vectors(self) -> bool:
        return self._embedder is not None and self._vectors.available

    def prepare(self) -> None:
        if self._embedder is None:
            return
        previous = self._meta.get("modelo")
        if previous is not None and previous != self._embedder.model:
            self._vectors.store.reset()
        self._meta.set("modelo", self._embedder.model)

    def start_up(self) -> None:
        if self._task is None and self.with_vectors:
            self._task = asyncio.get_running_loop().create_task(self._loop())

    async def close(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
        if self._embedder is not None:
            with contextlib.suppress(Exception):
                await self._embedder.close()

    def wake(self) -> None:
        self._wake_event.set()

    async def _loop(self) -> None:
        task = asyncio.current_task()
        failures = 0
        while True:
            try:
                done_items, failure = await self._batch()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                done_items, failure = 0, True
                self._error = f"{type(error).__name__}: {error}"[:ERROR_LIMIT]
            if task is not None and task.cancelling():
                raise asyncio.CancelledError
            if failure:
                failures += 1
                wait_time = RETRY_WAITS[min(failures, len(RETRY_WAITS)) - 1]
            elif done_items:
                failures = 0
                continue
            else:
                failures = 0
                wait_time = IDLE_WAIT
            self._wake_event.clear()
            await self._wait_for(wait_time)

    async def _wait_for(self, seconds: float) -> None:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._wake_event.wait(), seconds)

    def _ensure_tables(self, vector: list[float]) -> None:
        dims = self._vectors.dims()
        if dims is None or dims != len(vector):
            self._vectors.store.prepare(len(vector))
        else:
            self._vectors.store.complete_tables()

    async def vectorize_pending_once(self) -> int:
        done_items, _failure = await self._batch()
        return done_items

    async def _batch(self) -> tuple[int, bool]:
        if not self.with_vectors or self._embedder is None:
            return 0, False
        pending_ones = self._source.pending_ones(BATCH)
        if not pending_ones:
            return 0, False
        try:
            vectors = await self._embedder.embed([e.text_to_vectorize for e in pending_ones], consultation=False)
        except ProviderError as error:
            self._error = error.user_message()
            return 0, True
        self._error = ""
        self._ensure_tables(vectors[0])
        with self._source.transaction():
            live_items = {e.id for e in self._source.by_ids([e.id for e in pending_ones])}
            pairs = [(e.id, v) for e, v in zip(pending_ones, vectors, strict=True) if e.id in live_items]
            self._vectors.insert(pairs)
            self._source.mark_vectorized([i for i, _ in pairs])
        return len(pending_ones), False

    async def _vector(self, text: str, *, consultation: bool) -> list[float] | None:
        if not self.with_vectors or self._embedder is None:
            return None
        try:
            async with asyncio.timeout(CONSULTATION_SECONDS):
                (vector,) = await self._embedder.embed([text], consultation=consultation)
        except ProviderError as error:
            self._error = error.user_message()
            return None
        except TimeoutError:
            self._error = f"vectorizar la consulta tardó más de {CONSULTATION_SECONDS:g} s"
            return None
        self._error = ""
        self._ensure_tables(vector)
        return vector

    async def search(
        self,
        text: str,
        *,
        exclude_conv: int | None = None,
        exclude_from: int | None = None,
        k: int,
    ) -> tuple[list[E], bool]:
        if exclude_conv is not None and self._with_conversations is None:
            raise TypeError(
                "este indice no excluye por conversacion: se construyo con"
                " excluye_conversacion=False sobre una fuente que no las tiene"
            )
        if k <= 0:
            return [], not self.with_vectors
        vector = await self._vector(text, consultation=True)
        by_vector: list[tuple[int, float]] = []
        if vector is not None:
            raw_items = self._vectors.knn(vector, CANDIDATES + 2 * k + 20)
            visible_items = {e.id: e for e in self._source.by_ids([i for i, _ in raw_items])}
            by_vector = [
                (i, d)
                for i, d in raw_items
                if i in visible_items and self._passes(visible_items[i], exclude_conv, exclude_from)
            ][:CANDIDATES]
        by_fts = self._search_fts(fts_query(text), exclude_conv, exclude_from)
        distances: dict[int, float] = {}
        if vector is not None:
            from_knn = {i for i, _ in by_vector}
            distances = self._vectors.distances(vector, [i for i in by_fts if i not in from_knn])
        ids = list({*(i for i, _ in by_vector), *by_fts})
        candidates = {e.id: e for e in self._source.by_ids(ids)}
        moments = {i: e.moment for i, e in candidates.items()}
        chosen_ones = merge(by_vector, by_fts, distances, moments, self._clock(), k)
        return [candidates[i] for i in chosen_ones if i in candidates], vector is None

    def _search_fts(self, consultation: str, exclude_conv: int | None, exclude_from: int | None) -> list[int]:
        if self._with_conversations is not None:
            return self._with_conversations.search_fts(
                consultation,
                exclude_conv=exclude_conv,
                exclude_from=exclude_from,
                k=CANDIDATES,
            )
        assert self._no_conversations is not None
        return self._no_conversations.search_fts(consultation, k=CANDIDATES)

    @staticmethod
    def _passes(element: Indexable, exclude_conv: int | None, exclude_from: int | None) -> bool:
        if exclude_conv is None:
            return True
        assert isinstance(element, IndexableOfConversation)
        if element.conv_id != exclude_conv:
            return True
        return exclude_from is not None and element.message_id < exclude_from

    async def similar_memories(self, text: str) -> list[int]:
        vector = await self._vector(text, consultation=False)
        if vector is None:
            return []
        store = self._vectors.store
        return [i for i, d in store.memories_knn(vector, 5) if d <= DUPLICATE_DISTANCE]

    async def index_memory(self, memory_id: int, text: str) -> None:
        vector = await self._vector(text, consultation=False)
        if vector is not None:
            self._vectors.store.insert_memory(memory_id, vector)

    def delete_memory(self, memory_id: int) -> None:
        self._vectors.store.delete_memory(memory_id)

    def delete_fragments(self, ids: list[int]) -> None:
        self._vectors.delete(ids)

    def reindex(self) -> None:
        self._vectors.store.reset()
        self.wake()

    def state(self) -> IndexState:
        total, pending_ones = self._source.count()
        if self._embedder is None:
            error = ""
        elif not self._vectors.available:
            error = "sqlite-vec no cargó: solo texto"
        else:
            error = self._error
        return IndexState(
            model="" if self._embedder is None else self._embedder.model,
            dims=self._vectors.dims(),
            fragments=total,
            pending_ones=pending_ones,
            error=error,
            vectors=self.with_vectors,
        )
