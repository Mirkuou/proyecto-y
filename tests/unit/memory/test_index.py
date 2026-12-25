import asyncio
import contextlib
import sqlite3
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from proyecto_y.memory import index as module
from proyecto_y.memory.index import (
    BATCH,
    DUPLICATE_DISTANCE,
    IDLE_WAIT,
    RETRY_WAITS,
    Index,
)
from proyecto_y.providers.embeddings import EmbeddingsError
from proyecto_y.providers.fake import FakeEmbedder
from proyecto_y.storage.db import load_vectors, open_db
from proyecto_y.storage.repositories import (
    ConversationRepository,
    FragmentsRepository,
    MemoryMeta,
    VectorsRepository,
)

NOW = datetime(2026, 9, 4, 12, tzinfo=UTC)


class BrokenEmbedder(FakeEmbedder):
    async def embed(self, texts: Sequence[str], *, consultation: bool) -> list[list[float]]:
        self.calls.append((tuple(texts), consultation))
        await asyncio.sleep(0)
        raise RuntimeError("database is locked")


@dataclass
class Table:
    conn: sqlite3.Connection
    fragments: FragmentsRepository
    vectors: VectorsRepository
    meta: MemoryMeta
    conversations: ConversationRepository
    _next_message: int = field(default=0, init=False)

    def conversation(self, title: str = "Charla") -> int:
        return self.conversations.create(title)

    def round_(
        self,
        text: str,
        *,
        conv: int | None = None,
        message_id: int | None = None,
        ago_days: float = 0.0,
    ) -> int:
        if conv is None:
            conv = self.conversation()
        if message_id is None:
            self._next_message += 1
            message_id = self._next_message
        else:
            self._next_message = max(self._next_message, message_id)
        identifier = self.fragments.add(conv, message_id, text, NOW - timedelta(days=ago_days))
        assert identifier is not None
        return identifier

    def index(self, embedder: FakeEmbedder | None) -> Index:
        return Index(
            self.fragments,
            self.vectors.for_("fragmentos"),
            self.meta,
            embedder,
            clock=lambda: NOW,
        )

    def tables(self) -> set[str]:
        rows = self.conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        return {f[0] for f in rows}

    def rows(self, table: str) -> int:
        return int(self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


def _table(conn: sqlite3.Connection) -> Table:
    meta = MemoryMeta(conn)
    return Table(
        conn,
        FragmentsRepository(conn),
        VectorsRepository(conn, meta),
        meta,
        ConversationRepository(conn),
    )


@pytest.fixture
def table(tmp_path: Path) -> Iterator[Table]:
    conn = open_db(tmp_path / "a.db")
    assert load_vectors(conn) is None
    try:
        yield _table(conn)
    finally:
        conn.close()


@pytest.fixture
def table_without_extension(tmp_path: Path) -> Iterator[Table]:
    conn = open_db(tmp_path / "sinvec.db")
    try:
        yield _table(conn)
    finally:
        conn.close()


async def _do_not_wait(_index: Index, _seconds: float) -> None:
    await asyncio.sleep(0)


async def _until(condition: Callable[[], bool], deadline: float = 3.0) -> None:
    boundary_limit = time.perf_counter() + deadline
    while not condition():
        assert time.perf_counter() < boundary_limit, "se agoto el plazo esperando al bucle"
        await asyncio.sleep(0.005)


def test_prepare_with_empty_meta_only_points_to_model(table: Table) -> None:
    table.round_("El médico llegó a Málaga")
    index = table.index(FakeEmbedder(dims=16))

    index.prepare()

    assert table.meta.get("modelo") == "falso"
    assert table.vectors.dims() is None
    assert "vec_fragmentos" not in table.tables()
    assert table.fragments.count() == (1, 1)


def test_prepare_without_embedder_does_not_touch_the_target(table: Table) -> None:
    table.index(None).prepare()

    assert table.meta.get("modelo") is None


async def test_the_first_batch_creates_tables_with_the_vector_dims(table: Table) -> None:
    table.round_("El médico llegó a Málaga")
    index = table.index(FakeEmbedder(dims=16))
    index.prepare()

    done_items = await index.vectorize_pending_once()

    assert done_items == 1
    assert table.vectors.dims() == 16
    assert {"vec_fragmentos", "vec_recuerdos"} <= table.tables()
    assert table.meta.get("modelo") == "falso"
    assert table.fragments.count() == (1, 0)


async def test_prepare_with_another_model_resets_and_requeues(table: Table) -> None:
    table.round_("El médico llegó a Málaga")
    table.round_("El gato se llama Bigotes")
    index = table.index(FakeEmbedder(dims=16))
    index.prepare()
    await index.vectorize_pending_once()
    assert table.fragments.count() == (2, 0)
    table.meta.set("modelo", "otro")

    index.prepare()

    assert table.vectors.dims() is None
    assert "vec_fragmentos" not in table.tables()
    assert table.fragments.count() == (2, 2)
    assert table.meta.get("modelo") == "falso"


async def test_prepare_with_same_model_doesnt_touch_anything(table: Table) -> None:
    table.round_("El médico llegó a Málaga")
    index = table.index(FakeEmbedder(dims=16))
    index.prepare()
    await index.vectorize_pending_once()

    index.prepare()

    assert table.vectors.dims() == 16
    assert table.fragments.count() == (1, 0)
    assert table.rows("vec_fragmentos") == 1


async def test_vector_of_other_dimension_resets_requeues_and_does_not_blow_up(table: Table) -> None:
    old = table.round_("El médico llegó a Málaga")
    new = table.round_("El gato se llama Bigotes")
    table.vectors.prepare(8)
    table.vectors.insert_fragments([(old, [1.0] * 8)])
    table.fragments.mark_vectorized([old])
    assert table.fragments.count() == (2, 1)
    index = table.index(FakeEmbedder(dims=16))

    done_items = await index.vectorize_pending_once()

    assert done_items == 1
    assert table.vectors.dims() == 16
    assert table.fragments.count() == (2, 1)
    assert table.fragments.pending_ones() == table.fragments.by_ids([old])
    assert table.rows("vec_fragmentos") == 1
    assert [i for i, _ in table.vectors.fragments_knn([1.0] * 16, 5)] == [new]


async def test_vectorizes_in_batches_of_sixteen_marks_and_returns_how_many(table: Table) -> None:
    conv = table.conversation()
    for i in range(20):
        table.round_(f"Ronda número {i} de la charla", conv=conv)
    embedder = FakeEmbedder(dims=16)
    index = table.index(embedder)

    first = await index.vectorize_pending_once()
    second = await index.vectorize_pending_once()
    third = await index.vectorize_pending_once()

    assert (first, second, third) == (BATCH, 4, 0)
    assert [len(texts) for texts, _ in embedder.calls] == [BATCH, 4]
    assert all(consultation is False for _, consultation in embedder.calls)
    assert table.fragments.count() == (20, 0)
    assert table.rows("vec_fragmentos") == 20


async def test_without_pending_tasks_does_not_call_the_embedder(table: Table) -> None:
    embedder = FakeEmbedder(dims=16)
    index = table.index(embedder)

    assert await index.vectorize_pending_once() == 0
    assert embedder.calls == []


async def test_embedder_failure_returns_zero_leaves_pending_and_error(
    table: Table,
) -> None:
    table.round_("El médico llegó a Málaga")
    failure = EmbeddingsError("bge-m3", "Ollama no responde")
    embedder = FakeEmbedder(dims=16, fail=failure)
    index = table.index(embedder)

    done_items = await index.vectorize_pending_once()

    assert done_items == 0
    assert table.fragments.count() == (1, 1)
    assert index.state().error == failure.user_message()
    assert "Ollama" in index.state().error

    embedder.fail = None
    assert await index.vectorize_pending_once() == 1
    assert index.state().error == ""


async def test_a_deleted_fragment_with_its_batch_in_flight_does_not_leave_an_orphan_vector(
    table: Table,
) -> None:
    conv = table.conversation()
    table.round_("Mi contraseña del router la cambié la semana pasada", conv=conv)
    index = table.index(FakeEmbedder(dims=16, delay=0.05))

    task = asyncio.create_task(index.vectorize_pending_once())
    await asyncio.sleep(0)
    assert table.fragments.delete_conversation(conv) != []
    done_items = await task

    assert done_items == 1
    assert table.rows("vec_fragmentos") == 0


async def _three_rounds(table: Table) -> Index:
    table.round_("El médico llegó a Málaga por la tarde")
    table.round_("El gato se llama Bigotes y tiene tres años")
    table.round_("Hoy he corrido diez kilómetros en cincuenta minutos")
    index = table.index(FakeEmbedder(dims=16))
    index.prepare()
    assert await index.vectorize_pending_once() == 3
    return index


async def test_search_puts_in_front_the_doctor_round(table: Table) -> None:
    index = await _three_rounds(table)

    chosen_ones, no_vectors = await index.search("médico", exclude_conv=None, exclude_from=None, k=3)

    assert no_vectors is False
    assert chosen_ones[0].text.startswith("El médico llegó a Málaga")
    assert chosen_ones[0].title == "Charla"


async def test_search_without_embedder_goes_only_by_fts_and_says_so(table: Table) -> None:
    table.round_("El médico llegó a Málaga por la tarde")
    table.round_("El gato se llama Bigotes y tiene tres años")
    index = table.index(None)

    chosen_ones, no_vectors = await index.search("médico", exclude_conv=None, exclude_from=None, k=3)

    assert no_vectors is True
    assert [f.text[:9] for f in chosen_ones] == ["El médico"]


async def test_search_with_slow_consultation_falls_to_fts_before_one_second(
    table: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "CONSULTATION_SECONDS", 0.05)
    table.round_("El médico llegó a Málaga por la tarde")
    index = table.index(FakeEmbedder(dims=16, delay=10))

    beginning = time.perf_counter()
    chosen_ones, no_vectors = await index.search("médico", exclude_conv=None, exclude_from=None, k=3)

    assert time.perf_counter() - beginning < 1.0
    assert no_vectors is True
    assert [f.text[:9] for f in chosen_ones] == ["El médico"]
    assert index.state().error == "vectorizar la consulta tardó más de 0.05 s"


async def test_search_with_broken_embedder_falls_to_fts_and_logs_error(table: Table) -> None:
    table.round_("El médico llegó a Málaga por la tarde")
    failure = EmbeddingsError("bge-m3", "HTTP 500")
    index = table.index(FakeEmbedder(dims=16, fail=failure))

    chosen_ones, no_vectors = await index.search("médico", exclude_conv=None, exclude_from=None, k=3)

    assert no_vectors is True
    assert [f.text[:9] for f in chosen_ones] == ["El médico"]
    assert index.state().error == failure.user_message()


async def test_search_excludes_current_conversation_except_before_trim(
    table: Table,
) -> None:
    in_progress = table.conversation("En curso")
    another = table.conversation("Otra")
    m1 = table.round_("Viaje a Málaga en julio", conv=in_progress, message_id=1)
    m3 = table.round_("Viaje a Málaga en agosto", conv=in_progress, message_id=3)
    m5 = table.round_("Viaje a Málaga en septiembre", conv=in_progress, message_id=5)
    m7 = table.round_("Viaje a Málaga con mis padres", conv=another, message_id=7)
    index = table.index(FakeEmbedder(dims=16))
    assert await index.vectorize_pending_once() == 4

    async def ids(exclude_conv: int | None, exclude_from: int | None) -> set[int]:
        chosen_ones, no_vectors = await index.search(
            "viaje a Málaga", exclude_conv=exclude_conv, exclude_from=exclude_from, k=10
        )
        assert no_vectors is False
        return {f.id for f in chosen_ones}

    assert await ids(None, None) == {m1, m3, m5, m7}
    assert await ids(in_progress, 4) == {m1, m3, m7}
    assert await ids(in_progress, None) == {m7}
    assert await ids(another, 8) == {m1, m3, m5, m7}
    assert await ids(in_progress, 3) == {m1, m7}


async def test_search_measures_distance_of_those_only_coming_by_fts(
    table: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "CANDIDATES", 2)
    near = table.round_("ab cd")
    half = table.round_("ab cd ef")
    long = table.round_("medico gh ij kl mn")
    short = table.round_("medico gh ij")
    index = table.index(FakeEmbedder(dims=64))
    assert await index.vectorize_pending_once() == 4

    chosen_ones, no_vectors = await index.search("ab cd medico", exclude_conv=None, exclude_from=None, k=4)

    assert no_vectors is False
    assert [f.id for f in chosen_ones] == [near, half, short, long]


async def test_search_without_vectors_respects_fts_order_not_recency_order(
    table: Table,
) -> None:
    all_items = table.round_("médico Málaga tarde", ago_days=100)
    one = table.round_("el médico", ago_days=0)
    index = table.index(None)

    chosen_ones, no_vectors = await index.search("médico Málaga tarde", exclude_conv=None, exclude_from=None, k=2)

    assert no_vectors is True
    assert [f.id for f in chosen_ones] == [all_items, one]


async def test_search_with_zero_k_finds_nothing(table: Table) -> None:
    table.round_("El médico llegó a Málaga por la tarde")
    embedder = FakeEmbedder(dims=16)

    with_vectors = table.index(embedder)
    assert await with_vectors.search("médico", exclude_conv=None, exclude_from=None, k=0) == (
        [],
        False,
    )
    assert embedder.calls == []

    no_vectors = table.index(None)
    assert await no_vectors.search("médico", exclude_conv=None, exclude_from=None, k=0) == (
        [],
        True,
    )


async def test_search_ignores_vector_whose_fragment_does_not_exist(table: Table) -> None:
    index = await _three_rounds(table)
    doctor = table.fragments.by_ids([1])[0]
    assert doctor.text.startswith("El médico")
    table.conn.execute("DELETE FROM fragmentos WHERE id = ?", (doctor.id,))
    assert table.rows("vec_fragmentos") == 3

    chosen_ones, no_vectors = await index.search("médico", exclude_conv=None, exclude_from=None, k=2)

    assert no_vectors is False
    assert doctor.id not in {f.id for f in chosen_ones}
    assert len(chosen_ones) == 2


async def test_similar_memories_returns_the_almost_same_not_the_different(table: Table) -> None:
    index = table.index(FakeEmbedder(dims=16))
    await index.index_memory(1, "Soy alérgico a las nueces")
    await index.index_memory(2, "El gato se llama Bigotes")

    assert await index.similar_memories("soy alérgico a las nueces") == [1]
    assert await index.similar_memories("mi jefe se llama Roberto") == []
    assert 0.0 < DUPLICATE_DISTANCE < 1.0


async def test_similar_memories_without_vectors_is_empty(table: Table) -> None:
    assert await table.index(None).similar_memories("lo que sea") == []


async def test_indexing_memory_inserts_into_vec_memories_and_deleting_removes_it(table: Table) -> None:
    index = table.index(FakeEmbedder(dims=16))

    await index.index_memory(7, "Soy alérgico a las nueces")
    assert table.vectors.dims() == 16
    assert table.rows("vec_recuerdos") == 1
    assert table.conn.execute("SELECT recuerdo_id FROM vec_recuerdos").fetchone()[0] == 7

    index.delete_memory(7)
    assert table.rows("vec_recuerdos") == 0


async def test_delete_chunks_gets_their_vectors(table: Table) -> None:
    index = await _three_rounds(table)
    assert table.rows("vec_fragmentos") == 3

    index.delete_fragments([1, 2])

    assert table.rows("vec_fragmentos") == 1


async def test_starting_creates_task_and_closing_cancel_and_closes_embedder(
    table: Table,
) -> None:
    embedder = FakeEmbedder(dims=16)
    index = table.index(embedder)
    before = len(asyncio.all_tasks())

    index.start_up()
    assert len(asyncio.all_tasks()) == before + 1

    await index.close()
    assert len(asyncio.all_tasks()) == before
    assert embedder.closed is True


async def test_starting_twice_does_not_create_two_tasks(table: Table) -> None:
    index = table.index(FakeEmbedder(dims=16))
    before = len(asyncio.all_tasks())
    try:
        index.start_up()
        index.start_up()
        assert len(asyncio.all_tasks()) == before + 1
    finally:
        await index.close()


async def test_no_embedder_start_does_not_create_task_and_close_does_not_protest(table: Table) -> None:
    index = table.index(None)
    before = len(asyncio.all_tasks())

    index.start_up()

    assert len(asyncio.all_tasks()) == before
    await index.close()


async def test_no_extension_start_does_not_create_task(table_without_extension: Table) -> None:
    embedder = FakeEmbedder(dims=16)
    index = table_without_extension.index(embedder)
    before = len(asyncio.all_tasks())

    index.start_up()

    assert len(asyncio.all_tasks()) == before
    await index.close()
    assert embedder.closed is True


async def test_close_with_an_embedder_in_flight_exits_clean_and_fast(table: Table) -> None:
    table.round_("El médico llegó a Málaga por la tarde")
    embedder = FakeEmbedder(dims=16, delay=10)
    index = table.index(embedder)
    index.start_up()
    await asyncio.sleep(0.05)
    assert len(embedder.calls) == 1

    beginning = time.perf_counter()
    await index.close()

    assert time.perf_counter() - beginning < 1.0
    assert embedder.closed is True
    assert table.fragments.count() == (1, 1)


async def test_close_does_not_hang_if_client_swallows_cancellation(table: Table) -> None:
    class EmbedderThatSwallowsTheCancellation(FakeEmbedder):
        async def embed(self, texts: Sequence[str], *, consultation: bool) -> list[list[float]]:
            with contextlib.suppress(asyncio.CancelledError):
                await super().embed(texts, consultation=consultation)
            return [self._vector(t) for t in texts]

    table.round_("El médico llegó a Málaga por la tarde")
    embedder = EmbedderThatSwallowsTheCancellation(dims=16, delay=10)
    index = table.index(embedder)
    index.start_up()
    await asyncio.sleep(0.05)

    beginning = time.perf_counter()
    async with asyncio.timeout(3):
        await index.close()

    assert time.perf_counter() - beginning < 1.0
    assert embedder.closed is True


async def test_wake_processes_new_pending_without_waiting(table: Table) -> None:
    index = table.index(FakeEmbedder(dims=16))
    index.start_up()
    try:
        await asyncio.sleep(0.02)
        table.round_("El médico llegó a Málaga por la tarde")
        assert table.fragments.count() == (1, 1)

        index.wake()

        await _until(lambda: table.fragments.count() == (1, 0))
    finally:
        await index.close()


async def test_after_failure_loop_retries_with_delays_and_on_recovery_forgets_them(
    table: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    wait_times: list[float] = []

    async def spy(_index: Index, seconds: float) -> None:
        wait_times.append(seconds)
        await asyncio.sleep(0)

    monkeypatch.setattr(Index, "_wait_for", spy)
    table.round_("El médico llegó a Málaga por la tarde")
    embedder = FakeEmbedder(dims=16, fail=EmbeddingsError("bge-m3", "no responde"))
    index = table.index(embedder)
    index.start_up()
    try:
        await _until(lambda: len(wait_times) >= 4)
        assert wait_times[:4] == [
            RETRY_WAITS[0],
            RETRY_WAITS[1],
            RETRY_WAITS[2],
            RETRY_WAITS[2],
        ]
        assert table.fragments.count() == (1, 1)

        embedder.fail = None
        await _until(lambda: table.fragments.count() == (1, 0))
        await _until(lambda: wait_times[-1] == IDLE_WAIT)
        assert index.state().error == ""

        since = len(wait_times)
        embedder.fail = EmbeddingsError("bge-m3", "otra vez")
        table.round_("El gato se llama Bigotes")
        await _until(lambda: any(e != IDLE_WAIT for e in wait_times[since:]))
        first = next(e for e in wait_times[since:] if e != IDLE_WAIT)
        assert first == RETRY_WAITS[0]
    finally:
        await index.close()


async def test_consultation_error_does_not_count_as_vectorizer_failure(
    table: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    wait_times: list[float] = []

    async def spy(_index: Index, seconds: float) -> None:
        wait_times.append(seconds)
        await asyncio.sleep(0)

    monkeypatch.setattr(Index, "_wait_for", spy)
    failure = EmbeddingsError("bge-m3", "HTTP 500")
    index = table.index(FakeEmbedder(dims=16, fail=failure))

    _chosen_ones, no_vectors = await index.search("médico", exclude_conv=None, exclude_from=None, k=3)
    assert no_vectors is True
    assert index.state().error == failure.user_message()

    index.start_up()
    try:
        await _until(lambda: len(wait_times) >= 3)
        assert wait_times[:3] == [IDLE_WAIT] * 3
        assert index.state().error == failure.user_message()
    finally:
        await index.close()


async def test_a_non_provider_failure_does_not_kill_the_loop_or_closing(
    table: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    wait_times: list[float] = []

    async def spy(_index: Index, seconds: float) -> None:
        wait_times.append(seconds)
        await asyncio.sleep(0)

    monkeypatch.setattr(Index, "_wait_for", spy)
    table.round_("El médico llegó a Málaga")
    embedder = BrokenEmbedder(dims=16)
    index = table.index(embedder)
    index.start_up()
    try:
        await _until(lambda: len(wait_times) >= 2)
        assert index._task is not None and index._task.done() is False
        assert index.state().error == "RuntimeError: database is locked"
        assert wait_times[:2] == [RETRY_WAITS[0], RETRY_WAITS[1]]
        assert table.fragments.count() == (1, 1)
    finally:
        await index.close()

    assert embedder.closed is True
    await index.close()


async def test_close_does_not_launch_even_if_loop_dies_for_non_exception_reason(
    table: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    class HardFailure(BaseException):
        pass

    class MortalEmbedder(FakeEmbedder):
        async def embed(self, texts: Sequence[str], *, consultation: bool) -> list[list[float]]:
            await asyncio.sleep(0)
            raise HardFailure("ni Exception ni cancelacion")

    monkeypatch.setattr(Index, "_wait_for", _do_not_wait)
    table.round_("El médico llegó a Málaga")
    embedder = MortalEmbedder(dims=16)
    index = table.index(embedder)
    index.start_up()
    task = index._task
    assert task is not None
    await _until(task.done)

    await index.close()

    assert embedder.closed is True


async def test_close_does_not_launch_even_if_embedder_overflows_on_close(table: Table) -> None:
    class EmbedderThatDoesntKnowHowToClose(FakeEmbedder):
        async def close(self) -> None:
            await super().close()
            raise RuntimeError("el cliente HTTP ya estaba roto")

    embedder = EmbedderThatDoesntKnowHowToClose(dims=16)
    index = table.index(embedder)
    index.start_up()

    await index.close()

    assert embedder.closed is True
    assert index._task is None


async def test_close_leaves_the_embedder_cancellation_rising(table: Table) -> None:
    class EmbedderThatDoesntFinishClosing(FakeEmbedder):
        async def close(self) -> None:
            await asyncio.sleep(10)
            await super().close()

    index = table.index(EmbedderThatDoesntFinishClosing(dims=16))
    task = asyncio.create_task(index.close())
    await asyncio.sleep(0.05)

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert task.cancelled() is True


async def test_close_leaves_the_index_ready_to_restart(table: Table) -> None:
    table.round_("El médico llegó a Málaga")
    index = table.index(FakeEmbedder(dims=16))
    index.start_up()
    await index.close()

    index.start_up()
    try:
        await _until(lambda: table.fragments.count() == (1, 0))
    finally:
        await index.close()


async def test_a_very_long_error_is_trimmed_for_the_footer(table: Table, monkeypatch: pytest.MonkeyPatch) -> None:
    class VerboseEmbedder(FakeEmbedder):
        async def embed(self, texts: Sequence[str], *, consultation: bool) -> list[list[float]]:
            await asyncio.sleep(0)
            raise RuntimeError("x" * 500)

    monkeypatch.setattr(Index, "_wait_for", _do_not_wait)
    table.round_("El médico llegó a Málaga")
    index = table.index(VerboseEmbedder(dims=16))
    index.start_up()
    try:
        await _until(lambda: index.state().error != "")
        assert len(index.state().error) == module.ERROR_LIMIT
    finally:
        await index.close()


class SpyConnection:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self.statements: list[str] = []

    def execute(self, sql: str, *args: object) -> sqlite3.Cursor:
        self.statements.append(sql)
        return self._conn.execute(sql, *args)

    def executemany(self, sql: str, parameters: Iterable[object]) -> sqlite3.Cursor:
        self.statements.append(sql)
        return self._conn.executemany(sql, parameters)  # type: ignore[arg-type]


def _requeued_and_pulls(statements: list[str]) -> tuple[list[int], list[int]]:
    return (
        [i for i, s in enumerate(statements) if "vectorizado = 0" in s],
        [i for i, s in enumerate(statements) if s.startswith("DROP TABLE")],
    )


async def test_requeue_before_dropping_vectors_into_the_three_sites(table: Table) -> None:
    spy = SpyConnection(table.conn)
    vectors = VectorsRepository(spy, table.meta)  # type: ignore[arg-type]
    index = Index(
        table.fragments,
        vectors.for_("fragmentos"),
        table.meta,
        FakeEmbedder(dims=16),
        clock=lambda: NOW,
    )

    def set_order(place: str) -> None:
        requeued, jerks = _requeued_and_pulls(spy.statements)
        assert len(requeued) == 2, f"{place}: {spy.statements}"
        assert len(jerks) == 3, f"{place}: {spy.statements}"
        assert max(requeued) < min(jerks), f"{place}: {spy.statements}"

    table.round_("El médico llegó a Málaga")
    index.prepare()
    await index.vectorize_pending_once()
    table.meta.set("modelo", "otro")
    spy.statements.clear()

    index.prepare()

    set_order("preparar")

    assert await index.vectorize_pending_once() == 1
    assert vectors.dims() == 16
    narrower = Index(
        table.fragments,
        vectors.for_("fragmentos"),
        table.meta,
        FakeEmbedder(dims=8),
        clock=lambda: NOW,
    )
    table.round_("El gato se llama Bigotes")
    spy.statements.clear()

    assert await narrower.vectorize_pending_once() == 1

    set_order("otra anchura")
    assert vectors.dims() == 8

    spy.statements.clear()

    index.reindex()

    set_order("reindexar")


async def test_loop_handles_real_wait_timeout(table: Table, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "IDLE_WAIT", 0.01)
    monkeypatch.setattr(module, "RETRY_WAITS", (0.01,))
    index = table.index(FakeEmbedder(dims=16))
    index.start_up()
    try:
        await asyncio.sleep(0.06)
        assert index._task is not None and index._task.done() is False
        assert index.state().error == ""

        table.round_("El médico llegó a Málaga")
        await _until(lambda: table.fragments.count() == (1, 0))
    finally:
        await index.close()


async def test_search_requests_extra_from_knn_so_a_conversation_doesnt_overload_it(
    table: Table,
) -> None:
    in_progress = table.conversation("En curso")
    another = table.conversation("Otra")
    for _ in range(30):
        table.round_("ab cd", conv=in_progress)
    good = table.round_("ab cd ef", conv=another)
    index = table.index(FakeEmbedder(dims=64))
    while await index.vectorize_pending_once():
        pass

    chosen_ones, no_vectors = await index.search("ab cd", exclude_conv=in_progress, exclude_from=None, k=3)

    assert no_vectors is False
    assert [f.id for f in chosen_ones] == [good]


async def test_reindex_resets_requeues_and_wakes_up(table: Table) -> None:
    index = await _three_rounds(table)
    index.start_up()
    try:
        await asyncio.sleep(0.02)

        index.reindex()

        assert table.vectors.dims() is None
        assert table.fragments.count() == (3, 3)
        await _until(lambda: table.fragments.count() == (3, 0))
        assert table.vectors.dims() == 16
        assert table.rows("vec_fragmentos") == 3
    finally:
        await index.close()


async def test_account_state_of_fragments_and_pending_items(table: Table) -> None:
    table.round_("El médico llegó a Málaga por la tarde")
    table.round_("El gato se llama Bigotes")
    index = table.index(FakeEmbedder(dims=16))
    assert index.state().model == "falso"
    assert index.state().dims is None
    assert index.state().vectors is True
    assert (index.state().fragments, index.state().pending_ones) == (2, 2)

    await index.vectorize_pending_once()

    state = index.state()
    assert (state.fragments, state.pending_ones, state.dims, state.error) == (2, 0, 16, "")


def test_state_without_embedder_has_no_vectors_or_error(table: Table) -> None:
    table.round_("El médico llegó a Málaga por la tarde")

    state = table.index(None).state()

    assert state.vectors is False
    assert state.model == ""
    assert state.error == ""
    assert (state.fragments, state.pending_ones) == (1, 1)


async def test_state_without_extension_says_only_text(table_without_extension: Table) -> None:
    table_without_extension.round_("El médico llegó a Málaga por la tarde")
    embedder = FakeEmbedder(dims=16)
    index = table_without_extension.index(embedder)

    state = index.state()

    assert state.vectors is False
    assert state.model == "falso"
    assert state.error == "sqlite-vec no cargó: solo texto"
    assert await index.vectorize_pending_once() == 0
    chosen_ones, no_vectors = await index.search("médico", exclude_conv=None, exclude_from=None, k=3)
    assert no_vectors is True
    assert len(chosen_ones) == 1
    assert embedder.calls == []
