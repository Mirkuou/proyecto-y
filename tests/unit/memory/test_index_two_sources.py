import asyncio
import sqlite3
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from proyecto_y.domain.documents import Chunk, DocumentState
from proyecto_y.domain.memory import Fragment
from proyecto_y.memory.index import (
    Index,
    Indexable,
    IndexableOfConversation,
    IndexSource,
    SharedEmbedder,
    SourceWithConversations,
    share_embedder,
)
from proyecto_y.providers.embeddings import Embedder
from proyecto_y.providers.fake import FakeEmbedder
from proyecto_y.storage.db import load_vectors, open_db
from proyecto_y.storage.repositories import (
    ChunksRepository,
    ConversationRepository,
    DocumentsRepository,
    FragmentsRepository,
    MemoryMeta,
    VectorsRepository,
)

NOW = datetime(2026, 9, 14, 12, tzinfo=UTC)
FOLDER = "C:/papeles"


class SourceOfChunks:
    def __init__(self, repo: ChunksRepository) -> None:
        self._repo = repo

    def transaction(self) -> AbstractContextManager[None]:
        return self._repo.transaction()

    def pending_ones(self, boundary_limit: int = 16) -> list[Chunk]:
        return self._repo.pending_ones(boundary_limit)

    def by_ids(self, ids: Sequence[int]) -> list[Chunk]:
        return self._repo.by_ids(ids)

    def mark_vectorized(self, ids: Sequence[int]) -> None:
        self._repo.mark_vectorized(ids)

    def requeue_all(self) -> None:
        self._repo.requeue_all()

    def count(self) -> tuple[int, int]:
        return self._repo.count()

    def search_fts(self, consultation: str, *, k: int) -> list[int]:
        return self._repo.search_fts(consultation, k=k)


class EmbedderCounted(FakeEmbedder):
    def __init__(self, dims: int = 16) -> None:
        super().__init__(dims=dims)
        self.closings = 0

    async def close(self) -> None:
        self.closings += 1
        await super().close()


@dataclass
class Table:
    conn: sqlite3.Connection
    fragments: FragmentsRepository
    documents: DocumentsRepository
    chunks: ChunksRepository
    vectors: VectorsRepository
    meta: MemoryMeta
    conversations: ConversationRepository
    _next_message: int = field(default=0, init=False)
    _next_order: int = field(default=0, init=False)

    def round_(self, text: str, *, conv: int | None = None) -> int:
        if conv is None:
            conv = self.conversations.create("Charla")
        self._next_message += 1
        identifier = self.fragments.add(conv, self._next_message, text, NOW)
        assert identifier is not None
        return identifier

    def document(self, path: str = "a.md", *, hash_: str = "aa", folder: str = FOLDER) -> int:
        return self.documents.high(
            folder,
            path,
            size=10,
            mtime_ns=1,
            hash_=hash_,
            pages=None,
            state=DocumentState.INDEXED,
        )

    def chunk(self, text: str, *, section: str = "", document_id: int | None = None) -> int:
        if document_id is None:
            document_id = self.document()
        self._next_order += 1
        (identifier,) = self.chunks.add_batch(document_id, [(self._next_order, "l. 1-3", section, text)])
        return identifier

    def history_index(self, embedder: Embedder | None) -> Index[Fragment]:
        return Index(
            self.fragments,
            self.vectors.for_("fragmentos"),
            self.meta,
            embedder,
            clock=lambda: NOW,
        )

    def documents_index(self, embedder: Embedder | None) -> Index[Chunk]:
        return Index(
            SourceOfChunks(self.chunks),
            self.vectors.for_("trozos"),
            self.meta,
            embedder,
            clock=lambda: NOW,
            excludes_conversation=False,
        )

    def couple(self, embedder: Embedder) -> tuple[Index[Fragment], Index[Chunk]]:
        shared = SharedEmbedder(embedder)
        return (
            self.history_index(shared.part()),
            self.documents_index(shared.part()),
        )

    def tables(self) -> set[str]:
        rows = self.conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        return {f[0] for f in rows}

    def rows(self, table: str) -> int:
        return int(self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


@pytest.fixture
def table(tmp_path: Path) -> Iterator[Table]:
    conn = open_db(tmp_path / "a.db")
    assert load_vectors(conn) is None
    meta = MemoryMeta(conn)
    try:
        yield Table(
            conn,
            FragmentsRepository(conn),
            DocumentsRepository(conn),
            ChunksRepository(conn),
            VectorsRepository(conn, meta),
            meta,
            ConversationRepository(conn),
        )
    finally:
        conn.close()


async def _until(condition: Callable[[], bool], deadline: float = 3.0) -> None:
    boundary_limit = time.perf_counter() + deadline
    while not condition():
        assert time.perf_counter() < boundary_limit, "se agoto el plazo esperando al bucle"
        await asyncio.sleep(0.005)


def test_the_two_repositories_for_real_fulfill_the_index_source() -> None:
    conn = sqlite3.connect(":memory:")
    try:
        assert isinstance(FragmentsRepository(conn), IndexSource)
        assert isinstance(ChunksRepository(conn), IndexSource)
    finally:
        conn.close()


def test_only_the_history_source_knows_about_conversations() -> None:
    conn = sqlite3.connect(":memory:")
    try:
        assert isinstance(FragmentsRepository(conn), SourceWithConversations)
        assert not isinstance(ChunksRepository(conn), SourceWithConversations)
    finally:
        conn.close()


def test_round_is_indexable_and_conversation_and_chunk_only_indexable(table: Table) -> None:
    table.round_("El médico llegó a Málaga")
    table.chunk("La factura de la luz de marzo")

    (fragment,) = table.fragments.pending_ones()
    (chunk,) = SourceOfChunks(table.chunks).pending_ones()

    assert isinstance(fragment, IndexableOfConversation)
    assert isinstance(chunk, Indexable)
    assert not isinstance(chunk, IndexableOfConversation)


async def test_index_accepts_any_source_that_meets_protocol(table: Table) -> None:
    table.chunk("La factura de la luz de marzo")
    index = table.documents_index(FakeEmbedder(dims=16))

    assert await index.vectorize_pending_once() == 1

    chosen_ones, no_vectors = await index.search("factura luz", k=3)
    assert no_vectors is False
    assert [t.text for t in chosen_ones] == ["La factura de la luz de marzo"]


def test_an_empty_conversation_source_cannot_be_constructed_as_history(table: Table) -> None:
    with pytest.raises(TypeError, match="SourceWithConversations"):
        Index(
            SourceOfChunks(table.chunks),
            table.vectors.for_("trozos"),
            table.meta,
            None,
            excludes_conversation=True,
        )


def test_the_history_source_cannot_be_built_without_excluding_conversations(
    table: Table,
) -> None:
    with pytest.raises(TypeError, match="excluye_conversacion=False"):
        Index(
            table.fragments,
            table.vectors.for_("fragmentos"),
            table.meta,
            None,
            excludes_conversation=False,
        )


def test_an_incomplete_source_also_cannot_be_built_without_conversations(table: Table) -> None:
    class SourceToMedias:
        def search_fts(self, consultation: str, *, k: int) -> list[int]:
            return []

    with pytest.raises(TypeError, match="IndexSource"):
        Index(
            SourceToMedias(),  # type: ignore[arg-type]
            table.vectors.for_("trozos"),
            table.meta,
            None,
            excludes_conversation=False,
        )


async def test_each_index_vectorizes_its_own_stuff_in_its_table_and_counts_its_own(table: Table) -> None:
    table.round_("El médico llegó a Málaga")
    table.chunk("La factura de la luz de marzo")
    table.chunk("El recibo del agua de abril")
    history, documents = table.couple(FakeEmbedder(dims=16))

    assert await history.vectorize_pending_once() == 1

    assert table.rows("vec_fragmentos") == 1
    assert table.rows("vec_trozos") == 0
    assert table.fragments.count() == (1, 0)
    assert table.chunks.count() == (2, 2)

    assert await documents.vectorize_pending_once() == 2

    assert table.rows("vec_fragmentos") == 1
    assert table.rows("vec_trozos") == 2
    assert table.chunks.count() == (2, 0)


def test_each_index_has_its_state_even_if_they_share_model_and_dimensions(table: Table) -> None:
    table.round_("El médico llegó a Málaga")
    table.chunk("La factura de la luz de marzo")
    table.chunk("El recibo del agua de abril")
    history, documents = table.couple(FakeEmbedder(dims=16))

    assert (history.state().fragments, history.state().pending_ones) == (1, 1)
    assert (documents.state().fragments, documents.state().pending_ones) == (2, 2)
    assert history.state().model == documents.state().model == "falso"


async def test_each_index_starts_its_task_and_stops_one_for_the_other(table: Table) -> None:
    history, documents = table.couple(FakeEmbedder(dims=16))
    before = len(asyncio.all_tasks())

    history.start_up()
    documents.start_up()
    assert len(asyncio.all_tasks()) == before + 2

    try:
        table.round_("El médico llegó a Málaga")
        table.chunk("La factura de la luz de marzo")
        history.wake()
        documents.wake()
        await _until(lambda: table.fragments.count() == (1, 0) and table.chunks.count() == (1, 0))

        await history.close()
        assert len(asyncio.all_tasks()) == before + 1

        table.chunk("El recibo del agua de abril")
        documents.wake()
        await _until(lambda: table.chunks.count() == (2, 0))
    finally:
        await documents.close()


async def test_document_index_writes_and_reads_its_table_not_history(
    table: Table,
) -> None:
    table.round_("El gato se llama Bigotes")
    invoice = table.chunk("La factura de la luz de marzo")
    cat = table.chunk("El gato se llama Bigotes")
    history, documents = table.couple(FakeEmbedder(dims=16))
    await history.vectorize_pending_once()
    await documents.vectorize_pending_once()
    assert (invoice, cat) == (1, 2)

    chosen_ones, _no_vectors = await documents.search("gato Bigotes", k=1)

    assert [t.id for t in chosen_ones] == [cat]


async def test_new_model_requeues_two_sources_with_single_reset(table: Table, monkeypatch: pytest.MonkeyPatch) -> None:
    resets: list[str] = []
    real_reset = table.vectors.reset

    def reset() -> None:
        resets.append("reset")
        real_reset()

    monkeypatch.setattr(table.vectors, "reset", reset)
    table.round_("El médico llegó a Málaga")
    table.chunk("La factura de la luz de marzo")
    history, documents = table.couple(FakeEmbedder(dims=16))
    history.prepare()
    documents.prepare()
    await history.vectorize_pending_once()
    await documents.vectorize_pending_once()
    assert (table.fragments.count(), table.chunks.count()) == ((1, 0), (1, 0))
    table.meta.set("modelo", "otro")
    resets.clear()

    history.prepare()
    documents.prepare()

    assert table.fragments.count() == (1, 1)
    assert table.chunks.count() == (1, 1)
    assert resets == ["reset"]
    assert table.vectors.dims() is None
    assert "vec_trozos" not in table.tables()
    assert table.meta.get("modelo") == "falso"


async def test_the_new_model_sees_it_first_no_matter_what_prepare_is(table: Table) -> None:
    table.round_("El médico llegó a Málaga")
    table.chunk("La factura de la luz de marzo")
    history, documents = table.couple(FakeEmbedder(dims=16))
    history.prepare()
    await history.vectorize_pending_once()
    await documents.vectorize_pending_once()
    table.meta.set("modelo", "otro")

    documents.prepare()

    assert table.fragments.count() == (1, 1)
    assert table.chunks.count() == (1, 1)


async def test_a_single_index_throwing_the_vectors_leaves_the_other_source_pending(
    table: Table,
) -> None:
    table.round_("El médico llegó a Málaga")
    chunk = table.chunk("La factura de la luz de marzo")
    table.chunks.mark_vectorized([chunk])
    history = table.history_index(FakeEmbedder(dims=16))
    history.prepare()
    await history.vectorize_pending_once()
    assert (table.fragments.count(), table.chunks.count()) == ((1, 0), (1, 0))
    table.meta.set("modelo", "otro")

    history.prepare()

    assert table.chunks.count() == (1, 1)


async def test_two_unbound_indices_also_do_not_lose_each_others(table: Table) -> None:
    table.round_("El médico llegó a Málaga")
    table.chunk("La factura de la luz de marzo")
    shared = SharedEmbedder(FakeEmbedder(dims=16))
    history = table.history_index(shared.part())
    documents = table.documents_index(shared.part())
    history.prepare()
    await history.vectorize_pending_once()
    await documents.vectorize_pending_once()
    table.meta.set("modelo", "otro")

    history.prepare()

    assert table.fragments.count() == (1, 1)
    assert table.chunks.count() == (1, 1)


def test_reset_requeues_sources_before_dropping_tables(table: Table) -> None:
    class SpyConnection:
        def __init__(self, conn: sqlite3.Connection) -> None:
            self._conn = conn
            self.statements: list[str] = []

        def execute(self, sql: str, *args: object) -> sqlite3.Cursor:
            self.statements.append(sql)
            return self._conn.execute(sql, *args)

    spy = SpyConnection(table.conn)
    vectors = VectorsRepository(spy, table.meta)  # type: ignore[arg-type]
    vectors.prepare(4)
    spy.statements.clear()

    vectors.reset()

    requeued = [i for i, s in enumerate(spy.statements) if "vectorizado = 0" in s]
    jerks = [i for i, s in enumerate(spy.statements) if s.startswith("DROP TABLE")]
    assert len(requeued) == 2, spy.statements
    assert len(jerks) == 3, spy.statements
    assert max(requeued) < min(jerks), spy.statements


async def test_reindexing_one_also_leaves_the_other_pending(table: Table) -> None:
    table.round_("El médico llegó a Málaga")
    table.chunk("La factura de la luz de marzo")
    history, documents = table.couple(FakeEmbedder(dims=16))
    await history.vectorize_pending_once()
    await documents.vectorize_pending_once()

    history.reindex()

    assert table.fragments.count() == (1, 1)
    assert table.chunks.count() == (1, 1)
    assert table.vectors.dims() is None


async def test_vector_of_other_width_requeues_both_sources(table: Table) -> None:
    table.round_("El médico llegó a Málaga")
    table.chunk("La factura de la luz de marzo")
    documents = table.documents_index(FakeEmbedder(dims=16))
    await documents.vectorize_pending_once()
    assert (table.vectors.dims(), table.chunks.count()) == (16, (1, 0))
    history = table.history_index(FakeEmbedder(dims=8))

    await history.vectorize_pending_once()

    assert table.vectors.dims() == 8
    assert table.chunks.count() == (1, 1)


def _how_i_left_it_at_4(table: Table, dims: int) -> None:
    table.vectors.prepare(dims)
    table.conn.execute("DROP TABLE vec_trozos")
    assert "vec_trozos" not in table.tables()


async def test_about_a_base_of_4_to_search_in_documents_does_not_blow_up(table: Table) -> None:
    table.vectors.prepare(16)
    table.round_("El médico llegó a Málaga")
    history = table.history_index(FakeEmbedder(dims=16))
    assert await history.vectorize_pending_once() == 1
    table.conn.execute("DROP TABLE vec_trozos")
    table.chunk("La factura de la luz de marzo")
    documents = table.documents_index(FakeEmbedder(dims=16))

    chosen_ones, no_vectors = await documents.search("factura luz", k=3)

    assert no_vectors is False
    assert [t.text for t in chosen_ones] == ["La factura de la luz de marzo"]
    assert "vec_trozos" in table.tables()
    assert table.fragments.count() == (1, 0), "la memoria no puede perder sus vectores"
    assert table.rows("vec_fragmentos") == 1


async def test_about_a_base_of_4_to_the_document_vectorizer_fills_vec_chunks(
    table: Table,
) -> None:
    _how_i_left_it_at_4(table, 16)
    table.chunk("La factura de la luz de marzo")
    documents = table.documents_index(FakeEmbedder(dims=16))

    assert await documents.vectorize_pending_once() == 1

    assert table.rows("vec_trozos") == 1
    assert table.chunks.count() == (1, 0)
    assert table.vectors.dims() == 16


async def test_in_a_new_base_without_dims_no_path_touches_a_nonexistent_table(
    table: Table,
) -> None:
    assert table.vectors.dims() is None
    table.chunk("La factura de la luz de marzo")
    documents = table.documents_index(FakeEmbedder(dims=16))

    table.vectors.complete_tables()
    table.vectors.for_("trozos").delete([1])
    assert table.vectors.for_("trozos").knn([0.1] * 16, 3) == []
    assert table.vectors.memories_knn([0.1] * 16, 3) == []
    assert not ({"vec_fragmentos", "vec_recuerdos", "vec_trozos"} & table.tables())

    chosen_ones, no_vectors = await documents.search("factura luz", k=3)

    assert no_vectors is False
    assert [t.text for t in chosen_ones] == ["La factura de la luz de marzo"]
    assert {"vec_fragmentos", "vec_recuerdos", "vec_trozos"} <= table.tables()
    assert table.vectors.dims() == 16


async def test_search_in_documents_does_not_receive_conversation(table: Table) -> None:
    table.chunk("La factura de la luz de marzo")
    table.chunk("El recibo del agua de abril")
    index = table.documents_index(FakeEmbedder(dims=16))
    await index.vectorize_pending_once()

    chosen_ones, no_vectors = await index.search("recibo agua", k=1)

    assert no_vectors is False
    assert [t.text for t in chosen_ones] == ["El recibo del agua de abril"]


async def test_asking_index_to_exclude_conversation_is_error(
    table: Table,
) -> None:
    table.chunk("La factura de la luz de marzo")
    index = table.documents_index(FakeEmbedder(dims=16))

    with pytest.raises(TypeError, match="no excluye por conversacion"):
        await index.search("factura", exclude_conv=1, k=3)


async def test_history_still_excludes_ongoing_conversation(table: Table) -> None:
    conv = table.conversations.create("En curso")
    table.round_("El médico llegó a Málaga", conv=conv)
    another = table.round_("El médico llegó a Málaga por la tarde")
    table.chunk("El médico llegó a Málaga de madrugada")
    history, documents = table.couple(FakeEmbedder(dims=16))
    await history.vectorize_pending_once()
    await documents.vectorize_pending_once()

    chosen_ones, _no_vectors = await history.search("médico Málaga", exclude_conv=conv, exclude_from=None, k=5)

    assert [f.id for f in chosen_ones] == [another]


async def test_round_is_vectorized_with_its_text_as_is(table: Table) -> None:
    table.round_("El médico llegó a Málaga")
    embedder = FakeEmbedder(dims=16)
    index = table.history_index(embedder)

    await index.vectorize_pending_once()

    assert embedder.calls == [(("El médico llegó a Málaga",), False)]


def test_text_for_vectorization_in_a_round_is_just_its_text() -> None:
    fragment = Fragment(
        id=1,
        conv_id=2,
        title="Facturas de marzo",
        message_id=3,
        text="El médico llegó a Málaga",
        moment=NOW,
    )

    assert fragment.text_to_vectorize == fragment.text
    assert fragment.text_to_vectorize == "El médico llegó a Málaga"


async def test_a_chunk_is_vectorized_with_the_prefix_not_in_the_saved(
    table: Table,
) -> None:
    document = table.document(path="contratos/luz.md")
    table.chunk("Consumo de marzo", section="Facturas", document_id=document)
    embedder = FakeEmbedder(dims=16)
    index = table.documents_index(embedder)

    await index.vectorize_pending_once()

    assert embedder.calls == [(("«luz.md» › Facturas: Consumo de marzo",), False)]
    (saved,) = table.chunks.by_ids([1])
    assert saved.text == "Consumo de marzo"


async def test_the_recency_of_a_chunk_is_the_index_date_of_its_document(
    table: Table,
) -> None:
    old = table.document(path="factura.md", hash_="aa", folder="C:/papeles")
    new = table.document(path="factura.md", hash_="bb", folder="D:/copias")
    table.conn.execute(
        "UPDATE documentos SET indexado_en = ? WHERE id = ?",
        ((NOW - timedelta(days=200)).isoformat(), old),
    )
    table.conn.execute("UPDATE documentos SET indexado_en = ? WHERE id = ?", (NOW.isoformat(), new))
    id_old = table.chunk("La factura de la luz de marzo", document_id=old)
    id_new = table.chunk("La factura de la luz de marzo", document_id=new)
    index = table.documents_index(FakeEmbedder(dims=16))
    await index.vectorize_pending_once()
    assert id_old < id_new

    chosen_ones, _no_vectors = await index.search("factura luz marzo", k=2)

    assert [t.id for t in chosen_ones] == [id_new, id_old]


async def test_delete_vectors_from_one_index_does_not_touch_others(table: Table) -> None:
    table.round_("El médico llegó a Málaga")
    chunk = table.chunk("La factura de la luz de marzo")
    history, documents = table.couple(FakeEmbedder(dims=16))
    await history.vectorize_pending_once()
    await documents.vectorize_pending_once()
    assert (table.rows("vec_fragmentos"), table.rows("vec_trozos")) == (1, 1)

    documents.delete_fragments([chunk])

    assert (table.rows("vec_fragmentos"), table.rows("vec_trozos")) == (1, 0)


async def test_closing_an_index_does_not_close_the_embedder_that_the_other_still_uses(
    table: Table,
) -> None:
    real = FakeEmbedder(dims=16)
    history, documents = table.couple(real)
    table.chunk("La factura de la luz de marzo")

    await history.close()

    assert real.closed is False
    assert await documents.vectorize_pending_once() == 1

    await documents.close()

    assert real.closed is True


async def test_closing_twice_one_side_does_not_take_its_from_the_other(table: Table) -> None:
    real = FakeEmbedder(dims=16)
    history, documents = table.couple(real)
    table.chunk("La factura de la luz de marzo")

    await history.close()
    await history.close()

    assert real.closed is False
    assert await documents.vectorize_pending_once() == 1


async def test_shared_shares_model_and_embed_and_closes_with_last_part() -> None:
    real = FakeEmbedder(dims=4)
    shared = SharedEmbedder(real)
    one, another = shared.part(), shared.part()

    assert (one.model, another.model, shared.model) == ("falso", "falso", "falso")
    assert await one.embed(["hola"], consultation=True) == await real.embed(["hola"], consultation=True)

    await one.close()
    assert real.closed is False

    await another.close()
    assert real.closed is True


async def test_the_owner_can_close_the_shared_even_if_parts_remain_alive() -> None:
    real = EmbedderCounted(dims=4)
    shared = SharedEmbedder(real)
    shared.part()

    await shared.close()

    assert real.closings == 1


async def test_real_client_doesnt_close_twice() -> None:
    real = EmbedderCounted(dims=4)
    shared = SharedEmbedder(real)

    await shared.close()
    await shared.close()

    assert real.closings == 1


async def test_the_last_part_and_the_owner_together_also_do_not_close_it_twice() -> None:
    real = EmbedderCounted(dims=4)
    shared = SharedEmbedder(real)
    one, another = shared.part(), shared.part()

    await one.close()
    await another.close()
    await shared.close()

    assert real.closings == 1


async def test_distribute_embedder_yields_two_parts_and_shared_with_both_indices() -> None:
    one = EmbedderCounted(dims=4)
    of_memory, documents, shared = share_embedder(one, memory=True, documents=True)

    assert shared is not None, "con los dos indices hay que repartir, no entregar el mismo"
    assert of_memory is not one
    assert documents is not one
    assert of_memory is not documents
    assert of_memory is not None
    assert documents is not None

    await of_memory.close()
    assert one.closings == 0, (
        "con una parte todavia viva el cliente sigue abierto: cerrarlo aqui dejaria al indice "
        "de trozos hablando por un cliente muerto a mitad de un lote"
    )
    await documents.close()
    assert one.closings == 1, "con la ultima parte se cierra el cliente de verdad"
    await shared.close()
    assert one.closings == 1, "el cierre del dueno llega detras y no lo cierra dos veces"


def test_with_a_single_source_the_index_receives_the_bare_embedder() -> None:
    other = EmbedderCounted(dims=4)

    assert share_embedder(other, memory=True, documents=False) == (other, None, None)
    assert share_embedder(other, memory=False, documents=True) == (None, other, None)


def test_no_embedder_nothing_to_distribute_or_to_close() -> None:
    assert share_embedder(None, memory=True, documents=True) == (None, None, None)
    assert share_embedder(None, memory=False, documents=False) == (None, None, None)


async def test_a_pre_close_distributed_part_does_not_speak_for_the_dead_client() -> None:
    shared = SharedEmbedder(EmbedderCounted(dims=4))
    part = shared.part()
    await shared.close()

    with pytest.raises(RuntimeError, match="ya se cerro"):
        await part.embed(["hola"], consultation=False)


async def test_do_not_split_parts_of_a_shared_closed_folder() -> None:
    shared = SharedEmbedder(EmbedderCounted(dims=4))
    await shared.part().close()

    with pytest.raises(RuntimeError, match="ya se cerro"):
        shared.part()
