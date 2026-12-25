import sqlite3
import unicodedata
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from proyecto_y.domain.documents import Chunk, Document, DocumentState
from proyecto_y.storage.db import load_vectors, open_db
from proyecto_y.storage.repositories import (
    ChunksRepository,
    ConversationRepository,
    DocumentsRepository,
    FragmentsRepository,
    MemoryMeta,
    VectorsRepository,
)


@pytest.fixture
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    connection = open_db(tmp_path / "a.db")
    load_vectors(connection)
    try:
        yield connection
    finally:
        connection.close()


def _high(
    documents: DocumentsRepository,
    folder: str = "C:/papeles",
    path: str = "a.md",
    *,
    size: int = 10,
    mtime_ns: int = 1,
    hash_: str = "aa",
    pages: int | None = None,
    state: DocumentState = DocumentState.INDEXED,
    reason: str = "",
) -> int:
    return documents.high(
        folder,
        path,
        size=size,
        mtime_ns=mtime_ns,
        hash_=hash_,
        pages=pages,
        state=state,
        reason=reason,
    )


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {f[0] for f in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


_OLD = datetime(2000, 1, 1, tzinfo=UTC)
_OLD_ISO = _OLD.isoformat()


def test_registration_returns_id_and_the_same_pair_updates_instead_of_duplicating(
    conn: sqlite3.Connection,
) -> None:
    documents = DocumentsRepository(conn)

    first = _high(documents, size=10, mtime_ns=1, hash_="aa", state=DocumentState.PENDING)
    second = _high(
        documents,
        size=99,
        mtime_ns=7,
        hash_="bb",
        pages=3,
        state=DocumentState.INDEXED,
        reason="x",
    )

    assert first > 0
    assert second == first
    assert conn.execute("SELECT COUNT(*) FROM documentos").fetchone()[0] == 1
    document = documents.by_id(first)
    assert document is not None
    assert (document.size, document.mtime_ns, document.hash) == (99, 7, "bb")
    assert (document.pages, document.reason) == (3, "x")
    assert document.state is DocumentState.INDEXED


def test_registration_of_the_same_pair_preserves_chunks(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents, hash_="aa")
    chunks.add_batch(doc, [(0, "l. 1-3", "", "el gato duerme")])

    again = _high(documents, hash_="bb")

    assert again == doc
    assert chunks.count() == (1, 1)


def test_high_refreshes_indexed_when_document_changes(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    doc = _high(documents, hash_="aa")
    conn.execute("UPDATE documentos SET indexado_en = ? WHERE id = ?", (_OLD_ISO, doc))

    _high(documents, hash_="bb")

    document = documents.by_id(doc)
    assert document is not None
    assert document.indexed_at > _OLD


def test_registration_preserves_indexed_when_hash_does_not_change(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    doc = _high(documents, hash_="aa", mtime_ns=1)
    conn.execute("UPDATE documentos SET indexado_en = ? WHERE id = ?", (_OLD_ISO, doc))

    _high(documents, hash_="aa", mtime_ns=99)

    document = documents.by_id(doc)
    assert document is not None
    assert document.indexed_at == _OLD
    assert document.mtime_ns == 99


def test_high_is_atomic_even_if_other_connection_deletes_document(tmp_path: Path) -> None:
    path = tmp_path / "a.db"
    conn = open_db(path)
    another = open_db(path)
    try:
        documents = DocumentsRepository(conn)
        the_window = DocumentsRepository(another)

        def _the_window_removes_the_folder(sql: str) -> None:
            if "documentos" in sql.lower():
                the_window.delete_folder("C:/papeles")

        conn.set_trace_callback(_the_window_removes_the_folder)
        try:
            doc = _high(documents, folder="C:/papeles", path="a.md")
        finally:
            conn.set_trace_callback(None)

        assert doc > 0
    finally:
        another.close()
        conn.close()


def test_registration_of_the_same_path_in_another_folder_is_a_different_document(
    conn: sqlite3.Connection,
) -> None:
    documents = DocumentsRepository(conn)

    one = _high(documents, folder="C:/papeles", path="a.md")
    other = _high(documents, folder="C:/notas", path="a.md")

    assert one != other
    assert conn.execute("SELECT COUNT(*) FROM documentos").fetchone()[0] == 2


def test_unique_folder_path_schema_imposes_it(conn: sqlite3.Connection) -> None:
    _high(DocumentsRepository(conn), folder="C:/papeles", path="a.md")

    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        conn.execute(
            "INSERT INTO documentos"
            " (carpeta, ruta, tamano, mtime_ns, hash, estado, indexado_en)"
            " VALUES ('C:/papeles', 'a.md', 1, 1, 'x', 'indexado', 'ahora')"
        )


def test_signature_returns_mtime_size_and_hash_or_none(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    _high(documents, folder="C:/papeles", path="sub/a.md", size=42, mtime_ns=123, hash_="ff")

    assert documents.signature("C:/papeles", "sub/a.md") == (42, 123, "ff")
    assert documents.signature("C:/papeles", "no/esta.md") is None
    assert documents.signature("C:/otra", "sub/a.md") is None


def test_per_folder_brings_those_of_that_folder_sorted_by_path(
    conn: sqlite3.Connection,
) -> None:
    documents = DocumentsRepository(conn)
    _high(documents, folder="C:/papeles", path="z.md")
    _high(documents, folder="C:/papeles", path="a.md")
    _high(documents, folder="C:/notas", path="m.md")

    of_the_folder = documents.by_folder("C:/papeles")

    assert [d.path for d in of_the_folder] == ["a.md", "z.md"]
    assert all(isinstance(d, Document) for d in of_the_folder)


def test_by_absolute_id_and_path(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    doc = _high(documents, folder="C:/papeles", path="sub/a.md")

    document = documents.by_id(doc)
    assert document is not None
    assert (document.folder, document.path) == ("C:/papeles", "sub/a.md")
    assert documents.absolute_path(doc) == Path("C:/papeles") / "sub/a.md"

    assert documents.by_id(999) is None
    assert documents.absolute_path(999) is None


def test_delete_returns_ids_of_its_chunks_and_takes_them(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents, path="a.md")
    other = _high(documents, path="b.md")
    ids = chunks.add_batch(doc, [(0, "l. 1", "", "uno"), (1, "l. 2", "", "dos")])
    unotherside = chunks.add_batch(other, [(0, "l. 1", "", "tres")])

    deleted_items = documents.delete(doc)

    assert sorted(deleted_items) == sorted(ids)
    assert [chunk.id for chunk in chunks.pending_ones()] == unotherside
    assert documents.by_id(doc) is None


def test_delete_a_document_cascades_its_chunks(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents)
    chunks.add_batch(doc, [(0, "l. 1", "", "uno")])

    conn.execute("DELETE FROM documentos WHERE id = ?", (doc,))

    assert conn.execute("SELECT COUNT(*) FROM trozos").fetchone()[0] == 0


def test_delete_folder_returns_chunk_ids_and_leaves_others(
    conn: sqlite3.Connection,
) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    a = _high(documents, folder="C:/papeles", path="a.md")
    b = _high(documents, folder="C:/papeles", path="b.md")
    outside = _high(documents, folder="C:/notas", path="c.md")
    ids_a = chunks.add_batch(a, [(0, "l. 1", "", "uno")])
    ids_b = chunks.add_batch(b, [(0, "l. 1", "", "dos"), (1, "l. 2", "", "tres")])
    ids_outside = chunks.add_batch(outside, [(0, "l. 1", "", "cuatro")])

    deleted_items = documents.delete_folder("C:/papeles")

    assert sorted(deleted_items) == sorted(ids_a + ids_b)
    assert [d.path for d in documents.by_folder("C:/notas")] == ["c.md"]
    assert [chunk.id for chunk in chunks.pending_ones()] == ids_outside


def test_delete_folder_with_no_documents_returns_empty_list(conn: sqlite3.Connection) -> None:
    assert DocumentsRepository(conn).delete_folder("C:/nada") == []


def test_delete_from_document_takes_its_chunks_and_leaves_the_document(
    conn: sqlite3.Connection,
) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents, path="a.md")
    other = _high(documents, path="b.md")
    ids = chunks.add_batch(doc, [(0, "l. 1", "", "uno"), (1, "l. 2", "", "dos")])
    unotherside = chunks.add_batch(other, [(0, "l. 1", "", "tres")])

    deleted_items = chunks.delete_from_document(doc)

    assert sorted(deleted_items) == sorted(ids)
    assert documents.by_id(doc) is not None, "el documento se queda"
    assert [chunk.id for chunk in chunks.pending_ones()] == unotherside


def test_delete_from_document_without_chunks_returns_empty_list(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    assert ChunksRepository(conn).delete_from_document(_high(documents)) == []


def test_delete_chunks_and_register_keeps_document_id(
    conn: sqlite3.Connection,
) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents, path="a.md", hash_="viejo")
    _high(documents, path="b.md")
    chunks.add_batch(doc, [(0, "l. 1", "", "uno")])

    chunks.delete_from_document(doc)
    another_time = _high(documents, path="a.md", hash_="nuevo")

    assert another_time == doc
    assert chunks.add_batch(another_time, [(0, "l. 1", "", "nuevo")])


def test_deleted_document_id_is_not_reused(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    _high(documents, folder="C:/papeles", path="a.md")
    last = _high(documents, folder="C:/papeles", path="impuestos.md")

    documents.delete(last)
    new = _high(documents, folder="C:/trabajo", path="acta.md")

    assert new != last, "el id del borrado no puede volver: abriria otro fichero"
    assert documents.by_id(last) is None


def test_count_by_state_groups_and_only_looks_at_its_folder(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    _high(documents, folder="C:/papeles", path="a.md", state=DocumentState.INDEXED)
    _high(documents, folder="C:/papeles", path="b.md", state=DocumentState.INDEXED)
    _high(documents, folder="C:/papeles", path="c.md", state=DocumentState.UNREADABLE)
    _high(documents, folder="C:/notas", path="d.md", state=DocumentState.WITHOUT_TEXT)

    assert documents.count_by_state("C:/papeles") == {"indexado": 2, "ilegible": 1}
    assert documents.count_by_state("C:/notas") == {"sin_texto": 1}
    assert documents.count_by_state("C:/nada") == {}


def test_the_real_row_state_is_the_enum_member_not_its_text(
    conn: sqlite3.Connection,
) -> None:
    documents = DocumentsRepository(conn)
    _high(documents, path="a.md", state=DocumentState.UNREADABLE, reason="PDF cifrado")

    (document,) = documents.by_folder("C:/papeles")

    assert type(document.state) is DocumentState
    assert document.state is DocumentState.UNREADABLE


def test_indexing_dates_arrive_converted_and_with_zone(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents)
    chunks.add_batch(doc, [(0, "l. 1", "", "uno")])

    document = documents.by_id(doc)
    (chunk,) = chunks.pending_ones()

    assert document is not None
    assert isinstance(document.indexed_at, datetime)
    assert document.indexed_at.tzinfo is not None
    assert isinstance(chunk.indexed_at, datetime)
    assert chunk.indexed_at.tzinfo is not None
    assert chunk.indexed_at == document.indexed_at


def test_unique_document_id_order_schema_imposes_it(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents)
    chunks.add_batch(doc, [(0, "l. 1", "", "uno")])

    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        chunks.add_batch(doc, [(0, "l. 9", "", "otro con el mismo orden")])


def test_add_batch_returns_ids_and_pending_with_their_file(
    conn: sqlite3.Connection,
) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents, folder="C:/papeles", path="sub/contrato.md")

    ids = chunks.add_batch(doc, [(0, "p. 1", "Fianza", "el gato duerme")])

    assert len(ids) == 1
    (pending,) = chunks.pending_ones()
    assert isinstance(pending, Chunk)
    assert pending.id == ids[0]
    assert pending.document_id == doc
    assert pending.order == 0
    assert pending.where == "p. 1"
    assert pending.section == "Fianza"
    assert pending.text == "el gato duerme"
    assert pending.folder == "C:/papeles"
    assert pending.path == "sub/contrato.md"
    document = documents.by_id(doc)
    assert document is not None
    assert pending.indexed_at == document.indexed_at


def test_pending_respects_limit_and_marks_vectorized_removes_them(
    conn: sqlite3.Connection,
) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents)
    ids = chunks.add_batch(doc, [(i, f"l. {i}", "", f"texto {i}") for i in range(5)])

    assert [chunk.id for chunk in chunks.pending_ones(boundary_limit=2)] == ids[:2]

    chunks.mark_vectorized(ids[:2])

    assert [chunk.id for chunk in chunks.pending_ones()] == ids[2:]


def test_by_ids_returns_only_requests_and_empty_returns_empty(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents)
    ids = chunks.add_batch(doc, [(0, "l. 1", "", "uno"), (1, "l. 2", "", "dos")])

    assert chunks.by_ids([]) == []
    assert [chunk.id for chunk in chunks.by_ids([ids[0]])] == [ids[0]]
    assert chunks.by_ids([ids[0]])[0].text == "uno"


def test_count_returns_total_and_pending(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents)
    ids = chunks.add_batch(doc, [(0, "l. 1", "", "uno"), (1, "l. 2", "", "dos")])

    assert chunks.count() == (2, 2)

    chunks.mark_vectorized([ids[0]])

    assert chunks.count() == (2, 1)


def test_requeueing_everything_sets_all_to_pending(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents)
    ids = chunks.add_batch(doc, [(0, "l. 1", "", "uno")])
    chunks.mark_vectorized(ids)
    assert chunks.count() == (1, 0)

    chunks.requeue_all()

    assert chunks.count() == (1, 1)


def test_search_fts_finds_with_tildes(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents)
    (tid,) = chunks.add_batch(doc, [(0, "p. 1", "", "El médico llegó a Málaga")])

    assert chunks.search_fts('"medico" OR "malaga"', k=5) == [tid]


def test_search_fts_folds_also_diacritics_outside_latin1(
    conn: sqlite3.Connection,
) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents)
    (tid,) = chunks.add_batch(doc, [(0, "p. 1", "", "un manual en việt")])

    assert chunks.search_fts('"viet"', k=5) == [tid]


def test_search_fts_orders_by_bm25_not_by_id(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents)
    short, length, double = chunks.add_batch(
        doc,
        [
            (0, "l. 1", "", "el medico"),
            (1, "l. 2", "", "el perro y el gato y la casa y el arbol y el medico"),
            (2, "l. 3", "", "medico medico"),
        ],
    )

    assert chunks.search_fts('"medico"', k=10) == [double, short, length]


def test_search_fts_empty_query_returns_empty_list(conn: sqlite3.Connection) -> None:
    assert ChunksRepository(conn).search_fts("", k=5) == []


def test_fts_search_respects_limit(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents)
    chunks.add_batch(doc, [(i, f"l. {i}", "", "medico") for i in range(5)])

    assert len(chunks.search_fts('"medico"', k=2)) == 2


def test_add_batch_normalizes_text_to_nfc(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents)
    nfd_text = unicodedata.normalize("NFD", "El médico llegó a Málaga")
    assert nfd_text != unicodedata.normalize("NFC", nfd_text), "el texto de prueba debe ser NFD"

    (tid,) = chunks.add_batch(doc, [(0, "p. 1", "", nfd_text)])

    assert chunks.by_ids([tid])[0].text == unicodedata.normalize("NFC", nfd_text)
    assert chunks.search_fts('"malaga"', k=5) == [tid]


def test_update_text_reindexes_in_fts(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents)
    (tid,) = chunks.add_batch(doc, [(0, "l. 1", "", "el gato duerme")])

    conn.execute("UPDATE trozos SET texto = 'el perro corre' WHERE id = ?", (tid,))

    assert chunks.search_fts('"perro"', k=5) == [tid]
    assert chunks.search_fts('"gato"', k=5) == []


def test_deleting_a_chunk_removes_it_from_the_fts_index(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents)
    (tid,) = chunks.add_batch(doc, [(0, "l. 1", "", "el gato duerme")])

    conn.execute("DELETE FROM trozos WHERE id = ?", (tid,))

    assert chunks.search_fts('"gato"', k=5) == []


def test_deleting_a_chunk_leaves_the_fts_index_without_trace(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents)
    (tid,) = chunks.add_batch(doc, [(0, "l. 1", "", "el gato duerme")])

    conn.execute("DELETE FROM trozos WHERE id = ?", (tid,))

    raw_value = conn.execute("SELECT rowid FROM trozos_fts WHERE trozos_fts MATCH ?", ('"gato"',)).fetchall()
    assert raw_value == []
    conn.execute("INSERT INTO trozos_fts(trozos_fts, rank) VALUES('integrity-check', 1)")


def test_requeueing_everything_does_not_break_fts_index_integrity(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents)
    chunks.add_batch(doc, [(0, "l. 1", "", "el gato duerme"), (1, "l. 2", "", "el perro corre")])

    chunks.requeue_all()

    conn.execute("INSERT INTO trozos_fts(trozos_fts, rank) VALUES('integrity-check', 1)")


def test_transaction_groups_and_reverts_exception_inside(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents)

    with pytest.raises(RuntimeError), chunks.transaction():
        chunks.add_batch(doc, [(0, "l. 1", "", "uno")])
        raise RuntimeError("boom")

    assert chunks.count() == (0, 0)


def test_transaction_confirms_if_no_exception(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    doc = _high(documents)

    with chunks.transaction():
        chunks.add_batch(doc, [(0, "l. 1", "", "uno"), (1, "l. 2", "", "dos")])

    assert chunks.count() == (2, 2)


def test_transaction_takes_write_lock_at_start(tmp_path: Path) -> None:
    path = tmp_path / "a.db"
    conn = open_db(path)
    another = open_db(path)
    writing = (
        "INSERT INTO documentos"
        " (carpeta, ruta, tamano, mtime_ns, hash, estado, indexado_en)"
        " VALUES ('C:/papeles', 'a.md', 1, 1, 'aa', 'indexado', 'ahora')"
    )
    try:
        another.execute("PRAGMA busy_timeout = 0")
        chunks = ChunksRepository(conn)

        with (
            chunks.transaction(),
            pytest.raises(sqlite3.OperationalError, match="database is locked"),
        ):
            another.execute(writing)

        another.execute(writing)
        assert another.execute("SELECT COUNT(*) FROM documentos").fetchone()[0] == 1
    finally:
        another.close()
        conn.close()


def test_transaction_if_body_already_confirmed_does_not_attempt_rollback_of_more(
    conn: sqlite3.Connection,
) -> None:
    chunks = ChunksRepository(conn)

    with pytest.raises(ValueError), chunks.transaction():
        conn.execute("COMMIT")
        raise ValueError("boom")


def test_prepare_creates_the_three_tables(conn: sqlite3.Connection) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))

    vectors.prepare(4)

    names = {f[0] for f in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"vec_fragmentos", "vec_recuerdos", "vec_trozos"} <= names


def test_reset_clears_three_tables(conn: sqlite3.Connection) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    vectors.prepare(4)

    vectors.reset()

    assert vectors.dims() is None
    names = {f[0] for f in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert not ({"vec_fragmentos", "vec_recuerdos", "vec_trozos"} & names)


def test_prepare_with_other_dims_discards_vec_chunks_too(conn: sqlite3.Connection) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    vectors.prepare(4)
    vectors.insert_fragments([(1, [1.0, 0.0, 0.0, 0.0])])
    vectors.for_("trozos").insert([(1, [1.0, 0.0, 0.0, 0.0])])

    vectors.prepare(8)

    assert vectors.dims() == 8
    assert conn.execute("SELECT COUNT(*) FROM vec_fragmentos").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM vec_trozos").fetchone()[0] == 0
    vectors.for_("trozos").insert([(1, [1.0] * 8)])
    assert conn.execute("SELECT COUNT(*) FROM vec_trozos").fetchone()[0] == 1


def test_prepare_on_a_base_of_4_adds_vec_chunks_without_touching_already_saved_vectors(
    conn: sqlite3.Connection,
) -> None:
    meta = MemoryMeta(conn)
    conn.execute(
        "CREATE VIRTUAL TABLE vec_fragmentos USING vec0("
        "fragmento_id INTEGER PRIMARY KEY, emb float[3] distance_metric=cosine)"
    )
    conn.execute(
        "CREATE VIRTUAL TABLE vec_recuerdos USING vec0("
        "recuerdo_id INTEGER PRIMARY KEY, emb float[3] distance_metric=cosine)"
    )
    meta.set("dims", "3")
    vectors = VectorsRepository(conn, meta)
    vectors.insert_fragments([(7, [1.0, 0.0, 0.0])])
    vectors.insert_memory(4, [0.0, 1.0, 0.0])
    assert "vec_trozos" not in _tables(conn)

    vectors.prepare(3)

    assert "vec_trozos" in _tables(conn)
    assert vectors.dims() == 3
    assert vectors.fragments_knn([1.0, 0.0, 0.0], 1) == [(7, pytest.approx(0.0, abs=1e-5))]
    assert conn.execute("SELECT COUNT(*) FROM vec_recuerdos").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM vec_trozos").fetchone()[0] == 0


def _how_i_left_it_at_4(conn: sqlite3.Connection, meta: MemoryMeta, dims: int = 3) -> None:
    conn.execute(
        "CREATE VIRTUAL TABLE vec_fragmentos USING vec0("
        f"fragmento_id INTEGER PRIMARY KEY, emb float[{dims}] distance_metric=cosine)"
    )
    conn.execute(
        "CREATE VIRTUAL TABLE vec_recuerdos USING vec0("
        f"recuerdo_id INTEGER PRIMARY KEY, emb float[{dims}] distance_metric=cosine)"
    )
    meta.set("dims", str(dims))


def _a_vectorized_row_in_each_source(conn: sqlite3.Connection, vectors: VectorsRepository) -> tuple[int, int]:
    conv = ConversationRepository(conn).create("c")
    fragments = FragmentsRepository(conn)
    fragment = fragments.add(conv, 1, "hola", datetime(2026, 9, 28, tzinfo=UTC))
    assert fragment is not None
    chunks = ChunksRepository(conn)
    (chunk,) = chunks.add_batch(_high(DocumentsRepository(conn)), [(0, "l. 1", "", "adiós")])
    fragments.mark_vectorized([fragment])
    chunks.mark_vectorized([chunk])
    vectors.insert_fragments([(fragment, [1.0, 0.0, 0.0])])
    vectors.for_("trozos").insert([(chunk, [0.0, 1.0, 0.0])])
    return fragment, chunk


def _pending_ones(conn: sqlite3.Connection) -> set[str]:
    return {
        source
        for source in ("fragmentos", "trozos")
        if conn.execute(f"SELECT COUNT(*) FROM {source} WHERE vectorizado = 0").fetchone()[0]
    }


def test_complete_tables_on_base_4_creates_vec_chunks_without_touching_guarded(
    conn: sqlite3.Connection,
) -> None:
    meta = MemoryMeta(conn)
    _how_i_left_it_at_4(conn, meta)
    vectors = VectorsRepository(conn, meta)
    vectors.insert_fragments([(7, [1.0, 0.0, 0.0])])
    vectors.insert_memory(4, [0.0, 1.0, 0.0])

    vectors.complete_tables()

    assert "vec_trozos" in _tables(conn)
    assert vectors.dims() == 3
    chunks = vectors.for_("trozos")
    assert chunks.knn([1.0, 0.0, 0.0], 3) == []
    chunks.insert([(1, [0.0, 0.0, 1.0])])
    assert chunks.knn([0.0, 0.0, 1.0], 1) == [(1, pytest.approx(0.0, abs=1e-5))]
    chunks.delete([1])
    assert chunks.knn([0.0, 0.0, 1.0], 1) == []
    assert vectors.fragments_knn([1.0, 0.0, 0.0], 1) == [(7, pytest.approx(0.0, abs=1e-5))]
    assert vectors.memories_knn([0.0, 1.0, 0.0], 1) == [(4, pytest.approx(0.0, abs=1e-5))]


@pytest.mark.parametrize(
    ("missing_part", "requeued"),
    [
        (None, set()),
        ("vec_trozos", {"trozos"}),
        ("vec_fragmentos", {"fragmentos"}),
        ("vec_recuerdos", set()),
    ],
)
def test_complete_tables_requeue_only_source_missing_table(
    conn: sqlite3.Connection, missing_part: str | None, requeued: set[str]
) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    vectors.prepare(3)
    _a_vectorized_row_in_each_source(conn, vectors)
    if missing_part is not None:
        conn.execute(f"DROP TABLE {missing_part}")

    vectors.complete_tables()

    assert {"vec_fragmentos", "vec_recuerdos", "vec_trozos"} <= _tables(conn)
    assert _pending_ones(conn) == requeued
    assert vectors.dims() == 3


def test_complete_tables_requeue_before_create(conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    vectors.prepare(3)
    _a_vectorized_row_in_each_source(conn, vectors)
    conn.execute("DROP TABLE vec_trozos")

    def falls(_dims: int) -> None:
        raise sqlite3.OperationalError("disco lleno (simulado)")

    monkeypatch.setattr(vectors, "prepare", falls)
    with pytest.raises(sqlite3.OperationalError, match="disco lleno"):
        vectors.complete_tables()

    assert _pending_ones(conn) == {"trozos"}
    assert "vec_trozos" not in _tables(conn)


def test_complete_tables_second_time_redoes_not_requeue_or_requeue_anything(
    conn: sqlite3.Connection,
) -> None:
    meta = MemoryMeta(conn)
    _how_i_left_it_at_4(conn, meta)
    vectors = VectorsRepository(conn, meta)
    vectors.complete_tables()
    fragment, chunk = _a_vectorized_row_in_each_source(conn, vectors)

    vectors.complete_tables()

    assert _pending_ones(conn) == set()
    assert vectors.fragments_knn([1.0, 0.0, 0.0], 1) == [(fragment, pytest.approx(0.0, abs=1e-5))]
    assert vectors.for_("trozos").knn([0.0, 1.0, 0.0], 1) == [(chunk, pytest.approx(0.0, abs=1e-5))]


def test_complete_tables_no_dims_creates_no_table(conn: sqlite3.Connection) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))

    vectors.complete_tables()

    assert vectors.dims() is None
    assert not ({"vec_fragmentos", "vec_recuerdos", "vec_trozos"} & _tables(conn))


def test_complete_tables_without_extension_does_nothing(tmp_path: Path) -> None:
    with_without = open_db(tmp_path / "sinvec.db")
    try:
        meta = MemoryMeta(with_without)
        meta.set("dims", "3")
        chunks = ChunksRepository(with_without)
        (chunk,) = chunks.add_batch(_high(DocumentsRepository(with_without)), [(0, "l. 1", "", "x")])
        chunks.mark_vectorized([chunk])
        vectors = VectorsRepository(with_without, meta)
        assert vectors.available is False

        vectors.complete_tables()

        assert not ({"vec_fragmentos", "vec_recuerdos", "vec_trozos"} & _tables(with_without))
        assert vectors.dims() == 3
        assert chunks.count() == (1, 0)
    finally:
        with_without.close()


def test_stop_on_chunks_operates_over_next_chunks_and_does_not_touch_vec_fragments(
    conn: sqlite3.Connection,
) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    vectors.prepare(3)
    v1 = [1.0, 0.0, 0.0]
    v2 = [0.0, 1.0, 0.0]

    vectors.for_("trozos").insert([(1, v1), (2, v2)])

    assert [f[0] for f in conn.execute("SELECT trozo_id FROM vec_trozos ORDER BY trozo_id")] == [
        1,
        2,
    ]
    assert conn.execute("SELECT COUNT(*) FROM vec_fragmentos").fetchone()[0] == 0
    assert vectors.fragments_knn(v1, 3) == []

    results = vectors.for_("trozos").knn(v1, 2)
    assert results[0][0] == 1
    assert results[0][1] == pytest.approx(0.0, abs=1e-5)
    assert [d for _, d in results] == sorted(d for _, d in results)


def test_for_fragments_it_is_same_table_as_named_methods(
    conn: sqlite3.Connection,
) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    vectors.prepare(3)
    v1 = [1.0, 0.0, 0.0]

    vectors.for_("fragmentos").insert([(7, v1)])

    assert vectors.fragments_knn(v1, 1) == [(7, pytest.approx(0.0, abs=1e-5))]
    assert vectors.for_("fragmentos").knn(v1, 1) == [(7, pytest.approx(0.0, abs=1e-5))]
    assert conn.execute("SELECT COUNT(*) FROM vec_trozos").fetchone()[0] == 0


def test_chunk_view_reinserting_same_id_updates_vector(
    conn: sqlite3.Connection,
) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    vectors.prepare(3)
    chunks = vectors.for_("trozos")
    chunks.insert([(1, [1.0, 0.0, 0.0])])

    chunks.insert([(1, [0.0, 1.0, 0.0])])

    assert conn.execute("SELECT COUNT(*) FROM vec_trozos").fetchone()[0] == 1
    assert chunks.knn([0.0, 1.0, 0.0], 1) == [(1, pytest.approx(0.0, abs=1e-5))]


def test_chunk_view_deletes_by_ids(conn: sqlite3.Connection) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    vectors.prepare(3)
    chunks = vectors.for_("trozos")
    chunks.insert([(1, [1.0, 0.0, 0.0]), (2, [0.0, 1.0, 0.0])])

    chunks.delete([1])

    assert [f[0] for f in conn.execute("SELECT trozo_id FROM vec_trozos")] == [2]


def test_chunk_view_returns_distances_of_requested_ids(conn: sqlite3.Connection) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    vectors.prepare(3)
    chunks = vectors.for_("trozos")
    chunks.insert([(1, [1.0, 0.0, 0.0]), (2, [0.0, 1.0, 0.0])])

    distances = chunks.distances([1.0, 0.0, 0.0], [1, 2, 3])

    assert set(distances) == {1, 2}
    assert distances[1] == pytest.approx(0.0, abs=1e-5)
    assert distances[2] > distances[1]
    assert chunks.distances([1.0, 0.0, 0.0], []) == {}


def test_fragment_view_does_not_see_vectors_of_chunks(conn: sqlite3.Connection) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    vectors.prepare(3)
    vectors.for_("trozos").insert([(1, [1.0, 0.0, 0.0])])

    assert vectors.for_("fragmentos").knn([1.0, 0.0, 0.0], 5) == []
    assert vectors.for_("fragmentos").distances([1.0, 0.0, 0.0], [1]) == {}


def test_for_unknown_source_throws(conn: sqlite3.Connection) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))

    with pytest.raises(ValueError, match="recuerdos"):
        vectors.for_("recuerdos")


def test_chunk_view_exposes_available_and_dims(conn: sqlite3.Connection) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    chunks = vectors.for_("trozos")
    assert chunks.available is True
    assert chunks.dims() is None

    vectors.prepare(5)

    assert chunks.dims() == 5


def test_reset_requeues_sources_even_if_extension_not_loaded(
    tmp_path: Path,
) -> None:
    conn = open_db(tmp_path / "sinvec.db")
    try:
        conv = ConversationRepository(conn).create("Charla")
        fragments = FragmentsRepository(conn)
        identifier = fragments.add(conv, 1, "El médico llegó a Málaga", _OLD)
        assert identifier is not None
        fragments.mark_vectorized([identifier])
        documents = DocumentsRepository(conn)
        chunks = ChunksRepository(conn)
        document = documents.high(
            "C:/papeles",
            "a.md",
            size=10,
            mtime_ns=1,
            hash_="aa",
            pages=None,
            state=DocumentState.INDEXED,
        )
        chunks.mark_vectorized(chunks.add_batch(document, [(1, "l. 1", "", "La factura")]))
        assert (fragments.count(), chunks.count()) == ((1, 0), (1, 0))
        vectors = VectorsRepository(conn, MemoryMeta(conn))
        assert vectors.available is False

        vectors.reset()

        assert fragments.count() == (1, 1)
        assert chunks.count() == (1, 1)
    finally:
        conn.close()


def test_without_extension_view_is_no_op(tmp_path: Path) -> None:
    with_without = open_db(tmp_path / "sinvec.db")
    try:
        vectors = VectorsRepository(with_without, MemoryMeta(with_without))
        chunks = vectors.for_("trozos")
        assert chunks.available is False

        vectors.prepare(4)
        chunks.insert([(1, [1.0, 2.0])])
        chunks.delete([1])

        assert chunks.dims() is None
        assert chunks.knn([1.0], 3) == []
        assert chunks.distances([1.0], [1]) == {}
    finally:
        with_without.close()
