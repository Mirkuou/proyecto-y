import sqlite3
import unicodedata
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from proyecto_y.domain.memory import ASSISTANT_ORIGIN, USER_ORIGIN
from proyecto_y.storage.db import load_vectors, open_db
from proyecto_y.storage.repositories import (
    ConversationRepository,
    FragmentsRepository,
    MemoriesRepository,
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


def test_mark_private_changes_is_private(conn: sqlite3.Connection) -> None:
    convs = ConversationRepository(conn)
    conv = convs.create("a")
    assert convs.is_private(conv) is False
    convs.mark_private(conv, True)
    assert convs.is_private(conv) is True
    convs.mark_private(conv, False)
    assert convs.is_private(conv) is False


def test_is_private_of_a_nonexistent_dialog_is_false(conn: sqlite3.Connection) -> None:
    assert ConversationRepository(conn).is_private(999) is False


def test_privates_returns_marked_ids_set(conn: sqlite3.Connection) -> None:
    convs = ConversationRepository(conn)
    a, b, c = convs.create("a"), convs.create("b"), convs.create("c")
    convs.mark_private(a, True)
    convs.mark_private(c, True)
    assert convs.private_items() == frozenset({a, c})
    assert b not in convs.private_items()


def test_title_returns_title_or_none_if_not_exists(conn: sqlite3.Connection) -> None:
    convs = ConversationRepository(conn)
    conv = convs.create("Mi charla")
    assert convs.title(conv) == "Mi charla"
    assert convs.title(999) is None


def test_create_returns_id_and_list_retrieves_it_with_dates_and_active(
    conn: sqlite3.Connection,
) -> None:
    convs = ConversationRepository(conn)
    memories = MemoriesRepository(conn)
    conv = convs.create("c")
    rid = memories.create("le gusta el cafe solo", USER_ORIGIN, conv, 1)
    assert rid > 0

    (r,) = memories.list_()
    assert r.id == rid
    assert r.text == "le gusta el cafe solo"
    assert r.origin == USER_ORIGIN
    assert r.conv_id == conv
    assert r.message_id == 1
    assert r.active is True
    assert r.created.tzinfo is not None
    assert r.updated.tzinfo is not None
    assert r.created.utcoffset() == timedelta(0)


def test_create_accepts_origin_assistant_without_conversation(conn: sqlite3.Connection) -> None:
    memories = MemoriesRepository(conn)
    rid = memories.create("prefiere respuestas cortas", ASSISTANT_ORIGIN, None, None)
    r = memories.by_id(rid)
    assert r is not None
    assert r.origin == ASSISTANT_ORIGIN
    assert r.conv_id is None
    assert r.message_id is None


def test_editing_changes_text_and_updates(conn: sqlite3.Connection) -> None:
    memories = MemoriesRepository(conn)
    rid = memories.create("texto viejo", USER_ORIGIN, None, None)
    conn.execute("UPDATE recuerdos SET actualizado = '2000-01-01T00:00:00+00:00' WHERE id = ?", (rid,))
    original = memories.by_id(rid)
    assert original is not None

    memories.edit(rid, "texto nuevo")

    edited = memories.by_id(rid)
    assert edited is not None
    assert edited.text == "texto nuevo"
    assert edited.updated > original.updated
    assert edited.created == original.created


def test_activate_false_removes_from_list_active_only_not_from_all_lists(
    conn: sqlite3.Connection,
) -> None:
    memories = MemoriesRepository(conn)
    rid = memories.create("x", USER_ORIGIN, None, None)

    memories.activate(rid, False)

    assert memories.list_(only_active=True) == []
    all_items = memories.list_()
    assert len(all_items) == 1
    assert all_items[0].active is False

    memories.activate(rid, True)
    assert len(memories.list_(only_active=True)) == 1


def test_delete_removes_the_memory(conn: sqlite3.Connection) -> None:
    memories = MemoriesRepository(conn)
    rid = memories.create("x", USER_ORIGIN, None, None)
    memories.delete(rid)
    assert memories.by_id(rid) is None
    assert memories.list_() == []


def test_by_nonexistent_id_is_none(conn: sqlite3.Connection) -> None:
    assert MemoriesRepository(conn).by_id(999) is None


def test_delete_origin_conversation_sets_conv_id_to_none(conn: sqlite3.Connection) -> None:
    convs = ConversationRepository(conn)
    memories = MemoriesRepository(conn)
    conv = convs.create("c")
    rid = memories.create("x", USER_ORIGIN, conv, None)

    convs.delete(conv)

    r = memories.by_id(rid)
    assert r is not None
    assert r.conv_id is None


def test_add_returns_id_and_same_message_id_returns_none(
    conn: sqlite3.Connection,
) -> None:
    convs = ConversationRepository(conn)
    fragments = FragmentsRepository(conn)
    conv = convs.create("c")
    moment = datetime.now(UTC)

    fid = fragments.add(conv, 1, "hola", moment)
    assert fid is not None
    assert fragments.add(conv, 1, "otro texto distinto", moment) is None


def test_add_with_nonexistent_conv_id_throws_foreign_key_error(conn: sqlite3.Connection) -> None:
    fragments = FragmentsRepository(conn)
    with pytest.raises(sqlite3.IntegrityError):
        fragments.add(999, 1, "x", datetime.now(UTC))


def test_add_normalizes_timestamp_to_utc(conn: sqlite3.Connection) -> None:
    convs = ConversationRepository(conn)
    fragments = FragmentsRepository(conn)
    conv = convs.create("c")
    original = datetime(2026, 1, 1, 10, 0, tzinfo=timezone(timedelta(hours=2)))

    fid = fragments.add(conv, 1, "x", original)
    assert fid is not None

    (fragment,) = fragments.by_ids([fid])
    assert fragment.moment == original
    assert fragment.moment.utcoffset() == timedelta(0)


def test_add_normalizes_text_to_nfc(conn: sqlite3.Connection) -> None:
    convs = ConversationRepository(conn)
    fragments = FragmentsRepository(conn)
    conv = convs.create("c")
    nfd_text = unicodedata.normalize("NFD", "El médico llegó a Málaga")
    assert nfd_text != unicodedata.normalize("NFC", nfd_text), "el texto de prueba debe ser NFD"

    fid = fragments.add(conv, 1, nfd_text, datetime.now(UTC))
    assert fid is not None

    (fragment,) = fragments.by_ids([fid])
    assert fragment.text == unicodedata.normalize("NFC", nfd_text)

    ids = fragments.search_fts('"malaga"', exclude_conv=None, exclude_from=None, k=5)
    assert ids == [fid]


def test_pending_bring_title_of_its_conversation_and_marks_vectorized_removes_them(
    conn: sqlite3.Connection,
) -> None:
    convs = ConversationRepository(conn)
    fragments = FragmentsRepository(conn)
    conv = convs.create("Sobre el spike")
    fid = fragments.add(conv, 1, "hola", datetime.now(UTC))
    assert fid is not None

    (pending,) = fragments.pending_ones()
    assert pending.id == fid
    assert pending.title == "Sobre el spike"
    assert pending.conv_id == conv
    assert pending.message_id == 1

    fragments.mark_vectorized([fid])
    assert fragments.pending_ones() == []


def test_by_ids_returns_only_requests_and_empty_returns_empty(conn: sqlite3.Connection) -> None:
    convs = ConversationRepository(conn)
    fragments = FragmentsRepository(conn)
    conv = convs.create("c")
    f1 = fragments.add(conv, 1, "uno", datetime.now(UTC))
    f2 = fragments.add(conv, 2, "dos", datetime.now(UTC))
    assert f1 is not None
    assert f2 is not None

    assert fragments.by_ids([]) == []
    brought_back = fragments.by_ids([f1])
    assert [t.id for t in brought_back] == [f1]


def test_count_returns_total_and_pending(conn: sqlite3.Connection) -> None:
    convs = ConversationRepository(conn)
    fragments = FragmentsRepository(conn)
    conv = convs.create("c")
    one = fragments.add(conv, 1, "uno", datetime.now(UTC))
    fragments.add(conv, 2, "dos", datetime.now(UTC))
    assert one is not None

    assert fragments.count() == (2, 2)
    fragments.mark_vectorized([one])
    assert fragments.count() == (2, 1)


def test_search_fts_finds_with_tildes(conn: sqlite3.Connection) -> None:
    convs = ConversationRepository(conn)
    fragments = FragmentsRepository(conn)
    conv = convs.create("c")
    fragments.add(conv, 1, "El médico llegó a Málaga", datetime.now(UTC))

    ids = fragments.search_fts('"medico" OR "malaga"', exclude_conv=None, exclude_from=None, k=5)

    assert len(ids) == 1


def test_search_fts_folds_also_diacritics_outside_latin1(
    conn: sqlite3.Connection,
) -> None:
    convs = ConversationRepository(conn)
    fragments = FragmentsRepository(conn)
    conv = convs.create("c")
    fragments.add(conv, 1, "Un viaje a Việt Nam en año nuevo", datetime.now(UTC))

    ids = fragments.search_fts('"viet"', exclude_conv=None, exclude_from=None, k=5)

    assert len(ids) == 1, (
        "con `remove_diacritics 1` (el defecto) «viet» no casa con «việt»: el punto bajo de la ệ"
        " no es latin-1 y el modo 1 no lo pliega"
    )


def test_fragment_transaction_takes_write_lock_when_starting(
    tmp_path: Path,
) -> None:
    path = tmp_path / "a.db"
    conn = open_db(path)
    another = open_db(path)
    try:
        conv = ConversationRepository(conn).create("c")
        another.execute("PRAGMA busy_timeout = 0")
        writing = (
            "INSERT INTO mensajes (conv_id, rol, contenido, estado, creado_en)"
            f" VALUES ({conv}, 'user', '[]', 'completo', '2026-01-01T00:00:00+00:00')"
        )
        fragments = FragmentsRepository(conn)

        with (
            fragments.transaction(),
            pytest.raises(sqlite3.OperationalError, match="database is locked"),
        ):
            another.execute(writing)

        another.execute(writing)
        assert another.execute("SELECT COUNT(*) FROM mensajes").fetchone()[0] == 1
    finally:
        another.close()
        conn.close()


def test_prepare_with_same_dims_doesnt_touch_vectors(conn: sqlite3.Connection) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    vectors.prepare(4)
    vectors.insert_fragments([(1, [0.1, 0.2, 0.3, 0.4])])
    assert vectors.fragments_knn([0.1, 0.2, 0.3, 0.4], 3) != []

    vectors.prepare(4)

    assert vectors.fragments_knn([0.1, 0.2, 0.3, 0.4], 3) != [], (
        "preparar con las mismas dimensiones se llevó los vectores por delante"
    )


def test_prepare_removes_the_tables_that_a_reset_without_extension_left_alive(tmp_path: Path) -> None:
    path = tmp_path / "m.db"
    first = open_db(path)
    assert load_vectors(first) is None
    meta = MemoryMeta(first)
    vectors = VectorsRepository(first, meta)
    vectors.prepare(4)
    vectors.insert_fragments([(1, [0.1] * 4)])
    vectors.insert_memory(1, [0.2] * 4)
    vectors.for_("trozos").insert([(1, [0.3] * 4)])
    assert vectors.fragments_knn([0.1] * 4, 3) != []
    assert vectors.memories_knn([0.2] * 4, 3) != []
    assert vectors.for_("trozos").knn([0.3] * 4, 3) != []
    first.close()

    second = open_db(path)
    meta = MemoryMeta(second)
    vectors = VectorsRepository(second, meta)
    assert vectors.available is False, "esta prueba necesita la conexion SIN sqlite-vec cargado"
    vectors.reset()
    assert meta.get("dims") is None
    second.close()

    third = open_db(path)
    assert load_vectors(third) is None
    meta = MemoryMeta(third)
    vectors = VectorsRepository(third, meta)
    chunks = vectors.for_("trozos")
    try:
        assert meta.get("dims") is None, "el escenario empieza con la meta sin dimensiones"

        vectors.prepare(8)

        vectors.insert_fragments([(2, [0.1] * 8)])
        assert vectors.fragments_knn([0.1] * 8, 3) != []
        vectors.insert_memory(2, [0.2] * 8)
        assert vectors.memories_knn([0.2] * 8, 3) != []
        chunks.insert([(2, [0.3] * 8)])
        assert chunks.knn([0.3] * 8, 3) != []
        assert meta.get("dims") == "8"
    finally:
        third.close()


def test_search_fts_orders_by_bm25_not_by_id(conn: sqlite3.Connection) -> None:
    convs = ConversationRepository(conn)
    fragments = FragmentsRepository(conn)
    conv = convs.create("c")
    short = fragments.add(conv, 1, "el medico", datetime.now(UTC))
    length = fragments.add(conv, 2, "el perro y el gato y la casa y el arbol y el medico", datetime.now(UTC))
    double = fragments.add(conv, 3, "medico medico", datetime.now(UTC))
    assert short is not None
    assert length is not None
    assert double is not None

    ids = fragments.search_fts('"medico"', exclude_conv=None, exclude_from=None, k=10)

    assert ids == [double, short, length]


def test_search_fts_empty_query_returns_empty_list(conn: sqlite3.Connection) -> None:
    fragments = FragmentsRepository(conn)
    assert fragments.search_fts("", exclude_conv=None, exclude_from=None, k=5) == []


def test_search_fts_four_combinations_of_exclusion(conn: sqlite3.Connection) -> None:
    convs = ConversationRepository(conn)
    fragments = FragmentsRepository(conn)
    c1 = convs.create("uno")
    c2 = convs.create("dos")
    moment = datetime.now(UTC)
    id_c1_10 = fragments.add(c1, 10, "el medico de malaga", moment)
    id_c1_20 = fragments.add(c1, 20, "otro medico de malaga", moment)
    id_c2_30 = fragments.add(c2, 30, "un medico de malaga tambien", moment)
    assert id_c1_10 is not None
    assert id_c1_20 is not None
    assert id_c2_30 is not None

    consultation = '"medico" OR "malaga"'

    everything = fragments.search_fts(consultation, exclude_conv=None, exclude_from=None, k=10)
    assert set(everything) == {id_c1_10, id_c1_20, id_c2_30}

    no_c_1 = fragments.search_fts(consultation, exclude_conv=c1, exclude_from=None, k=10)
    assert set(no_c_1) == {id_c2_30}

    partial = fragments.search_fts(consultation, exclude_conv=c1, exclude_from=20, k=10)
    assert set(partial) == {id_c1_10, id_c2_30}

    with_from_without_conv = fragments.search_fts(consultation, exclude_conv=None, exclude_from=20, k=10)
    assert set(with_from_without_conv) == {id_c1_10, id_c1_20, id_c2_30}


def test_delete_conversation_cascades_deletes_its_fragments(
    conn: sqlite3.Connection,
) -> None:
    convs = ConversationRepository(conn)
    fragments = FragmentsRepository(conn)
    conv = convs.create("c")
    fragments.add(conv, 1, "x", datetime.now(UTC))

    convs.delete(conv)

    assert fragments.conversation_ids(conv) == []
    assert conn.execute("SELECT COUNT(*) FROM fragmentos").fetchone()[0] == 0


def test_delete_conversation_method_deletes_and_returns_ids_independent_of_pragma(
    conn: sqlite3.Connection,
) -> None:
    conn.execute("PRAGMA foreign_keys = OFF")
    convs = ConversationRepository(conn)
    fragments = FragmentsRepository(conn)
    conv = convs.create("c")
    f1 = fragments.add(conv, 1, "x", datetime.now(UTC))
    f2 = fragments.add(conv, 2, "y", datetime.now(UTC))
    assert f1 is not None
    assert f2 is not None

    conn.execute("DELETE FROM conversaciones WHERE id = ?", (conv,))
    deleted_items = fragments.delete_conversation(conv)

    assert sorted(deleted_items) == sorted([f1, f2])
    assert conn.execute("SELECT COUNT(*) FROM fragmentos").fetchone()[0] == 0


def test_indexed_conversation_and_message_ids(conn: sqlite3.Connection) -> None:
    convs = ConversationRepository(conn)
    fragments = FragmentsRepository(conn)
    conv = convs.create("c")
    f1 = fragments.add(conv, 10, "x", datetime.now(UTC))
    f2 = fragments.add(conv, 20, "y", datetime.now(UTC))
    assert f1 is not None
    assert f2 is not None

    assert sorted(fragments.conversation_ids(conv)) == sorted([f1, f2])
    assert fragments.indexed_messages(conv) == frozenset({10, 20})


def test_requeueing_everything_sets_all_to_pending(conn: sqlite3.Connection) -> None:
    fragments = FragmentsRepository(conn)
    conv = ConversationRepository(conn).create("c")
    f1 = fragments.add(conv, 1, "x", datetime.now(UTC))
    assert f1 is not None
    fragments.mark_vectorized([f1])
    assert fragments.count() == (1, 0)

    fragments.requeue_all()

    assert fragments.count() == (1, 1)


def test_update_text_reindexes_in_fts(conn: sqlite3.Connection) -> None:
    convs = ConversationRepository(conn)
    fragments = FragmentsRepository(conn)
    conv = convs.create("c")
    fid = fragments.add(conv, 1, "el gato duerme", datetime.now(UTC))
    assert fid is not None

    conn.execute("UPDATE fragmentos SET texto = 'el perro corre' WHERE id = ?", (fid,))

    assert fragments.search_fts('"perro"', exclude_conv=None, exclude_from=None, k=5) == [fid]
    assert fragments.search_fts('"gato"', exclude_conv=None, exclude_from=None, k=5) == []


def test_requeueing_everything_does_not_break_fts_index_integrity(conn: sqlite3.Connection) -> None:
    convs = ConversationRepository(conn)
    fragments = FragmentsRepository(conn)
    conv = convs.create("c")
    fragments.add(conv, 1, "el gato duerme", datetime.now(UTC))
    fragments.add(conv, 2, "el perro corre", datetime.now(UTC))

    fragments.requeue_all()

    conn.execute("INSERT INTO fragmentos_fts(fragmentos_fts) VALUES('integrity-check')")


def test_transaction_groups_and_reverts_exception_inside(conn: sqlite3.Connection) -> None:
    fragments = FragmentsRepository(conn)
    conv = ConversationRepository(conn).create("c")

    with pytest.raises(RuntimeError), fragments.transaction():
        fragments.add(conv, 1, "x", datetime.now(UTC))
        raise RuntimeError("boom")

    assert fragments.count() == (0, 0)


def test_transaction_confirms_if_no_exception(conn: sqlite3.Connection) -> None:
    fragments = FragmentsRepository(conn)
    conv = ConversationRepository(conn).create("c")

    with fragments.transaction():
        fragments.add(conv, 1, "x", datetime.now(UTC))
        fragments.add(conv, 2, "y", datetime.now(UTC))

    assert fragments.count() == (2, 2)


def test_transaction_if_body_already_confirmed_does_not_attempt_rollback_of_more(
    conn: sqlite3.Connection,
) -> None:
    fragments = FragmentsRepository(conn)

    with pytest.raises(ValueError), fragments.transaction():
        conn.execute("COMMIT")
        raise ValueError("boom")


def test_prepare_creates_the_tables_and_dims_reads_them(conn: sqlite3.Connection) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    assert vectors.available is True

    vectors.prepare(4)

    assert vectors.dims() == 4
    names = {f[0] for f in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"vec_fragmentos", "vec_recuerdos"} <= names


def test_available_updates_if_extension_loads_later(tmp_path: Path) -> None:
    with_delayed = open_db(tmp_path / "tardio.db")
    try:
        vectors = VectorsRepository(with_delayed, MemoryMeta(with_delayed))
        assert vectors.available is False

        load_vectors(with_delayed)

        assert vectors.available is True
        vectors.prepare(3)
        names = {f[0] for f in with_delayed.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "vec_fragmentos" in names
    finally:
        with_delayed.close()


def test_prepare_with_different_dims_resets_tables(conn: sqlite3.Connection) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    vectors.prepare(4)
    vectors.insert_fragments([(1, [1.0, 2.0, 3.0, 4.0])])

    vectors.prepare(8)

    assert vectors.dims() == 8
    assert conn.execute("SELECT COUNT(*) FROM vec_fragmentos").fetchone()[0] == 0
    vectors.insert_fragments([(1, [1.0] * 8)])
    assert conn.execute("SELECT COUNT(*) FROM vec_fragmentos").fetchone()[0] == 1


def test_insert_fragments_and_knn_identical_vector_distance_almost_zero(
    conn: sqlite3.Connection,
) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    vectors.prepare(4)
    v1 = [1.0, 0.0, 0.0, 0.0]
    v2 = [0.0, 1.0, 0.0, 0.0]
    v3 = [0.0, 0.0, 1.0, 0.0]
    vectors.insert_fragments([(1, v1), (2, v2), (3, v3)])

    results = vectors.fragments_knn(v1, 3)

    assert next(i for i, _ in results) == 1
    distances = [d for _, d in results]
    assert distances[0] == pytest.approx(0.0, abs=1e-5)
    assert distances == sorted(distances)


def test_insert_fragments_reinserting_same_id_updates_vector(
    conn: sqlite3.Connection,
) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    vectors.prepare(4)
    vectors.insert_fragments([(1, [1.0, 0.0, 0.0, 0.0])])

    vectors.insert_fragments([(1, [0.0, 1.0, 0.0, 0.0])])

    assert conn.execute("SELECT COUNT(*) FROM vec_fragmentos").fetchone()[0] == 1
    result = vectors.fragments_knn([0.0, 1.0, 0.0, 0.0], 1)
    assert result[0] == (1, pytest.approx(0.0, abs=1e-5))


def test_distances_gives_cosine_of_each_requested_id(conn: sqlite3.Connection) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    vectors.prepare(4)
    vectors.insert_fragments([(1, [1.0, 0.0, 0.0, 0.0]), (2, [0.0, 1.0, 0.0, 0.0]), (3, [-1.0, 0.0, 0.0, 0.0])])

    measures = vectors.distances([1.0, 0.0, 0.0, 0.0], [1, 2, 3])

    assert measures[1] == pytest.approx(0.0, abs=1e-5)
    assert measures[2] == pytest.approx(1.0, abs=1e-5)
    assert measures[3] == pytest.approx(2.0, abs=1e-5)


def test_distances_only_returns_requested_ids(conn: sqlite3.Connection) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    vectors.prepare(3)
    vectors.insert_fragments([(1, [1.0, 0.0, 0.0]), (2, [0.0, 1.0, 0.0])])

    assert list(vectors.distances([1.0, 0.0, 0.0], [2])) == [2]


def test_distances_omits_id_without_vector(conn: sqlite3.Connection) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    vectors.prepare(3)
    vectors.insert_fragments([(1, [1.0, 0.0, 0.0])])

    assert vectors.distances([1.0, 0.0, 0.0], [1, 7]) == {1: pytest.approx(0.0, abs=1e-5)}


def test_distances_without_ids_does_not_consult_or_fail(conn: sqlite3.Connection) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    vectors.prepare(3)

    assert vectors.distances([1.0, 0.0, 0.0], []) == {}


def test_distances_without_prepared_tables_is_empty(conn: sqlite3.Connection) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))

    assert vectors.dims() is None
    assert vectors.distances([1.0, 0.0, 0.0], [1]) == {}


def test_delete_chunks_by_ids(conn: sqlite3.Connection) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    vectors.prepare(3)
    vectors.insert_fragments([(1, [1.0, 0.0, 0.0]), (2, [0.0, 1.0, 0.0])])

    vectors.delete_fragments([1])

    remaining_ones = conn.execute("SELECT fragmento_id FROM vec_fragmentos").fetchall()
    assert [f[0] for f in remaining_ones] == [2]


def test_insert_memory_knn_memories_and_delete_memory(conn: sqlite3.Connection) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    vectors.prepare(3)
    vectors.insert_memory(1, [1.0, 0.0, 0.0])
    vectors.insert_memory(2, [0.0, 1.0, 0.0])

    results = vectors.memories_knn([1.0, 0.0, 0.0], 2)
    assert results[0][0] == 1

    vectors.delete_memory(1)

    remaining_ones = vectors.memories_knn([1.0, 0.0, 0.0], 2)
    assert 1 not in [i for i, _ in remaining_ones]


def test_insert_memory_if_insert_failure_does_not_leave_memory_without_vector(
    conn: sqlite3.Connection,
) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    vectors.prepare(3)
    vectors.insert_memory(1, [1.0, 0.0, 0.0])

    with pytest.raises(sqlite3.OperationalError):
        vectors.insert_memory(1, [1.0, 0.0])

    remainder = vectors.memories_knn([1.0, 0.0, 0.0], 1)
    assert remainder == [(1, pytest.approx(0.0, abs=1e-5))]


def test_reset_clears_tables_and_dims_is_none(conn: sqlite3.Connection) -> None:
    vectors = VectorsRepository(conn, MemoryMeta(conn))
    vectors.prepare(3)

    vectors.reset()

    assert vectors.dims() is None
    names = {f[0] for f in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "vec_fragmentos" not in names
    assert "vec_recuerdos" not in names


def test_without_extension_all_methods_are_no_op(tmp_path: Path) -> None:
    with_without = open_db(tmp_path / "sinvec.db")
    try:
        vectors = VectorsRepository(with_without, MemoryMeta(with_without))
        assert vectors.available is False

        vectors.prepare(4)
        assert vectors.dims() is None
        vectors.insert_fragments([(1, [1.0, 2.0])])
        vectors.insert_memory(1, [1.0, 2.0])
        vectors.delete_fragments([1])
        vectors.delete_memory(1)
        vectors.reset()

        assert vectors.fragments_knn([1.0], 3) == []
        assert vectors.memories_knn([1.0], 3) == []
        assert vectors.distances([1.0], [1]) == {}
    finally:
        with_without.close()


def test_memory_meta_get_absent_is_none_sets_overwrites_and_delete(
    conn: sqlite3.Connection,
) -> None:
    meta = MemoryMeta(conn)
    assert meta.get("x") is None

    meta.set("x", "1")
    assert meta.get("x") == "1"

    meta.set("x", "2")
    assert meta.get("x") == "2"

    meta.delete("x")
    assert meta.get("x") is None
