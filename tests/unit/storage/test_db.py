import re
import sqlite3
from pathlib import Path

import pytest

from proyecto_y.domain.documents import DocumentState
from proyecto_y.storage import db
from proyecto_y.storage.db import (
    SCHEMA_VERSION,
    SchemaTooNew,
    available_vectors,
    load_vectors,
    open_db,
)

SCHEME_V_1 = """
CREATE TABLE conversaciones (
    id        INTEGER PRIMARY KEY,
    titulo    TEXT NOT NULL,
    creada_en TEXT NOT NULL
);
CREATE TABLE mensajes (
    id        INTEGER PRIMARY KEY,
    conv_id   INTEGER NOT NULL REFERENCES conversaciones(id) ON DELETE CASCADE,
    rol       TEXT NOT NULL,
    contenido TEXT NOT NULL,
    proveedor TEXT,
    estado    TEXT NOT NULL CHECK (estado IN ('completo','truncado','fallido')),
    creado_en TEXT NOT NULL
);
CREATE INDEX idx_mensajes_conv ON mensajes(conv_id, id);
CREATE TABLE salidas_externas (
    id             INTEGER PRIMARY KEY,
    conv_id        INTEGER NOT NULL REFERENCES conversaciones(id) ON DELETE CASCADE,
    proveedor      TEXT NOT NULL,
    modelo         TEXT NOT NULL,
    tokens_entrada INTEGER NOT NULL,
    tokens_salida  INTEGER NOT NULL,
    coste_usd      REAL,
    resumen        TEXT NOT NULL,
    enviado_en     TEXT NOT NULL
);
CREATE INDEX idx_salidas_conv ON salidas_externas(conv_id, id);
"""


def test_a_new_database_remains_in_current_version(tmp_path: Path) -> None:
    with open_db(tmp_path / "a.db") as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_creates_the_three_tables(tmp_path: Path) -> None:
    with open_db(tmp_path / "a.db") as conn:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    names = {f[0] for f in rows}
    assert {"conversaciones", "mensajes", "salidas_externas"} <= names


def test_reopen_does_not_migrate_again_nor_lose_data(tmp_path: Path) -> None:
    path = tmp_path / "a.db"
    with open_db(path) as conn:
        conn.execute("INSERT INTO conversaciones (titulo, creada_en) VALUES ('x','2026-01-01')")
        conn.commit()
    with open_db(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM conversaciones").fetchone()[0] == 1
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_the_foreign_keys_are_active(tmp_path: Path) -> None:
    with open_db(tmp_path / "a.db") as conn:
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_deleting_a_conversation_dragging_its_messages(tmp_path: Path) -> None:
    with open_db(tmp_path / "a.db") as conn:
        cur = conn.execute("INSERT INTO conversaciones (titulo, creada_en) VALUES ('x','2026-01-01')")
        conv = cur.lastrowid
        conn.execute(
            "INSERT INTO mensajes (conv_id, rol, contenido, estado, creado_en)"
            " VALUES (?,'user','[]','completo','2026-01-01')",
            (conv,),
        )
        conn.execute("DELETE FROM conversaciones WHERE id = ?", (conv,))
        conn.commit()
        assert conn.execute("SELECT COUNT(*) FROM mensajes").fetchone()[0] == 0


def test_invalid_state_is_rejected(tmp_path: Path) -> None:
    with open_db(tmp_path / "a.db") as conn:
        cur = conn.execute("INSERT INTO conversaciones (titulo, creada_en) VALUES ('x','2026-01-01')")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO mensajes (conv_id, rol, contenido, estado, creado_en)"
                " VALUES (?,'user','[]','inventado','2026-01-01')",
                (cur.lastrowid,),
            )


def test_a_migration_failure_does_not_advance_version_or_leave_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = open_db(tmp_path / "a.db")
    try:
        broken = (
            *db._MIGRATIONS,
            "CREATE TABLE nueva (id INTEGER);\nCREATE TABLE conversaciones (x);",
        )
        monkeypatch.setattr(db, "_MIGRATIONS", broken)

        with pytest.raises(sqlite3.OperationalError):
            db._migrate(conn)

        conn.rollback()

        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        tables = {f[0] for f in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "nueva" not in tables
    finally:
        conn.close()


def test_deleting_a_conversation_preserving_its_audit_log(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "t.db")
    try:
        conn.execute("INSERT INTO conversaciones (titulo, creada_en) VALUES ('x', 'ahora')")
        conn.execute(
            "INSERT INTO salidas_externas (conv_id, proveedor, modelo, tokens_entrada,"
            " tokens_salida, coste_usd, resumen, enviado_en)"
            " VALUES (1, 'anthropic', 'm', 10, 20, 0.5, 'r', 'ahora')"
        )
        conn.execute("DELETE FROM conversaciones WHERE id = 1")

        rows = conn.execute("SELECT conv_id, coste_usd FROM salidas_externas").fetchall()
        assert len(rows) == 1, "el registro de lo que salio no debe borrarse"
        assert rows[0]["conv_id"] is None, "queda huerfano a proposito, no apuntando a nada"
        assert rows[0]["coste_usd"] == 0.5
    finally:
        conn.close()


def test_version_1_base_is_migrated_preserving_its_rows(tmp_path: Path) -> None:
    path = tmp_path / "vieja.db"
    conn = sqlite3.connect(path, isolation_level=None)
    conn.executescript(
        SCHEME_V_1
        + """
        INSERT INTO conversaciones (titulo, creada_en) VALUES ('vieja', 'ayer');
        INSERT INTO salidas_externas (conv_id, proveedor, modelo, tokens_entrada,
            tokens_salida, coste_usd, resumen, enviado_en)
            VALUES (1, 'openai', 'gpt', 1, 2, 1.25, 'lo de ayer', 'ayer');
        PRAGMA user_version = 1;
        """
    )
    conn.close()

    migrated = open_db(path)
    try:
        assert int(migrated.execute("PRAGMA user_version").fetchone()[0]) == SCHEMA_VERSION
        row = migrated.execute("SELECT * FROM salidas_externas").fetchone()
        assert row["coste_usd"] == 1.25, "la migracion no debe perder filas"
        assert row["resumen"] == "lo de ayer"
        migrated.execute("DELETE FROM conversaciones WHERE id = 1")
        assert migrated.execute("SELECT conv_id FROM salidas_externas").fetchone()[0] is None
        assert migrated.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        migrated.close()


def test_a_newer_database_than_code_does_not_open(tmp_path: Path) -> None:
    path = tmp_path / "t.db"
    with open_db(path):
        pass
    conn = sqlite3.connect(path, isolation_level=None)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    conn.close()

    with pytest.raises(SchemaTooNew):
        open_db(path)


def test_a_new_database_and_a_migrated_one_converge_to_same_schema(tmp_path: Path) -> None:
    def _schema(conn: sqlite3.Connection) -> list[str]:
        rows = conn.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY name").fetchall()
        return [" ".join(f["sql"].split()) for f in rows]

    with open_db(tmp_path / "nueva.db") as new:
        new_scheme = _schema(new)

    old_path = tmp_path / "vieja.db"
    with_old = sqlite3.connect(old_path, isolation_level=None)
    with_old.executescript("BEGIN;" + SCHEME_V_1 + "PRAGMA user_version = 1;COMMIT;")
    with_old.close()

    with open_db(old_path) as migrated:
        assert int(migrated.execute("PRAGMA user_version").fetchone()[0]) == SCHEMA_VERSION
        migrated_scheme = _schema(migrated)

    assert new_scheme == migrated_scheme


def test_memory_migration_creates_its_tables_and_the_private_column(
    tmp_path: Path,
) -> None:
    with open_db(tmp_path / "a.db") as conn:
        names = {f[0] for f in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"recuerdos", "fragmentos", "fragmentos_fts", "memoria_meta"} <= names
        columns = {f[1] for f in conn.execute("PRAGMA table_info(conversaciones)")}
        assert "privada" in columns


def test_memory_migration_reapplies_without_losing_rows_or_failing(
    tmp_path: Path,
) -> None:
    path = tmp_path / "a.db"
    conn = open_db(path)
    conn.execute("INSERT INTO conversaciones (titulo, creada_en) VALUES ('c', 'ahora')")
    conv = conn.execute("SELECT id FROM conversaciones").fetchone()[0]
    conn.execute(
        "INSERT INTO recuerdos (texto, origen, conv_id, mensaje_id, creado, actualizado)"
        " VALUES ('hola', 'usuario', ?, NULL, 'ahora', 'ahora')",
        (conv,),
    )
    conn.execute(f"PRAGMA user_version = {db._hook_index()}")
    conn.close()

    conn = open_db(path)
    try:
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == SCHEMA_VERSION
        rows = conn.execute("SELECT texto FROM recuerdos").fetchall()
        assert [f["texto"] for f in rows] == ["hola"]
        columns = {f[1] for f in conn.execute("PRAGMA table_info(conversaciones)")}
        assert "privada" in columns
    finally:
        conn.close()


def test_the_hook_of_the_memory_is_anchored_to_the_script_not_its_position(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken = (*db._MIGRATIONS, "CREATE TABLE futura_de_otro_subproyecto (id INTEGER);")
    monkeypatch.setattr(db, "_MIGRATIONS", broken)

    index = db._hook_index()

    assert db._MIGRATIONS[index] is db._MEMORY_MIGRATION
    assert index != len(db._MIGRATIONS) - 1, "la memoria ya no es la ultima migracion"


def test_future_migration_behind_memory_can_use_private_column(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    broken = (
        *db._MIGRATIONS,
        "CREATE INDEX IF NOT EXISTS idx_futura ON conversaciones(privada);",
    )
    monkeypatch.setattr(db, "_MIGRATIONS", broken)

    conn = db.open_db(tmp_path / "a.db")
    try:
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == len(db._MIGRATIONS)
        indices = {f[0] for f in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
        assert "idx_futura" in indices
    finally:
        conn.close()


def test_fragments_only_listen_to_text_updates(tmp_path: Path) -> None:
    with open_db(tmp_path / "a.db") as conn:
        sql = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'fragmentos_au'").fetchone()[0]
    assert "UPDATE OF texto" in sql


def test_document_migration_creates_its_tables_and_the_three_triggers(
    tmp_path: Path,
) -> None:
    with open_db(tmp_path / "a.db") as conn:
        names = {f[0] for f in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"documentos", "trozos", "trozos_fts"} <= names
        triggers = {f[0] for f in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'")}
        assert {"trozos_ai", "trozos_ad", "trozos_au"} <= triggers
        indices = {f[0] for f in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
        assert "idx_trozos_pend" in indices


def test_document_state_check_is_exactly_this_enum(tmp_path: Path) -> None:
    with open_db(tmp_path / "a.db") as conn:
        sql = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'documentos'").fetchone()[0]

    inside = re.search(r"CHECK\s*\(\s*estado\s+IN\s*\(([^)]*)\)", sql)
    assert inside is not None, "la columna `estado` de `documentos` se quedo sin CHECK"
    unschema = {value.strip().strip("'") for value in inside.group(1).split(",")}

    assert unschema == {state.value for state in DocumentState}


def test_documents_migration_goes_after_the_memory_one(tmp_path: Path) -> None:
    assert db._MIGRATIONS.index(db._DOCUMENTS_MIGRATION) > db._hook_index()

    path = tmp_path / "a.db"
    conn = open_db(path)
    conn.executescript("DROP TABLE trozos_fts; DROP TABLE trozos; DROP TABLE documentos;")
    conn.execute(f"PRAGMA user_version = {db._hook_index() + 1}")
    conn.close()

    conn = open_db(path)
    try:
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == SCHEMA_VERSION
        names = {f[0] for f in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"documentos", "trozos", "trozos_fts"} <= names
    finally:
        conn.close()


def test_document_migration_reapplies_without_losing_rows_or_failing(
    tmp_path: Path,
) -> None:
    path = tmp_path / "a.db"
    conn = open_db(path)
    conn.execute(
        "INSERT INTO documentos (carpeta, ruta, tamano, mtime_ns, hash, estado, indexado_en)"
        " VALUES ('C:/papeles', 'a.md', 1, 1, 'aa', 'indexado', 'ahora')"
    )
    doc = conn.execute("SELECT id FROM documentos").fetchone()[0]
    conn.execute(
        "INSERT INTO trozos (documento_id, orden, donde, texto) VALUES (?, 0, 'l. 1', 'hola')",
        (doc,),
    )
    conn.execute(f"PRAGMA user_version = {db._MIGRATIONS.index(db._DOCUMENTS_MIGRATION)}")
    conn.close()

    conn = open_db(path)
    try:
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == SCHEMA_VERSION
        assert [f["ruta"] for f in conn.execute("SELECT ruta FROM documentos")] == ["a.md"]
        assert [f["texto"] for f in conn.execute("SELECT texto FROM trozos")] == ["hola"]
    finally:
        conn.close()


def test_absent_reason_saved_as_empty_string_never_null(tmp_path: Path) -> None:
    with open_db(tmp_path / "a.db") as conn:
        conn.execute(
            "INSERT INTO documentos"
            " (carpeta, ruta, tamano, mtime_ns, hash, estado, indexado_en)"
            " VALUES ('C:/papeles', 'a.md', 1, 1, 'aa', 'indexado', 'ahora')"
        )

        assert conn.execute("SELECT motivo FROM documentos").fetchone()[0] == ""
        not_null = {f[1]: f[3] for f in conn.execute("PRAGMA table_info(documentos)")}
        assert not_null["motivo"] == 1


def test_absent_section_is_saved_as_empty_string_and_never_null(tmp_path: Path) -> None:
    with open_db(tmp_path / "a.db") as conn:
        conn.execute(
            "INSERT INTO documentos"
            " (carpeta, ruta, tamano, mtime_ns, hash, estado, indexado_en)"
            " VALUES ('C:/papeles', 'a.md', 1, 1, 'aa', 'indexado', 'ahora')"
        )
        doc = conn.execute("SELECT id FROM documentos").fetchone()[0]
        conn.execute(
            "INSERT INTO trozos (documento_id, orden, donde, texto) VALUES (?, 0, 'l. 1', 'hola')",
            (doc,),
        )

        assert conn.execute("SELECT seccion FROM trozos").fetchone()[0] == ""
        not_null = {f[1]: f[3] for f in conn.execute("PRAGMA table_info(trozos)")}
        assert not_null["seccion"] == 1


def test_chunks_only_listens_text_updates(tmp_path: Path) -> None:
    with open_db(tmp_path / "a.db") as conn:
        sql = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'trozos_au'").fetchone()[0]
    assert "UPDATE OF texto" in sql


def test_load_vectors_returns_none_and_marks_available(tmp_path: Path) -> None:
    with open_db(tmp_path / "a.db") as conn:
        assert load_vectors(conn) is None
        assert available_vectors(conn) is True


def test_load_vectors_degrades_if_the_extension_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sqlite_vec

    def _breaks(conn: sqlite3.Connection) -> None:
        raise RuntimeError("no hay rueda para esta plataforma")

    monkeypatch.setattr(sqlite_vec, "load", _breaks)
    with open_db(tmp_path / "a.db") as conn:
        error = load_vectors(conn)
        assert error is not None
        assert "no hay rueda para esta plataforma" in error
        assert available_vectors(conn) is False
