import sqlite3
from datetime import datetime
from pathlib import Path

import pytest

from proyecto_y.storage.db import SCHEMA_VERSION, open_db
from proyecto_y.storage.repositories import ActionsRepository, ConversationRepository


def test_the_schema_includes_version_4() -> None:
    assert SCHEMA_VERSION >= 4


def test_register_and_read_with_title(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        convs = ConversationRepository(conn)
        conv = convs.create("mi charla")
        conversation_actions = ActionsRepository(conn)
        conversation_actions.record(
            conv,
            tool="leer_fichero",
            requested_path="C:\\Users\\maria\\notas.txt",
            resolved_path="C:\\Users\\maria\\notas.txt",
            result="leido",
            source="allowlist",
            detail="1024 bytes",
        )
        rows = conversation_actions.last_items()
        assert len(rows) == 1
        assert rows[0]["herramienta"] == "leer_fichero"
        assert rows[0]["resultado"] == "leido"
        assert rows[0]["titulo"] == "mi charla"
        assert rows[0]["detalle"] == "1024 bytes"
        assert set(rows[0].keys()) == {
            "id",
            "conv_id",
            "titulo",
            "herramienta",
            "ruta_pedida",
            "ruta_resuelta",
            "resultado",
            "fuente",
            "detalle",
            "creado_en",
        }
        created = datetime.fromisoformat(rows[0]["creado_en"])
        assert created > datetime.fromisoformat("2026-01-01T00:00:00+00:00")
    finally:
        conn.close()


def test_invalid_result_fails_check(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        conversation_actions = ActionsRepository(conn)
        with pytest.raises(sqlite3.IntegrityError):
            conversation_actions.record(
                conv,
                tool="leer_fichero",
                requested_path="x",
                resolved_path="x",
                result="invalido",
                source="allowlist",
                detail="",
            )
    finally:
        conn.close()


def test_nine_check_results_insert_cleanly(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        conversation_actions = ActionsRepository(conn)
        results = (
            "leido",
            "listado",
            "denegado_duro",
            "denegado_protegido",
            "denegado",
            "una_vez",
            "recordado",
            "timeout",
            "rechazado",
        )
        for result in results:
            conversation_actions.record(
                conv,
                tool="leer_fichero",
                requested_path="x",
                resolved_path="x",
                result=result,
                source="allowlist",
                detail="",
            )
        rows = conversation_actions.last_items(boundary_limit=len(results))
        assert sorted(f["resultado"] for f in rows) == sorted(results)
    finally:
        conn.close()


def test_default_empty_detail_and_rest_by_name_only(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        conversation_actions = ActionsRepository(conn)
        conversation_actions.record(
            conv,
            tool="leer_fichero",
            requested_path="x",
            resolved_path="x",
            result="leido",
            source="allowlist",
        )
        rows = conversation_actions.last_items()
        assert rows[0]["detalle"] == ""

        with pytest.raises(TypeError):
            conversation_actions.record(  # type: ignore[misc]
                conv,
                "leer_fichero",
                "x",
                "x",
                "leido",
                "allowlist",
                "",
            )
    finally:
        conn.close()


def test_the_trace_survives_conversation_deletion(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        convs = ConversationRepository(conn)
        conv = convs.create("efimera")
        conversation_actions = ActionsRepository(conn)
        conversation_actions.record(
            conv,
            tool="listar_carpeta",
            requested_path="C:\\tmp",
            resolved_path="C:\\tmp",
            result="listado",
            source="sesion",
            detail="3 entradas",
        )
        convs.delete(conv)
        rows = conversation_actions.last_items()
        assert len(rows) == 1
        assert rows[0]["conv_id"] is None
        assert rows[0]["titulo"] is None
    finally:
        conn.close()


def test_last_orders_recent_first_and_respects_limit(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        conversation_actions = ActionsRepository(conn)
        for result in ("leido", "denegado", "timeout"):
            conversation_actions.record(
                conv,
                tool="leer_fichero",
                requested_path="x",
                resolved_path="x",
                result=result,
                source="allowlist",
                detail="",
            )
        assert [f["resultado"] for f in conversation_actions.last_items(boundary_limit=2)] == ["timeout", "denegado"]
    finally:
        conn.close()


def test_base_v3_migrates_without_losing_anything(tmp_path: Path) -> None:
    path = tmp_path / "db.sqlite"
    conn = open_db(path)
    conv = ConversationRepository(conn).create("vieja")
    conn.execute("PRAGMA user_version = 3")
    conn.execute("DROP TABLE acciones_locales")
    conn.close()

    conn = open_db(path)
    try:
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == SCHEMA_VERSION
        titles = [f["titulo"] for f in conn.execute("SELECT titulo FROM conversaciones")]
        assert titles == ["vieja"]
        ActionsRepository(conn).record(
            conv,
            tool="leer_fichero",
            requested_path="x",
            resolved_path="x",
            result="leido",
            source="allowlist",
            detail="",
        )
    finally:
        conn.close()


def test_the_migration_v4_is_reapplied_on_the_already_populated_table(tmp_path: Path) -> None:
    path = tmp_path / "db.sqlite"
    conn = open_db(path)
    conv = ConversationRepository(conn).create("c")
    conversation_actions = ActionsRepository(conn)
    conversation_actions.record(
        conv,
        tool="leer_fichero",
        requested_path="x",
        resolved_path="x",
        result="leido",
        source="allowlist",
        detail="uno",
    )
    conversation_actions.record(
        conv,
        tool="listar_carpeta",
        requested_path="y",
        resolved_path="y",
        result="listado",
        source="sesion",
        detail="dos",
    )
    conn.execute("PRAGMA user_version = 3")
    conn.close()

    conn = open_db(path)
    try:
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == SCHEMA_VERSION
        rows = ActionsRepository(conn).last_items()
        assert sorted(f["detalle"] for f in rows) == ["dos", "uno"]
        indices = conn.execute(
            "SELECT count(*) FROM sqlite_master WHERE type = 'index' AND name = 'idx_acciones_conv'"
        ).fetchone()[0]
        assert indices == 1
    finally:
        conn.close()
