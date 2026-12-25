import sqlite3
from datetime import datetime
from pathlib import Path

import pytest

from proyecto_y.storage.db import SCHEMA_VERSION, open_db
from proyecto_y.storage.repositories import BoundaryRepository, ConversationRepository


def test_the_schema_includes_version_3() -> None:
    assert SCHEMA_VERSION >= 3


def test_register_and_read_with_title(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        convs = ConversationRepository(conn)
        conv = convs.create("mi charla")
        boundary = BoundaryRepository(conn)
        boundary.record(
            conv,
            destination="anthropic",
            trigger="regla:revisiones",
            marks="dni",
            decision="local",
            mode="activo",
            excerpt="…el 12345***Z para el alta…",
        )
        rows = boundary.last_items()
        assert len(rows) == 1
        assert rows[0]["destino"] == "anthropic"
        assert rows[0]["decision"] == "local"
        assert rows[0]["titulo"] == "mi charla"
        assert rows[0]["extracto"] == "…el 12345***Z para el alta…"
        assert set(rows[0].keys()) == {
            "id",
            "conv_id",
            "titulo",
            "destino",
            "disparador",
            "marcas",
            "decision",
            "modo",
            "extracto",
            "creado_en",
        }
        created = datetime.fromisoformat(rows[0]["creado_en"])
        assert created > datetime.fromisoformat("2026-01-01T00:00:00+00:00")
    finally:
        conn.close()


def test_invalid_decision_fails_the_check(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        boundary = BoundaryRepository(conn)
        with pytest.raises(sqlite3.IntegrityError):
            boundary.record(
                conv,
                destination="anthropic",
                trigger="auto",
                marks="",
                decision="invalido",
                mode="activo",
            )
    finally:
        conn.close()


def test_the_trace_survives_conversation_deletion(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        convs = ConversationRepository(conn)
        conv = convs.create("efimera")
        boundary = BoundaryRepository(conn)
        boundary.record(
            conv,
            destination="openai",
            trigger="selector",
            marks="",
            decision="enviado",
            mode="observar",
        )
        convs.delete(conv)
        rows = boundary.last_items()
        assert len(rows) == 1
        assert rows[0]["conv_id"] is None
        assert rows[0]["titulo"] is None
    finally:
        conn.close()


def test_last_orders_recent_first_and_respects_limit(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        boundary = BoundaryRepository(conn)
        for decision in ("enviado", "local", "denegado"):
            boundary.record(
                conv,
                destination="anthropic",
                trigger="auto",
                marks="",
                decision=decision,
                mode="activo",
            )
        assert [f["decision"] for f in boundary.last_items(boundary_limit=2)] == ["denegado", "local"]
    finally:
        conn.close()


def test_base_v2_migrates_without_losing_anything(tmp_path: Path) -> None:
    path = tmp_path / "db.sqlite"
    conn = open_db(path)
    conv = ConversationRepository(conn).create("vieja")
    conn.execute("PRAGMA user_version = 2")
    conn.execute("DROP TABLE decisiones_frontera")
    conn.close()

    conn = open_db(path)
    try:
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == SCHEMA_VERSION
        titles = [f["titulo"] for f in conn.execute("SELECT titulo FROM conversaciones")]
        assert titles == ["vieja"]
        BoundaryRepository(conn).record(
            conv, destination="x", trigger="auto", marks="", decision="enviado", mode="observar"
        )
    finally:
        conn.close()


def test_migration_v3_reapplies_on_already_populated_table(tmp_path: Path) -> None:
    path = tmp_path / "db.sqlite"
    conn = open_db(path)
    conv = ConversationRepository(conn).create("c")
    boundary = BoundaryRepository(conn)
    boundary.record(
        conv,
        destination="a",
        trigger="auto",
        marks="",
        decision="enviado",
        mode="activo",
        excerpt="uno",
    )
    boundary.record(
        conv,
        destination="b",
        trigger="auto",
        marks="",
        decision="local",
        mode="activo",
        excerpt="dos",
    )
    conn.execute("PRAGMA user_version = 2")
    conn.close()

    conn = open_db(path)
    try:
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == SCHEMA_VERSION
        rows = BoundaryRepository(conn).last_items()
        assert sorted(f["extracto"] for f in rows) == ["dos", "uno"]
        indices = conn.execute(
            "SELECT count(*) FROM sqlite_master WHERE type = 'index' AND name = 'idx_frontera_conv'"
        ).fetchone()[0]
        assert indices == 1
    finally:
        conn.close()
