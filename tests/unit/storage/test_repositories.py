import json
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from proyecto_y.appearance import ConversationRow, group_items
from proyecto_y.domain.messages import EventPart, Message, MessageStatus, Role, TextPart
from proyecto_y.storage.db import open_db
from proyecto_y.storage.repositories import (
    NO_READABLE_ACTIVITY,
    AuditRepository,
    ConversationRepository,
    MessageRepository,
)


@pytest.fixture
def repos(tmp_path: Path) -> tuple[ConversationRepository, MessageRepository]:
    conn = open_db(tmp_path / "a.db")
    return ConversationRepository(conn), MessageRepository(conn)


def _msg(text: str, rol: Role = Role.USER, **kw: object) -> Message:
    return Message(role=rol, content=(TextPart(text),), created_at=datetime.now(UTC), **kw)  # type: ignore[arg-type]


def test_create_a_conversation_returns_its_id(repos) -> None:  # type: ignore[no-untyped-def]
    convs, _ = repos
    assert convs.create("Primera") > 0


def test_messages_return_in_the_order_they_were_saved(repos) -> None:  # type: ignore[no-untyped-def]
    convs, msgs = repos
    conv = convs.create("c")
    for text in ("uno", "dos", "tres"):
        msgs.append(conv, _msg(text))
    assert [m.plain_text() for m in msgs.history(conv)] == ["uno", "dos", "tres"]


def test_the_state_survives_the_round_trip(repos) -> None:  # type: ignore[no-untyped-def]
    convs, msgs = repos
    conv = convs.create("c")
    msgs.append(conv, _msg("a medias", Role.ASSISTANT, status=MessageStatus.TRUNCADO))
    (retrieved,) = msgs.history(conv)
    assert retrieved.status is MessageStatus.TRUNCADO


def test_the_provider_that_generated_the_message_is_preserved(repos) -> None:  # type: ignore[no-untyped-def]
    convs, msgs = repos
    conv = convs.create("c")
    msgs.append(conv, _msg("hola", Role.ASSISTANT, provider="ollama"))
    assert msgs.history(conv)[0].provider == "ollama"


def test_conversations_do_not_mix(repos) -> None:  # type: ignore[no-untyped-def]
    convs, msgs = repos
    a, b = convs.create("a"), convs.create("b")
    msgs.append(a, _msg("de a"))
    msgs.append(b, _msg("de b"))
    assert [m.plain_text() for m in msgs.history(a)] == ["de a"]


def test_a_part_of_event_survives_the_out_and_back(repos) -> None:  # type: ignore[no-untyped-def]
    convs, msgs = repos
    conv = convs.create("c")
    moment = datetime(2026, 9, 4, 9, 0, tzinfo=UTC)
    event = EventPart(
        kind="carpeta",
        text="llego archivo.pdf",
        detail="Descargas: 1 archivo",
        moment=moment,
        for_model="[resultado de sistema:carpeta ...]",
        lost=True,
    )
    msgs.append(conv, Message(role=Role.USER, content=(event,), created_at=datetime.now(UTC)))
    (retrieved,) = msgs.history(conv)
    assert retrieved.content == (event,)


def test_the_data_remains_after_reopening(tmp_path: Path) -> None:
    path = tmp_path / "a.db"
    conn = open_db(path)
    conv = ConversationRepository(conn).create("c")
    MessageRepository(conn).append(conv, _msg("persistente"))
    conn.close()

    with_2 = open_db(path)
    assert MessageRepository(with_2).history(conv)[0].plain_text() == "persistente"


def test_limit_bounds_loaded_content(repos) -> None:  # type: ignore[no-untyped-def]
    convs, msgs = repos
    conv = convs.create("c")
    for i in range(10):
        msgs.append(conv, _msg(f"m{i}"))
    assert [m.plain_text() for m in msgs.history(conv, boundary_limit=3)] == ["m7", "m8", "m9"]


def test_history_with_ids_returns_id_message_pairs_in_order(repos) -> None:  # type: ignore[no-untyped-def]
    convs, msgs = repos
    conv = convs.create("c")
    ids = [msgs.append(conv, _msg(text)) for text in ("uno", "dos", "tres")]
    pairs = msgs.history_with_ids(conv)
    assert [i for i, _ in pairs] == ids
    assert [m.plain_text() for _, m in pairs] == ["uno", "dos", "tres"]


def test_history_continues_returning_the_same_as_before(repos) -> None:  # type: ignore[no-untyped-def]
    convs, msgs = repos
    conv = convs.create("c")
    for text in ("uno", "dos", "tres"):
        msgs.append(conv, _msg(text))
    assert [m.plain_text() for m in msgs.history(conv)] == ["uno", "dos", "tres"]


def test_list_all_returns_the_most_recent_first() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        conn = open_db(Path(directory) / "a.db")
        try:
            convs = ConversationRepository(conn)
            convs.create("vieja")
            convs.create("nueva")
            assert [title for _, title in convs.list_all()] == ["nueva", "vieja"]
        finally:
            conn.close()


def test_an_illegible_row_does_not_crash_the_whole_conversation(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "a.db")
    try:
        convs, msgs = ConversationRepository(conn), MessageRepository(conn)
        conv = convs.create("c")
        msgs.append(conv, _msg("sano uno"))
        broken = msgs.append(conv, _msg("se va a corromper"))
        msgs.append(conv, _msg("sano dos"))
        conn.execute("UPDATE mensajes SET contenido = '{no es json' WHERE id = ?", (broken,))

        retrieved = msgs.history(conv)
        assert len(retrieved) == 3
        assert retrieved[0].plain_text() == "sano uno"
        assert retrieved[2].plain_text() == "sano dos"
        assert retrieved[1].status is MessageStatus.FAILED_ITEM
        assert "ilegible" in retrieved[1].plain_text()
    finally:
        conn.close()


def test_reasoning_with_giant_seconds_does_not_kill_the_conversation(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "a.db")
    try:
        convs, msgs = ConversationRepository(conn), MessageRepository(conn)
        conv = convs.create("c")
        msgs.append(conv, _msg("sano uno"))
        broken = msgs.append(conv, _msg("se va a corromper", rol=Role.ASSISTANT))
        msgs.append(conv, _msg("sano dos"))
        giant = json.dumps([{"tipo": "razonamiento", "texto": "x", "segundos": 10**400, "terminado": True}])
        conn.execute("UPDATE mensajes SET contenido = ? WHERE id = ?", (giant, broken))

        retrieved = msgs.history(conv)
        assert len(retrieved) == 3
        assert retrieved[0].plain_text() == "sano uno"
        assert retrieved[2].plain_text() == "sano dos"
        assert retrieved[1].status is MessageStatus.FAILED_ITEM
        assert "ilegible" in retrieved[1].plain_text()
    finally:
        conn.close()


def test_rename_changes_title(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "t.db")
    try:
        convs = ConversationRepository(conn)
        conv = convs.create("Conversación nueva")
        convs.rename(conv, "Sobre el spike")
        assert convs.list_all() == [(conv, "Sobre el spike")]
    finally:
        conn.close()


def test_rename_nonexistent_conversation_doesnt_blow_up(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "t.db")
    try:
        convs = ConversationRepository(conn)
        real = convs.create("la de verdad")
        convs.rename(999, "fantasma")
        assert convs.list_all() == [(real, "la de verdad")]
    finally:
        conn.close()


def test_delete_takes_the_messages_but_preserves_the_audit_log(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "t.db")
    try:
        convs = ConversationRepository(conn)
        messages = MessageRepository(conn)
        audit = AuditRepository(conn)

        conv = convs.create("se va a borrar")
        another = convs.create("se queda")
        message = Message(role=Role.USER, content=(TextPart("hola"),), created_at=datetime.now(UTC))
        messages.append(conv, message)
        messages.append(another, message)
        audit.record(
            conv,
            "fake",
            "fake-1",
            [message],
            input_tokens=1,
            output_tokens=1,
            usd_cost=1.0,
        )
        audit.record(
            another,
            "fake",
            "fake-1",
            [message],
            input_tokens=1,
            output_tokens=1,
            usd_cost=2.0,
        )

        convs.delete(conv)

        assert convs.list_all() == [(another, "se queda")]
        assert messages.history(conv) == []
        assert len(messages.history(another)) == 1
        assert audit.total_cost() == pytest.approx(3.0)
        orphans = conn.execute("SELECT COUNT(*) FROM salidas_externas WHERE conv_id IS NULL").fetchone()[0]
        assert orphans == 1
    finally:
        conn.close()


@pytest.fixture
def activity(tmp_path: Path) -> Iterator[tuple[sqlite3.Connection, ConversationRepository]]:
    conn = open_db(tmp_path / "actividad.db")
    try:
        yield conn, ConversationRepository(conn)
    finally:
        conn.close()


def _created_at(conn: sqlite3.Connection, conv_id: int, text: str) -> None:
    conn.execute("UPDATE conversaciones SET creada_en = ? WHERE id = ?", (text, conv_id))


def _written_in(conn: sqlite3.Connection, conv_id: int, moment: datetime) -> int:
    message = Message(role=Role.USER, content=(TextPart("x"),), created_at=moment)
    return MessageRepository(conn).append(conv_id, message)


def _day(day: int, hour: int = 10) -> datetime:
    return datetime(2026, 9, day, hour, 0, tzinfo=UTC)


def test_no_messages_activity_is_creation_and_conversation_exits(
    activity: tuple[sqlite3.Connection, ConversationRepository],
) -> None:
    conn, convs = activity
    alone = convs.create("sola")
    _created_at(conn, alone, _day(1).isoformat())

    assert convs.list_with_activity() == [(alone, "sola", _day(1))]


def test_with_messages_activity_is_last_one(
    activity: tuple[sqlite3.Connection, ConversationRepository],
) -> None:
    conn, convs = activity
    conv = convs.create("charla")
    _created_at(conn, conv, _day(1).isoformat())
    for day in (2, 3, 4):
        _written_in(conn, conv, _day(day))

    assert convs.list_with_activity() == [(conv, "charla", _day(4))]


def test_an_old_one_with_a_new_message_moves_before_a_new_one_without_messages(
    activity: tuple[sqlite3.Connection, ConversationRepository],
) -> None:
    conn, convs = activity
    old = convs.create("vieja")
    new = convs.create("nueva")
    _created_at(conn, old, datetime(2026, 8, 1, 10, 0, tzinfo=UTC).isoformat())
    _created_at(conn, new, _day(20).isoformat())
    _written_in(conn, old, _day(24))

    assert [row[0] for row in convs.list_with_activity()] == [old, new]


def test_go_from_most_active_to_least(
    activity: tuple[sqlite3.Connection, ConversationRepository],
) -> None:
    conn, convs = activity
    first, second, third = convs.create("a"), convs.create("b"), convs.create("c")
    _created_at(conn, first, _day(10).isoformat())
    _created_at(conn, second, _day(12).isoformat())
    _created_at(conn, third, _day(11).isoformat())

    assert [row[0] for row in convs.list_with_activity()] == [second, third, first]


def test_with_same_activity_higher_id_comes_first(
    activity: tuple[sqlite3.Connection, ConversationRepository],
) -> None:
    conn, convs = activity
    before, after = convs.create("antes"), convs.create("despues")
    for conv in (before, after):
        _created_at(conn, conv, _day(5).isoformat())

    assert [row[0] for row in convs.list_with_activity()] == [after, before]


def test_a_marking_without_zone_is_read_as_utc_and_all_come_out_in_utc(
    activity: tuple[sqlite3.Connection, ConversationRepository],
) -> None:
    conn, convs = activity
    no_zone = convs.create("sin zona")
    with_zone = convs.create("con zona")
    _created_at(conn, no_zone, "2026-09-01T10:00:00")
    _written_in(conn, with_zone, datetime(2026, 9, 2, 12, 0, tzinfo=timezone(timedelta(hours=2))))

    rows = {row[0]: row[2] for row in convs.list_with_activity()}

    assert rows == {no_zone: _day(1), with_zone: _day(2)}
    assert all(moment.utcoffset() == timedelta(0) for moment in rows.values())
    assert all(moment.tzinfo is UTC for moment in rows.values())


def test_an_illegible_date_does_not_crash_the_list(
    activity: tuple[sqlite3.Connection, ConversationRepository],
) -> None:
    conn, convs = activity
    broken_message = convs.create("mensaje roto")
    _created_at(conn, broken_message, _day(3).isoformat())
    broken = _written_in(conn, broken_message, _day(4))
    conn.execute("UPDATE mensajes SET creado_en = 'ayer por la tarde' WHERE id = ?", (broken,))
    creation_broken = convs.create("creación rota")
    _created_at(conn, creation_broken, "no es una fecha")

    assert convs.list_with_activity() == [
        (broken_message, "mensaje roto", _day(3)),
        (creation_broken, "creación rota", NO_READABLE_ACTIVITY),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "9999-12-31T23:00:00-05:00",
        "9999-12-31T20:00:00+00:00",
        "0001-01-01T00:30:00+00:00",
    ],
    ids=["no-cabe-en-utc", "fin-de-los-tiempos", "principio-de-los-tiempos"],
)
def test_date_that_cannot_be_grouped_counts_as_unreadable(
    activity: tuple[sqlite3.Connection, ConversationRepository], text: str
) -> None:
    conn, convs = activity
    unmessage = convs.create("mensaje en el borde")
    _created_at(conn, unmessage, _day(3).isoformat())
    broken = _written_in(conn, unmessage, _day(4))
    conn.execute("UPDATE mensajes SET creado_en = ? WHERE id = ?", (text, broken))
    of_creation = convs.create("creacion en el borde")
    _created_at(conn, of_creation, text)

    assert convs.list_with_activity() == [
        (unmessage, "mensaje en el borde", _day(3)),
        (of_creation, "creacion en el borde", NO_READABLE_ACTIVITY),
    ]


@pytest.mark.parametrize(
    "zone",
    ["Pacific/Pago_Pago", "America/Los_Angeles", "Europe/Madrid", "Pacific/Kiritimati"],
)
def test_without_readable_activity_falls_into_same_group_in_any_zone(zone: str) -> None:
    now = datetime(2026, 9, 25, 12, 0, tzinfo=ZoneInfo(zone))

    (group,) = group_items([ConversationRow(1, "ilegible", NO_READABLE_ACTIVITY)], now)

    assert group.title == "1970"
