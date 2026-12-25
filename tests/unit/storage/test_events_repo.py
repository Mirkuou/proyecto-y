import sqlite3
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from proyecto_y.domain.events import (
    DeliveredAs,
    EnergyTrigger,
    Event,
    EventState,
    EventType,
    FolderTrigger,
    ReminderTrigger,
    Repetition,
    Trigger,
    UsbTrigger,
)
from proyecto_y.storage.db import SCHEMA_VERSION, open_db
from proyecto_y.storage.repositories import ConversationRepository, EventsRepository


def _event(
    *,
    conv_id: int | None,
    kind: EventType,
    trigger: Trigger,
    text: str = "algo",
    state: EventState = EventState.ARMED,
    next_in: datetime | None = None,
) -> Event:
    return Event(
        id=None,
        conv_id=conv_id,
        kind=kind,
        trigger=trigger,
        text=text,
        state=state,
        created_at=datetime.now(UTC),
        next_in=next_in,
        last_firing=None,
    )


_TRIGGER_BY_TYPE: dict[EventType, Trigger] = {
    EventType.REMINDER: ReminderTrigger(
        local_datetime="2026-09-05T09:00:00",
        zone="America/Lima",
        repetition=Repetition.DAILY,
    ),
    EventType.FOLDER: FolderTrigger(path="C:\\Users\\maria\\Descargas"),
    EventType.USB: UsbTrigger(),
    EventType.ENERGY: EnergyTrigger(),
}


def test_the_schema_includes_version_6() -> None:
    assert SCHEMA_VERSION >= 6


@pytest.mark.parametrize("kind", list(EventType))
def test_create_and_get_do_round_trip_of_the_trigger(tmp_path: Path, kind: EventType) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        trigger = _TRIGGER_BY_TYPE[kind]
        original = _event(conv_id=conv, kind=kind, trigger=trigger, text="hola")
        id_ = events.create(original)
        read_text = events.get(id_)
        assert read_text is not None
        assert read_text.id == id_
        assert read_text.conv_id == conv
        assert read_text.kind == kind
        assert read_text.trigger == trigger
        assert read_text.text == "hola"
        assert read_text.state == EventState.ARMED
    finally:
        conn.close()


def test_get_from_nonexistent_id_returns_none(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        assert EventsRepository(conn).get(999) is None
    finally:
        conn.close()


def test_create_ignores_the_id_of_the_past_event(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        with_fake_id = Event(
            id=999999,
            conv_id=conv,
            kind=EventType.USB,
            trigger=UsbTrigger(),
            text="",
            state=EventState.ARMED,
            created_at=datetime.now(UTC),
            next_in=None,
            last_firing=None,
        )
        new_id = events.create(with_fake_id)
        assert new_id != 999999
        assert events.get(new_id) is not None
    finally:
        conn.close()


def test_invalid_type_fails_check(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO eventos (conv_id, tipo, disparador, texto, estado, creado_en) VALUES (?,?,?,?,?,?)",
                (None, "invalido", "{}", "", "armado", datetime.now(UTC).isoformat()),
            )
    finally:
        conn.close()


def test_state_invalid_fails_check(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO eventos (conv_id, tipo, disparador, texto, estado, creado_en) VALUES (?,?,?,?,?,?)",
                (None, "usb", "{}", "", "invalido", datetime.now(UTC).isoformat()),
            )
    finally:
        conn.close()


def test_delivered_as_invalid_fails_check(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        id_ = events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger()))
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO disparos (evento_id, momento, entregado_como, detalle) VALUES (?,?,?,?)",
                (id_, datetime.now(UTC).isoformat(), "invalido", ""),
            )
    finally:
        conn.close()


def test_the_four_types_insert_cleanly(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        ids = [
            events.create(_event(conv_id=conv, kind=kind, trigger=trigger))
            for kind, trigger in _TRIGGER_BY_TYPE.items()
        ]
        read_types = set()
        for id_ in ids:
            read_text = events.get(id_)
            assert read_text is not None
            read_types.add(read_text.kind)
        assert read_types == set(EventType)
    finally:
        conn.close()


def test_five_states_insert_cleanly(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        id_ = events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger()))
        for state in EventState:
            events.change_state(id_, state)
            read_text = events.get(id_)
            assert read_text is not None
            assert read_text.state == state
    finally:
        conn.close()


def test_five_delivered_as_clean_inserts(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        id_ = events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger()))
        for delivered_as in DeliveredAs:
            events.record_firing(id_, delivered_as=delivered_as, detail="d")
        seen = {d.delivered_as for d in events.firings(id_)}
        assert seen == set(DeliveredAs)
    finally:
        conn.close()


def test_the_event_survives_the_deletion_of_the_conversation(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        convs = ConversationRepository(conn)
        conv = convs.create("efimera")
        events = EventsRepository(conn)
        id_ = events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger()))
        convs.delete(conv)
        read_text = events.get(id_)
        assert read_text is not None
        assert read_text.conv_id is None
    finally:
        conn.close()


def test_delete_an_event_cascades_its_fires(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        id_ = events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger()))
        events.record_firing(id_, delivered_as=DeliveredAs.TOAST, detail="uno")
        events.record_firing(id_, delivered_as=DeliveredAs.CHAT, detail="dos")
        assert len(events.firings(id_)) == 2

        conn.execute("DELETE FROM eventos WHERE id = ?", (id_,))
        row = conn.execute("SELECT count(*) FROM disparos WHERE evento_id = ?", (id_,)).fetchone()
        assert row[0] == 0
    finally:
        conn.close()


def test_armed_only_returns_armed_and_orders_by_next_with_none_at_end(
    tmp_path: Path,
) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        now = datetime.now(UTC)
        reminder = _TRIGGER_BY_TYPE[EventType.REMINDER]

        id_without_next = events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger(), text="sin"))
        id_late = events.create(
            _event(
                conv_id=conv,
                kind=EventType.REMINDER,
                trigger=reminder,
                text="tarde",
                next_in=now + timedelta(hours=2),
            )
        )
        id_ready = events.create(
            _event(
                conv_id=conv,
                kind=EventType.REMINDER,
                trigger=reminder,
                text="pronto",
                next_in=now + timedelta(hours=1),
            )
        )
        id_cancelled = events.create(
            _event(
                conv_id=conv,
                kind=EventType.USB,
                trigger=UsbTrigger(),
                text="cancelado",
                state=EventState.CANCELLED,
            )
        )
        for state in (EventState.FIRED, EventState.LOST, EventState.MUTED):
            events.create(
                _event(
                    conv_id=conv,
                    kind=EventType.USB,
                    trigger=UsbTrigger(),
                    text=str(state),
                    state=state,
                )
            )

        armed_items = events.armed_items()
        assert [e.id for e in armed_items] == [id_ready, id_late, id_without_next]
        assert id_cancelled not in [e.id for e in armed_items]
        assert all(e.state == EventState.ARMED for e in armed_items)
    finally:
        conn.close()


def test_live_adds_armed_and_muted_with_same_order_as_armed(
    tmp_path: Path,
) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        now = datetime.now(UTC)
        reminder = _TRIGGER_BY_TYPE[EventType.REMINDER]

        id_without_next = events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger(), text="sin"))
        id_late = events.create(
            _event(
                conv_id=conv,
                kind=EventType.REMINDER,
                trigger=reminder,
                text="tarde",
                next_in=now + timedelta(hours=2),
            )
        )
        id_ready = events.create(
            _event(
                conv_id=conv,
                kind=EventType.REMINDER,
                trigger=reminder,
                text="pronto",
                next_in=now + timedelta(hours=1),
            )
        )
        id_muted = events.create(
            _event(
                conv_id=conv,
                kind=EventType.FOLDER,
                trigger=FolderTrigger(path="C:\\silenciada"),
                text="silenciada",
                state=EventState.MUTED,
            )
        )
        id_cancelled = events.create(
            _event(
                conv_id=conv,
                kind=EventType.USB,
                trigger=UsbTrigger(),
                text="cancelado",
                state=EventState.CANCELLED,
            )
        )
        for state in (EventState.FIRED, EventState.LOST):
            events.create(
                _event(
                    conv_id=conv,
                    kind=EventType.USB,
                    trigger=UsbTrigger(),
                    text=str(state),
                    state=state,
                )
            )

        live_items = events.live_items()
        assert [e.id for e in live_items] == [id_ready, id_late, id_without_next, id_muted]
        assert id_cancelled not in [e.id for e in live_items]
        assert {e.state for e in live_items} == {EventState.ARMED, EventState.MUTED}
    finally:
        conn.close()


def test_listing_orders_by_most_recent_first_and_respects_limit(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        ids = [
            events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger(), text=str(n))) for n in range(3)
        ]
        assert [e.id for e in events.list_(boundary_limit=2)] == list(reversed(ids))[:2]
    finally:
        conn.close()


def test_listing_returns_events_of_any_state(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        id_ = events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger()))
        events.change_state(id_, EventState.CANCELLED)
        assert [e.state for e in events.list_()] == [EventState.CANCELLED]
    finally:
        conn.close()


def test_scheduler_updates_next_and_last_firing(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        id_ = events.create(
            _event(
                conv_id=conv,
                kind=EventType.REMINDER,
                trigger=_TRIGGER_BY_TYPE[EventType.REMINDER],
            )
        )
        next_item = datetime(2026, 9, 6, 9, 0, tzinfo=UTC)
        firing = datetime(2026, 9, 5, 9, 0, tzinfo=UTC)
        events.schedule(id_, next_in=next_item, last_firing=firing)
        read_text = events.get(id_)
        assert read_text is not None
        assert read_text.next_in == next_item
        assert read_text.last_firing == firing

        events.schedule(id_, next_in=None, last_firing=None)
        read_text = events.get(id_)
        assert read_text is not None
        assert read_text.next_in is None
        assert read_text.last_firing is None
    finally:
        conn.close()


def test_register_firing_and_fires_in_chronological_order(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        id_ = events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger()))
        events.record_firing(id_, delivered_as=DeliveredAs.TOAST, detail="primero")
        events.record_firing(id_, delivered_as=DeliveredAs.CHAT, detail="segundo")
        firings = events.firings(id_)
        assert [d.detail for d in firings] == ["primero", "segundo"]
        assert all(d.event_id == id_ for d in firings)
        assert all(d.moment.tzinfo is not None for d in firings)
    finally:
        conn.close()


def test_last_rows_left_join_with_chip_title_and_columns(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        convs = ConversationRepository(conn)
        conv = convs.create("mi charla")
        events = EventsRepository(conn)
        events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger(), text="pendrive"))
        rows = events.last_rows()
        assert len(rows) == 1
        assert rows[0]["titulo"] == "mi charla"
        assert rows[0]["tipo"] == "usb"
        assert rows[0]["texto"] == "pendrive"
        assert rows[0]["conv_id"] == conv
        assert set(rows[0].keys()) == {
            "id",
            "conv_id",
            "creado_en",
            "titulo",
            "tipo",
            "texto",
            "estado",
            "proximo_en",
            "ultimo_disparo",
        }
    finally:
        conn.close()


def test_last_orphan_rows_exit_with_title_none(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        convs = ConversationRepository(conn)
        conv = convs.create("efimera")
        events = EventsRepository(conn)
        events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger()))
        convs.delete(conv)
        rows = events.last_rows()
        assert rows[0]["titulo"] is None
    finally:
        conn.close()


def test_last_rows_orders_recent_first_and_respects_limit(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        for n in range(3):
            events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger(), text=str(n)))
        rows = events.last_rows(boundary_limit=2)
        assert [f["texto"] for f in rows] == ["2", "1"]
    finally:
        conn.close()


def test_created_in_es_utc_aware(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        id_ = events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger()))
        read_text = events.get(id_)
        assert read_text is not None
        assert read_text.created_at.tzinfo is not None
        assert read_text.created_at > datetime.fromisoformat("2026-01-01T00:00:00+00:00")
    finally:
        conn.close()


def test_v5_base_migrates_to_v6_without_losing_anything(tmp_path: Path) -> None:
    path = tmp_path / "db.sqlite"
    conn = open_db(path)
    conv = ConversationRepository(conn).create("vieja")
    conn.execute("PRAGMA user_version = 5")
    conn.execute("DROP TABLE eventos")
    conn.execute("DROP TABLE disparos")
    conn.close()

    conn = open_db(path)
    try:
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == SCHEMA_VERSION
        titles = [f["titulo"] for f in conn.execute("SELECT titulo FROM conversaciones")]
        assert titles == ["vieja"]
        events = EventsRepository(conn)
        id_ = events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger()))
        assert events.get(id_) is not None
    finally:
        conn.close()


def test_the_migration_v6_is_reapplied_on_already_populated_tables(tmp_path: Path) -> None:
    path = tmp_path / "db.sqlite"
    conn = open_db(path)
    conv = ConversationRepository(conn).create("c")
    events = EventsRepository(conn)
    id_1 = events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger(), text="uno"))
    events.record_firing(id_1, delivered_as=DeliveredAs.TOAST, detail="uno")
    conn.execute("PRAGMA user_version = 5")
    conn.close()

    conn = open_db(path)
    try:
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == SCHEMA_VERSION
        events = EventsRepository(conn)
        assert events.get(id_1) is not None
        assert len(events.firings(id_1)) == 1
        for name in ("idx_eventos_estado", "idx_disparos_evento"):
            indices = conn.execute(
                "SELECT count(*) FROM sqlite_master WHERE type = 'index' AND name = ?",
                (name,),
            ).fetchone()[0]
            assert indices == 1
    finally:
        conn.close()


def test_foreign_keys_enabled_after_opening_db(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        conn.close()


_LIMA = timezone(timedelta(hours=-5))


@pytest.mark.parametrize(
    "field_name",
    ["creado_en", "proximo_en", "ultimo_disparo"],
)
def test_create_rejects_a_datetime_naive_and_says_which(tmp_path: Path, field_name: str) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        naive = datetime(2026, 9, 5, 9, 0)
        field_names: dict[str, datetime] = {field_name: naive}
        event = Event(
            id=None,
            conv_id=conv,
            kind=EventType.USB,
            trigger=UsbTrigger(),
            text="",
            state=EventState.ARMED,
            created_at=field_names.get("creado_en", datetime.now(UTC)),
            next_in=field_names.get("proximo_en"),
            last_firing=field_names.get("ultimo_disparo"),
        )
        with pytest.raises(ValueError, match=field_name):
            events.create(event)
        assert events.list_() == []
    finally:
        conn.close()


def test_scheduler_rejects_naive_datetimes(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        id_ = events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger()))
        naive = datetime(2026, 9, 5, 9, 0)
        with pytest.raises(ValueError, match="proximo_en"):
            events.schedule(id_, next_in=naive, last_firing=None)
        with pytest.raises(ValueError, match="ultimo_disparo"):
            events.schedule(id_, next_in=None, last_firing=naive)
    finally:
        conn.close()


def test_register_firing_rejects_a_naive_moment(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        id_ = events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger()))
        with pytest.raises(ValueError, match="momento"):
            events.record_firing(
                id_,
                delivered_as=DeliveredAs.TOAST,
                detail="",
                moment=datetime(2026, 9, 5, 9, 0),
            )
        assert events.firings(id_) == []
    finally:
        conn.close()


def test_aware_in_another_zone_is_saved_as_utc(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        in_lima = datetime(2026, 9, 5, 9, 0, tzinfo=_LIMA)
        id_ = events.create(
            _event(
                conv_id=conv,
                kind=EventType.USB,
                trigger=UsbTrigger(),
                next_in=in_lima,
            )
        )
        row = conn.execute("SELECT proximo_en FROM eventos WHERE id = ?", (id_,)).fetchone()
        assert row["proximo_en"] == "2026-09-05T14:00:00+00:00"
        read_text = events.get(id_)
        assert read_text is not None
        assert read_text.next_in == in_lima
    finally:
        conn.close()


def test_armed_orders_by_instant_and_not_by_zone_text(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        reminder = _TRIGGER_BY_TYPE[EventType.REMINDER]

        def arm(next_in: datetime, text: str) -> int:
            return events.create(
                _event(
                    conv_id=conv,
                    kind=EventType.REMINDER,
                    trigger=reminder,
                    text=text,
                    next_in=next_in,
                )
            )

        id_ready = arm(datetime(2026, 9, 5, 13, 0, tzinfo=UTC), "13:00Z")
        id_lima = arm(datetime(2026, 9, 5, 9, 0, tzinfo=_LIMA), "09:00-05:00")
        id_utc = arm(datetime(2026, 9, 5, 14, 0, tzinfo=UTC), "14:00Z")

        assert [e.id for e in events.armed_items()] == [id_ready, id_lima, id_utc]
    finally:
        conn.close()


def test_created_in_and_next_will_reload_exactly_as_written(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        created = datetime(2026, 9, 4, 12, 34, 56, tzinfo=UTC)
        next_item = datetime(2026, 9, 5, 9, 0, tzinfo=UTC)
        id_ = events.create(
            Event(
                id=None,
                conv_id=conv,
                kind=EventType.REMINDER,
                trigger=_TRIGGER_BY_TYPE[EventType.REMINDER],
                text="pinchado",
                state=EventState.ARMED,
                created_at=created,
                next_in=next_item,
                last_firing=None,
            )
        )
        read_text = events.get(id_)
        assert read_text is not None
        assert read_text.created_at == created
        assert read_text.next_in == next_item
        assert read_text.last_firing is None
    finally:
        conn.close()


_UNREADABLE_ROWS = {
    "json_roto": "no soy json",
    "claves_de_otro_tipo": '{"ruta":"C:\\\\Descargas"}',
    "valor_del_tipo_equivocado": '{"ac_dc":"si"}',
}


@pytest.mark.parametrize("case", sorted(_UNREADABLE_ROWS))
def test_an_illegible_row_skips_on_read_and_exits_as_illegibles(tmp_path: Path, case: str) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        good = events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger(), text="sano"))
        conn.execute(
            "INSERT INTO eventos (conv_id, tipo, disparador, texto, estado, creado_en) VALUES (?,?,?,?,?,?)",
            (conv, "usb", _UNREADABLE_ROWS[case], "roto", "armado", "2026-09-04T12:00:00+00:00"),
        )
        bad = int(conn.execute("SELECT max(id) FROM eventos").fetchone()[0])
        assert bad != good

        assert [e.id for e in events.armed_items()] == [good]
        assert [e.id for e in events.list_()] == [good]
        assert events.unreadable() == [bad]
    finally:
        conn.close()


def test_unreadables_is_empty_when_all_rows_are_read(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        for kind, trigger in _TRIGGER_BY_TYPE.items():
            events.create(_event(conv_id=conv, kind=kind, trigger=trigger))
        assert events.unreadable() == []
    finally:
        conn.close()


def test_scheduler_requires_two_fields_by_name_only(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        id_ = events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger()))
        next_item = datetime(2026, 9, 6, 9, 0, tzinfo=UTC)

        with pytest.raises(TypeError):
            events.schedule(id_, next_item, None)  # type: ignore[misc]
        with pytest.raises(TypeError):
            events.schedule(id_, next_in=next_item)  # type: ignore[call-arg]
    finally:
        conn.close()


def test_register_firing_only_accepts_its_own_by_name(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        id_ = events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger()))
        with pytest.raises(TypeError):
            events.record_firing(id_, DeliveredAs.TOAST, "detalle")  # type: ignore[misc]
    finally:
        conn.close()


def test_register_firing_accepts_an_injected_moment(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        id_ = events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger()))
        moment = datetime(2026, 9, 5, 9, 0, tzinfo=_LIMA)
        events.record_firing(id_, delivered_as=DeliveredAs.TOAST, detail="fijo", moment=moment)
        firings = events.firings(id_)
        assert [d.moment for d in firings] == [moment]
        assert firings[0].moment == datetime(2026, 9, 5, 14, 0, tzinfo=UTC)
    finally:
        conn.close()


def test_register_firing_of_a_nonexistent_event_violates_the_foreign_key(
    tmp_path: Path,
) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        with pytest.raises(sqlite3.IntegrityError):
            EventsRepository(conn).record_firing(999999, delivered_as=DeliveredAs.TOAST, detail="")
    finally:
        conn.close()


def test_fires_respects_limit_and_returns_last(tmp_path: Path) -> None:
    conn = open_db(tmp_path / "db.sqlite")
    try:
        conv = ConversationRepository(conn).create("c")
        events = EventsRepository(conn)
        id_ = events.create(_event(conv_id=conv, kind=EventType.USB, trigger=UsbTrigger()))
        for n in range(3):
            events.record_firing(id_, delivered_as=DeliveredAs.TOAST, detail=str(n))
        assert [d.detail for d in events.firings(id_, boundary_limit=2)] == ["1", "2"]
        assert [d.detail for d in events.firings(id_)] == ["0", "1", "2"]
    finally:
        conn.close()
