import dataclasses
from datetime import UTC, datetime

import pytest

from proyecto_y.domain.events import (
    DeliveredAs,
    EnergyTrigger,
    Event,
    EventState,
    EventType,
    Firing,
    FolderTrigger,
    ReminderTrigger,
    Repetition,
    Trigger,
    UsbTrigger,
    trigger_from_json,
    trigger_to_json,
)


def test_pin_event_type_of_four_values() -> None:
    assert EventType.REMINDER == "recordatorio"
    assert EventType.FOLDER == "carpeta"
    assert EventType.USB == "usb"
    assert EventType.ENERGY == "energia"


def test_state_event_pin_of_five_values() -> None:
    assert EventState.ARMED == "armado"
    assert EventState.FIRED == "disparado"
    assert EventState.CANCELLED == "cancelado"
    assert EventState.LOST == "perdido"
    assert EventState.MUTED == "silenciado"


def test_pin_repeat_for_four_values() -> None:
    assert Repetition.ONE_TIME == "una_vez"
    assert Repetition.DAILY == "diario"
    assert Repetition.WEEKLY == "semanal"
    assert Repetition.MONTHLY == "mensual"


def test_delivered_as_pin_of_five_values() -> None:
    assert DeliveredAs.TOAST == "toast"
    assert DeliveredAs.CHAT == "chat"
    assert DeliveredAs.TERMINAL == "terminal"
    assert DeliveredAs.LOST == "perdido"
    assert DeliveredAs.DEFERRED == "diferido"


def test_trigger_reminder_default_values() -> None:
    d = ReminderTrigger(local_datetime="2026-09-05T09:00:00", zone="America/Lima", repetition=Repetition.ONE_TIME)
    assert d.weekdays == ()
    assert d.month_day is None


def test_trigger_energy_default_values() -> None:
    d = EnergyTrigger()
    assert d.ac_dc is True
    assert d.low_battery is True
    assert d.resume is True


@pytest.mark.parametrize(
    "instance",
    [
        ReminderTrigger(
            local_datetime="2026-09-05T09:00:00",
            zone="America/Lima",
            repetition=Repetition.DAILY,
        ),
        FolderTrigger(path="C:\\Users\\maria\\Descargas"),
        UsbTrigger(),
        EnergyTrigger(),
    ],
)
def test_triggers_have_no_instance_dict(instance: Trigger) -> None:
    assert not hasattr(instance, "__dict__")


@pytest.mark.parametrize(
    ("instance", "field_name"),
    [
        (
            ReminderTrigger(
                local_datetime="2026-09-05T09:00:00",
                zone="America/Lima",
                repetition=Repetition.DAILY,
            ),
            "zone",
        ),
        (FolderTrigger(path="C:\\Users\\maria\\Descargas"), "path"),
        (EnergyTrigger(), "ac_dc"),
    ],
)
def test_triggers_are_frozen(instance: Trigger, field_name: str) -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(instance, field_name, "otro valor")


def test_event_builds_with_all_fields() -> None:
    created = datetime(2026, 9, 4, 12, 0, tzinfo=UTC)
    next_item = datetime(2026, 9, 5, 14, 0, tzinfo=UTC)
    event = Event(
        id=None,
        conv_id=3,
        kind=EventType.REMINDER,
        trigger=ReminderTrigger(
            local_datetime="2026-09-05T09:00:00",
            zone="America/Lima",
            repetition=Repetition.ONE_TIME,
        ),
        text="tomar la medicacion",
        state=EventState.ARMED,
        created_at=created,
        next_in=next_item,
        last_firing=None,
    )
    assert event.conv_id == 3
    assert event.kind == EventType.REMINDER
    assert event.next_in == next_item
    with pytest.raises(dataclasses.FrozenInstanceError):
        event.__setattr__("text", "other")  # type: ignore[arg-type]
    assert not hasattr(event, "__dict__")


def test_fire_builds_with_all_fields() -> None:
    moment = datetime(2026, 9, 5, 9, 0, tzinfo=UTC)
    firing = Firing(
        id=None,
        event_id=7,
        moment=moment,
        delivered_as=DeliveredAs.TOAST,
        detail="tomar la medicacion",
    )
    assert firing.event_id == 7
    assert firing.delivered_as == DeliveredAs.TOAST
    with pytest.raises(dataclasses.FrozenInstanceError):
        firing.__setattr__("detail", "other")  # type: ignore[arg-type]
    assert not hasattr(firing, "__dict__")


def test_trigger_to_json_is_canonical_with_ordered_keys() -> None:
    d = ReminderTrigger(
        local_datetime="2026-09-05T09:00:00",
        zone="America/Lima",
        repetition=Repetition.WEEKLY,
        weekdays=(1, 4),
    )
    text = trigger_to_json(d)
    assert text == (
        '{"dia_mes":null,"dias_semana":[1,4],'
        '"fecha_hora_local":"2026-09-05T09:00:00",'
        '"repeticion":"semanal","zona":"America/Lima"}'
    )


def test_trigger_to_json_of_same_trigger_is_identical_twice() -> None:
    def construct() -> ReminderTrigger:
        return ReminderTrigger(
            local_datetime="2026-09-05T09:00:00",
            zone="Europe/Madrid",
            repetition=Repetition.MONTHLY,
            month_day=1,
        )

    assert trigger_to_json(construct()) == trigger_to_json(construct())


@pytest.mark.parametrize(
    ("kind", "instance"),
    [
        (
            EventType.REMINDER,
            ReminderTrigger(
                local_datetime="2026-09-05T09:00:00",
                zone="America/Lima",
                repetition=Repetition.WEEKLY,
                weekdays=(1, 4),
            ),
        ),
        (EventType.FOLDER, FolderTrigger(path="C:\\Users\\maria\\Descargas")),
        (EventType.USB, UsbTrigger()),
        (
            EventType.ENERGY,
            EnergyTrigger(ac_dc=False, low_battery=True, resume=False),
        ),
    ],
)
def test_trigger_to_json_and_from_json_make_round_trip(kind: EventType, instance: Trigger) -> None:
    text = trigger_to_json(instance)
    reconstructed = trigger_from_json(kind, text)
    assert reconstructed == instance


def test_trigger_from_json_rejects_malformed_json() -> None:
    with pytest.raises(ValueError, match="JSON"):
        trigger_from_json(EventType.USB, "esto no es json")


def test_trigger_from_json_rejects_non_object_json() -> None:
    with pytest.raises(ValueError, match="objeto"):
        trigger_from_json(EventType.USB, "[1,2,3]")


def test_trigger_from_json_rejects_keys_of_other_type() -> None:
    text = trigger_to_json(FolderTrigger(path="C:\\Descargas"))
    with pytest.raises(ValueError):
        trigger_from_json(EventType.USB, text)


def test_trigger_from_json_rejects_missing_required_key() -> None:
    with pytest.raises(ValueError):
        trigger_from_json(EventType.FOLDER, "{}")


_REMINDER = ReminderTrigger(local_datetime="2026-09-05T09:00:00", zone="America/Lima", repetition=Repetition.DAILY)

_TRIGGER_THAT_REQUESTS_THE_TYPE: dict[EventType, Trigger] = {
    EventType.REMINDER: _REMINDER,
    EventType.FOLDER: FolderTrigger(path="C:\\Descargas"),
    EventType.USB: UsbTrigger(),
    EventType.ENERGY: EnergyTrigger(),
}


def _event(kind: EventType, trigger: Trigger) -> Event:
    return Event(
        id=None,
        conv_id=None,
        kind=kind,
        trigger=trigger,
        text="algo",
        state=EventState.ARMED,
        created_at=datetime(2026, 9, 4, 12, 0, tzinfo=UTC),
        next_in=None,
        last_firing=None,
    )


@pytest.mark.parametrize("kind", list(EventType))
def test_event_accepts_trigger_of_requested_type(kind: EventType) -> None:
    assert _event(kind, _TRIGGER_THAT_REQUESTS_THE_TYPE[kind]).kind == kind


@pytest.mark.parametrize(
    ("kind", "trigger"),
    [
        (EventType.USB, FolderTrigger(path="C:\\Descargas")),
        (EventType.FOLDER, UsbTrigger()),
        (EventType.REMINDER, EnergyTrigger()),
        (EventType.ENERGY, _REMINDER),
    ],
)
def test_event_rejects_trigger_not_matching_its_type(kind: EventType, trigger: Trigger) -> None:
    with pytest.raises(ValueError, match="disparador"):
        _event(kind, trigger)


def test_days_of_week_is_normalized_to_tuple_and_leaves_trigger_hashable() -> None:
    d = ReminderTrigger(
        local_datetime="2026-09-05T09:00:00",
        zone="America/Lima",
        repetition=Repetition.WEEKLY,
        weekdays=[1, 4],  # type: ignore[arg-type]
    )
    assert d.weekdays == (1, 4)
    assert hash(d) == hash(
        ReminderTrigger(
            local_datetime="2026-09-05T09:00:00",
            zone="America/Lima",
            repetition=Repetition.WEEKLY,
            weekdays=(1, 4),
        )
    )


def test_trigger_to_json_writes_unicode_literal_not_escapes() -> None:
    d = FolderTrigger(path="C:\\Users\\maria\\Descargas\\ñandú_日本語")
    text = trigger_to_json(d)
    assert text == '{"ruta":"C:\\\\Users\\\\maria\\\\Descargas\\\\ñandú_日本語"}'
    assert "ñandú_日本語" in text
    assert trigger_from_json(EventType.FOLDER, text) == d


def test_trigger_to_json_rejects_non_trigger() -> None:
    with pytest.raises(ValueError, match="disparador"):
        trigger_to_json(object())  # type: ignore[arg-type]


def test_trigger_from_json_rejects_unknown_type() -> None:
    with pytest.raises(ValueError, match="desconocido"):
        trigger_from_json("teletransporte", "{}")  # type: ignore[arg-type]


_BASE = '"fecha_hora_local":"2026-09-05T09:00:00","zona":"America/Lima"'


@pytest.mark.parametrize(
    ("kind", "garbage"),
    [
        (EventType.REMINDER, '{"fecha_hora_local":5,"zona":"A","repeticion":"diario"}'),
        (EventType.REMINDER, '{"fecha_hora_local":"x","zona":"","repeticion":"diario"}'),
        (EventType.REMINDER, "{" + _BASE + ',"repeticion":"cada rato"}'),
        (EventType.REMINDER, "{" + _BASE + ',"repeticion":"semanal","dias_semana":"abc"}'),
        (EventType.REMINDER, "{" + _BASE + ',"repeticion":"semanal","dias_semana":[9]}'),
        (EventType.REMINDER, "{" + _BASE + ',"repeticion":"mensual","dia_mes":0}'),
        (EventType.REMINDER, "{" + _BASE + ',"repeticion":"mensual","dia_mes":"5"}'),
        (EventType.REMINDER, "{" + _BASE + ',"repeticion":"mensual","dia_mes":true}'),
        (EventType.REMINDER, "{" + _BASE + ',"repeticion":"semanal","dias_semana":[true]}'),
        (EventType.FOLDER, '{"ruta":null}'),
        (EventType.FOLDER, '{"ruta":""}'),
        (EventType.ENERGY, '{"ac_dc":"si"}'),
        (EventType.ENERGY, '{"bateria_baja":1}'),
    ],
)
def test_trigger_from_json_rejects_wrong_type_values(kind: EventType, garbage: str) -> None:
    with pytest.raises(ValueError, match="mal formado"):
        trigger_from_json(kind, garbage)


@pytest.mark.parametrize(
    ("kind", "valid"),
    [
        (EventType.FOLDER, '{"ruta":"C:\\\\Descargas"}'),
        (EventType.ENERGY, '{"ac_dc":true,"bateria_baja":false,"reanudar":true}'),
        (
            EventType.REMINDER,
            "{" + _BASE + ',"repeticion":"semanal","dias_semana":[1,7],"dia_mes":31}',
        ),
    ],
)
def test_trigger_from_json_accepts_well_typed_values(kind: EventType, valid: str) -> None:
    reconstructed = trigger_from_json(kind, valid)
    assert trigger_from_json(kind, trigger_to_json(reconstructed)) == reconstructed
