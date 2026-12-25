import json
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any


class EventType(StrEnum):
    REMINDER = "recordatorio"
    FOLDER = "carpeta"
    USB = "usb"
    ENERGY = "energia"


class EventState(StrEnum):
    ARMED = "armado"
    FIRED = "disparado"
    CANCELLED = "cancelado"
    LOST = "perdido"
    MUTED = "silenciado"


class Repetition(StrEnum):
    ONE_TIME = "una_vez"
    DAILY = "diario"
    WEEKLY = "semanal"
    MONTHLY = "mensual"


class DeliveredAs(StrEnum):
    TOAST = "toast"
    CHAT = "chat"
    TERMINAL = "terminal"
    LOST = "perdido"
    DEFERRED = "diferido"


@dataclass(frozen=True, slots=True)
class ReminderTrigger:
    local_datetime: str
    zone: str
    repetition: Repetition
    weekdays: tuple[int, ...] = ()
    month_day: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "weekdays", tuple(self.weekdays))


@dataclass(frozen=True, slots=True)
class FolderTrigger:
    path: str


@dataclass(frozen=True, slots=True)
class UsbTrigger:
    pass


@dataclass(frozen=True, slots=True)
class EnergyTrigger:
    ac_dc: bool = True
    low_battery: bool = True
    resume: bool = True


Trigger = ReminderTrigger | FolderTrigger | UsbTrigger | EnergyTrigger


_CLASS_BY_TYPE: dict[EventType, type[Trigger]] = {
    EventType.REMINDER: ReminderTrigger,
    EventType.FOLDER: FolderTrigger,
    EventType.USB: UsbTrigger,
    EventType.ENERGY: EnergyTrigger,
}


@dataclass(frozen=True, slots=True)
class Event:
    id: int | None
    conv_id: int | None
    kind: EventType
    trigger: Trigger
    text: str
    state: EventState
    created_at: datetime
    next_in: datetime | None
    last_firing: datetime | None

    def __post_init__(self) -> None:
        expected = _CLASS_BY_TYPE.get(self.kind)
        if expected is None:
            raise ValueError(f"tipo de evento desconocido: {self.kind!r}")
        if type(self.trigger) is not expected:
            raise ValueError(
                f"el evento dice ser de tipo {self.kind!s}, pero su disparador es"
                f" {type(self.trigger).__name__} y no {expected.__name__}"
            )


@dataclass(frozen=True, slots=True)
class Firing:
    id: int | None
    event_id: int
    moment: datetime
    delivered_as: DeliveredAs
    detail: str


def trigger_to_json(trigger: Trigger) -> str:
    match trigger:
        case ReminderTrigger():
            data: dict[str, Any] = {
                "fecha_hora_local": trigger.local_datetime,
                "zona": trigger.zone,
                "repeticion": str(trigger.repetition),
                "dias_semana": list(trigger.weekdays),
                "dia_mes": trigger.month_day,
            }
        case FolderTrigger():
            data = {"ruta": trigger.path}
        case UsbTrigger():
            data = {}
        case EnergyTrigger():
            data = {
                "ac_dc": trigger.ac_dc,
                "bateria_baja": trigger.low_battery,
                "reanudar": trigger.resume,
            }
        case _:
            raise ValueError(f"no es un disparador conocido: {type(trigger).__name__}")
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def trigger_from_json(kind: EventType, text: str) -> Trigger:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"disparador de tipo {kind!s} no es JSON valido: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"disparador de tipo {kind!s} debe ser un objeto JSON, no {type(data).__name__}")

    try:
        match kind:
            case EventType.REMINDER:
                _validate_keys(
                    data,
                    {"fecha_hora_local", "zona", "repeticion"},
                    {"dias_semana", "dia_mes"},
                    kind,
                )
                return ReminderTrigger(
                    local_datetime=_non_empty_text(data["fecha_hora_local"], "fecha_hora_local"),
                    zone=_non_empty_text(data["zona"], "zona"),
                    repetition=Repetition(data["repeticion"]),
                    weekdays=_weekdays(data.get("dias_semana", [])),
                    month_day=_month_day(data.get("dia_mes")),
                )
            case EventType.FOLDER:
                _validate_keys(data, {"ruta"}, set(), kind)
                return FolderTrigger(path=_non_empty_text(data["ruta"], "ruta"))
            case EventType.USB:
                _validate_keys(data, set(), set(), kind)
                return UsbTrigger()
            case EventType.ENERGY:
                _validate_keys(data, set(), {"ac_dc", "bateria_baja", "reanudar"}, kind)
                return EnergyTrigger(
                    ac_dc=_flag(data, "ac_dc"),
                    low_battery=_flag(data, "bateria_baja"),
                    resume=_flag(data, "reanudar"),
                )
            case _:
                raise ValueError(f"tipo de evento desconocido: {kind!r}")
    except (TypeError, ValueError) as error:
        raise ValueError(f"disparador de tipo {kind!s} mal formado: {error}") from error


def _validate_keys(data: dict[str, Any], required: set[str], optionals: set[str], kind: EventType) -> None:
    missing = required - set(data)
    if missing:
        raise ValueError(f"disparador de tipo {kind!s}: le faltan las claves {sorted(missing)}")
    extra = set(data) - required - optionals
    if extra:
        raise ValueError(f"disparador de tipo {kind!s}: trae claves que no le pertenecen {sorted(extra)}")


def _non_empty_text(value: Any, key: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"`{key}` debe ser un texto no vacio, no {value!r}")
    return value


def _flag(data: dict[str, Any], key: str) -> bool:
    value = data.get(key, True)
    if not isinstance(value, bool):
        raise ValueError(f"`{key}` debe ser true o false, no {value!r}")
    return value


def _weekdays(value: Any) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise ValueError(f"`dias_semana` debe ser una lista de dias ISO 1-7, no {value!r}")
    for day in value:
        if not isinstance(day, int) or isinstance(day, bool) or not 1 <= day <= 7:
            raise ValueError(f"`dias_semana` solo admite dias ISO 1-7, no {day!r}")
    return tuple(value)


def _month_day(value: Any) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 31:
        raise ValueError(f"`dia_mes` debe ser un dia 1-31 o null, no {value!r}")
    return value
