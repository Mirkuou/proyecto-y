"""Crear y cancelar recordatorios, solo para el modelo local."""

import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Self, TypeGuard

from proyecto_y.domain.events import (
    EnergyTrigger,
    Event,
    EventState,
    EventType,
    FolderTrigger,
    ReminderTrigger,
    Repetition,
    UsbTrigger,
)
from proyecto_y.domain.streaming import CancelToken, ToolSpec
from proyecto_y.events import event_time
from proyecto_y.events.event_time import UnreadableTrigger
from proyecto_y.events.text import neutralize
from proyecto_y.permissions.guardian import Guardian
from proyecto_y.storage.repositories import EventsRepository

SCHEDULE_NAME = "programar_recordatorio"
WATCH_NAME = "vigilar"
LIST_EVENTS_NAME = "listar_eventos"
CANCEL_NAME = "cancelar_evento"

EVENTS_TOOLS_OF: tuple[str, ...] = (
    SCHEDULE_NAME,
    WATCH_NAME,
    LIST_EVENTS_NAME,
    CANCEL_NAME,
)

TEXT_LIMIT = 200

FOLDERS_LIMIT = 8

USB_DESCRIPTION = "dispositivos USB (llegada y retirada)"
ENERGY_DESCRIPTION = "energía (corriente, batería baja, reanudación)"

USB_LABEL = "USB"
ENERGY_LABEL = "energía"

UNREADABLE_LABEL = "(ilegible)"
SCRIPT = "—"

SEPARATOR = " · "

NO_DATABASE_REASON = "no hay base de eventos"
NO_BASE_RESULT = "no se pudo: no hay base de eventos en esta sesión, así que no se puede recordar ni vigilar nada"

NO_WHEN_RESULT = "falta el argumento «cuando_local»: escríbelo en ISO 8601 local, por ejemplo «2026-09-05T09:00»"
NO_TEXT_RESULT = "falta el argumento «texto»: escribe qué hay que recordar"
NO_PATH_RESULT = "falta el argumento «ruta»: escríbela absoluta y completa"
NO_TYPE_RESULT = "falta el argumento «tipo»: usa carpeta, usb o energia"
NO_ID_RESULT = "falta el argumento «id»: es el número entero que da «listar_eventos»"

NO_REPETITION_RESULT = "falta la repetición: usa una_vez, diario, semanal o mensual"

_ID_LIMIT = 2**63 - 1

ALWAYS_NEEDED_REASON = "hace falta «Permitir siempre»; vuelve a pedirlo y elige esa opción"
ALWAYS_NEEDED_RESULT = f"Para vigilar «{{path}}» {ALWAYS_NEEDED_REASON}."

NOT_A_FOLDER_REASON = "no es una carpeta"
NOT_A_FOLDER_RESULT = "«{path}» no es una carpeta: se vigilan carpetas, no ficheros."

ALREADY_WATCHED_REASON = "ya se vigila"
FOLDERS_LIMIT_REASON = f"ya hay {FOLDERS_LIMIT} carpetas vigiladas"
FOLDERS_LIMIT_RESULT = f"Ya hay {FOLDERS_LIMIT} carpetas vigiladas: cancela alguna antes de vigilar otra."

UNEXPECTED_FAILURE_RESULT = "no se pudo: ocurrió un error inesperado y no se guardó nada"

SCHEDULE_DESCRIPTION = (
    "Programa un recordatorio que sonará en este equipo. «cuando_local» es la fecha y"
    " la hora LOCALES en ISO 8601 («2026-09-05T09:00»), sin zona horaria ni segundos:"
    " la fecha de hoy ya la tienes en tu bloque de identidad, calcula a partir de ella."
    " No sale nada del equipo."
)
WATCH_DESCRIPTION = (
    "Vigila algo de este equipo y avisa cuando cambie: «carpeta» (necesita «ruta»"
    " absoluta y el permiso del usuario), «usb» (llegada y retirada de dispositivos)"
    " o «energia» (corriente, batería baja, reanudación). Vigilar una carpeta requiere"
    " permiso permanente de lectura sobre ella."
)
LIST_DESCRIPTION = (
    "Lista los recordatorios y las vigilancias de este equipo con su número, su estado y cuándo toca el próximo."
)
CANCEL_DESCRIPTION = "Cancela un recordatorio o una vigilancia por su número; el número lo da «listar_eventos»."

_REPETITIONS: frozenset[str] = frozenset(str(r) for r in Repetition)

_WATCHABLE_TYPES: dict[str, EventType] = {
    "carpeta": EventType.FOLDER,
    "usb": EventType.USB,
    "energia": EventType.ENERGY,
    "energía": EventType.ENERGY,
}

_CANCELABLES: frozenset[EventState] = frozenset({EventState.ARMED, EventState.MUTED})

_TYPE_LABEL: dict[EventType, str] = {
    EventType.REMINDER: "recordatorio",
    EventType.FOLDER: "carpeta",
    EventType.USB: USB_LABEL,
    EventType.ENERGY: ENERGY_LABEL,
}

_WATCH_LABEL: dict[EventType, str] = {
    EventType.USB: USB_LABEL,
    EventType.ENERGY: ENERGY_LABEL,
}

_FAR = datetime(1, 1, 1, tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class EventAction:
    tool: str
    description: str
    detail: str
    reason: str


class _EventsTool:
    def __init__(
        self,
        repo: EventsRepository | None,
        guardian: Guardian,
        *,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        on_change: Callable[[], None] | None = None,
        conv_id: int = 0,
    ) -> None:
        self._repo = repo
        self._guardian = guardian
        self._now = now
        self._on_change = on_change
        self._conv_id = conv_id
        self.last: EventAction | None = None

    def for_(self, conv_id: int) -> Self:
        return type(self)(
            self._repo,
            self._guardian,
            now=self._now,
            on_change=self._on_change,
            conv_id=conv_id,
        )

    def spec(self) -> ToolSpec:
        raise NotImplementedError

    async def run(self, arguments: dict[str, object], cancel: CancelToken) -> str:
        self.last = None
        if self._repo is None:
            output, description, detail, reason = NO_BASE_RESULT, "", "", NO_DATABASE_REASON
        else:
            try:
                output, description, detail, reason = await self._act(arguments, self._repo, cancel)
            except Exception:
                output, description, detail, reason = _not(UNEXPECTED_FAILURE_RESULT)
        self.last = EventAction(
            tool=self.spec().name,
            description=description,
            detail=detail,
            reason=reason,
        )
        return output

    async def _act(
        self, arguments: dict[str, object], repo: EventsRepository, cancel: CancelToken
    ) -> tuple[str, str, str, str]:
        raise NotImplementedError

    def _notify(self) -> None:
        if self._on_change is None:
            return
        with contextlib.suppress(Exception):
            self._on_change()

    def _conversation(self) -> int | None:
        return self._conv_id or None


class ScheduleReminder(_EventsTool):
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=SCHEDULE_NAME,
            description=SCHEDULE_DESCRIPTION,
            input_schema={
                "type": "object",
                "properties": {
                    "cuando_local": {
                        "type": "string",
                        "description": (
                            "Fecha y hora locales en ISO 8601, «2026-09-05T09:00». Sin zona"
                            " horaria: se usa la del equipo. En una repetición es la primera"
                            " vez que suena."
                        ),
                    },
                    "texto": {
                        "type": "string",
                        "description": "Qué hay que recordar, tal y como lo dijo el usuario.",
                    },
                    "repeticion": {
                        "type": "string",
                        "enum": sorted(_REPETITIONS),
                        "description": "Por defecto «una_vez».",
                    },
                    "dias_semana": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": ("Días ISO 1-7 (1 lunes … 7 domingo). Obligatorio con «semanal»."),
                    },
                    "dia_mes": {
                        "type": "integer",
                        "description": "Día del mes 1-31. Obligatorio con «mensual».",
                    },
                },
                "required": ["cuando_local", "texto"],
            },
        )

    async def _act(
        self, arguments: dict[str, object], repo: EventsRepository, cancel: CancelToken
    ) -> tuple[str, str, str, str]:
        when = _string(arguments, "cuando_local")
        if not when:
            return _not(NO_WHEN_RESULT)

        raw_text = arguments.get("repeticion", str(Repetition.ONE_TIME))
        if raw_text is None:
            return _not(NO_REPETITION_RESULT)
        if not isinstance(raw_text, str):
            return _not(f"«{raw_text}» no es una repetición válida: usa una_vez, diario, semanal o mensual")
        normalized = raw_text.strip().lower()
        if normalized not in _REPETITIONS:
            return _not(f"«{raw_text}» no es una repetición válida: usa una_vez, diario, semanal o mensual")
        repetition = Repetition(normalized)

        days = arguments.get("dias_semana") or []
        if not isinstance(days, list) or not all(_is_day(d) for d in days):
            return _not("«dias_semana» tiene que ser una lista de días ISO 1-7 (1 lunes … 7 domingo)")
        if repetition is Repetition.WEEKLY and not days:
            return _not("un recordatorio semanal necesita al menos un día en «dias_semana»")

        month_day: int | None = None
        raw_month_day = arguments.get("dia_mes")
        if raw_month_day is not None:
            if not _is_day_of_month(raw_month_day):
                return _not("«dia_mes» tiene que ser un día del mes entre 1 y 31")
            month_day = raw_month_day
        if repetition is Repetition.MONTHLY and month_day is None:
            return _not("un recordatorio mensual necesita «dia_mes» entre 1 y 31")

        zone = event_time.system_zone()
        try:
            local = event_time.validate_local_when(when, zone, self._now())
        except ValueError as error:
            return _not(str(error))

        clean_text = neutralize(_raw_string(arguments, "texto"), TEXT_LIMIT)
        if not clean_text:
            return _not(NO_TEXT_RESULT)

        trigger = ReminderTrigger(
            local_datetime=local.strftime("%Y-%m-%dT%H:%M"),
            zone=zone,
            repetition=repetition,
            weekdays=tuple(days) if repetition is Repetition.WEEKLY else (),
            month_day=month_day if repetition is Repetition.MONTHLY else None,
        )
        try:
            next_in = event_time.next_item(trigger, self._now())
            description = event_time.describe(trigger)
        except UnreadableTrigger as error:
            return _not(str(error))

        identifier = repo.create(
            Event(
                id=None,
                conv_id=self._conversation(),
                kind=EventType.REMINDER,
                trigger=trigger,
                text=clean_text,
                state=EventState.ARMED,
                created_at=self._now(),
                next_in=next_in,
                last_firing=None,
            )
        )
        self._notify()
        return (
            f"Programado (#{identifier}): {description} — «{clean_text}»",
            f"(#{identifier}) {description}",
            clean_text,
            "",
        )


class WatchRequest(_EventsTool):
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=WATCH_NAME,
            description=WATCH_DESCRIPTION,
            input_schema={
                "type": "object",
                "properties": {
                    "tipo": {
                        "type": "string",
                        "enum": ["carpeta", "usb", "energia"],
                        "description": "Qué se vigila.",
                    },
                    "ruta": {
                        "type": "string",
                        "description": (
                            "Con «carpeta»: la ruta absoluta, tal cual está en el equipo."
                            " No se entra en las subcarpetas."
                        ),
                    },
                    "texto": {
                        "type": "string",
                        "description": "Nota opcional: para qué se vigila.",
                    },
                },
                "required": ["tipo"],
            },
        )

    async def _act(
        self, arguments: dict[str, object], repo: EventsRepository, cancel: CancelToken
    ) -> tuple[str, str, str, str]:
        raw_value = _string(arguments, "tipo").lower()
        if not raw_value:
            return _not(NO_TYPE_RESULT)
        kind = _WATCHABLE_TYPES.get(raw_value)
        if kind is None:
            return _not(f"«{raw_value}» no es algo que se pueda vigilar: usa carpeta, usb o energia")
        note = neutralize(_raw_string(arguments, "texto"), TEXT_LIMIT)
        if kind is EventType.FOLDER:
            return await self._folder(arguments, repo, cancel, note)
        trigger = UsbTrigger() if kind is EventType.USB else EnergyTrigger()
        description = USB_DESCRIPTION if kind is EventType.USB else ENERGY_DESCRIPTION
        return await self._device(repo, cancel, kind, trigger, description, note)

    async def _folder(
        self,
        arguments: dict[str, object],
        repo: EventsRepository,
        cancel: CancelToken,
        note: str,
    ) -> tuple[str, str, str, str]:
        path = _string(arguments, "ruta")
        if not path:
            return _not(NO_PATH_RESULT)

        live_items = [e for e in repo.live_items() if e.kind is EventType.FOLDER]
        if len(live_items) >= FOLDERS_LIMIT:
            return FOLDERS_LIMIT_RESULT, path, "", FOLDERS_LIMIT_REASON

        verdict = await self._guardian.authorize(path, conv_id=self._conv_id, tool=WATCH_NAME, cancel=cancel)
        clean_requested = neutralize(verdict.requested, TEXT_LIMIT)
        if not verdict.granted:
            return (
                f"No se vigila «{verdict.requested}»: {verdict.reason}",
                clean_requested,
                "",
                verdict.reason,
            )
        try:
            is_folder = Path(verdict.resolved).is_dir()
        except OSError:
            is_folder = False
        if not is_folder:
            return (
                NOT_A_FOLDER_RESULT.format(path=verdict.requested),
                clean_requested,
                "",
                NOT_A_FOLDER_REASON,
            )
        if not self._guardian.always_granted_folder(verdict.resolved):
            return (
                ALWAYS_NEEDED_RESULT.format(path=verdict.requested),
                clean_requested,
                "",
                ALWAYS_NEEDED_REASON,
            )

        resolved = verdict.resolved
        if any(isinstance(e.trigger, FolderTrigger) and e.trigger.path == resolved for e in live_items):
            return f"Ya se vigila «{resolved}».", resolved, "", ALREADY_WATCHED_REASON
        return self._create(repo, EventType.FOLDER, FolderTrigger(path=resolved), resolved, note)

    async def _device(
        self,
        repo: EventsRepository,
        cancel: CancelToken,
        kind: EventType,
        trigger: UsbTrigger | EnergyTrigger,
        description: str,
        note: str,
    ) -> tuple[str, str, str, str]:
        if any(e.kind is kind for e in repo.live_items()):
            return f"Ya se vigila «{description}».", description, "", ALREADY_WATCHED_REASON
        verdict = await self._guardian.authorize_watch(description, conv_id=self._conv_id, cancel=cancel)
        if not verdict.granted:
            return (
                f"No se vigila «{description}»: {verdict.reason}",
                description,
                "",
                verdict.reason,
            )
        return self._create(repo, kind, trigger, description, note)

    def _create(
        self,
        repo: EventsRepository,
        kind: EventType,
        trigger: FolderTrigger | UsbTrigger | EnergyTrigger,
        description: str,
        note: str,
    ) -> tuple[str, str, str, str]:
        identifier = repo.create(
            Event(
                id=None,
                conv_id=self._conversation(),
                kind=kind,
                trigger=trigger,
                text=note,
                state=EventState.ARMED,
                created_at=self._now(),
                next_in=None,
                last_firing=None,
            )
        )
        self._notify()
        return (
            f"Vigilando (#{identifier}): {description}",
            f"(#{identifier}) {description}",
            note,
            "",
        )


class ListEvents(_EventsTool):
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=LIST_EVENTS_NAME,
            description=LIST_DESCRIPTION,
            input_schema={"type": "object", "properties": {}},
        )

    async def _act(
        self, arguments: dict[str, object], repo: EventsRepository, cancel: CancelToken
    ) -> tuple[str, str, str, str]:
        events = repo.list_()
        unreadable = repo.unreadable()
        account = len(events)
        description = f"{account} evento" if account == 1 else f"{account} eventos"
        if not events and not unreadable:
            return "No hay eventos.", description, "", ""
        lines = [_row(event) for event in _ordered(events)]
        if unreadable:
            lines.append(f"(ilegibles: {', '.join(str(i) for i in unreadable)})")
        return "\n".join(lines), description, "", ""


class CancelEvent(_EventsTool):
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=CANCEL_NAME,
            description=CANCEL_DESCRIPTION,
            input_schema={
                "type": "object",
                "properties": {
                    "id": {
                        "type": "integer",
                        "description": "El número que da «listar_eventos».",
                    }
                },
                "required": ["id"],
            },
        )

    async def _act(
        self, arguments: dict[str, object], repo: EventsRepository, cancel: CancelToken
    ) -> tuple[str, str, str, str]:
        identifier = arguments.get("id")
        if not isinstance(identifier, int) or isinstance(identifier, bool):
            return _not(NO_ID_RESULT)
        if not 1 <= identifier <= _ID_LIMIT:
            return _not(NO_ID_RESULT)
        event = repo.get(identifier)
        if event is None:
            return (
                f"No hay ningún evento con el número {identifier}.",
                f"(#{identifier})",
                "",
                "no existe",
            )
        if event.state not in _CANCELABLES:
            return (
                f"El evento #{identifier} ya está {event.state}: no hay nada que cancelar.",
                f"(#{identifier})",
                "",
                f"ya está {event.state}",
            )
        description = _safe_description(event)
        repo.change_state(identifier, EventState.CANCELLED)
        self._notify()
        return (
            f"Cancelado (#{identifier}): {description}",
            f"(#{identifier}) {description}",
            "",
            "",
        )


def _not(reason: str) -> tuple[str, str, str, str]:
    return reason, "", "", reason


def _string(arguments: dict[str, object], key: str) -> str:
    value = arguments.get(key)
    return value.strip() if isinstance(value, str) else ""


def _raw_string(arguments: dict[str, object], key: str) -> str:
    value = arguments.get(key)
    return value if isinstance(value, str) else ""


def _is_day(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 7


def _is_day_of_month(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 31


def _ordered(events: list[Event]) -> list[Event]:
    armed_items = [e for e in events if e.state is EventState.ARMED]
    rest = [e for e in events if e.state is not EventState.ARMED]
    armed_items.sort(key=lambda e: (e.next_in is None, e.next_in or _FAR, e.id or 0))
    return [*armed_items, *rest]


def _row(event: Event) -> str:
    try:
        description = _description(event)
        next_item = _next_item(event)
    except UnreadableTrigger:
        description, next_item = UNREADABLE_LABEL, SCRIPT
    parts = [
        f"#{event.id}",
        _TYPE_LABEL.get(event.kind, str(event.kind)),
        description,
        str(event.state),
        f"próximo {next_item}",
    ]
    if event.text:
        parts.append(f"«{event.text}»")
    return SEPARATOR.join(parts)


def _description(event: Event) -> str:
    if isinstance(event.trigger, ReminderTrigger):
        return event_time.describe(event.trigger)
    if isinstance(event.trigger, FolderTrigger):
        return event.trigger.path
    return _WATCH_LABEL.get(event.kind, str(event.kind))


def _safe_description(event: Event) -> str:
    try:
        return _description(event)
    except UnreadableTrigger:
        return UNREADABLE_LABEL


def neutralized_description(event: Event) -> str:
    return neutralize(_safe_description(event), TEXT_LIMIT)


def _next_item(event: Event) -> str:
    if event.next_in is None:
        return SCRIPT
    tz = event_time.zone(event.trigger.zone) if isinstance(event.trigger, ReminderTrigger) else UTC
    return event.next_in.astimezone(tz).strftime("%H:%M %d/%m")
