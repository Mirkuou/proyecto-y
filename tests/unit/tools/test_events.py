import ast
import sqlite3
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from proyecto_y.config.permissions import PermissionsConfig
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
from proyecto_y.domain.streaming import CancelToken
from proyecto_y.events import event_time
from proyecto_y.events.event_time import UnreadableTrigger
from proyecto_y.permissions.guardian import (
    Guardian,
    PermissionConfirmer,
    PermissionDecision,
    PermissionRequest,
    PermissionResponse,
)
from proyecto_y.storage.db import open_db
from proyecto_y.storage.repositories import ConversationRepository, EventsRepository
from proyecto_y.tools import events as event_module
from proyecto_y.tools.events import (
    ALWAYS_NEEDED_RESULT,
    CANCEL_NAME,
    ENERGY_DESCRIPTION,
    FOLDERS_LIMIT,
    FOLDERS_LIMIT_RESULT,
    LIST_EVENTS_NAME,
    NO_BASE_RESULT,
    NO_DATABASE_REASON,
    NO_ID_RESULT,
    NO_PATH_RESULT,
    NO_REPETITION_RESULT,
    NO_TEXT_RESULT,
    NO_WHEN_RESULT,
    NOT_A_FOLDER_RESULT,
    SCHEDULE_NAME,
    SCRIPT,
    TEXT_LIMIT,
    UNEXPECTED_FAILURE_RESULT,
    USB_DESCRIPTION,
    WATCH_NAME,
    CancelEvent,
    EventAction,
    ListEvents,
    ScheduleReminder,
    WatchRequest,
)
from proyecto_y.tools.files import LOCAL_ONLY_TOOLS, ReadFile

ZONE = "America/Lima"

NOW = datetime(2026, 9, 1, 12, 0, tzinfo=UTC)


class FakeConfirmer:
    def __init__(self, response: PermissionResponse) -> None:
        self.response = response
        self.requests: list[tuple[int, PermissionRequest]] = []

    async def __call__(self, conv_id: int, request: PermissionRequest) -> PermissionResponse:
        self.requests.append((conv_id, request))
        return self.response


def _always_allow() -> FakeConfirmer:
    return FakeConfirmer(PermissionResponse(PermissionDecision.ALWAYS))


def _allow_once() -> FakeConfirmer:
    return FakeConfirmer(PermissionResponse(PermissionDecision.ONE_TIME))


def _deny() -> FakeConfirmer:
    return FakeConfirmer(PermissionResponse(PermissionDecision.DENY))


class Workshop:
    def __init__(self, root: Path, conn: sqlite3.Connection) -> None:
        self.root = root
        self.profile = root / "perfil"
        self.appdata = self.profile / "AppData" / "Roaming"
        self.local = self.profile / "AppData" / "Local"
        self.work = root / "trabajo"
        self.outside = root / "fuera"
        for folder in (self.profile, self.appdata, self.local, self.work, self.outside):
            folder.mkdir(parents=True, exist_ok=True)
        self.conn = conn
        self.repo = EventsRepository(conn)
        self.conv = ConversationRepository(conn).create("charla")
        self.another_conv = ConversationRepository(conn).create("otra")
        self.changes = 0

    def now(self) -> datetime:
        return NOW

    def on_change(self) -> None:
        self.changes += 1

    def folder(self, relative: str) -> Path:
        destination = self.root / relative
        destination.mkdir(parents=True, exist_ok=True)
        return destination

    def file(self, relative: str, content: str = "hola") -> Path:
        destination = self.root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8", newline="")
        return destination

    def guardian(
        self,
        *,
        folders: Iterable[Path | str] = (),
        confirmer: PermissionConfirmer | None = None,
        seconds: float = 5.0,
    ) -> Guardian:
        return Guardian(
            PermissionsConfig(
                folders=tuple(str(c) for c in folders),
                denied_folders=(),
                override_protected=(),
            ),
            confirmer=confirmer,
            seconds=seconds,
        )

    def schedule(self, **kwargs: object) -> ScheduleReminder:
        return self._bound_item(ScheduleReminder, **kwargs)

    def watch(self, **kwargs: object) -> WatchRequest:
        return self._bound_item(WatchRequest, **kwargs)

    def list_(self, **kwargs: object) -> ListEvents:
        return self._bound_item(ListEvents, **kwargs)

    def cancel(self, **kwargs: object) -> CancelEvent:
        return self._bound_item(CancelEvent, **kwargs)

    def _bound_item(self, category: type, **kwargs: object) -> object:
        guardian = kwargs.pop("guardian", None) or self.guardian()
        repo = self.repo if kwargs.pop("con_base", True) else None
        tool = category(
            repo,
            guardian,
            now=self.now,
            on_change=self.on_change,
        )
        return tool.for_(self.conv)

    def create(
        self,
        trigger: object,
        *,
        kind: EventType,
        state: EventState = EventState.ARMED,
        text: str = "",
        next_in: datetime | None = None,
        conv_id: int | None = None,
    ) -> int:
        return self.repo.create(
            Event(
                id=None,
                conv_id=self.conv if conv_id is None else conv_id,
                kind=kind,
                trigger=trigger,  # type: ignore[arg-type]
                text=text,
                state=state,
                created_at=NOW,
                next_in=next_in,
                last_firing=None,
            )
        )

    def events(self) -> list[Event]:
        return self.repo.list_()


@pytest.fixture
def workshop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Workshop:
    created = Workshop(tmp_path, open_db(tmp_path / "eventos.db"))
    monkeypatch.setenv("USERPROFILE", str(created.profile))
    monkeypatch.setenv("APPDATA", str(created.appdata))
    monkeypatch.setenv("LOCALAPPDATA", str(created.local))
    monkeypatch.setattr(event_time, "system_zone", lambda: ZONE)
    return created


async def _run(tool: object, **arguments: object) -> str:
    return await tool.run(arguments, CancelToken())  # type: ignore[attr-defined]


async def test_the_echo_of_a_reminder_is_letter_by_letter(workshop: Workshop) -> None:
    tool = workshop.schedule()
    output = await _run(tool, cuando_local="2026-09-03T09:00", texto="tomar la medicación")
    assert output == ("Programado (#1): jueves 3 de septiembre, 09:00 (America/Lima), una vez — «tomar la medicación»")
    assert tool.last == EventAction(
        tool=SCHEDULE_NAME,
        description="(#1) jueves 3 de septiembre, 09:00 (America/Lima), una vez",
        detail="tomar la medicación",
        reason="",
    )
    (event,) = workshop.events()
    assert event.kind is EventType.REMINDER
    assert event.state is EventState.ARMED
    assert event.conv_id == workshop.conv
    assert event.text == "tomar la medicación"
    assert event.trigger == ReminderTrigger(
        local_datetime="2026-09-03T09:00", zone=ZONE, repetition=Repetition.ONE_TIME
    )
    assert event.next_in == datetime(2026, 9, 3, 14, 0, tzinfo=UTC)
    assert workshop.changes == 1


async def test_a_daily_reminder_echoes_its_repetition(workshop: Workshop) -> None:
    output = await _run(
        workshop.schedule(),
        cuando_local="2026-09-03T09:00",
        texto="estirar",
        repeticion="diario",
    )
    assert output == "Programado (#1): cada día a las 09:00 (America/Lima) — «estirar»"


async def test_weekly_reminder_echoes_its_days(workshop: Workshop) -> None:
    output = await _run(
        workshop.schedule(),
        cuando_local="2026-09-03T09:00",
        texto="la basura",
        repeticion="semanal",
        dias_semana=[4, 1],
    )
    assert output == ("Programado (#1): cada lunes y jueves a las 09:00 (America/Lima) — «la basura»")
    (event,) = workshop.events()
    assert isinstance(event.trigger, ReminderTrigger)
    assert event.trigger.weekdays == (4, 1)


async def test_a_monthly_reminder_echoes_its_day(workshop: Workshop) -> None:
    output = await _run(
        workshop.schedule(),
        cuando_local="2026-09-03T09:00",
        texto="el alquiler",
        repeticion="mensual",
        dia_mes=1,
    )
    assert output == ("Programado (#1): el día 1 de cada mes a las 09:00 (America/Lima) — «el alquiler»")


async def test_a_past_date_does_not_create_anything(workshop: Workshop) -> None:
    tool = workshop.schedule()
    output = await _run(tool, cuando_local="2026-08-30T09:00", texto="tarde")
    assert output == "La fecha y hora están en el pasado."
    assert tool.last is not None
    assert tool.last.reason == output
    assert workshop.events() == []
    assert workshop.changes == 0


async def test_a_date_more_than_one_year_ago_does_not_create_anything(workshop: Workshop) -> None:
    output = await _run(workshop.schedule(), cuando_local="2028-01-01T09:00", texto="lejos")
    assert "días vista" in output
    assert workshop.events() == []


async def test_an_iso_date_that_is_not_valid_creates_nothing(workshop: Workshop) -> None:
    output = await _run(workshop.schedule(), cuando_local="mañana a las nueve", texto="x")
    assert "ISO 8601" in output
    assert workshop.events() == []


async def test_no_when_local_no_reminder_exists(workshop: Workshop) -> None:
    output = await _run(workshop.schedule(), texto="x")
    assert output == NO_WHEN_RESULT
    assert workshop.events() == []


async def test_no_text_no_reminder(workshop: Workshop) -> None:
    output = await _run(workshop.schedule(), cuando_local="2026-09-03T09:00", texto="   ")
    assert output == NO_TEXT_RESULT
    assert workshop.events() == []


async def test_an_unknown_repeat_creates_nothing(workshop: Workshop) -> None:
    output = await _run(
        workshop.schedule(),
        cuando_local="2026-09-03T09:00",
        texto="x",
        repeticion="cada dos horas",
    )
    assert "repetición" in output
    assert workshop.events() == []


async def test_a_null_repeat_does_not_teach_python_none(workshop: Workshop) -> None:
    output = await _run(workshop.schedule(), cuando_local="2026-09-03T09:00", texto="x", repeticion=None)
    assert output == NO_REPETITION_RESULT
    assert "None" not in output
    assert workshop.events() == []


async def test_repetition_is_normalized_as_type(workshop: Workshop) -> None:
    output = await _run(workshop.schedule(), cuando_local="2026-09-03T09:00", texto="x", repeticion=" DIARIO ")
    assert output.startswith("Programado")
    (event,) = workshop.events()
    assert isinstance(event.trigger, ReminderTrigger)
    assert event.trigger.repetition is Repetition.DAILY


async def test_a_weekly_without_days_creates_nothing(workshop: Workshop) -> None:
    output = await _run(workshop.schedule(), cuando_local="2026-09-03T09:00", texto="x", repeticion="semanal")
    assert "dias_semana" in output
    assert workshop.events() == []


@pytest.mark.parametrize("days", [[0], [8], ["lunes"], [True], "1"])
async def test_impossible_week_days_create_nothing(workshop: Workshop, days: object) -> None:
    output = await _run(
        workshop.schedule(),
        cuando_local="2026-09-03T09:00",
        texto="x",
        repeticion="semanal",
        dias_semana=days,
    )
    assert "1-7" in output
    assert workshop.events() == []


@pytest.mark.parametrize("day", [0, 32, "1", None])
async def test_a_monthly_without_valid_day_does_not_create_anything(workshop: Workshop, day: object) -> None:
    output = await _run(
        workshop.schedule(),
        cuando_local="2026-09-03T09:00",
        texto="x",
        repeticion="mensual",
        dia_mes=day,
    )
    assert "dia_mes" in output
    assert workshop.events() == []


async def test_once_ignores_extra_weekdays_and_month_days(workshop: Workshop) -> None:
    await _run(
        workshop.schedule(),
        cuando_local="2026-09-03T09:00",
        texto="x",
        dias_semana=[1, 2],
        dia_mes=15,
    )
    (event,) = workshop.events()
    assert isinstance(event.trigger, ReminderTrigger)
    assert event.trigger.weekdays == ()
    assert event.trigger.month_day is None


async def test_a_journal_ignores_extra_weekdays_and_day_of_month(workshop: Workshop) -> None:
    await _run(
        workshop.schedule(),
        cuando_local="2026-09-03T09:00",
        texto="x",
        repeticion="diario",
        dias_semana=[3],
        dia_mes=20,
    )
    (event,) = workshop.events()
    assert isinstance(event.trigger, ReminderTrigger)
    assert event.trigger.weekdays == ()
    assert event.trigger.month_day is None


async def test_hostile_text_is_neutralized_before_saving(workshop: Workshop) -> None:
    hostile = "avisar\u202e" + "\U000e0041" * 3 + "\u200b de la cita"
    output = await _run(workshop.schedule(), cuando_local="2026-09-03T09:00", texto=hostile)
    (event,) = workshop.events()
    assert event.text == "avisar de la cita"
    assert "\u202e" not in event.text
    assert "\u202e" not in output


async def test_text_is_truncated_at_the_limit(workshop: Workshop) -> None:
    await _run(workshop.schedule(), cuando_local="2026-09-03T09:00", texto="x" * 400)
    (event,) = workshop.events()
    assert len(event.text) == TEXT_LIMIT
    assert event.text.endswith("…")


async def test_a_trigger_that_cannot_be_scheduled_does_not_break_the_turn(
    workshop: Workshop, monkeypatch: pytest.MonkeyPatch
) -> None:
    def explodes(*args: object, **kwargs: object) -> datetime:
        raise UnreadableTrigger("no se pudo calcular")

    monkeypatch.setattr(event_time, "next_item", explodes)
    output = await _run(workshop.schedule(), cuando_local="2026-09-03T09:00", texto="x")
    assert "no se pudo calcular" in output
    assert workshop.events() == []


async def test_a_allowlisted_folder_is_watched_without_dialog(workshop: Workshop) -> None:
    target = workshop.folder("trabajo/descargas")
    confirmer = _always_allow()
    tool = workshop.watch(guardian=workshop.guardian(folders=[workshop.work], confirmer=confirmer))
    output = await _run(tool, tipo="carpeta", ruta=str(target))
    assert output == f"Vigilando (#1): {target}"
    assert confirmer.requests == []
    (event,) = workshop.events()
    assert event.kind is EventType.FOLDER
    assert event.trigger == FolderTrigger(path=str(target))
    assert event.next_in is None
    assert tool.last == EventAction(tool=WATCH_NAME, description=f"(#1) {target}", detail="", reason="")
    assert workshop.changes == 1


async def test_allow_also_in_dialog(workshop: Workshop) -> None:
    target = workshop.folder("fuera/descargas")
    confirmer = _always_allow()
    tool = workshop.watch(guardian=workshop.guardian(confirmer=confirmer))
    output = await _run(tool, tipo="carpeta", ruta=str(target))
    assert output == f"Vigilando (#1): {target}"
    assert len(confirmer.requests) == 1
    _conv, request = confirmer.requests[0]
    assert request.tool == WATCH_NAME
    assert len(workshop.events()) == 1


async def test_allowed_folder_only_this_time_is_not_watched(workshop: Workshop) -> None:
    target = workshop.folder("fuera/descargas")
    tool = workshop.watch(guardian=workshop.guardian(confirmer=_allow_once()))
    output = await _run(tool, tipo="carpeta", ruta=str(target))
    assert output == ALWAYS_NEEDED_RESULT.format(path=target)
    assert output == (f"Para vigilar «{target}» hace falta «Permitir siempre»; vuelve a pedirlo y elige esa opción.")
    assert workshop.events() == []
    assert workshop.changes == 0


async def test_denied_folder_is_not_watched(workshop: Workshop) -> None:
    target = workshop.folder("fuera/descargas")
    tool = workshop.watch(guardian=workshop.guardian(confirmer=_deny()))
    output = await _run(tool, tipo="carpeta", ruta=str(target))
    assert output.startswith(f"No se vigila «{target}»: ")
    assert "denegaste" in output
    assert workshop.events() == []


async def test_a_hostile_path_that_does_not_resolve_is_neutralized_in_the_description(
    workshop: Workshop,
) -> None:
    hostile = str(workshop.work / "avisar") + "\u202e" + "\u200b" + "carpeta"
    tool = workshop.watch()
    await _run(tool, tipo="carpeta", ruta=hostile)
    assert tool.last is not None
    assert "\u202e" not in tool.last.description
    assert "\u200b" not in tool.last.description
    assert workshop.events() == []


async def test_a_denylist_folder_is_not_watched(workshop: Workshop) -> None:
    target = workshop.folder("perfil/AppData/Roaming/Microsoft/Protect")
    tool = workshop.watch(guardian=workshop.guardian(folders=[workshop.profile], confirmer=_always_allow()))
    output = await _run(tool, tipo="carpeta", ruta=str(target))
    assert "protegido siempre" in output
    assert workshop.events() == []


async def test_do_not_watch_same_folder_twice(workshop: Workshop) -> None:
    target = workshop.folder("trabajo/descargas")
    guardian = workshop.guardian(folders=[workshop.work], confirmer=_always_allow())
    await _run(workshop.watch(guardian=guardian), tipo="carpeta", ruta=str(target))
    output = await _run(workshop.watch(guardian=guardian), tipo="carpeta", ruta=str(target))
    assert output == f"Ya se vigila «{target}»."
    assert len(workshop.events()) == 1


async def test_a_muted_folder_is_also_detected_as_duplicate(workshop: Workshop) -> None:
    target = workshop.folder("trabajo/descargas")
    workshop.create(
        FolderTrigger(path=str(target)),
        kind=EventType.FOLDER,
        state=EventState.MUTED,
    )
    guardian = workshop.guardian(folders=[workshop.work], confirmer=_always_allow())
    output = await _run(workshop.watch(guardian=guardian), tipo="carpeta", ruta=str(target))
    assert output == f"Ya se vigila «{target}»."
    assert len(workshop.events()) == 1


async def test_cancelled_folder_can_be_watched_again(workshop: Workshop) -> None:
    target = workshop.folder("trabajo/descargas")
    guardian = workshop.guardian(folders=[workshop.work], confirmer=_always_allow())
    workshop.create(
        FolderTrigger(path=str(target)),
        kind=EventType.FOLDER,
        state=EventState.CANCELLED,
    )
    output = await _run(workshop.watch(guardian=guardian), tipo="carpeta", ruta=str(target))
    assert output == f"Vigilando (#2): {target}"


async def test_eight_folder_limit_does_not_open_dialog(workshop: Workshop) -> None:
    for number in range(FOLDERS_LIMIT):
        workshop.create(FolderTrigger(path=f"C:\\v{number}"), kind=EventType.FOLDER)
    target = workshop.folder("fuera/descargas")
    confirmer = _always_allow()
    tool = workshop.watch(guardian=workshop.guardian(confirmer=confirmer))
    output = await _run(tool, tipo="carpeta", ruta=str(target))
    assert output == FOLDERS_LIMIT_RESULT
    assert confirmer.requests == [], "no se pide un permiso que no se va a poder usar"
    assert len(workshop.events()) == FOLDERS_LIMIT


async def test_the_folder_limit_counts_silenced_folders_as_well(workshop: Workshop) -> None:
    for number in range(FOLDERS_LIMIT):
        workshop.create(
            FolderTrigger(path=f"C:\\s{number}"),
            kind=EventType.FOLDER,
            state=EventState.MUTED,
        )
    target = workshop.folder("fuera/descargas")
    confirmer = _always_allow()
    tool = workshop.watch(guardian=workshop.guardian(confirmer=confirmer))
    output = await _run(tool, tipo="carpeta", ruta=str(target))
    assert output == FOLDERS_LIMIT_RESULT
    assert confirmer.requests == [], "no se pide un permiso que no se va a poder usar"


async def test_watching_a_folder_without_path(workshop: Workshop) -> None:
    output = await _run(workshop.watch(), tipo="carpeta")
    assert output == NO_PATH_RESULT
    assert workshop.events() == []


async def test_watching_folder_type_on_file_does_not_watch_it(workshop: Workshop) -> None:
    target = workshop.file("trabajo/notas.txt")
    tool = workshop.watch(guardian=workshop.guardian(folders=[workshop.work]))
    output = await _run(tool, tipo="carpeta", ruta=str(target))
    assert output == NOT_A_FOLDER_RESULT.format(path=target)
    assert output == f"«{target}» no es una carpeta: se vigilan carpetas, no ficheros."
    assert workshop.events() == []
    assert tool.last is not None
    assert tool.last.reason == "no es una carpeta"


async def test_watching_usb_requests_own_dialogue(workshop: Workshop) -> None:
    confirmer = _always_allow()
    tool = workshop.watch(guardian=workshop.guardian(confirmer=confirmer))
    output = await _run(tool, tipo="usb")
    assert output == f"Vigilando (#1): {USB_DESCRIPTION}"
    conv_id, request = confirmer.requests[0]
    assert conv_id == workshop.conv
    assert request.tool == WATCH_NAME
    assert request.folder == USB_DESCRIPTION
    assert request.files == ()
    (event,) = workshop.events()
    assert event.kind is EventType.USB
    assert event.trigger == UsbTrigger()


async def test_watching_energy_creates_its_trigger(workshop: Workshop) -> None:
    tool = workshop.watch(guardian=workshop.guardian(confirmer=_always_allow()))
    output = await _run(tool, tipo="energia")
    assert output == f"Vigilando (#1): {ENERGY_DESCRIPTION}"
    (event,) = workshop.events()
    assert event.kind is EventType.ENERGY
    assert event.trigger == EnergyTrigger()


async def test_a_denied_usb_watch_does_not_create_a_row(workshop: Workshop) -> None:
    tool = workshop.watch(guardian=workshop.guardian(confirmer=_deny()))
    output = await _run(tool, tipo="usb")
    assert output.startswith(f"No se vigila «{USB_DESCRIPTION}»: ")
    assert workshop.events() == []
    assert workshop.changes == 0


async def test_an_energy_watch_without_any_authorizer_does_not_create_a_row(
    workshop: Workshop,
) -> None:
    tool = workshop.watch(guardian=workshop.guardian(confirmer=None))
    output = await _run(tool, tipo="energia")
    assert "No se vigila" in output
    assert workshop.events() == []


async def test_do_not_watch_usb_twice(workshop: Workshop) -> None:
    confirmer = _always_allow()
    guardian = workshop.guardian(confirmer=confirmer)
    workshop.create(UsbTrigger(), kind=EventType.USB)
    output = await _run(workshop.watch(guardian=guardian), tipo="usb")
    assert output == f"Ya se vigila «{USB_DESCRIPTION}»."
    assert confirmer.requests == []
    assert len(workshop.events()) == 1


async def test_a_silenced_usb_also_counts_as_duplicate(workshop: Workshop) -> None:
    confirmer = _always_allow()
    guardian = workshop.guardian(confirmer=confirmer)
    workshop.create(UsbTrigger(), kind=EventType.USB, state=EventState.MUTED)
    output = await _run(workshop.watch(guardian=guardian), tipo="usb")
    assert output == f"Ya se vigila «{USB_DESCRIPTION}»."
    assert confirmer.requests == []
    assert len(workshop.events()) == 1


async def test_an_unknown_type_does_not_watch_anything(workshop: Workshop) -> None:
    output = await _run(workshop.watch(), tipo="red")
    assert "carpeta" in output and "usb" in output
    assert workshop.events() == []


async def test_surveillance_text_is_also_neutralized(workshop: Workshop) -> None:
    target = workshop.folder("trabajo/descargas")
    guardian = workshop.guardian(folders=[workshop.work], confirmer=_always_allow())
    await _run(
        workshop.watch(guardian=guardian),
        tipo="carpeta",
        ruta=str(target),
        texto="la\u202efactura",
    )
    (event,) = workshop.events()
    assert event.text == "lafactura"


async def test_no_events_table_says_it_all(workshop: Workshop) -> None:
    tool = workshop.list_()
    output = await _run(tool)
    assert output == "No hay eventos."
    assert tool.last == EventAction(tool=LIST_EVENTS_NAME, description="0 eventos", detail="", reason="")
    assert workshop.changes == 0


async def test_the_table_lists_armed_items_first_and_next(workshop: Workshop) -> None:
    workshop.create(
        ReminderTrigger("2026-09-05T09:00", ZONE, Repetition.ONE_TIME),
        kind=EventType.REMINDER,
        text="el dentista",
        next_in=datetime(2026, 9, 5, 14, 0, tzinfo=UTC),
    )
    workshop.create(
        ReminderTrigger("2026-09-03T09:00", ZONE, Repetition.ONE_TIME),
        kind=EventType.REMINDER,
        text="la medicación",
        next_in=datetime(2026, 9, 3, 14, 0, tzinfo=UTC),
    )
    workshop.create(FolderTrigger(path="C:\\Descargas"), kind=EventType.FOLDER)
    workshop.create(UsbTrigger(), kind=EventType.USB, state=EventState.CANCELLED)

    tool = workshop.list_()
    output = await _run(tool)
    assert output == "\n".join(
        (
            "#2 · recordatorio · jueves 3 de septiembre, 09:00 (America/Lima), una vez"
            " · armado · próximo 09:00 03/09 · «la medicación»",
            "#1 · recordatorio · sábado 5 de septiembre, 09:00 (America/Lima), una vez"
            " · armado · próximo 09:00 05/09 · «el dentista»",
            "#3 · carpeta · C:\\Descargas · armado · próximo —",
            "#4 · USB · USB · cancelado · próximo —",
        )
    )
    assert tool.last is not None
    assert tool.last.description == "4 eventos"


async def test_row_that_cannot_be_described_shows_as_unreadable(workshop: Workshop) -> None:
    workshop.create(
        ReminderTrigger("2026-09-05T09:00", "Marte/Olimpo", Repetition.ONE_TIME),
        kind=EventType.REMINDER,
        text="quien sabe",
        next_in=datetime(2026, 9, 5, 14, 0, tzinfo=UTC),
    )
    output = await _run(workshop.list_())
    assert output == "#1 · recordatorio · (ilegible) · armado · próximo — · «quien sabe»"


async def test_rows_never_read_are_counted_separately(workshop: Workshop) -> None:
    workshop.create(FolderTrigger(path="C:\\Descargas"), kind=EventType.FOLDER)
    broken = workshop.create(UsbTrigger(), kind=EventType.USB)
    workshop.conn.execute("UPDATE eventos SET disparador = '{' WHERE id = ?", (broken,))
    output = await _run(workshop.list_())
    assert output == "\n".join(
        (
            "#1 · carpeta · C:\\Descargas · armado · próximo —",
            f"(ilegibles: {broken})",
        )
    )


async def test_a_single_event_is_counted_in_singular(workshop: Workshop) -> None:
    workshop.create(FolderTrigger(path="C:\\Descargas"), kind=EventType.FOLDER)
    tool = workshop.list_()
    await _run(tool)
    assert tool.last is not None
    assert tool.last.description == "1 evento"


async def test_canceling_an_armed_state_cancels_and_echoes_it(workshop: Workshop) -> None:
    identifier = workshop.create(
        ReminderTrigger("2026-09-03T09:00", ZONE, Repetition.ONE_TIME),
        kind=EventType.REMINDER,
        text="la medicación",
        next_in=datetime(2026, 9, 3, 14, 0, tzinfo=UTC),
    )
    tool = workshop.cancel()
    output = await _run(tool, id=identifier)
    assert output == ("Cancelado (#1): jueves 3 de septiembre, 09:00 (America/Lima), una vez")
    assert workshop.repo.get(identifier) is not None
    event = workshop.repo.get(identifier)
    assert event is not None and event.state is EventState.CANCELLED
    assert tool.last == EventAction(
        tool=CANCEL_NAME,
        description="(#1) jueves 3 de septiembre, 09:00 (America/Lima), una vez",
        detail="",
        reason="",
    )
    assert workshop.changes == 1


async def test_canceling_a_muted_one_also_counts(workshop: Workshop) -> None:
    identifier = workshop.create(
        FolderTrigger(path="C:\\Descargas"),
        kind=EventType.FOLDER,
        state=EventState.MUTED,
    )
    output = await _run(workshop.cancel(), id=identifier)
    assert output == "Cancelado (#1): C:\\Descargas"


async def test_cancel_already_fired_does_not_change_anything(workshop: Workshop) -> None:
    identifier = workshop.create(
        FolderTrigger(path="C:\\Descargas"),
        kind=EventType.FOLDER,
        state=EventState.FIRED,
    )
    output = await _run(workshop.cancel(), id=identifier)
    assert output == "El evento #1 ya está disparado: no hay nada que cancelar."
    event = workshop.repo.get(identifier)
    assert event is not None and event.state is EventState.FIRED
    assert workshop.changes == 0


async def test_cancel_a_nonexistent_number(workshop: Workshop) -> None:
    tool = workshop.cancel()
    output = await _run(tool, id=42)
    assert output == "No hay ningún evento con el número 42."
    assert tool.last is not None
    assert tool.last.description == "(#42)"
    assert workshop.changes == 0


async def test_event_from_another_conversation_can_be_cancelled(workshop: Workshop) -> None:
    identifier = workshop.create(
        FolderTrigger(path="C:\\Descargas"),
        kind=EventType.FOLDER,
        conv_id=workshop.another_conv,
    )
    output = await _run(workshop.cancel(), id=identifier)
    assert output == "Cancelado (#1): C:\\Descargas"


@pytest.mark.parametrize("value", [None, "1", 1.5, True])
async def test_cancel_without_a_real_number(workshop: Workshop, value: object) -> None:
    arguments = {} if value is None else {"id": value}
    output = await _run(workshop.cancel(), **arguments)
    assert output == NO_ID_RESULT


@pytest.mark.parametrize("identifier", [0, -1, -(2**63) - 1, 2**63, 2**64])
async def test_cancel_with_out_of_range_id_does_not_blow_up(workshop: Workshop, identifier: int) -> None:
    output = await _run(workshop.cancel(), id=identifier)
    assert output == NO_ID_RESULT
    assert workshop.changes == 0


@pytest.mark.parametrize(
    ("which", "arguments"),
    [
        ("schedule", {"cuando_local": "2026-09-03T09:00", "texto": "x"}),
        ("watch", {"tipo": "usb"}),
        ("list_", {}),
        ("cancel", {"id": 1}),
    ],
)
async def test_no_events_blows_up(workshop: Workshop, which: str, arguments: dict[str, object]) -> None:
    tool = getattr(workshop, which)(con_base=False)
    output = await _run(tool, **arguments)
    assert output == NO_BASE_RESULT
    assert tool.last is not None
    assert tool.last.reason == NO_DATABASE_REASON
    assert workshop.changes == 0


async def test_an_event_that_blows_up_does_not_kill_the_turn(workshop: Workshop) -> None:
    def breaks() -> None:
        raise RuntimeError("el planificador ya esta cerrado")

    tool = ScheduleReminder(workshop.repo, workshop.guardian(), now=workshop.now, on_change=breaks).for_(workshop.conv)
    output = await _run(tool, cuando_local="2026-09-03T09:00", texto="tomar la medicación")
    assert output.startswith("Programado (#1): ")
    assert tool.last is not None
    assert tool.last.reason == ""
    (event,) = workshop.events()
    assert event.state is EventState.ARMED


async def test_an_unexpected_action_leaves_last_with_a_denied_outcome(
    workshop: Workshop, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = workshop.schedule()

    async def explodes(*args: object, **kwargs: object) -> tuple[str, str, str, str]:
        raise RuntimeError("un bug futuro cualquiera")

    monkeypatch.setattr(type(tool), "_act", explodes)
    output = await _run(tool, cuando_local="2026-09-03T09:00", texto="x")
    assert output == UNEXPECTED_FAILURE_RESULT
    assert tool.last is not None
    assert tool.last.reason == UNEXPECTED_FAILURE_RESULT
    assert tool.last.description == ""
    assert workshop.events() == []


async def test_registering_to_the_turn_does_not_notify_the_guardian(workshop: Workshop) -> None:
    notices: list[int] = []
    guardian = workshop.guardian()
    guardian.new_turn = lambda conv_id: notices.append(conv_id)  # type: ignore[method-assign]
    ScheduleReminder(workshop.repo, guardian).for_(7)
    WatchRequest(workshop.repo, guardian).for_(7)
    assert notices == []


async def test_two_event_tools_do_not_remove_file_coalescence(
    workshop: Workshop,
) -> None:
    one = workshop.file("fuera/notas/uno.txt")
    two = workshop.file("fuera/notas/dos.txt")
    confirmer = _allow_once()
    guardian = workshop.guardian(confirmer=confirmer)
    read = ReadFile(guardian).for_(workshop.conv)
    await read.run({"ruta": str(one)}, CancelToken())
    assert len(confirmer.requests) == 1

    ScheduleReminder(workshop.repo, guardian).for_(workshop.conv)
    ListEvents(workshop.repo, guardian).for_(workshop.conv)

    await read.run({"ruta": str(two)}, CancelToken())
    assert len(confirmer.requests) == 1, "la coalescencia de los permisos sigue en pie"


SOURCE = Path(event_module.__file__).read_text(encoding="utf-8")
TREE = ast.parse(SOURCE, filename=event_module.__file__)


def test_exec_lives_alone_in_base() -> None:
    definitions = [
        category.name
        for category in ast.walk(TREE)
        if isinstance(category, ast.ClassDef)
        for node in category.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == "run"
    ]
    assert definitions == ["_EventsTool"]


def _execute_from_base() -> ast.FunctionDef | ast.AsyncFunctionDef:
    for category in ast.walk(TREE):
        if not isinstance(category, ast.ClassDef) or category.name != "_EventsTool":
            continue
        for node in category.body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == "run":
                return node
    raise AssertionError("_HerramientaDeEventos ya no define `ejecutar`")


def test_last_is_cleared_before_acting() -> None:
    run = _execute_from_base()
    resets = [
        node.lineno
        for node in ast.walk(run)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and node.value.value is None
        and any(
            isinstance(destination, ast.Attribute)
            and destination.attr == "last"
            and isinstance(destination.value, ast.Name)
            and destination.value.id == "self"
            for destination in node.targets
        )
    ]
    calls = [
        node.lineno
        for node in ast.walk(run)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "_act"
    ]
    assert len(resets) == 1, "el reset de `ultima` tiene que estar, y una sola vez"
    assert calls, "`ejecutar` ya no llama a `_actuar`"
    assert resets[0] < min(calls), "`self.ultima = None` va ANTES de `_actuar`"


def test_the_four_names_are_not_seen_by_a_remote() -> None:
    assert {
        SCHEDULE_NAME,
        WATCH_NAME,
        LIST_EVENTS_NAME,
        CANCEL_NAME,
    } <= LOCAL_ONLY_TOOLS


def test_each_tool_declares_its_spec(workshop: Workshop) -> None:
    names = {
        category(None, workshop.guardian()).spec().name
        for category in (ScheduleReminder, WatchRequest, ListEvents, CancelEvent)
    }
    assert names == {
        SCHEDULE_NAME,
        WATCH_NAME,
        LIST_EVENTS_NAME,
        CANCEL_NAME,
    }


def test_script_is_always_the_same() -> None:
    assert SCRIPT == "—"
