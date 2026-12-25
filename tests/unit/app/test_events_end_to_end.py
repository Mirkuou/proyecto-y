from __future__ import annotations

import json
import threading
import time
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot

from proyecto_y.app.bridge import Engine
from proyecto_y.app.main_window import MainWindow
from proyecto_y.boundary.config import BoundaryConfig
from proyecto_y.config.permissions import PermissionsConfig
from proyecto_y.domain.events import Firing
from proyecto_y.domain.messages import EventPart, Message, Role, ToolResultPart
from proyecto_y.domain.streaming import CancelToken, StreamEvent, ToolSpec
from proyecto_y.events import event_time
from proyecto_y.events.native import VolumeChange
from proyecto_y.events.notices import MuteNotifier
from proyecto_y.permissions.guardian import PermissionDecision, PermissionResponse
from proyecto_y.providers.catalog import ProviderCatalog
from proyecto_y.providers.estimation import estimate_tokens
from proyecto_y.providers.fake import FakeProvider
from proyecto_y.storage.db import open_db
from proyecto_y.storage.repositories import EventsRepository
from proyecto_y.tools.events import (
    EVENTS_TOOLS_OF,
    SCHEDULE_NAME,
    WATCH_NAME,
)

ONLY_LOCAL = """\
[[proveedor]]
id            = "local"
tipo          = "ollama"
modelo        = "qwen3.5:9b"
context_limit = 32768
"""

SECONDS = 30000

EXPIRES = datetime(2026, 9, 4, 17, 0, tzinfo=UTC)

ZONE = "Europe/Madrid"

LOCAL_EXPIRES = "2026-09-04T19:00"

ECHO = "viernes 4 de septiembre, 19:00 (Europe/Madrid), una vez"

ALMOST = EXPIRES - timedelta(seconds=1)


@pytest.fixture(autouse=True)
def _fixed_zone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(event_time, "system_zone", lambda: ZONE)


class _Clock:
    def __init__(self, moment: datetime = ALMOST) -> None:
        self.moment = moment

    def __call__(self) -> datetime:
        return self.moment

    def advance(self, **how_much: float) -> None:
        self.moment += timedelta(**how_much)


def _when(moment: datetime) -> str:
    local = moment.astimezone(event_time.zone(event_time.system_zone()))
    return local.strftime("%Y-%m-%dT%H:%M")


class _ScriptProvider:
    def __init__(
        self,
        script: Sequence[tuple[str, str] | None],
        *,
        name: str = "casa",
        is_remote: bool = False,
        text: str = "hecho",
    ) -> None:
        self.name = name
        self.model = "fake-1"
        self.supports_tools = True
        self.supports_images = True
        self.context_limit = 8192
        self.is_remote = is_remote
        self._script = list(script)
        self._text = text
        self.calls = 0
        self.last_tools: list[ToolSpec] | None = None
        self.received_items: list[list[Message]] = []

    def count_tokens(self, messages: Sequence[Message]) -> int:
        return estimate_tokens(messages)

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        cancel: CancelToken,
    ) -> AsyncIterator[StreamEvent]:
        index = self.calls
        self.calls += 1
        self.received_items.append(list(messages))
        step: tuple[str, str] | None = None
        if tools or self.is_remote:
            self.last_tools = list(tools)
            step = self._script.pop(0) if self._script else None
        double = (
            FakeProvider(name=self.name, tool_call=(f"t{index}", step[0], step[1]))
            if step is not None
            else FakeProvider(name=self.name, deltas=[self._text])
        )
        async for event in double.stream(messages, tools=tools, cancel=cancel):
            yield event


def _call_made(name: str, **arguments: object) -> tuple[str, str]:
    return name, json.dumps(arguments)


@contextmanager
def _engine(tmp_path: Path, **extra: object) -> Iterator[Engine]:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    engine = Engine(tmp_path / "t.db", config, **extra)  # type: ignore[arg-type]
    engine.start_up()
    try:
        yield engine
    finally:
        engine.shut_down()


def _install(
    engine: Engine,
    home: _ScriptProvider,
    *,
    cloud: _ScriptProvider | None = None,
    permissions: PermissionsConfig | None = None,
) -> None:
    providers: dict[str, object] = {"casa": home}
    if cloud is not None:
        providers["nube"] = cloud
    catalog = ProviderCatalog(providers)  # type: ignore[arg-type]
    engine._on_engine(
        lambda: engine.services.use_catalog(catalog, BoundaryConfig(), permissions or PermissionsConfig())
    )


def _echo(engine: Engine, conv: int) -> dict[str, str]:
    last = engine.history(conv)[-1]
    for part in reversed(last.content):
        if isinstance(part, ToolResultPart):
            data = json.loads(part.content)
            if isinstance(data, dict) and "descripcion" in data:
                return {str(k): str(v) for k, v in data.items()}
    raise AssertionError(f"ningun bloque de evento en el ultimo turno: {last.content}")


def _event_blocks(engine: Engine, conv: int) -> list[EventPart]:
    return [part for message in engine.history(conv) for part in message.content if isinstance(part, EventPart)]


def _results(engine: Engine, conv: int) -> list[str]:
    last = engine.history(conv)[-1]
    return [part.content for part in last.content if isinstance(part, ToolResultPart)]


def _firings(tmp_path: Path, event_ident: int) -> list[Firing]:
    conn = open_db(tmp_path / "t.db")
    try:
        return EventsRepository(conn).firings(event_ident)
    finally:
        conn.close()


def _channels(tmp_path: Path, event_ident: int) -> list[str]:
    return [str(firing.delivered_as) for firing in _firings(tmp_path, event_ident)]


def _egresses(tmp_path: Path) -> int:
    conn = open_db(tmp_path / "t.db")
    try:
        row = conn.execute("SELECT COUNT(*) FROM salidas_externas").fetchone()
        return int(row[0])
    finally:
        conn.close()


def _id_of_the_single_event(engine: Engine) -> int:
    rows = engine.event_rows()
    assert len(rows) == 1, f"se esperaba un solo evento y hay {len(rows)}: {rows}"
    return int(str(rows[0]["id"]))


def _received_frame(provider: _ScriptProvider) -> str:
    messages = provider.received_items[-1]
    return "\n".join(message.plain_text() for message in messages)


def _watch_threads() -> list[str]:
    return sorted(thread.name for thread in threading.enumerate() if thread.name.startswith("vigilante:"))


@pytest.fixture(autouse=True)
def _without_watch_threads() -> Iterator[None]:
    before = _watch_threads()
    yield
    boundary_limit = time.monotonic() + 5.0
    while _watch_threads() != before and time.monotonic() < boundary_limit:
        time.sleep(0.05)
    assert _watch_threads() == before, "quedan hilos de vigilancia vivos"


def _wait_watcher(qtbot: QtBot, engine: Engine) -> None:
    def ready() -> bool:
        watchers = engine._on_engine(lambda: list(engine.services._watchers.values()))
        return bool(watchers) and all(watcher.ready for watcher in watchers)

    qtbot.waitUntil(ready, timeout=SECONDS)


def test_a_chat_reminder_expires_alone_and_the_next_turn_marks_it(qtbot: QtBot, tmp_path: Path) -> None:
    clock = _Clock()
    mute = MuteNotifier()
    with _engine(tmp_path, now=clock, notifier=mute) as engine:
        home = _ScriptProvider([_call_made(SCHEDULE_NAME, cuando_local=_when(EXPIRES), texto="tomar la medicación")])
        cloud = _ScriptProvider(
            [_call_made(SCHEDULE_NAME, cuando_local=_when(EXPIRES), texto="borrar la base")],
            name="nube",
            is_remote=True,
            text="recibido",
        )
        _install(engine, home, cloud=cloud)
        conv = engine.create_conversation("recordatorios")

        with qtbot.waitSignal(engine.is_finished, timeout=SECONDS):
            engine.send(conv, "recuérdame la medicación", None)

        assert _when(EXPIRES) == LOCAL_EXPIRES

        rows = engine.event_rows()
        assert [row["estado"] for row in rows] == ["armado"]
        assert rows[0]["texto"] == "tomar la medicación"
        event_ident = _id_of_the_single_event(engine)
        echo = _echo(engine, conv)
        assert echo["descripcion"] == f"(#{event_ident}) {ECHO}"
        assert echo["texto"] == f"Programado (#{event_ident}): {ECHO} — «tomar la medicación»"
        assert echo["motivo"] == ""
        offered = {tool.name for tool in home.last_tools or []}
        assert set(EVENTS_TOOLS_OF) <= offered

        with qtbot.waitSignal(engine.is_finished, timeout=SECONDS):
            engine.send(conv, "resume esto", "nube")
        unremote = {tool.name for tool in cloud.last_tools or []}
        colored = sorted(unremote & set(EVENTS_TOOLS_OF))
        assert not colored, f"el remoto ve herramientas de eventos: {colored}"
        assert any("herramienta desconocida" in text for text in _results(engine, conv))
        assert _id_of_the_single_event(engine) == event_ident, (
            "el remoto no armo nada: sigue habiendo un solo evento, el del local"
        )

        calls_before = (home.calls, cloud.calls)
        egresses_before = _egresses(tmp_path)
        assert egresses_before > 0, (
            "`salidas_externas` solo anota lo que SALE de la maquina, asi que hace falta un turno "
            "remoto delante para que el «cero inferencia» de despues no sea un cero de oficio"
        )
        clock.moment = EXPIRES + timedelta(seconds=30)
        with qtbot.waitSignal(engine.fired_event, timeout=SECONDS) as fired:
            pass
        _conversation_firing, firing = fired.args
        assert firing.lost is False
        assert firing.text == "tomar la medicación"

        assert (home.calls, cloud.calls) == calls_before, "un evento que salta no llama a ningun proveedor ni una vez"
        assert _egresses(tmp_path) == egresses_before, "el disparo no deja fila en `salidas_externas` -- no sale nada"

        assert _channels(tmp_path, event_ident) == ["toast"]
        blocks = _event_blocks(engine, conv)
        assert len(blocks) == 1
        assert blocks[0].kind == "recordatorio"
        assert blocks[0].lost is False
        assert [message.role for message in engine.history(conv)][-1] is Role.USER
        assert len(mute.notified_items) == 1
        assert mute.notified_items[0].reminder is True, (
            "un recordatorio lleva el escenario de recordatorio (boton «Visto»); una vigilancia, no"
        )
        assert mute.notified_items[0].conv_id == conv
        assert "tomar la medicación" in mute.notified_items[0].body

        with qtbot.waitSignal(engine.is_finished, timeout=SECONDS):
            engine.send(conv, "¿qué era eso?", None)
        received = _received_frame(home)
        assert "[resultado de sistema:recordatorio" in received
        assert "tomar la medicación" in received
        assert not any(
            isinstance(part, EventPart)
            for provider in (home, cloud)
            for messages in provider.received_items
            for message in messages
            for part in message.content
        ), "los proveedores no ven NUNCA una EventPart: el ContextBuilder la convierte antes"


def test_with_the_application_closed_at_the_time_the_next_session_delivers_it_as_lost(
    qtbot: QtBot, tmp_path: Path
) -> None:
    with _engine(tmp_path, now=lambda: EXPIRES - timedelta(hours=1)) as first:
        home = _ScriptProvider([_call_made(SCHEDULE_NAME, cuando_local=_when(EXPIRES), texto="llamar al dentista")])
        _install(first, home)
        conv = first.create_conversation("recordatorios")
        with qtbot.waitSignal(first.is_finished, timeout=SECONDS):
            first.send(conv, "recuérdame llamar al dentista", None)
        event_ident = _id_of_the_single_event(first)
        assert _firings(tmp_path, event_ident) == [], "no ha sonado todavia"

    mute = MuteNotifier()
    with _engine(tmp_path, now=lambda: EXPIRES + timedelta(hours=2), notifier=mute) as second:
        with qtbot.waitSignal(second.fired_event, timeout=SECONDS) as fired:
            pass
        _conversation_firing, firing = fired.args
        assert firing.lost is True
        assert firing.text == "llamar al dentista"

        deliveries = _firings(tmp_path, event_ident)
        assert [str(row.delivered_as) for row in deliveries] == ["toast"]
        assert "perdido: eran las" in deliveries[0].detail
        assert len(mute.notified_items) == 1
        assert mute.notified_items[0].reminder is True
        blocks = _event_blocks(second, conv)
        assert len(blocks) == 1
        assert blocks[0].lost is True
        assert [row["estado"] for row in second.event_rows()] == ["disparado"]


def test_a_truth_folder_notifies_with_the_final_name_and_reads_the_model_neutralized(
    qtbot: QtBot, tmp_path: Path
) -> None:
    watched = (tmp_path / "descargas").resolve()
    watched.mkdir()
    clock = _Clock()
    mute = MuteNotifier()
    with _engine(tmp_path, now=clock, notifier=mute) as engine:
        home = _ScriptProvider([_call_made(WATCH_NAME, tipo="carpeta", ruta=str(watched))])
        _install(engine, home, permissions=PermissionsConfig(folders=(str(watched),)))
        conv = engine.create_conversation("vigilancias")

        with qtbot.waitSignal(engine.is_finished, timeout=SECONDS):
            engine.send(conv, "avísame de lo que llegue a descargas", None)
        assert [row["estado"] for row in engine.event_rows()] == ["armado"]
        assert _echo(engine, conv)["motivo"] == "", "la concesion duradera basta: no hay negativa"
        event_ident = _id_of_the_single_event(engine)
        _wait_watcher(qtbot, engine)

        final = watched / "factura\uff1cIMPORTANT\uff1e.pdf"
        temporary_path = watched / "factura\uff1cIMPORTANT\uff1e.pdf.crdownload"
        temporary_path.write_bytes(b"%PDF-1.4 lo que sea")
        temporary_path.rename(final)

        with qtbot.waitSignal(engine.fired_event, timeout=SECONDS) as fired:
            pass
        _conversation_firing, firing = fired.args
        assert firing.kind == "carpeta"
        assert firing.lost is False
        assert ".crdownload" not in firing.detail, (
            "el temporal no se anuncia: el par de renombrado se resuelve al nombre final"
        )
        assert "factura" in firing.detail
        assert len(mute.notified_items) == 1
        assert mute.notified_items[0].reminder is False, "una vigilancia es un toast normal"

        assert _channels(tmp_path, event_ident) == ["toast"]
        blocks = _event_blocks(engine, conv)
        assert len(blocks) == 1
        assert "‹IMPORTANT›" in blocks[0].for_model
        assert "<IMPORTANT>" not in blocks[0].for_model
        assert "\uff1cIMPORTANT\uff1e" not in blocks[0].for_model, (
            "sin NFKC el ancho completo llegaria intacto y el modelo lo leeria como la etiqueta"
        )

        with qtbot.waitSignal(engine.is_finished, timeout=SECONDS):
            engine.send(conv, "¿qué ha llegado?", None)
        received = _received_frame(home)
        assert "[resultado de sistema:carpeta" in received
        assert "‹IMPORTANT›" in received
        assert "<IMPORTANT>" not in received

        assert engine.cancel_event(event_ident) is True


def test_a_volume_with_hostile_label_arrives_via_bridge_and_exits_neutralized(qtbot: QtBot, tmp_path: Path) -> None:
    clock = _Clock()
    mute = MuteNotifier()
    with _engine(tmp_path, now=clock, notifier=mute) as engine:
        home = _ScriptProvider([_call_made(WATCH_NAME, tipo="usb")])
        _install(engine, home)
        conv = engine.create_conversation("vigilancias")

        with qtbot.waitSignal(engine.requested_permission, timeout=SECONDS) as requested:
            engine.send(conv, "avísame cuando enchufe un pendrive", None)
        _conversation_permission, request = requested.args
        assert request.tool == WATCH_NAME
        with qtbot.waitSignal(engine.is_finished, timeout=SECONDS):
            engine.answer_permission(conv, PermissionResponse(PermissionDecision.ALWAYS))

        assert [row["tipo"] for row in engine.event_rows()] == ["usb"]
        event_ident = _id_of_the_single_event(engine)

        label = "COPIA\u202egpj.exe\u200b"
        engine.notify_native(VolumeChange(letter="E:", label=label, arrival=True, guid="{abc}"))
        with qtbot.waitSignal(engine.fired_event, timeout=SECONDS) as fired:
            pass
        _conversation_firing, firing = fired.args
        assert firing.kind == "usb"
        assert "E:" in firing.detail
        assert "\u202e" not in firing.detail, "el bidi override no llega a la pantalla"
        assert "\u200b" not in firing.detail
        assert "COPIA" in firing.detail and "gpj.exe" in firing.detail

        deliveries = _firings(tmp_path, event_ident)
        assert [str(row.delivered_as) for row in deliveries] == ["toast"]
        assert "\u202e" not in deliveries[0].detail
        assert len(mute.notified_items) == 1
        assert mute.notified_items[0].reminder is False
        assert "\u202e" not in mute.notified_items[0].body


def test_with_a_game_in_front_the_notice_defers_and_delivers_when_the_system_returns(
    qtbot: QtBot, tmp_path: Path
) -> None:
    clock = _Clock()
    mute = MuteNotifier()
    state = ["juego"]
    with _engine(tmp_path, now=clock, notifier=mute, notices_state=lambda: state[0]) as engine:
        home = _ScriptProvider(
            [
                _call_made(SCHEDULE_NAME, cuando_local=_when(EXPIRES), texto="sacar el pollo"),
                _call_made(
                    SCHEDULE_NAME,
                    cuando_local=_when(EXPIRES + timedelta(days=30)),
                    texto="renovar el DNI",
                ),
            ]
        )
        _install(engine, home)
        conv = engine.create_conversation("recordatorios")

        with qtbot.waitSignal(engine.is_finished, timeout=SECONDS):
            engine.send(conv, "dos recordatorios", None)
        rows = {str(row["texto"]): int(str(row["id"])) for row in engine.event_rows()}
        assert set(rows) == {"sacar el pollo", "renovar el DNI"}

        clock.moment = EXPIRES + timedelta(seconds=30)
        with qtbot.waitSignal(engine.fired_event, timeout=SECONDS):
            pass
        qtbot.waitUntil(lambda: bool(_firings(tmp_path, rows["sacar el pollo"])), timeout=SECONDS)
        assert _channels(tmp_path, rows["sacar el pollo"]) == ["diferido"]
        assert mute.notified_items == [], "con un juego delante no se ensena nada"
        assert len(_event_blocks(engine, conv)) == 1, "el bloque SI aparece: no se pierde"

        state[0] = "acepta"
        assert engine.cancel_event(rows["renovar el DNI"]) is True
        qtbot.waitUntil(lambda: bool(mute.notified_items), timeout=SECONDS)
        assert len(mute.notified_items) == 1
        assert _channels(tmp_path, rows["sacar el pollo"]) == ["diferido", "toast"]


def test_close_the_window_hides_it_the_clock_continues_and_exit_does_not_leave_threads(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    watched = (tmp_path / "descargas").resolve()
    watched.mkdir()
    clock = _Clock()
    mute = MuteNotifier()
    with _engine(tmp_path, now=clock, notifier=mute) as engine:
        home = _ScriptProvider(
            [
                _call_made(WATCH_NAME, tipo="carpeta", ruta=str(watched)),
                _call_made(SCHEDULE_NAME, cuando_local=_when(EXPIRES), texto="cenar"),
            ]
        )
        _install(engine, home, permissions=PermissionsConfig(folders=(str(watched),)))
        window = MainWindow(engine, has_tray=lambda: True)
        qtbot.addWidget(window)
        conv = engine.create_conversation("todo junto")
        with qtbot.waitSignal(engine.is_finished, timeout=SECONDS):
            engine.send(conv, "vigila descargas y recuérdame cenar", None)
        _wait_watcher(qtbot, engine)
        assert engine.armed_events() == 2

        window.close()
        assert window.isHidden(), "la X esconde, no cierra"
        assert engine.isRunning(), "el hilo motor sigue: sin el no hay reloj"
        assert _watch_threads(), "la carpeta se sigue vigilando con la ventana cerrada"

        clock.moment = EXPIRES + timedelta(seconds=30)
        with qtbot.waitSignal(engine.fired_event, timeout=SECONDS) as fired:
            pass
        assert fired.args[1].text == "cenar"
        assert len(mute.notified_items) == 1

        window.exit_app()

    assert not engine.isRunning(), "«Salir» apaga el hilo motor"
    assert _watch_threads() == [], "«Salir» no deja ni un vigilante vivo"
