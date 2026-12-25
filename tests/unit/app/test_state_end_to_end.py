from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import NamedTuple

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QObject, SignalInstance
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from proyecto_y.app import main as main_module
from proyecto_y.app.audio import NO_LOUDSPEAKER
from proyecto_y.app.bridge import Engine
from proyecto_y.app.composer import CONVERSATION_MODE
from proyecto_y.app.main_window import MainWindow
from proyecto_y.app.tray import Tray
from proyecto_y.domain.errors import AuthFailed
from proyecto_y.providers.fake import FakeProvider
from proyecto_y.state import Activity, Snapshot, tray_text
from unit.app.window_helpers import (
    FakeAudio,
    choose_provider,
    install_catalog,
    wait_voice,
    window_with_voice,
    with_conversation,
)
from unit.voice.doubles import WITH_VOICE_WITHOUT_MEMORY, FakeFactory, FakeSttEngine, FakeTtsEngine

DEADLINE = 15000

RESPONSE = ("Te lo cuento ", "ahora mismo")

REASONING = ("Pienso en ", "el café")

RESPONDING = "\u270e Respondiendo…"
THINKING = "\U0001f4ad Pensando…"
SPEAKING = "\U0001f50a Hablando"
COULD_NOT = "\u26a0 No se pudo responder"
VOICE_FAILURE = "\u26a0 Falló la voz"
HIDDEN = None

IDLE = "Proyecto Y"


def in_tray(line: str) -> str:
    return f"Proyecto Y — {line}"


class _SpyTray(Tray):
    def __init__(self, parent: QObject | None = None) -> None:
        self.received: list[Snapshot] = []
        self.tooltips: list[str] = []
        super().__init__(parent)

    def put_state(self, inst: Snapshot) -> None:
        super().put_state(inst)
        self.received.append(inst)
        self.tooltips.append(self.toolTip())


class Mounting(NamedTuple):
    engine: Engine
    window: MainWindow
    audio: FakeAudio
    tray: _SpyTray
    tts: FakeTtsEngine
    thinker: FakeProvider
    lines: list[str | None]
    notified: list[Snapshot]
    before_failure: list[Callable[[], None]]


def _sees(window: MainWindow) -> str | None:
    line = window.status_line
    return line.full_text() if line.isVisibleTo(window) else HIDDEN


@pytest.fixture
def mounting(
    qtbot: QtBot,
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    without_missing_files: None,
) -> Iterator[Mounting]:
    tts = FakeTtsEngine()
    factory = FakeFactory(stt=FakeSttEngine(), tts=tts)
    config = tmp_path / "proveedores.toml"
    config.write_text(WITH_VOICE_WITHOUT_MEMORY, encoding="utf-8")
    engine = Engine(tmp_path / "t.db", config, engine_factory=factory)
    tray: _SpyTray | None = None
    try:
        with qtbot.waitSignal(engine.reasoning_checked, timeout=DEADLINE):
            engine.start_up()
        wait_voice(qtbot, engine)
        thinker = FakeProvider(
            name="pensador",
            reasons=True,
            reasoning=REASONING,
            deltas=RESPONSE,
            delta_delay=0.05,
        )
        broken = FakeProvider(name="roto", fail_with=AuthFailed("roto"))
        halfway = FakeProvider(name="halfway", deltas=["Hola. ", "Adiós. "], raise_after=1, delayed_closing=0.2)
        install_catalog(engine, {"pensador": thinker, "roto": broken, "halfway": halfway})

        before_failure: list[Callable[[], None]] = []

        def _before_failure(_conv_id: int, _error: object) -> None:
            for do in before_failure:
                do()

        engine.failure.connect(_before_failure)

        audio = FakeAudio()
        window = window_with_voice(qtbot, engine, audio)
        assert window.composer.current_mode() == CONVERSATION_MODE
        lines: list[str | None] = []
        notified: list[Snapshot] = []

        def _note(inst: Snapshot) -> None:
            notified.append(inst)
            lines.append(_sees(window))

        window.state_changed.connect(_note)

        monkeypatch.setattr(main_module, "Tray", _SpyTray)
        monkeypatch.setattr(qapp, "setQuitOnLastWindowClosed", lambda _value: None)
        armed = main_module._assemble_tray(qapp, engine, window)
        assert isinstance(armed, _SpyTray)
        tray = armed

        with_conversation(window)
        choose_provider(window, "pensador")
        button = window.composer.think_button
        assert button.isEnabled(), button.toolTip()
        button.setChecked(True)

        yield Mounting(engine, window, audio, tray, tts, thinker, lines, notified, before_failure)
    finally:
        if tray is not None:
            tray.hide()
            tray.deleteLater()
            QCoreApplication.sendPostedEvents(tray, QEvent.Type.DeferredDelete)
        engine.shut_down()


def _turn(qtbot: QtBot, m: Mounting, text: str, terminal: SignalInstance | None = None) -> None:
    m.window.composer.box.setPlainText(text)
    with qtbot.waitSignal(m.engine.is_finished if terminal is None else terminal, timeout=DEADLINE):
        m.window.composer.button.click()


def _a_single_source(m: Mounting) -> None:
    assert m.tray.received == [Snapshot(Activity.IDLE), *m.notified]
    assert m.tray.tooltips == [tray_text(i, "Proyecto Y") for i in m.tray.received]


def test_a_turn_with_voice_answers_thinks_speaks_and_silences(qtbot: QtBot, mounting: Mounting) -> None:
    m = mounting

    _turn(qtbot, m, "cuéntame algo")
    qtbot.waitUntil(lambda: SPEAKING in m.lines, timeout=DEADLINE)

    assert m.lines == [RESPONDING, THINKING, RESPONDING, HIDDEN, SPEAKING]
    with qtbot.waitSignal(m.window.player.empty, timeout=DEADLINE):
        for output in m.audio.egresses:
            output.play_all()

    assert m.lines == [RESPONDING, THINKING, RESPONDING, HIDDEN, SPEAKING, HIDDEN]
    assert m.tray.tooltips == [
        IDLE,
        in_tray(RESPONDING),
        in_tray(THINKING),
        in_tray(RESPONDING),
        IDLE,
        in_tray(SPEAKING),
        IDLE,
    ]
    _a_single_source(m)
    assert m.thinker.reason_per_call == [True]
    assert m.tts.sentences == ["".join(RESPONSE)], "una frase, dicha en Locutor.terminar"


def test_a_turn_that_failed_could_not_answer_until_the_next_send(qtbot: QtBot, mounting: Mounting) -> None:
    m = mounting
    choose_provider(m.window, "roto")

    _turn(qtbot, m, "hola", m.engine.failure)

    assert m.lines == [RESPONDING, COULD_NOT]
    with qtbot.waitSignal(m.engine.failure, timeout=DEADLINE):
        m.window.composer.box.setPlainText("otra vez")
        m.window.composer.button.click()
        assert m.lines == [RESPONDING, COULD_NOT, RESPONDING]

    assert m.lines == [RESPONDING, COULD_NOT, RESPONDING, COULD_NOT]
    assert m.tray.tooltips == [
        IDLE,
        in_tray(RESPONDING),
        in_tray(COULD_NOT),
        in_tray(RESPONDING),
        in_tray(COULD_NOT),
    ]
    _a_single_source(m)
    assert m.audio.egresses == [], "un turno fallido no lee nada"


def test_a_turn_that_fails_halts_the_remaining_sentence_to_be_spoken(qtbot: QtBot, mounting: Mounting) -> None:
    m = mounting
    retained = threading.Event()
    m.tts.slow = retained
    choose_provider(m.window, "halfway")
    try:
        _turn(qtbot, m, "hola", m.engine.failure)
        qtbot.waitUntil(lambda: m.tts.sentences == ["Hola."], timeout=DEADLINE)
    finally:
        retained.set()

    wiring = m.engine.services.voice
    assert wiring is not None
    probe = wiring.speak_executor.submit(lambda: None)
    qtbot.waitUntil(probe.done, timeout=DEADLINE)
    m.engine._on_engine(lambda: None)
    qtbot.wait(0)

    assert m.lines == [RESPONDING, COULD_NOT]
    assert m.tray.tooltips == [IDLE, in_tray(RESPONDING), in_tray(COULD_NOT)]
    _a_single_source(m)
    assert m.window.player.speaking() is False, "nada llego a la cola del altavoz"
    assert m.audio.egresses == [], "ni se abrio el altavoz"
    assert m.tts.sentences == ["Hola."], "la segunda frase no se llego a pedir"


def test_a_sentence_synthesized_while_failure_arrives_also_does_not_sound(qtbot: QtBot, mounting: Mounting) -> None:
    m = mounting
    retained = threading.Event()
    m.tts.slow = retained
    wiring = m.engine.services.voice
    assert wiring is not None
    arrived: list[int] = []
    m.engine.audio_ready.connect(lambda conv_id, _chunk: arrived.append(conv_id))

    def release_and_wait_for_sentence() -> None:
        retained.set()
        wiring.speak_executor.submit(lambda: None).result(timeout=DEADLINE / 1000)
        m.engine._on_engine(lambda: None)

    m.before_failure.append(release_and_wait_for_sentence)
    choose_provider(m.window, "halfway")
    try:
        _turn(qtbot, m, "hola", m.engine.failure)
    finally:
        retained.set()
    conv = m.window.items.active_conversation()
    qtbot.waitUntil(lambda: arrived == [conv], timeout=DEADLINE)

    assert m.lines == [RESPONDING, COULD_NOT]
    assert m.tray.tooltips == [IDLE, in_tray(RESPONDING), in_tray(COULD_NOT)]
    _a_single_source(m)
    assert m.window.player.speaking() is False, "la frase no llego a la cola del altavoz"
    assert m.audio.egresses == [], "ni se abrio el altavoz"


def test_after_a_failed_turn_the_next_one_if_it_rings(qtbot: QtBot, mounting: Mounting) -> None:
    m = mounting
    choose_provider(m.window, "roto")
    _turn(qtbot, m, "hola", m.engine.failure)
    choose_provider(m.window, "pensador")
    assert m.window.composer.think_button.isChecked(), "«Pensar» sigue encendido"

    _turn(qtbot, m, "cuéntame algo")
    qtbot.waitUntil(lambda: SPEAKING in m.lines, timeout=DEADLINE)
    with qtbot.waitSignal(m.window.player.empty, timeout=DEADLINE):
        for output in m.audio.egresses:
            output.play_all()

    assert m.lines == [
        RESPONDING,
        COULD_NOT,
        RESPONDING,
        THINKING,
        RESPONDING,
        HIDDEN,
        SPEAKING,
        HIDDEN,
    ]
    _a_single_source(m)


def test_broken_loudspeaker_fails_voice_once_per_turn_without_speaking_ever(qtbot: QtBot, mounting: Mounting) -> None:
    m = mounting
    m.audio.output_factory.error = NO_LOUDSPEAKER
    failures: list[str] = []
    m.window.player.failure.connect(failures.append)
    a_turn = [RESPONDING, THINKING, RESPONDING, HIDDEN, VOICE_FAILURE]

    for turn in (1, 2):
        _turn(qtbot, m, "cuéntame algo")
        qtbot.waitUntil(lambda n=turn: len(failures) == n, timeout=DEADLINE)

        assert m.lines == a_turn * turn
        assert m.window.chat.toPlainText().count(NO_LOUDSPEAKER) == turn

    assert SPEAKING not in m.lines
    a_turn_in_tray = [
        in_tray(RESPONDING),
        in_tray(THINKING),
        in_tray(RESPONDING),
        IDLE,
        in_tray(VOICE_FAILURE),
    ]
    assert m.tray.tooltips == [IDLE, *a_turn_in_tray, *a_turn_in_tray]
    _a_single_source(m)
    assert m.tts.sentences == ["".join(RESPONSE)] * 2
