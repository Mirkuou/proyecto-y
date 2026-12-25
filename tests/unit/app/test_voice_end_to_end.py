from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot

from proyecto_y.app.bridge import Engine
from proyecto_y.app.composer import CONVERSATION_MODE, DICTATION_MODE, ComposerState
from proyecto_y.app.main_window import MainWindow
from proyecto_y.boundary.config import boundary_config
from proyecto_y.domain.streaming import DENIED_REASON
from proyecto_y.providers.catalog import ProviderCatalog
from proyecto_y.providers.fake import FakeProvider
from unit.app.window_helpers import (
    FakeAudio,
    engine_with_voice,
    install_reader,
    speak,
    wait_voice,
    window_with_voice,
    with_conversation,
)
from unit.voice.doubles import (
    BROKEN_VOICE,
    ONLY_LOCAL,
    WITH_REMOTE_VOICE,
    WITH_VOICE,
    WITH_VOICE_IN_DICTATION,
    FakeFactory,
    FakeSttEngine,
    FakeTtsEngine,
    pcm,
)

pytestmark = pytest.mark.usefixtures("without_missing_files")

SECONDS = 15000

WITH_REMOTE_STT = (
    ONLY_LOCAL
    + """
[voz]
stt = "openai"
"""
)

DNI = "12345678Z"

_VOICE_PREFIXES = ("voz-oir", "voz-hablar")


@contextmanager
def _engine(tmp_path: Path, factory: FakeFactory, toml: str = WITH_VOICE) -> Iterator[Engine]:
    engine = engine_with_voice(tmp_path, factory, toml)
    try:
        yield engine
    finally:
        engine.shut_down()


def _active_policy(engine: Engine, providers: dict[str, FakeProvider]) -> None:
    home = FakeProvider(name="casa", is_remote=False, deltas=["NO"])
    catalog = ProviderCatalog({"casa": home, **providers})
    config = boundary_config({"delegacion": {"modo": "activo"}})
    engine._on_engine(lambda: engine.services.use_catalog(catalog, config))


def _with_local_reader(engine: Engine, response: str) -> None:
    _active_policy(engine, {"lector": FakeProvider(name="lector", is_remote=False, deltas=[response])})


def _with_cloud(engine: Engine) -> FakeProvider:
    cloud = FakeProvider(name="nube", is_remote=True, deltas=["esto no deberia salir"])
    _active_policy(engine, {"nube": cloud})
    return cloud


def _choose(window: MainWindow, provider: str) -> None:
    index = window.composer.selector.findData(provider)
    assert index >= 0, f"el selector no ofrece {provider!r}"
    window.composer.selector.setCurrentIndex(index)


def _spending_rows(engine: Engine, conv: int) -> list[dict[str, object]]:
    return engine._on_engine(lambda: [dict(f) for f in engine.services._audit.for_conversation(conv)])


def _voice_threads() -> list[str]:
    return sorted(thread.name for thread in threading.enumerate() if thread.name.startswith(_VOICE_PREFIXES))


@pytest.fixture(autouse=True)
def _without_voice_threads() -> Iterator[None]:
    before = _voice_threads()
    yield
    boundary_limit = time.monotonic() + 5.0
    while _voice_threads() != before and time.monotonic() < boundary_limit:
        time.sleep(0.05)
    assert _voice_threads() == before, "quedan hilos de los ejecutores de voz vivos"


def test_speaking_in_conversation_reads_the_response_before_ending(qtbot: QtBot, tmp_path: Path) -> None:
    factory = FakeFactory(stt=FakeSttEngine(text="hola qué tal"), tts=FakeTtsEngine())
    with _engine(tmp_path, factory) as engine:
        wait_voice(qtbot, engine)
        install_reader(engine)
        audio = FakeAudio(pcm(1.0))
        window = window_with_voice(qtbot, engine, audio)
        with_conversation(window)
        _choose(window, "lector")
        events: list[str] = []
        engine.audio_ready.connect(lambda *_: events.append("audio"))
        engine.is_finished.connect(lambda *_: events.append("terminado"))

        window.composer.listening_started.emit()
        assert window.composer.state() is ComposerState.IS_LISTENING
        assert audio.entry.started == 1, "el clip se graba de verdad"
        with qtbot.waitSignal(engine.is_finished, timeout=SECONDS):
            window.composer.listening_finished.emit()

        text = window.chat.toPlainText()
        assert "hola qué tal" in text
        assert "Hola." in text and "Adiós." in text
        assert events.index("audio") < events.index("terminado"), "la lectura no espera al final"
        qtbot.waitUntil(lambda: audio.written() > 0, timeout=SECONDS)
        assert factory.fake_tts is not None and factory.fake_tts.sentences == ["Hola.", "Adiós."]


def test_stop_halfway_through_reading_silences_the_loudspeaker_and_the_queue(qtbot: QtBot, tmp_path: Path) -> None:
    sentences = ["Uno. ", "Dos. ", "Tres. ", "Cuatro. ", "Cinco. "]
    factory = FakeFactory(stt=FakeSttEngine(text="cuenta hasta cinco"), tts=FakeTtsEngine())
    with _engine(tmp_path, factory) as engine:
        wait_voice(qtbot, engine)
        install_reader(engine, sentences, delta_delay=0.5, delayed_closing=5.0)
        audio = FakeAudio(pcm(1.0))
        window = window_with_voice(qtbot, engine, audio)
        with_conversation(window)
        _choose(window, "lector")

        speak(window)
        qtbot.waitUntil(lambda: audio.written() > 0, timeout=SECONDS)
        assert window.composer.state() is ComposerState.SENDING
        assert window.composer.button.text() == "Parar"
        (output,) = audio.egresses
        written_before = len(output.written)

        with qtbot.waitSignal(engine.cancelled, timeout=SECONDS):
            window.composer.button.click()

        assert output.silent is True
        assert factory.fake_tts is not None
        said_things = list(factory.fake_tts.sentences)
        assert len(said_things) < len(sentences), "quedaban frases por decir cuando se paro"

        qtbot.waitUntil(lambda: not engine.busy(), timeout=SECONDS)
        wiring = engine.services.voice
        assert wiring is not None
        probe = wiring.speak_executor.submit(lambda: None)
        qtbot.waitUntil(probe.done, timeout=SECONDS)
        engine._on_engine(lambda: None)
        qtbot.wait(0)

        assert len(output.written) == written_before, "callado no sale ni un byte mas"
        assert factory.fake_tts.sentences == said_things, "la cola del Locutor no sigue produciendo"
        assert window.player.speaking() is False, "nada volvio a la cola del altavoz"


def test_speaking_in_dictation_falls_into_the_box_and_does_not_play_anything(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = FakeFactory(stt=FakeSttEngine(text="haz una lista de la compra"), tts=FakeTtsEngine())
    with _engine(tmp_path, factory, WITH_VOICE_IN_DICTATION) as engine:
        wait_voice(qtbot, engine)
        install_reader(engine)
        audio = FakeAudio(pcm(1.0))
        window = window_with_voice(qtbot, engine, audio)
        with_conversation(window)
        assert window.composer.current_mode() == DICTATION_MODE, "el modo sale del TOML"
        sent_items: list[str] = []
        monkeypatch.setattr(engine, "send", lambda *a, **k: sent_items.append("enviar"))

        with qtbot.waitSignal(engine.transcribed, timeout=SECONDS):
            speak(window)

        box = window.composer.box
        assert box.toPlainText() == "haz una lista de la compra"
        assert box.textCursor().position() == len("haz una lista de la compra")
        assert sent_items == []
        assert factory.fake_tts is not None and factory.fake_tts.sentences == []
        assert audio.egresses == [], "en dictado no se abre ni la salida"


def test_silence_shuts_reading_without_switching_mode(qtbot: QtBot, tmp_path: Path) -> None:
    factory = FakeFactory(stt=FakeSttEngine(text="hola qué tal"), tts=FakeTtsEngine())
    with _engine(tmp_path, factory) as engine:
        wait_voice(qtbot, engine)
        install_reader(engine)
        audio = FakeAudio(pcm(1.0))
        window = window_with_voice(qtbot, engine, audio)
        with_conversation(window)
        _choose(window, "lector")
        window.composer.mute_button.setChecked(True)

        with qtbot.waitSignal(engine.is_finished, timeout=SECONDS):
            speak(window)

        assert window.composer.current_mode() == CONVERSATION_MODE, "el modo no se toca"
        assert "hola qué tal" in window.chat.toPlainText(), "el turno se envia igual"
        assert "Hola." in window.chat.toPlainText()
        assert factory.fake_tts is not None and factory.fake_tts.sentences == []
        assert audio.egresses == [], "ni se llega a abrir el altavoz"


def test_a_clip_with_remote_stt_leaves_spending_row_line_and_lists_the_boundary_for_it(
    qtbot: QtBot, tmp_path: Path
) -> None:
    stt = FakeSttEngine(text="hola qué tal", is_remote=True, cost=0.001, identifier="openai-stt:x")
    factory = FakeFactory(stt=stt, tts=FakeTtsEngine())
    with _engine(tmp_path, factory, WITH_REMOTE_STT) as engine:
        wait_voice(qtbot, engine)
        install_reader(engine)
        audio = FakeAudio(pcm(4.2))
        window = window_with_voice(qtbot, engine, audio)
        conv = with_conversation(window)
        _choose(window, "lector")

        with qtbot.waitSignal(engine.is_finished, timeout=SECONDS):
            speak(window)

        (row,) = engine.boundary_rows()
        assert row["conv_id"] == conv
        assert row["destino"] == "openai"
        assert row["disparador"] == "voz:transcribir"
        assert row["marcas"] == "audio"
        assert row["decision"] == "enviado"
        assert row["extracto"] == "🎤 4,2 s"

        (spending,) = _spending_rows(engine, conv)
        assert spending["proveedor"] == "openai"
        assert spending["modelo"] == "openai-stt:x"
        assert spending["resumen"] == "🎤 4,2 s"
        assert engine.spending(conv) == pytest.approx(0.001)

        text = window.chat.toPlainText()
        assert "🎤 ⇗ Salió del equipo → openai · 4,2 s · 0,001 $ · sesión 0,001 $" in text
        assert text.index("Salió del equipo") < text.index("hola qué tal")

        window.boundary_button.click()
        assert window.boundary.table.rowCount() == 1
        assert window.boundary.table.item(0, 2).text() == "openai"
        assert window.boundary.table.item(0, 3).text() == "voz:transcribir"
        assert window.boundary.table.item(0, 4).text() == "audio"
        assert window.boundary.table.item(0, 5).text() == "enviado (sin preguntar)"
        assert "🎤 4,2 s" in window.boundary.detail_of(0)
        window.boundary.close()


def test_dni_in_answer_read_by_remote_opens_dialog_and_not_synthesized(qtbot: QtBot, tmp_path: Path) -> None:
    tts = FakeTtsEngine(is_remote=True, cost=0.002, identifier="openai-tts:x")
    factory = FakeFactory(stt=FakeSttEngine(), tts=tts)
    with _engine(tmp_path, factory, WITH_REMOTE_VOICE) as engine:
        wait_voice(qtbot, engine)
        _with_local_reader(engine, response=f"Tu DNI es {DNI}. Y ya está. ")
        audio = FakeAudio()
        window = window_with_voice(qtbot, engine, audio)
        conv = with_conversation(window)
        _choose(window, "lector")

        window.composer.box.setPlainText("dime mi dni")
        with qtbot.waitSignal(engine.requested_confirmation, timeout=SECONDS) as requested:
            window.composer.button.click()

        assert requested.args[0] == conv
        assert window._boundary_dialog is not None
        _conversation_dialog, dialog = window._boundary_dialog
        assert dialog.isVisible()
        assert "openai" in dialog.windowTitle()
        assert tts.sentences == [], "nada se sintetiza mientras se pregunta"

        with qtbot.waitSignal(engine.is_finished, timeout=SECONDS):
            dialog.local_button.click()

        assert tts.sentences == [], "denegada la lectura, el motor no recibe ni una frase"
        assert audio.egresses == [], "y no se abre el altavoz"
        assert DENIED_REASON in window.chat.toPlainText()
        assert "🔊 Frontera: no se envió → openai" in window.chat.toPlainText()
        rows = [f for f in engine.boundary_rows() if f["disparador"] == "voz:hablar"]
        assert len(rows) == 1
        assert rows[0]["decision"] == "local", "el usuario eligio quedarse en local"
        assert _spending_rows(engine, conv) == []


def test_dictated_dni_with_remote_destination_opens_dialog_just_like_written(qtbot: QtBot, tmp_path: Path) -> None:
    sentence = f"mi dni es {DNI}"
    factory = FakeFactory(stt=FakeSttEngine(text=sentence), tts=FakeTtsEngine())
    with _engine(tmp_path, factory) as engine:
        wait_voice(qtbot, engine)
        cloud = _with_cloud(engine)
        audio = FakeAudio(pcm(1.0))
        window = window_with_voice(qtbot, engine, audio)
        conv = with_conversation(window)
        _choose(window, "nube")
        assert window.composer.current_mode() == CONVERSATION_MODE

        with qtbot.waitSignal(engine.requested_confirmation, timeout=SECONDS) as speaking:
            speak(window)

        assert window._boundary_dialog is not None
        _conv, dialog = window._boundary_dialog
        assert dialog.isVisible()
        spoken_marks = [mark.kind for mark in speaking.args[1].marks]
        assert spoken_marks == ["dni"]
        with qtbot.waitSignal(engine.is_finished, timeout=SECONDS):
            dialog.local_button.click()

        with_conversation(window)
        window.composer.box.setPlainText(sentence)
        with qtbot.waitSignal(engine.requested_confirmation, timeout=SECONDS) as writing:
            window.composer.button.click()

        written_marks = [mark.kind for mark in writing.args[1].marks]
        assert written_marks == spoken_marks
        assert writing.args[1].destination == speaking.args[1].destination == "nube"
        assert window._boundary_dialog is not None
        _conv_2, dialog_2 = window._boundary_dialog
        with qtbot.waitSignal(engine.is_finished, timeout=SECONDS):
            dialog_2.local_button.click()

        rows = engine.boundary_rows()
        assert [f["destino"] for f in rows] == ["nube", "nube"]
        assert {f["decision"] for f in rows} == {"local"}
        assert [f["marcas"] for f in rows] == ["dni", "dni"]
        assert not any(f["marcas"] == "audio" for f in rows)
        assert cloud.calls == 0, "las dos veces se paro antes de salir"
        assert engine.history(conv)[0].plain_text() == sentence


def test_with_voice_section_broken_window_opens_and_says_it(qtbot: QtBot, tmp_path: Path) -> None:
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())
    with _engine(tmp_path, factory, BROKEN_VOICE) as engine:
        window = window_with_voice(qtbot, engine, FakeAudio())

        assert window.isEnabled()
        assert window.notice.isVisible() or window.notice.text()
        assert "[voz] stt" in window.notice.text()
        assert "grabadora" in window.notice.text()
        assert window.composer.isEnabled() is False
        available, reason = engine.voice_available()
        assert available is False
        assert window.composer.microphone_button.toolTip() == reason
        assert factory.calls == [], "con el TOML roto no se construye ningun motor"


def test_close_the_window_does_not_leave_live_threads_or_an_extra_byte_of_sound(qtbot: QtBot, tmp_path: Path) -> None:
    factory = FakeFactory(stt=FakeSttEngine(text="hola qué tal"), tts=FakeTtsEngine())
    previous_threads = threading.active_count()
    with _engine(tmp_path, factory) as engine:
        wait_voice(qtbot, engine)
        install_reader(engine)
        audio = FakeAudio(pcm(1.0))
        window = window_with_voice(qtbot, engine, audio)
        with_conversation(window)
        _choose(window, "lector")
        with qtbot.waitSignal(engine.is_finished, timeout=SECONDS):
            speak(window)
        qtbot.waitUntil(lambda: audio.written() > 0, timeout=SECONDS)
        (output,) = audio.egresses
        written = len(output.written)

        window.close()

        assert output.silent is True
        assert audio.entry.stops >= 1, "la Grabadora suelta el aparato"
        qtbot.waitUntil(lambda: threading.active_count() <= previous_threads + 1, timeout=SECONDS)
        qtbot.wait(200)
        assert len(output.written) == written


def _click_hold(window: MainWindow) -> None:
    window.composer.microphone_button.setDown(True)
    window.composer.listening_started.emit()
    assert window.composer.state() is ComposerState.IS_LISTENING


def _decisions(path: Path) -> list[tuple[object, ...]]:
    conn = sqlite3.connect(path)
    try:
        rows = conn.execute("SELECT destino, disparador, decision FROM decisiones_frontera")
        return rows.fetchall()
    finally:
        conn.close()


def test_close_with_the_microphone_pressed_does_not_send_the_clip_to_any_site(qtbot: QtBot, tmp_path: Path) -> None:
    stt = FakeSttEngine(text="esto no tenía que salir", is_remote=True, cost=0.001)
    factory = FakeFactory(stt=stt, tts=FakeTtsEngine())
    with _engine(tmp_path, factory, WITH_REMOTE_STT) as engine:
        wait_voice(qtbot, engine)
        install_reader(engine)
        window = window_with_voice(qtbot, engine, FakeAudio(pcm(4.2)))
        with_conversation(window)
        _click_hold(window)

        window.close()

        assert stt.audios == [], "el clip no puede llegar al motor de oír"
    assert _decisions(tmp_path / "t.db") == []


def test_exit_with_microphone_pressed_does_not_send_clip(qtbot: QtBot, tmp_path: Path) -> None:
    stt = FakeSttEngine(text="esto no tenía que salir", is_remote=True, cost=0.001)
    factory = FakeFactory(stt=stt, tts=FakeTtsEngine())
    with _engine(tmp_path, factory, WITH_REMOTE_STT) as engine:
        wait_voice(qtbot, engine)
        install_reader(engine)
        window = window_with_voice(qtbot, engine, FakeAudio(pcm(4.2)), has_tray=True)
        with_conversation(window)
        _click_hold(window)

        window.exit_app()

        assert stt.audios == [], "el clip no puede llegar al motor de oír"
    assert _decisions(tmp_path / "t.db") == []


def test_the_base_remains_usable_after_closing_with_voice_speaking(qtbot: QtBot, tmp_path: Path) -> None:
    factory = FakeFactory(stt=FakeSttEngine(text="hola qué tal"), tts=FakeTtsEngine())
    with _engine(tmp_path, factory) as engine:
        wait_voice(qtbot, engine)
        install_reader(engine)
        window = window_with_voice(qtbot, engine, FakeAudio(pcm(1.0)))
        with_conversation(window)
        _choose(window, "lector")
        with qtbot.waitSignal(engine.is_finished, timeout=SECONDS):
            speak(window)

        window.close()

    conn = sqlite3.connect(tmp_path / "t.db")
    try:
        rows = conn.execute("SELECT rol, contenido FROM mensajes ORDER BY id").fetchall()
    finally:
        conn.close()
    assert len(rows) == 2
    assert "hola qué tal" in rows[0][1]
    assert "Hola." in rows[1][1]
