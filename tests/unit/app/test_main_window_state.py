from collections.abc import Callable
from typing import NamedTuple

import pytest
from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtWidgets import QDialog, QLabel
from pytestqt.qtbot import QtBot

from proyecto_y.app.audio import NO_LOUDSPEAKER, NO_MICROPHONE
from proyecto_y.app.bridge import Engine
from proyecto_y.app.composer import CONVERSATION_MODE, DICTATION_MODE
from proyecto_y.app.confirm_dialog import ConfirmDialog
from proyecto_y.app.main_window import MainWindow
from proyecto_y.app.mcp_permission_dialog import McpPermissionDialog
from proyecto_y.app.permission_dialog import PermissionDialog
from proyecto_y.app.tray import Tray
from proyecto_y.boundary.patterns import Mark
from proyecto_y.boundary.policy import ConfirmationRequest
from proyecto_y.domain.errors import ProviderUnavailable
from proyecto_y.domain.messages import ReasoningPart
from proyecto_y.domain.streaming import ConsultationDone, Done, Usage
from proyecto_y.mcp.client import McpTool
from proyecto_y.mcp.mcp_guardian import McpPermissionRequest
from proyecto_y.permissions.guardian import PermissionRequest
from proyecto_y.state import Activity, Snapshot, line_text_of, tray_text
from unit.app.window_helpers import (
    FakeAudio,
    chunk,
    speak,
    window_with_voice,
    with_conversation,
)
from unit.voice.doubles import pcm

IS_LISTENING = "\U0001f3a4 Escuchando"
TRANSCRIBING = "\u270d Transcribiendo…"
THINKING = "\U0001f4ad Pensando…"
RESPONDING = "\u270e Respondiendo…"
SPEAKING = "\U0001f50a Hablando"
WAITING = "\u23f3 Esperando tu confirmación"
COULD_NOT = "\u26a0 No se pudo responder"
VOICE_FAILURE = "\u26a0 Falló la voz"
HIDDEN = None


def consulting(destination: str) -> str:
    return f"\u21d7 Consultando a {destination}…"


DONE = Done(usage=Usage(input_tokens=1, output_tokens=1), stop_reason="end_turn")
REASONED = ReasoningPart("pienso en el café", 3.0)
DONE_ITEM = ConsultationDone(
    destination="nube",
    question="¿cuánto es 6 por 7?",
    response="42",
    input_tokens=120,
    output_tokens=8,
    usd_cost=0.0002,
)

REQUEST = ConfirmationRequest(
    destination="nube",
    marks=(
        Mark(
            kind="dni",
            hidden_datum="12345***Z",
            excerpt="…me pidio el 12345***Z para el alta…",
            reason="patron DNI (letra de control valida)",
            message_index=0,
        ),
    ),
    n_messages=2,
    estimated_tokens=120,
    message_time="14:32",
)
PERMISSION_REQUEST = PermissionRequest(
    tool="leer_fichero",
    folder=r"C:\notas",
    files=("notas.txt",),
    always_grantable=True,
)
MCP_PERMISSION_REQUEST = McpPermissionRequest(
    id="busqueda",
    resolved_command="npx -y @ejemplo/servidor",
    tools=(
        McpTool(
            name="buscar",
            title="Buscar en la web",
            description="Busca una consulta en la web.",
            input_schema={},
            annotations={},
        ),
    ),
    destructive=(),
    diff="",
)


def _window(
    qtbot: QtBot, engine: Engine, audio: FakeAudio | None = None, *, has_tray: bool = False
) -> tuple[MainWindow, list[str]]:
    window = window_with_voice(qtbot, engine, FakeAudio() if audio is None else audio, has_tray=has_tray)
    notices: list[str] = []
    window.state_changed.connect(lambda inst: notices.append(line_text_of(inst)))
    return window, notices


def _sees(window: MainWindow) -> str | None:
    line = window.status_line
    return line.full_text() if line.isVisibleTo(window) else HIDDEN


def _spy_send(monkeypatch: pytest.MonkeyPatch, engine: Engine) -> list[str]:
    sent_items: list[str] = []

    def _send(
        _conv_id: int,
        text: str,
        _provider_ident: str | None,
        *,
        consult: bool = False,
        think: bool = False,
    ) -> None:
        sent_items.append(text)

    monkeypatch.setattr(engine, "send", _send)
    return sent_items


def _spy_transcribe(monkeypatch: pytest.MonkeyPatch, engine: Engine) -> list[int]:
    requested_items: list[int] = []
    monkeypatch.setattr(engine, "transcribe", lambda conv, _audio, _mode: requested_items.append(conv))
    return requested_items


def _send(window: MainWindow, text: str = "hola") -> None:
    provider = window.composer.current_provider()
    assert provider is not None
    window.composer.sent.emit(text, provider)


def _until_street(qtbot: QtBot, window: MainWindow) -> None:
    qtbot.waitUntil(lambda: not window.player.speaking(), timeout=5000)


def test_plain_text_line_with_name_above_box(qtbot: QtBot, engine: Engine) -> None:
    window, notices = _window(qtbot, engine)

    line = window.status_line
    assert isinstance(line, QLabel)
    assert line.textFormat() == Qt.TextFormat.PlainText
    assert line.accessibleName() == "Estado del asistente"
    right_side = window.chat.parentWidget().layout()
    below = right_side.itemAt(right_side.indexOf(window.chat) + 1).layout()
    assert below.itemAt(0).layout().indexOf(line) >= 0
    assert below.itemAt(1).layout().indexOf(window.composer) >= 0
    assert _sees(window) is HIDDEN
    assert line.full_text() == ""
    assert window.current_state == Snapshot(Activity.IDLE)
    assert notices == []


def test_a_window_over_a_base_with_conversations_is_born_at_rest(qtbot: QtBot, engine: Engine) -> None:
    engine.create_conversation("de antes")

    window, _notices = _window(qtbot, engine)

    assert window.items.active_conversation() is not None
    assert window.current_state == Snapshot(Activity.IDLE)
    assert _sees(window) is HIDDEN


def test_changed_state_holds_what_line_already_shows(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy_send(monkeypatch, engine)
    window, _notices = _window(qtbot, engine)
    conv = with_conversation(window)
    seen: list[tuple[str, str | None]] = []
    window.state_changed.connect(lambda inst: seen.append((line_text_of(inst), _sees(window))))

    _send(window)
    engine.reasoning.emit(conv, "pienso")
    engine.failure.emit(conv, ProviderUnavailable("local", "sin respuesta"))
    engine.voice_failed.emit(conv, "la lectura falló")

    assert seen == [
        (RESPONDING, RESPONDING),
        (THINKING, THINKING),
        (COULD_NOT, COULD_NOT),
        (VOICE_FAILURE, VOICE_FAILURE),
    ]
    assert window.current_state == Snapshot(Activity.ERROR, "Falló la voz")


def test_click_microphone_listens(qtbot: QtBot, engine: Engine) -> None:
    window, notices = _window(qtbot, engine, FakeAudio(pcm(1.0)))
    with_conversation(window)

    window.composer.listening_started.emit()

    assert notices == [IS_LISTENING]
    assert _sees(window) == IS_LISTENING


def test_clicking_microphone_while_speaking_switches_to_listening_with_a_single_notice(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy_transcribe(monkeypatch, engine)
    audio = FakeAudio(pcm(1.0))
    window, notices = _window(qtbot, engine, audio)
    conv = with_conversation(window)
    window.player.enqueue(conv, chunk())
    qtbot.waitUntil(lambda: notices == [SPEAKING], timeout=5000)

    window.composer.listening_started.emit()

    assert notices == [SPEAKING, IS_LISTENING]
    assert audio.egresses[0].silent is True

    window.composer.listening_finished.emit()

    assert notices == [SPEAKING, IS_LISTENING, TRANSCRIBING]
    assert not window.player.speaking()


def test_releasing_with_a_clip_moves_to_transcribing_with_a_single_notice(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    requested_items = _spy_transcribe(monkeypatch, engine)
    window, notices = _window(qtbot, engine, FakeAudio(pcm(1.0)))
    conv = with_conversation(window)

    speak(window)

    assert requested_items == [conv]
    assert notices == [IS_LISTENING, TRANSCRIBING]
    assert _sees(window) == TRANSCRIBING


def test_releasing_too_short_clip_returns_to_rest(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    requested_items = _spy_transcribe(monkeypatch, engine)
    window, notices = _window(qtbot, engine, FakeAudio(pcm(0.2)))
    with_conversation(window)

    speak(window)

    assert requested_items == []
    assert notices == [IS_LISTENING, ""]
    assert _sees(window) is HIDDEN


def test_microphone_that_fails_halfway_ends_listening(qtbot: QtBot, engine: Engine) -> None:
    window, notices = _window(qtbot, engine, FakeAudio(pcm(1.0)))
    with_conversation(window)
    window.composer.listening_started.emit()

    window.recorder.failure.emit("Se perdió la señal del micrófono.")

    assert notices == [IS_LISTENING, ""]
    assert _sees(window) is HIDDEN


def test_microphone_that_never_opens_leaves_still_listening(qtbot: QtBot, engine: Engine) -> None:
    window, notices = _window(qtbot, engine, FakeAudio(names=()))
    with_conversation(window)

    window.composer.listening_started.emit()

    assert NO_MICROPHONE in window.chat.toPlainText()
    assert notices == [IS_LISTENING, ""]
    assert _sees(window) is HIDDEN


def test_hide_in_tray_with_microphone_pressed_ends_listening(qtbot: QtBot, engine: Engine) -> None:
    window, notices = _window(qtbot, engine, FakeAudio(pcm(1.0)), has_tray=True)
    with_conversation(window)
    window.composer.listening_started.emit()

    assert window.close() is False

    assert notices == [IS_LISTENING, ""]
    assert _sees(window) is HIDDEN


def test_in_dictation_end_of_clip_returns_to_rest(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy_transcribe(monkeypatch, engine)
    window, notices = _window(qtbot, engine, FakeAudio(pcm(1.0)))
    conv = with_conversation(window)
    window.composer.put_mode(DICTATION_MODE)
    speak(window)

    engine.transcribed.emit(conv, "hola", DICTATION_MODE)
    engine.transcription_finished.emit(conv)

    assert window.composer.box.toPlainText() == "hola"
    assert notices == [IS_LISTENING, TRANSCRIBING, ""]
    assert _sees(window) is HIDDEN


def test_in_conversation_send_occurs_with_clip_still_in_flight(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy_transcribe(monkeypatch, engine)
    sent_items = _spy_send(monkeypatch, engine)
    window, notices = _window(qtbot, engine, FakeAudio(pcm(1.0)))
    conv = with_conversation(window)
    speak(window)

    engine.transcribed.emit(conv, "hola", CONVERSATION_MODE)
    engine.transcription_finished.emit(conv)

    assert sent_items == ["hola"]
    assert notices == [IS_LISTENING, TRANSCRIBING, RESPONDING]


def test_two_flying_clips_until_the_second_ends(qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    requested_items = _spy_transcribe(monkeypatch, engine)
    audio = FakeAudio(clips=[pcm(1.0), pcm(1.0)])
    window, notices = _window(qtbot, engine, audio)
    conv = with_conversation(window)
    speak(window)
    speak(window)
    assert requested_items == [conv, conv]
    assert _sees(window) == TRANSCRIBING

    engine.transcription_finished.emit(conv)
    assert _sees(window) == TRANSCRIBING

    engine.transcription_finished.emit(conv)
    assert _sees(window) is HIDDEN
    assert notices == [IS_LISTENING, TRANSCRIBING, IS_LISTENING, TRANSCRIBING, ""]


def test_switch_conversation_with_floating_clip_does_not_stick_it(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy_transcribe(monkeypatch, engine)
    window, notices = _window(qtbot, engine, FakeAudio(pcm(1.0)))
    conv_a = with_conversation(window)
    conv_b = with_conversation(window)
    assert window.items.choose(conv_a)
    speak(window)
    assert window.items.choose(conv_b)
    assert _sees(window) == TRANSCRIBING

    engine.transcribed.emit(conv_a, "lo de antes", DICTATION_MODE)
    engine.transcription_finished.emit(conv_a)

    assert window.composer.box.toPlainText() == ""
    assert _sees(window) is HIDDEN
    assert notices == [IS_LISTENING, TRANSCRIBING, ""]


def test_with_engine_shutdown_clip_ends_in_failure_voice(qtbot: QtBot, engine: Engine) -> None:
    window, notices = _window(qtbot, engine, FakeAudio(pcm(1.0)))
    with_conversation(window)
    window.composer.listening_started.emit()
    engine.shut_down()

    window.composer.listening_finished.emit()

    assert notices == [IS_LISTENING, VOICE_FAILURE]
    assert _sees(window) == VOICE_FAILURE


def test_a_voice_failure_with_a_flying_clip_does_not_close_it(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy_transcribe(monkeypatch, engine)
    window, notices = _window(qtbot, engine, FakeAudio(pcm(1.0)))
    conv = with_conversation(window)
    speak(window)

    engine.voice_failed.emit(conv, "la lectura falló")
    assert _sees(window) == TRANSCRIBING

    engine.transcription_finished.emit(conv)
    assert _sees(window) == VOICE_FAILURE
    assert notices == [IS_LISTENING, TRANSCRIBING, VOICE_FAILURE]


def test_send_responds_and_finish_returns_to_idle(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent_items = _spy_send(monkeypatch, engine)
    window, notices = _window(qtbot, engine)
    conv = with_conversation(window)

    _send(window)
    assert sent_items == ["hola"]
    assert _sees(window) == RESPONDING

    engine.is_finished.emit(conv, DONE)
    assert _sees(window) is HIDDEN
    assert notices == [RESPONDING, ""]


def test_no_conversation_send_starts_nothing(qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    sent_items = _spy_send(monkeypatch, engine)
    window, notices = _window(qtbot, engine)

    window.composer.sent.emit("hola", "local")

    assert sent_items == []
    assert notices == []


def test_with_engine_shutdown_send_ends_in_could_not_answer(qtbot: QtBot, engine: Engine) -> None:
    conv = engine.create_conversation("ya tiene nombre")
    window, notices = _window(qtbot, engine)
    assert window.items.active_conversation() == conv
    engine.shut_down()

    _send(window)

    assert notices == [RESPONDING, COULD_NOT]
    assert _sees(window) == COULD_NOT


def test_reason_thinks_and_answers_on_close(qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    _spy_send(monkeypatch, engine)
    window, notices = _window(qtbot, engine)
    conv = with_conversation(window)
    _send(window)

    engine.reasoning.emit(conv, "pienso")
    engine.reasoning.emit(conv, " en el café")
    assert _sees(window) == THINKING

    engine.reasoning_done.emit(conv, REASONED)
    assert _sees(window) == RESPONDING
    assert notices == [RESPONDING, THINKING, RESPONDING]


def test_late_reasoning_thinks_again_and_removes_a_mid_turn_error(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy_send(monkeypatch, engine)
    window, notices = _window(qtbot, engine)
    conv = with_conversation(window)
    _send(window)
    engine.reasoning.emit(conv, "pienso")
    engine.reasoning_done.emit(conv, REASONED)
    engine.voice_failed.emit(conv, "la lectura falló")
    assert _sees(window) == RESPONDING

    engine.reasoning.emit(conv, "lo pienso otra vez")
    assert _sees(window) == THINKING

    engine.reasoning_done.emit(conv, REASONED)
    engine.is_finished.emit(conv, DONE)

    assert _sees(window) is HIDDEN
    assert notices == [RESPONDING, THINKING, RESPONDING, THINKING, RESPONDING, ""]


def test_repeatedly_made_reasoning_changes_nothing_or_removes_no_error(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy_send(monkeypatch, engine)
    window, notices = _window(qtbot, engine)
    conv = with_conversation(window)
    _send(window)
    engine.reasoning.emit(conv, "pienso")
    engine.reasoning_done.emit(conv, REASONED)
    engine.voice_failed.emit(conv, "la lectura falló")

    engine.reasoning_done.emit(conv, REASONED)
    engine.is_finished.emit(conv, DONE)

    assert notices == [RESPONDING, THINKING, RESPONDING, VOICE_FAILURE]
    assert _sees(window) == VOICE_FAILURE


def test_consultation_teaches_literal_destination_and_on_return_answers(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy_send(monkeypatch, engine)
    window, notices = _window(qtbot, engine)
    conv = with_conversation(window)
    _send(window)

    engine.consultation_started.emit(conv, "a<b>")
    assert _sees(window) == consulting("a<b>")
    assert window.status_line.textFormat() == Qt.TextFormat.PlainText

    engine.consultation_done.emit(conv, DONE_ITEM)
    assert _sees(window) == RESPONDING
    assert notices == [RESPONDING, consulting("a<b>"), RESPONDING]


def test_a_very_long_destination_does_not_widen_the_window(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy_send(monkeypatch, engine)
    window, _notices = _window(qtbot, engine)
    conv = with_conversation(window)
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.show()
    _send(window)
    QCoreApplication.processEvents()
    assert _sees(window) == RESPONDING
    minimum = window.minimumSizeHint().width()
    width = window.width()
    destination = "consultor_" + "x" * 240

    engine.consultation_started.emit(conv, destination)
    QCoreApplication.processEvents()

    assert window.minimumSizeHint().width() == minimum
    assert window.width() == width
    assert _sees(window) == consulting(destination)
    assert window.status_line.text().endswith("…")
    assert len(window.status_line.text()) < len(consulting(destination))

    engine.consultation_done.emit(conv, DONE_ITEM)
    engine.is_finished.emit(conv, DONE)
    QCoreApplication.processEvents()

    assert _sees(window) is HIDDEN
    assert window.minimumSizeHint().width() == minimum
    assert window.width() == width


class Dialog(NamedTuple):
    requested: str
    expired: str
    request: object
    category: type[QDialog]
    respond: str
    button: str


DIALOGS = {
    "frontera": Dialog(
        "requested_confirmation",
        "expired_confirmation",
        REQUEST,
        ConfirmDialog,
        "answer_confirmation",
        "local_button",
    ),
    "permiso": Dialog(
        "requested_permission",
        "expired_permission",
        PERMISSION_REQUEST,
        PermissionDialog,
        "answer_permission",
        "once_button",
    ),
    "permiso_mcp": Dialog(
        "requested_mcp_permission",
        "expired_mcp_permission",
        MCP_PERMISSION_REQUEST,
        McpPermissionDialog,
        "answer_mcp_permission",
        "once_button",
    ),
}


def _without_answering_engine(monkeypatch: pytest.MonkeyPatch, engine: Engine) -> list[str]:
    responded: list[str] = []
    for dialog in DIALOGS.values():
        monkeypatch.setattr(
            engine,
            dialog.respond,
            lambda _conv, _resp, r=dialog.respond: responded.append(r),
        )
    return responded


def _ask_for(engine: Engine, key: str, conv: int) -> None:
    dialog = DIALOGS[key]
    getattr(engine, dialog.requested).emit(conv, dialog.request)


def _respond(window: MainWindow, key: str) -> None:
    dialog = DIALOGS[key]
    opened = [d for d in window.findChildren(dialog.category) if d.isVisible()]
    assert len(opened) == 1, opened
    getattr(opened[0], dialog.button).click()


@pytest.mark.parametrize("key", list(DIALOGS))
def test_an_open_dialog_waits_until_responded_to(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    responded = _without_answering_engine(monkeypatch, engine)
    window, notices = _window(qtbot, engine)
    conv = with_conversation(window)

    _ask_for(engine, key, conv)
    assert _sees(window) == WAITING

    _respond(window, key)
    assert responded == [DIALOGS[key].respond]
    assert notices == [WAITING, ""]
    assert _sees(window) is HIDDEN


@pytest.mark.parametrize("key", list(DIALOGS))
def test_a_dialog_that_expires_considered_as_closed(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    responded = _without_answering_engine(monkeypatch, engine)
    window, notices = _window(qtbot, engine)
    conv = with_conversation(window)
    _ask_for(engine, key, conv)

    getattr(engine, DIALOGS[key].expired).emit(conv)

    assert responded == []
    assert notices == [WAITING, ""]
    assert _sees(window) is HIDDEN


@pytest.mark.parametrize("key", list(DIALOGS))
def test_a_second_answered_request_alone_leaves_nothing_pending(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    responded = _without_answering_engine(monkeypatch, engine)
    window, notices = _window(qtbot, engine)
    conv = with_conversation(window)
    _ask_for(engine, key, conv)

    _ask_for(engine, key, conv + 999)
    assert responded == [DIALOGS[key].respond]
    assert _sees(window) == WAITING

    _respond(window, key)
    assert notices == [WAITING, ""]
    assert _sees(window) is HIDDEN


@pytest.mark.parametrize(
    ("first", "second"),
    [("frontera", "permiso"), ("frontera", "permiso_mcp"), ("permiso", "permiso_mcp")],
)
def test_two_dialogs_at_once_wait_for_both_responses(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch, first: str, second: str
) -> None:
    _without_answering_engine(monkeypatch, engine)
    window, notices = _window(qtbot, engine)
    conv = with_conversation(window)
    _ask_for(engine, first, conv)
    _ask_for(engine, second, conv)

    _respond(window, first)
    assert _sees(window) == WAITING

    _respond(window, second)
    assert _sees(window) is HIDDEN
    assert notices == [WAITING, ""]


def test_spoken_follows_after_ending_while_playing(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy_send(monkeypatch, engine)
    audio = FakeAudio()
    window, notices = _window(qtbot, engine, audio)
    conv = with_conversation(window)
    _send(window)
    engine.audio_ready.emit(conv, chunk())
    qtbot.waitUntil(lambda: _sees(window) == SPEAKING, timeout=5000)

    engine.is_finished.emit(conv, DONE)
    assert _sees(window) == SPEAKING

    audio.egresses[0].play_all()
    _until_street(qtbot, window)
    assert _sees(window) is HIDDEN
    assert notices == [RESPONDING, SPEAKING, ""]


def test_between_sentence_and_sentence_it_sees_answering(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy_send(monkeypatch, engine)
    audio = FakeAudio()
    window, notices = _window(qtbot, engine, audio)
    conv = with_conversation(window)
    _send(window)
    engine.audio_ready.emit(conv, chunk())
    qtbot.waitUntil(lambda: _sees(window) == SPEAKING, timeout=5000)
    audio.egresses[0].play_all()
    _until_street(qtbot, window)

    engine.audio_ready.emit(conv, chunk())
    qtbot.waitUntil(lambda: _sees(window) == SPEAKING, timeout=5000)

    assert notices == [RESPONDING, SPEAKING, RESPONDING, SPEAKING]


def test_spoken_over_thinking_and_consulting(qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    _spy_send(monkeypatch, engine)
    audio = FakeAudio()
    window, notices = _window(qtbot, engine, audio)
    conv = with_conversation(window)
    _send(window)
    engine.audio_ready.emit(conv, chunk())
    qtbot.waitUntil(lambda: _sees(window) == SPEAKING, timeout=5000)

    engine.reasoning.emit(conv, "pienso")
    engine.consultation_started.emit(conv, "nube")
    assert notices == [RESPONDING, SPEAKING]

    audio.egresses[0].play_all()
    _until_street(qtbot, window)
    assert _sees(window) == consulting("nube")

    engine.consultation_done.emit(conv, DONE_ITEM)
    assert _sees(window) == THINKING
    assert notices == [RESPONDING, SPEAKING, consulting("nube"), THINKING]


def test_a_turn_with_reasoning_consultation_and_voice_produces_the_full_sequence(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy_send(monkeypatch, engine)
    audio = FakeAudio()
    window, _notices = _window(qtbot, engine, audio)
    conv = with_conversation(window)
    lines: list[str | None] = []
    window.state_changed.connect(lambda _inst: lines.append(_sees(window)))

    _send(window)
    engine.reasoning.emit(conv, "pienso")
    engine.consultation_started.emit(conv, "nube")
    engine.reasoning_done.emit(conv, REASONED)
    engine.consultation_done.emit(conv, DONE_ITEM)
    engine.audio_ready.emit(conv, chunk())
    qtbot.waitUntil(lambda: _sees(window) == SPEAKING, timeout=5000)
    engine.is_finished.emit(conv, DONE)
    audio.egresses[0].play_all()
    _until_street(qtbot, window)

    assert lines == [
        RESPONDING,
        THINKING,
        consulting("nube"),
        RESPONDING,
        SPEAKING,
        HIDDEN,
    ]


def test_an_turn_failure_remains_after_completion(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy_send(monkeypatch, engine)
    window, notices = _window(qtbot, engine)
    conv = with_conversation(window)
    _send(window)

    engine.failure.emit(conv, ProviderUnavailable("local", "sin respuesta"))

    assert notices == [RESPONDING, COULD_NOT]
    assert _sees(window) == COULD_NOT


def test_an_failure_with_voice_sounding_calls_itself_and_moves_to_error_with_a_single_notice(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy_send(monkeypatch, engine)
    silenced: list[str] = []
    monkeypatch.setattr(engine, "silence", lambda: silenced.append("motor"))
    audio = FakeAudio()
    window, notices = _window(qtbot, engine, audio)
    conv = with_conversation(window)
    _send(window)
    engine.audio_ready.emit(conv, chunk())
    qtbot.waitUntil(lambda: _sees(window) == SPEAKING, timeout=5000)

    engine.failure.emit(conv, ProviderUnavailable("local", "sin respuesta"))

    assert notices == [RESPONDING, SPEAKING, COULD_NOT]
    assert audio.egresses[0].silent is True
    assert not window.player.speaking()
    assert silenced == ["motor"]


def test_a_failure_from_another_conversation_does_not_silence_the_open_voice(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy_send(monkeypatch, engine)
    silenced: list[str] = []
    monkeypatch.setattr(engine, "silence", lambda: silenced.append("motor"))
    audio = FakeAudio()
    window, notices = _window(qtbot, engine, audio)
    conv = with_conversation(window)
    _send(window)
    engine.audio_ready.emit(conv, chunk())
    qtbot.waitUntil(lambda: _sees(window) == SPEAKING, timeout=5000)

    engine.failure.emit(conv + 999, ProviderUnavailable("x", "ajeno"))

    assert notices == [RESPONDING, SPEAKING]
    assert audio.egresses[0].silent is False
    assert window.player.speaking()
    assert silenced == []


def test_discarded_voice_is_only_the_one_from_the_failed_conversation(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy_send(monkeypatch, engine)
    audio = FakeAudio()
    window, notices = _window(qtbot, engine, audio)
    failed_row = with_conversation(window)
    _send(window)
    engine.failure.emit(failed_row, ProviderUnavailable("local", "sin respuesta"))
    another = with_conversation(window)

    engine.audio_ready.emit(another, chunk())

    qtbot.waitUntil(lambda: _sees(window) == SPEAKING, timeout=5000)
    assert notices == [RESPONDING, COULD_NOT, "", SPEAKING]


REMOVE_ERROR: dict[str, tuple[int, Callable[[MainWindow, list[int]], object], str | None]] = {
    "enviar otro turno": (1, lambda window, _convs: _send(window), RESPONDING),
    "abrir otra conversacion": (
        2,
        lambda window, convs: window.items.choose(convs[0]),
        HIDDEN,
    ),
    "crear una nueva": (1, lambda window, _convs: window.items.new_button.click(), HIDDEN),
    "borrar la abierta": (
        1,
        lambda window, convs: window.items.requested_deletion.emit(convs[-1]),
        HIDDEN,
    ),
}


@pytest.mark.parametrize("gesture", list(REMOVE_ERROR))
def test_error_removed_when_starting_something_else_or_switching_conversation(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch, gesture: str
) -> None:
    _spy_send(monkeypatch, engine)
    window, _notices = _window(qtbot, engine)
    how_many, do, after = REMOVE_ERROR[gesture]
    convs = [with_conversation(window) for _ in range(how_many)]
    _send(window)
    engine.failure.emit(convs[-1], ProviderUnavailable("local", "sin respuesta"))
    assert _sees(window) == COULD_NOT

    do(window, convs)

    assert _sees(window) == after


def test_delete_another_conversation_does_not_remove_error(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy_send(monkeypatch, engine)
    window, _notices = _window(qtbot, engine)
    another = with_conversation(window)
    conv = with_conversation(window)
    _send(window)
    engine.failure.emit(conv, ProviderUnavailable("local", "sin respuesta"))

    window.items.requested_deletion.emit(another)

    assert window.items.active_conversation() == conv
    assert _sees(window) == COULD_NOT


def test_reopen_open_conversation_does_not_remove_error(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy_send(monkeypatch, engine)
    window, _notices = _window(qtbot, engine)
    conv = with_conversation(window)
    _send(window)
    engine.failure.emit(conv, ProviderUnavailable("local", "sin respuesta"))

    window.items.selected.emit(conv)

    assert _sees(window) == COULD_NOT


def test_stop_is_not_an_error(qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    _spy_send(monkeypatch, engine)
    window, notices = _window(qtbot, engine)
    conv = with_conversation(window)
    _send(window)

    engine.cancelled.emit(conv)

    assert notices == [RESPONDING, ""]
    assert _sees(window) is HIDDEN


def test_the_open_conversation_voice_failure_is_visible(qtbot: QtBot, engine: Engine) -> None:
    window, notices = _window(qtbot, engine)
    conv = with_conversation(window)

    engine.voice_failed.emit(conv, "no se pudo anotar el gasto de la lectura")

    assert notices == [VOICE_FAILURE]
    assert _sees(window) == VOICE_FAILURE


def _a_chunk_against_the_broken_loudspeaker(qtbot: QtBot, engine: Engine, window: MainWindow, conv: int) -> None:
    engine.audio_ready.emit(conv, chunk())
    assert window.player.speaking()
    _until_street(qtbot, window)


def _two_chunks_against_the_broken_loudspeaker(qtbot: QtBot, engine: Engine, window: MainWindow, conv: int) -> None:
    for _ in range(2):
        _a_chunk_against_the_broken_loudspeaker(qtbot, engine, window, conv)


def test_broken_loudspeaker_sets_voice_failure_without_passing_through_speaking(qtbot: QtBot, engine: Engine) -> None:
    audio = FakeAudio()
    audio.output_factory.error = NO_LOUDSPEAKER
    window, notices = _window(qtbot, engine, audio)
    conv = with_conversation(window)

    _two_chunks_against_the_broken_loudspeaker(qtbot, engine, window, conv)

    assert notices == [VOICE_FAILURE]
    assert _sees(window) == VOICE_FAILURE
    assert window.chat.toPlainText().count(NO_LOUDSPEAKER) == 1


def test_broken_loudspeaker_notifies_once_per_turn(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy_send(monkeypatch, engine)
    audio = FakeAudio()
    audio.output_factory.error = NO_LOUDSPEAKER
    window, notices = _window(qtbot, engine, audio)
    conv = with_conversation(window)
    failures: list[str] = []
    window.player.failure.connect(failures.append)

    for turn in (1, 2):
        _send(window)
        _a_chunk_against_the_broken_loudspeaker(qtbot, engine, window, conv)
        engine.is_finished.emit(conv, DONE)
        _a_chunk_against_the_broken_loudspeaker(qtbot, engine, window, conv)
        assert len(failures) == turn
        assert window.chat.toPlainText().count(NO_LOUDSPEAKER) == turn
        assert _sees(window) == VOICE_FAILURE

    assert notices == [RESPONDING, VOICE_FAILURE, RESPONDING, VOICE_FAILURE]


ANOTHER_CONVERSATION: dict[str, tuple[Callable[[Engine, int], object], list[str]]] = {
    "terminado": (lambda engine, conv: engine.is_finished.emit(conv + 999, DONE), [RESPONDING]),
    "fallo": (
        lambda engine, conv: engine.failure.emit(conv + 999, ProviderUnavailable("x", "ajeno")),
        [RESPONDING],
    ),
    "cancelado": (lambda engine, conv: engine.cancelled.emit(conv + 999), [RESPONDING]),
    "razonamiento": (
        lambda engine, conv: engine.reasoning.emit(conv + 999, "ajeno"),
        [RESPONDING],
    ),
    "reasoning_done": (
        lambda engine, conv: (
            engine.reasoning.emit(conv, "propio"),
            engine.reasoning_done.emit(conv + 999, REASONED),
        ),
        [RESPONDING, THINKING],
    ),
    "consultation_started": (
        lambda engine, conv: engine.consultation_started.emit(conv + 999, "nube"),
        [RESPONDING],
    ),
    "consultation_done": (
        lambda engine, conv: (
            engine.consultation_started.emit(conv, "nube"),
            engine.consultation_done.emit(conv + 999, DONE_ITEM),
        ),
        [RESPONDING, consulting("nube")],
    ),
    "voice_failed": (
        lambda engine, conv: (
            engine.is_finished.emit(conv, DONE),
            engine.voice_failed.emit(conv + 999, "ajeno"),
        ),
        [RESPONDING, ""],
    ),
    "transcrito": (
        lambda engine, conv: (
            engine.is_finished.emit(conv, DONE),
            engine.transcribed.emit(conv + 999, "hola", CONVERSATION_MODE),
        ),
        [RESPONDING, ""],
    ),
}


@pytest.mark.parametrize("signal", list(ANOTHER_CONVERSATION))
def test_a_signal_from_another_conversation_changes_nothing(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch, signal: str
) -> None:
    sent_items = _spy_send(monkeypatch, engine)
    window, notices = _window(qtbot, engine)
    conv = with_conversation(window)
    _send(window)
    emit, expected_ones = ANOTHER_CONVERSATION[signal]

    emit(engine, conv)

    assert notices == expected_ones
    assert sent_items == ["hola"]


def test_the_end_of_an_clip_from_another_conversation_if_it_is_closed(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy_transcribe(monkeypatch, engine)
    window, _notices = _window(qtbot, engine, FakeAudio(pcm(1.0)))
    conv = with_conversation(window)
    speak(window)

    engine.transcription_finished.emit(conv + 999)

    assert _sees(window) is HIDDEN


def test_no_state_slot_touches_player(qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    audio = FakeAudio()
    window, notices = _window(qtbot, engine, audio)
    conv = with_conversation(window)
    tray = Tray()
    tray.put_state(window.current_state)
    window.state_changed.connect(tray.put_state)
    player = window.player
    notifying = [False]
    touched: list[str] = []
    notified_items: list[bool] = []
    notify = player._notify_speaking

    def _notify_marked(value: bool) -> None:
        notified_items.append(value)
        notifying[0] = True
        try:
            notify(value)
        finally:
            notifying[0] = False

    def _watched(name: str, method: Callable[..., None]) -> Callable[..., None]:
        def _call(*args: object) -> None:
            if notifying[0]:
                touched.append(name)
            method(*args)

        return _call

    monkeypatch.setattr(player, "_notify_speaking", _notify_marked)
    monkeypatch.setattr(player, "silence", _watched("callar", player.silence))
    monkeypatch.setattr(player, "enqueue", _watched("encolar", player.enqueue))
    try:
        engine.audio_ready.emit(conv, chunk())
        qtbot.waitUntil(lambda: notices == [SPEAKING], timeout=5000)
        audio.egresses[0].play_all()
        _until_street(qtbot, window)
        audio.output_factory.error = NO_LOUDSPEAKER
        with qtbot.waitSignal(player.failure, timeout=5000):
            engine.audio_ready.emit(conv, chunk(frequency=24000))

        assert notices == [SPEAKING, "", VOICE_FAILURE]
        assert touched == []
        assert True in notified_items
        assert False in notified_items
        assert tray.toolTip() == tray_text(window.current_state, "Proyecto Y")
    finally:
        tray.deleteLater()
        QCoreApplication.processEvents()
