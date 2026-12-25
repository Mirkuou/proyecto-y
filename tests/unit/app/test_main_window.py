from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QKeyEvent, QTextCursor
from PySide6.QtWidgets import QApplication, QHBoxLayout, QMessageBox
from pytestqt.qtbot import QtBot

from proyecto_y.app import main_window as main_window_module
from proyecto_y.app import render
from proyecto_y.app.audio import NO_LOUDSPEAKER, NO_MICROPHONE
from proyecto_y.app.boundary_window import EVENTS_TABLE_ACCESSIBLE_NAME
from proyecto_y.app.bridge import PROGRESS_READY, Engine
from proyecto_y.app.chat_view import ChatView
from proyecto_y.app.composer import (
    AUTO,
    CONSULT,
    CONVERSATION_MODE,
    DICTATION_MODE,
    MICROPHONE_HELP_TEXT,
    THINK_HELP_TEXT,
    ComposerState,
)
from proyecto_y.app.main_window import (
    DOCUMENT_WONT_OPEN_TEXT,
    NOTHING_UNDERSTOOD_TEXT,
    OTHER_CONVERSATION_TEXT,
    PREPARING_VOICE_TEXT,
    TOO_SHORT_TEXT,
    TURN_IN_PROGRESS_TEXT,
    VOICE_LIMIT_TEXT,
    MainWindow,
    invalid_key_text,
    voice_missing_text,
)
from proyecto_y.app.services import (
    REASON_CHECKING,
    REASON_FAILED,
    REASON_ONLY_LOCAL,
    REASON_UNKNOWN,
)
from proyecto_y.app.settings_dialog import SettingsDialog
from proyecto_y.boundary.patterns import Mark
from proyecto_y.boundary.policy import (
    ConfirmationRequest,
    ConfirmationResponse,
    UserDecision,
)
from proyecto_y.domain.errors import AuthFailed
from proyecto_y.domain.messages import (
    EventPart,
    MemoryPart,
    Message,
    MessageStatus,
    ReasoningPart,
    Role,
    SeenChunk,
    SeenFragment,
    SeenMemory,
    TextPart,
)
from proyecto_y.domain.streaming import (
    ConsultationDone,
    Done,
    FiredEvent,
    MemoryActionDone,
    Usage,
    VoiceDone,
)
from proyecto_y.mcp.client import McpTool
from proyecto_y.mcp.mcp_guardian import McpPermissionDecision, McpPermissionRequest, McpPermissionResponse
from proyecto_y.permissions.guardian import PermissionDecision, PermissionRequest, PermissionResponse
from proyecto_y.providers.fake import FakeProvider
from proyecto_y.voice import models
from unit.app.window_helpers import (
    FakeAudio,
    chunk,
    engine_with_voice,
    install_reader,
    speak,
    wait_voice,
    window_with_voice,
    with_conversation,
)
from unit.voice.doubles import (
    ONLY_LOCAL,
    WITH_REMOTE_VOICE,
    WITH_VOICE_IN_DICTATION,
    FakeFactory,
    FakeSttEngine,
    FakeTtsEngine,
    pcm,
)

ONLY_REMOTE_WITHOUT_KEY = """
[[proveedor]]
id     = "remoto"
tipo   = "anthropic"
modelo = "claude-sonnet-4-5"
"""


@pytest.fixture
def engine(tmp_path: Path, qapp: object) -> Iterator[Engine]:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    m = Engine(tmp_path / "t.db", config)
    m.start_up()
    yield m
    m.shut_down()


@pytest.fixture
def no_config_engine(tmp_path: Path, qapp: object) -> Iterator[Engine]:
    m = Engine(tmp_path / "t.db", tmp_path / "proveedores.toml")
    m.start_up()
    yield m
    m.shut_down()


def _install(engine: Engine, provider: FakeProvider) -> None:
    from proyecto_y.providers.catalog import ProviderCatalog

    catalog = ProviderCatalog({provider.name: provider})
    engine._on_engine(lambda: engine.services.use_catalog(catalog))


def test_without_config_the_window_opens_and_explains(qtbot: QtBot, no_config_engine: Engine) -> None:
    window = MainWindow(no_config_engine)
    qtbot.addWidget(window)
    assert window.notice.isVisible() or window.notice.text()
    assert "proveedores.toml" in window.notice.text()
    assert not window.composer.isEnabled()


def test_create_a_conversation_selects_it(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    assert len(window.items.titles()) == 1
    assert window.composer.isEnabled()


def test_a_complete_turn_is_seen_and_guarded(qtbot: QtBot, engine: Engine) -> None:
    fast = FakeProvider(deltas=["ho", "la"], delta_delay=0.01, name="rapido")
    _install(engine, fast)
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    window.composer.selector.setCurrentIndex(window.composer.selector.findData("rapido"))

    window.composer.box.setPlainText("¿qué tal?")
    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        window.composer.button.click()

    text = window.chat.toPlainText()
    assert "¿qué tal?" in text
    assert "hola" in text
    assert "rapido" in text
    assert window.composer.state() is ComposerState.READY
    assert window.items.items.isEnabled()


def test_the_first_message_renames_the_conversation(qtbot: QtBot, engine: Engine) -> None:
    fast = FakeProvider(deltas=["ya"], delta_delay=0.01, name="rapido")
    _install(engine, fast)
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()

    window.composer.box.setPlainText("¿cuánto gasté este mes?")
    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        window.composer.button.click()

    assert window.items.titles()[0] == "¿cuánto gasté este mes?"


def test_if_first_message_is_provisional_title_second_overwrites_it(qtbot: QtBot, engine: Engine) -> None:
    fast = FakeProvider(deltas=["ok"], delta_delay=0.01, name="rapido")
    _install(engine, fast)
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()

    window.composer.box.setPlainText(render.PROVISIONAL_TITLE)
    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        window.composer.button.click()
    assert window.items.titles()[0] == render.PROVISIONAL_TITLE

    window.composer.box.setPlainText("hola que tal estas")
    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        window.composer.button.click()
    assert window.items.titles()[0] == "hola que tal estas"


def test_while_response_arrives_bar_is_locked(qtbot: QtBot, engine: Engine) -> None:
    slow = FakeProvider(deltas=["a", "b"], delta_delay=0.4, name="lento")
    _install(engine, slow)
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()

    window.composer.box.setPlainText("hola")
    with qtbot.waitSignal(engine.fragment, timeout=3000):
        window.composer.button.click()
    assert not window.items.items.isEnabled()
    assert window.composer.state() is ComposerState.SENDING
    assert not window.settings_button.isEnabled()

    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        pass
    assert window.items.items.isEnabled()
    assert window.settings_button.isEnabled()


def test_stop_marks_response_as_cut_off(qtbot: QtBot, engine: Engine) -> None:
    slow = FakeProvider(deltas=["ho", "la"], delta_delay=0.5, name="lento")
    _install(engine, slow)
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()

    window.composer.box.setPlainText("hola")
    with qtbot.waitSignal(engine.fragment, timeout=3000):
        window.composer.button.click()
    with qtbot.waitSignal(engine.cancelled, timeout=3000):
        window.composer.button.click()
    assert "respuesta cortada" in window.chat.toPlainText()


def test_a_done_by_token_limit_is_seen_as_truncated(qtbot: QtBot, engine: Engine) -> None:
    truncated = FakeProvider(deltas=["se corta"], delta_delay=0.01, stop_reason="max_tokens", name="cortado")
    _install(engine, truncated)
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()

    window.composer.box.setPlainText("hola")
    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        window.composer.button.click()
    assert "respuesta cortada" in window.chat.toPlainText()


def test_on_opening_over_a_populated_base_the_bar_highlights_the_conversation(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine.create_conversation("una")
    engine.create_conversation("otra")

    window = MainWindow(engine)
    qtbot.addWidget(window)

    active = window.items.active_conversation()
    assert active is not None, "la barra tiene que resaltar una fila al abrir"
    assert window.title.text() in ("una", "otra")
    monkeypatch.setattr(window.items, "_confirm_deletion", lambda _t: True)
    with qtbot.waitSignal(window.items.requested_deletion, timeout=1000) as captured:
        window.items.request_deletion()
    assert captured.args == [active]


def test_two_consecutive_sends_do_not_start_two_turns(qtbot: QtBot, engine: Engine) -> None:
    slow = FakeProvider(deltas=["a", "b"], delta_delay=0.4, name="lento")
    _install(engine, slow)
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()

    window.composer.box.setPlainText("primero")
    with qtbot.waitSignal(engine.fragment, timeout=3000):
        window.composer.button.click()

    window.composer.box.setPlainText("segundo")
    with qtbot.assertNotEmitted(window.composer.sent):
        window.composer.box.send_request.emit()

    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        pass
    conv = window.items.active_conversation()
    assert conv is not None
    assert [m.plain_text() for m in engine.history(conv)] == ["primero", "ab"]


def test_delete_active_conversation_makes_window_usable(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    monkeypatch.setattr(window.items, "_confirm_deletion", lambda _t: True)
    window.items.request_deletion()
    assert window.items.items.count() == 0
    assert not window.composer.isEnabled()


def test_close_with_a_live_turn_waits_for_persistence(
    qtbot: QtBot, tmp_path: Path, qapp: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "t.db"
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")

    engine = Engine(db_path, config)
    engine.start_up()
    slow = FakeProvider(deltas=["ho", "la"], delta_delay=0.5, name="lento")
    _install(engine, slow)

    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()

    window.composer.box.setPlainText("hola")
    with qtbot.waitSignal(engine.fragment, timeout=3000):
        window.composer.button.click()

    conv = window.items.active_conversation()
    assert conv is not None

    calls_to_stop: list[object] = []
    stop_for_real = engine.halt

    def stop_being_spied(*args: object, **kwargs: object) -> None:
        calls_to_stop.append((args, kwargs))
        stop_for_real(*args, **kwargs)

    monkeypatch.setattr(engine, "halt", stop_being_spied)

    window.close()

    assert calls_to_stop, (
        "closeEvent tiene que pedir la cancelacion del turno vivo con "
        "motor.parar(), no limitarse a apagar() y confiar en su drenaje"
    )

    verification_engine = Engine(db_path, config)
    verification_engine.start_up()
    try:
        history = verification_engine.history(conv)
    finally:
        verification_engine.shut_down()

    assert [m.plain_text() for m in history] == ["hola", "ho"]
    assert history[-1].status is MessageStatus.TRUNCADO


def test_if_shut_down_blows_up_close_event_does_not_escape_exception(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)

    notices: list[object] = []

    def _fake_notice(*args: object, **kwargs: object) -> QMessageBox.StandardButton:
        notices.append(args)
        return QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QMessageBox, "warning", _fake_notice)

    shut_down_for_real = engine.shut_down

    def _shut_down_that_blows_up(*args: object, **kwargs: object) -> None:
        raise RuntimeError("el hilo motor no termino en 5000 ms")

    monkeypatch.setattr(engine, "shut_down", _shut_down_that_blows_up)

    try:
        closed = window.close()
        assert closed is False, "closeEvent tiene que ignorar el cierre, no dejarlo pasar"
        assert notices, "closeEvent tiene que avisar cuando apagar() revienta, no fallar en silencio"
        assert not window.isEnabled()
    finally:
        monkeypatch.setattr(engine, "shut_down", shut_down_for_real)
        shut_down_for_real()


def test_if_chosen_provider_stops_being_available_composer_is_disabled(qtbot: QtBot, engine: Engine) -> None:
    from proyecto_y.providers.catalog import ProviderCatalog

    alpha = FakeProvider(deltas=["a"], name="alfa")
    beta = FakeProvider(deltas=["b"], name="beta")
    full_catalog = ProviderCatalog({"alfa": alpha, "beta": beta})
    engine._on_engine(lambda: engine.services.use_catalog(full_catalog))

    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()

    beta_index = window.composer.selector.findData("beta")
    assert beta_index >= 0
    window.composer.selector.setCurrentIndex(beta_index)
    assert window.composer.current_provider() == "beta"
    assert window.composer.isEnabled()

    catalog_only_alpha = ProviderCatalog({"alfa": alpha})
    engine._on_engine(lambda: engine.services.use_catalog(catalog_only_alpha))
    window._refresh_catalog()

    assert window.composer.current_provider() is None
    assert not window.composer.isEnabled()


def test_deleting_with_active_turn_does_nothing(qtbot: QtBot, engine: Engine) -> None:
    slow = FakeProvider(deltas=["a", "b"], delta_delay=0.4, name="lento")
    _install(engine, slow)
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None

    window.composer.box.setPlainText("hola")
    with qtbot.waitSignal(engine.fragment, timeout=3000):
        window.composer.button.click()

    window._delete_conversation(conv)

    assert len(window.items.titles()) == 1
    assert window.items.active_conversation() == conv

    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        pass


def test_an_event_from_another_conversation_does_not_touch_the_current(qtbot: QtBot, engine: Engine) -> None:
    from proyecto_y.domain.errors import ProviderUnavailable
    from proyecto_y.domain.streaming import Done, Usage

    fast = FakeProvider(deltas=["hola"], name="rapido")
    _install(engine, fast)
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None

    window.chat.begin_response("rapido")
    window.composer.put_state(ComposerState.SENDING)
    window.items.block_it(True)

    foreign = conv + 999

    window._on_finish(foreign, Done(usage=Usage(input_tokens=1, output_tokens=1), stop_reason="end_turn"))
    window._on_failure(foreign, ProviderUnavailable("otro", "no deberia tocar nada"))
    window._on_cancel(foreign)

    assert window.composer.state() is ComposerState.SENDING
    assert not window.items.items.isEnabled()


def test_the_notice_does_not_interpret_html_from_toml(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    assert window.notice.textFormat() == Qt.TextFormat.PlainText


def test_title_and_notice_have_accessible_name(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    assert window.title.accessibleName()
    assert window.notice.accessibleName()
    assert window.chat.accessibleName() == "Conversación"


def test_saving_key_in_settings_updates_window_selector(
    qtbot: QtBot, tmp_path: Path, qapp: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys: dict[str, str] = {}
    monkeypatch.setattr("proyecto_y.providers.catalog.get_api_key", lambda pid: keys.get(pid))
    monkeypatch.setattr(
        "proyecto_y.app.services.set_api_key",
        lambda pid, key: keys.__setitem__(pid, key),
    )

    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_REMOTE_WITHOUT_KEY, encoding="utf-8")
    m = Engine(tmp_path / "t.db", config)
    m.start_up()
    try:
        window = MainWindow(m)
        qtbot.addWidget(window)
        assert window.composer.selector.findData("remoto") == -1, (
            "sin clave, 'remoto' esta omitido y no sale en el selector"
        )
        assert not window.composer.isEnabled()

        def _exec_that_saves_the_key(self: SettingsDialog) -> int:
            self.table.setCurrentCell(0, 0)
            monkeypatch.setattr(self, "_request_key", lambda _p: "sk-loquesea")
            self.put_key()
            return 0

        monkeypatch.setattr(SettingsDialog, "exec", _exec_that_saves_the_key)

        window._open_settings()

        assert window.composer.selector.findData("remoto") >= 0, (
            "guardada la clave, el selector de la ventana tiene que estrenar 'remoto'"
        )
        assert window.composer.current_provider() == AUTO
    finally:
        m.shut_down()


def test_a_bridge_failure_is_visible_and_the_window_remains_usable(qtbot: QtBot, engine: Engine) -> None:
    error = AuthFailed("roto")
    _install(engine, FakeProvider(fail_with=error, name="roto"))
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()

    window.composer.box.setPlainText("hola")
    with qtbot.waitSignal(engine.failure, timeout=3000):
        window.composer.button.click()

    text = window.chat.toPlainText()
    assert error.user_message() in text
    assert error.suggested_action() in text
    assert window.composer.state() is ComposerState.READY
    assert window.items.items.isEnabled()


def test_a_bridge_timeout_while_creating_conversation_notifies_and_keeps_window_alive(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _bursts(_title: str) -> int:
        raise TimeoutError("el motor no respondio a tiempo")

    monkeypatch.setattr(engine, "create_conversation", _bursts)

    window = MainWindow(engine)
    qtbot.addWidget(window)

    texts: list[str] = []

    def _fake_exec(self: QMessageBox) -> int:
        texts.append(self.text())
        return int(QMessageBox.StandardButton.Ok)

    monkeypatch.setattr(QMessageBox, "exec", _fake_exec)

    window.items.new_button.click()

    assert len(texts) == 1, "un fallo tiene que avisar exactamente una vez, no reventar"
    assert "el motor no respondio a tiempo" in texts[0]
    assert window.isEnabled(), "la ventana tiene que seguir viva y usable"
    assert window.items.items.count() == 0, "crear_conversacion revento: no se creo ninguna fila"


def test_a_bridge_timeout_while_building_settings_notifies_and_keeps_window_alive(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)

    def _bursts(self: Engine) -> str | None:
        raise TimeoutError("el motor no respondio a tiempo")

    monkeypatch.setattr(Engine, "problem", _bursts)

    texts: list[str] = []

    def _fake_exec(self: QMessageBox) -> int:
        texts.append(self.text())
        return int(QMessageBox.StandardButton.Ok)

    monkeypatch.setattr(QMessageBox, "exec", _fake_exec)

    window._open_settings()

    assert len(texts) == 1, "un fallo tiene que avisar exactamente una vez, no reventar"
    assert "el motor no respondio a tiempo" in texts[0]
    assert window.isEnabled(), "la ventana tiene que seguir viva y usable"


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
    allows_remembering=True,
)


PERMISSION_REQUEST = PermissionRequest(
    tool="leer_fichero",
    folder=r"C:\Users\maria\Documents\notas",
    files=("notas.txt",),
    always_grantable=True,
)

MCP_PERMISSION_REQUEST = McpPermissionRequest(
    id="busqueda",
    resolved_command=r"C:\Users\maria\AppData\Roaming\npm\npx.cmd -y @ejemplo/servidor",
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


DONE_ITEM = ConsultationDone(
    destination="nube",
    question="¿cuánto es 6 por 7?",
    response="42",
    input_tokens=120,
    output_tokens=8,
    usd_cost=0.0002,
)


def test_send_with_auto_passes_none_to_engine(qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    _install(engine, FakeProvider(deltas=["ho", "la"], delta_delay=0.01, name="rapido"))
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    assert window.composer.current_provider() == AUTO, "el selector abre en «auto»"

    on_engine: list[tuple[str | None, bool]] = []
    send_for_real = engine.send

    def _send_spyed(conv_id: int, text: str, provider_ident: str | None, *, consult: bool = False) -> None:
        on_engine.append((provider_ident, consult))
        send_for_real(conv_id, text, provider_ident, consult=consult)

    monkeypatch.setattr(engine, "send", _send_spyed)

    to_header: list[str | None] = []
    start_for_real = window.chat.begin_response

    def _start_spying(provider: str | None) -> None:
        to_header.append(provider)
        start_for_real(provider)

    monkeypatch.setattr(window.chat, "begin_response", _start_spying)

    window.composer.box.setPlainText("¿por dónde sale?")
    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        window.composer.button.click()

    assert on_engine == [(None, False)], "«auto» tiene que llegar al motor como None y sin consultar, no como la cadena"
    assert to_header == [None]
    conv = window.items.active_conversation()
    assert conv is not None
    history = engine.history(conv)
    assert [m.plain_text() for m in history] == ["¿por dónde sale?", "hola"]
    assert history[-1].provider == "rapido", "el destino real si queda escrito en la base"


def test_requested_confirmation_opens_dialog_and_replies(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None

    responses: list[tuple[int, ConfirmationResponse]] = []
    monkeypatch.setattr(
        engine,
        "answer_confirmation",
        lambda conv_id, response: responses.append((conv_id, response)),
    )

    engine.requested_confirmation.emit(conv, REQUEST)

    assert window._boundary_dialog is not None
    dialog_conv, dialog = window._boundary_dialog
    assert dialog_conv == conv
    assert dialog.isVisible()
    assert dialog.windowModality() == Qt.WindowModality.WindowModal, (
        "modal A LA VENTANA, no a la aplicacion: la ventana principal SI queda "
        "bloqueada -- la unica salida desde ella es el propio Cancelar o el "
        "plazo de la puerta -- pero el resto de la aplicacion no"
    )
    assert "nube" in dialog.windowTitle()

    dialog.local_button.click()

    assert len(responses) == 1
    conversation_responded, response = responses[0]
    assert conversation_responded == conv
    assert response.decision is UserDecision.LOCAL
    assert window._boundary_dialog is None, (
        "respondido el dialogo, la ventana no puede quedarse con la referencia: "
        "una caducidad posterior la encontraria y volveria a cerrarlo"
    )


def test_expired_confirmation_closes_the_dialog(qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None

    responses: list[tuple[int, ConfirmationResponse]] = []
    monkeypatch.setattr(
        engine,
        "answer_confirmation",
        lambda conv_id, response: responses.append((conv_id, response)),
    )

    engine.requested_confirmation.emit(conv, REQUEST)
    assert window._boundary_dialog is not None
    _conv, dialog = window._boundary_dialog

    engine.expired_confirmation.emit(conv)

    assert not dialog.isVisible()
    assert window._boundary_dialog is None
    assert responses == [], "caducada la confirmacion, la ventana no responde nada"


def test_another_conversation_expiry_does_not_close_the_dialog(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None

    engine.requested_confirmation.emit(conv, REQUEST)
    assert window._boundary_dialog is not None
    _conv, dialog = window._boundary_dialog

    engine.expired_confirmation.emit(conv + 999)

    assert dialog.isVisible()
    assert window._boundary_dialog is not None
    dialog.reject()


def test_a_second_request_with_the_dialog_open_resolves_to_the_safe_side(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None

    responses: list[tuple[int, ConfirmationResponse]] = []
    monkeypatch.setattr(
        engine,
        "answer_confirmation",
        lambda conv_id, response: responses.append((conv_id, response)),
    )

    engine.requested_confirmation.emit(conv, REQUEST)
    assert window._boundary_dialog is not None
    _conv, first = window._boundary_dialog

    another = conv + 999
    engine.requested_confirmation.emit(another, REQUEST)

    assert responses == [(another, ConfirmationResponse(UserDecision.CANCEL))]
    assert window._boundary_dialog is not None
    assert window._boundary_dialog == (conv, first)
    assert first.isVisible()

    first.local_button.click()
    assert responses[-1][0] == conv
    assert responses[-1][1].decision is UserDecision.LOCAL
    assert window._boundary_dialog is None


def test_rerouted_renders_the_note_in_the_response(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None

    window.chat.begin_response(None)
    engine.rerouted.emit(conv, "La frontera negó la salida: respondo en local.")

    assert "La frontera negó la salida" in window.chat.accumulated_text

    engine.rerouted.emit(conv + 999, "esto es de otra conversación")
    assert "otra conversación" not in window.chat.accumulated_text


def test_boundary_button_opens_window_not_modal(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.boundary_button.click()
    assert window.boundary.isVisible()
    assert not window.boundary.isModal(), "la Frontera convive con el chat, no lo bloquea"


def test_an_end_of_turn_refreshes_the_open_boundary(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from proyecto_y.domain.errors import ProviderUnavailable
    from proyecto_y.domain.streaming import Done, Usage

    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = engine.create_conversation("una")

    refreshments: list[str] = []
    monkeypatch.setattr(window.boundary, "refresh_if_visible", lambda: refreshments.append("refresco"))

    engine.is_finished.emit(conv, Done(usage=Usage(input_tokens=1, output_tokens=1), stop_reason="end_turn"))
    engine.failure.emit(conv, ProviderUnavailable("x", "un fallo cualquiera"))
    engine.cancelled.emit(conv)
    engine.rerouted.emit(conv, "un motivo cualquiera")
    engine.consultation_done.emit(conv, DONE_ITEM)

    assert len(refreshments) == 5


def test_close_event_resolves_pending_confirmations(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)

    order: list[str] = []
    shut_down_for_real = engine.shut_down

    monkeypatch.setattr(engine, "cancel_confirmations", lambda: order.append("cancelar"))

    def _shut_down_spy(*args: object, **kwargs: object) -> None:
        order.append("apagar")
        shut_down_for_real(*args, **kwargs)

    monkeypatch.setattr(engine, "shut_down", _shut_down_spy)

    window.close()

    assert order == ["cancelar", "apagar"], "cancelar_confirmaciones tiene que correr antes de apagar el motor"


def test_requested_permission_opens_dialog_and_responds(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None

    responses: list[tuple[int, PermissionResponse]] = []
    monkeypatch.setattr(
        engine,
        "answer_permission",
        lambda conv_id, response: responses.append((conv_id, response)),
    )

    engine.requested_permission.emit(conv, PERMISSION_REQUEST)

    assert window._permission_dialog is not None
    dialog_conv, dialog = window._permission_dialog
    assert dialog_conv == conv
    assert dialog.isVisible()
    assert dialog.windowModality() == Qt.WindowModality.WindowModal

    dialog.once_button.click()

    assert len(responses) == 1
    conversation_responded, response = responses[0]
    assert conversation_responded == conv
    assert response.decision is PermissionDecision.ONE_TIME
    assert window._permission_dialog is None, (
        "respondido el dialogo, la ventana no puede quedarse con la referencia: "
        "una caducidad posterior la encontraria y volveria a cerrarlo"
    )


def test_expired_permission_closes_dialog(qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None

    responses: list[tuple[int, PermissionResponse]] = []
    monkeypatch.setattr(
        engine,
        "answer_permission",
        lambda conv_id, response: responses.append((conv_id, response)),
    )

    engine.requested_permission.emit(conv, PERMISSION_REQUEST)
    assert window._permission_dialog is not None
    _conv, dialog = window._permission_dialog

    engine.expired_permission.emit(conv)

    assert not dialog.isVisible()
    assert window._permission_dialog is None
    assert responses == [], "caducado el permiso, la ventana no responde nada"


def test_another_conversation_permission_expiry_does_not_close_the_dialog(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None

    engine.requested_permission.emit(conv, PERMISSION_REQUEST)
    assert window._permission_dialog is not None
    _conv, dialog = window._permission_dialog

    engine.expired_permission.emit(conv + 999)

    assert dialog.isVisible()
    assert window._permission_dialog is not None
    dialog.reject()


def test_a_second_permission_request_with_the_dialog_open_resolves_to_the_safe_side(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None

    responses: list[tuple[int, PermissionResponse]] = []
    monkeypatch.setattr(
        engine,
        "answer_permission",
        lambda conv_id, response: responses.append((conv_id, response)),
    )

    engine.requested_permission.emit(conv, PERMISSION_REQUEST)
    assert window._permission_dialog is not None
    _conv, first = window._permission_dialog

    another = conv + 999
    engine.requested_permission.emit(another, PERMISSION_REQUEST)

    assert responses == [(another, PermissionResponse(PermissionDecision.DENY))]
    assert window._permission_dialog is not None
    assert window._permission_dialog == (conv, first)
    assert first.isVisible()

    first.deny_button.click()
    assert responses[-1][0] == conv
    assert responses[-1][1].decision is PermissionDecision.DENY
    assert window._permission_dialog is None


def test_close_event_resolves_pending_permissions(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)

    order: list[str] = []
    shut_down_for_real = engine.shut_down

    monkeypatch.setattr(engine, "cancel_confirmations", lambda: order.append("cancelar_conf"))
    monkeypatch.setattr(engine, "cancel_permissions", lambda: order.append("cancelar_permiso"))
    monkeypatch.setattr(engine, "cancel_mcp_permissions", lambda: order.append("cancelar_permiso_mcp"))

    def _shut_down_spy(*args: object, **kwargs: object) -> None:
        order.append("apagar")
        shut_down_for_real(*args, **kwargs)

    monkeypatch.setattr(engine, "shut_down", _shut_down_spy)

    window.close()

    for canceller in ("cancelar_conf", "cancelar_permiso", "cancelar_permiso_mcp"):
        assert order.index(canceller) < order.index("apagar"), f"{canceller} tiene que correr antes de apagar el motor"
    assert set(order) == {"cancelar_conf", "cancelar_permiso", "cancelar_permiso_mcp", "apagar"}


def test_close_event_revokes_mcp_permission_before_waiting_for_current_turn(
    qtbot: QtBot, tmp_path: Path, qapp: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "t.db"
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")

    engine = Engine(db_path, config)
    engine.start_up()
    slow = FakeProvider(deltas=["ho", "la"], delta_delay=0.5, name="lento")
    _install(engine, slow)

    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()

    window.composer.box.setPlainText("hola")
    with qtbot.waitSignal(engine.fragment, timeout=3000):
        window.composer.button.click()

    order: list[str] = []
    monkeypatch.setattr(engine, "cancel_mcp_permissions", lambda: order.append("cancelar_permiso_mcp"))
    stop_for_real = engine.halt

    def _stop_being_spied(*args: object, **kwargs: object) -> None:
        order.append("parar")
        stop_for_real(*args, **kwargs)

    monkeypatch.setattr(engine, "halt", _stop_being_spied)

    window.close()

    assert "parar" in order, "el turno en vuelo tiene que forzar el bloque de espera de verdad"
    assert order.index("cancelar_permiso_mcp") < order.index("parar"), (
        "cancelar_permisos_mcp tiene que correr ANTES de pedir la cancelacion "
        "del turno en curso, no solo antes de apagar()"
    )


def test_mcp_requested_permission_opens_dialog_and_responds(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None

    responses: list[tuple[int, McpPermissionResponse]] = []
    monkeypatch.setattr(
        engine,
        "answer_mcp_permission",
        lambda conv_id, response: responses.append((conv_id, response)),
    )

    engine.requested_mcp_permission.emit(conv, MCP_PERMISSION_REQUEST)

    assert window._mcp_permission_dialog is not None
    dialog_conv, dialog = window._mcp_permission_dialog
    assert dialog_conv == conv
    assert dialog.isVisible()
    assert dialog.windowModality() == Qt.WindowModality.WindowModal

    dialog.once_button.click()

    assert len(responses) == 1
    conversation_responded, response = responses[0]
    assert conversation_responded == conv
    assert response.decision is McpPermissionDecision.ONE_TIME
    assert window._mcp_permission_dialog is None, (
        "respondido el dialogo, la ventana no puede quedarse con la referencia: "
        "una caducidad posterior la encontraria y volveria a cerrarlo"
    )


def test_expired_mcp_permission_closes_dialog(qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None

    responses: list[tuple[int, McpPermissionResponse]] = []
    monkeypatch.setattr(
        engine,
        "answer_mcp_permission",
        lambda conv_id, response: responses.append((conv_id, response)),
    )

    engine.requested_mcp_permission.emit(conv, MCP_PERMISSION_REQUEST)
    assert window._mcp_permission_dialog is not None
    _conv, dialog = window._mcp_permission_dialog

    engine.expired_mcp_permission.emit(conv)

    assert not dialog.isVisible()
    assert window._mcp_permission_dialog is None
    assert responses == [], "caducado el permiso MCP, la ventana no responde nada"


def test_another_conversation_mcp_permission_expiry_does_not_close_the_dialog(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None

    engine.requested_mcp_permission.emit(conv, MCP_PERMISSION_REQUEST)
    assert window._mcp_permission_dialog is not None
    _conv, dialog = window._mcp_permission_dialog

    engine.expired_mcp_permission.emit(conv + 999)

    assert dialog.isVisible()
    assert window._mcp_permission_dialog is not None
    dialog.reject()


def test_a_second_mcp_permission_request_with_the_dialog_open_resolves_to_the_safe_side(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None

    responses: list[tuple[int, McpPermissionResponse]] = []
    monkeypatch.setattr(
        engine,
        "answer_mcp_permission",
        lambda conv_id, response: responses.append((conv_id, response)),
    )

    engine.requested_mcp_permission.emit(conv, MCP_PERMISSION_REQUEST)
    assert window._mcp_permission_dialog is not None
    _conv, first = window._mcp_permission_dialog

    another = conv + 999
    engine.requested_mcp_permission.emit(another, MCP_PERMISSION_REQUEST)

    assert responses == [(another, McpPermissionResponse(McpPermissionDecision.DENY))]
    assert window._mcp_permission_dialog is not None
    assert window._mcp_permission_dialog == (conv, first)
    assert first.isVisible()

    first.deny_button.click()
    assert responses[-1][0] == conv
    assert responses[-1][1].decision is McpPermissionDecision.DENY
    assert window._mcp_permission_dialog is None


def _install_consultation(
    engine: Engine,
    *,
    house_deltas: tuple[str, ...] = ("según nube, 42",),
    cloud_deltas: tuple[str, ...] = ("42",),
    delayed_closing: float = 0.0,
) -> tuple[FakeProvider, FakeProvider]:
    from proyecto_y.providers.catalog import ProviderCatalog

    home = FakeProvider(
        name="casa",
        is_remote=False,
        deltas=list(house_deltas),
        delta_delay=0.01,
        delayed_closing=delayed_closing,
    )
    cloud = FakeProvider(name="nube", is_remote=True, deltas=list(cloud_deltas), delta_delay=0.01)
    catalog = ProviderCatalog({"casa": home, "nube": cloud})
    engine._on_engine(lambda: engine.services.use_catalog(catalog))
    return home, cloud


def test_the_window_selector_debuts_the_entry_of_consult(qtbot: QtBot, engine: Engine) -> None:
    _install_consultation(engine)
    window = MainWindow(engine)
    qtbot.addWidget(window)

    index = window.composer.selector.findData(CONSULT)
    assert index >= 0, "con consultor disponible, la entrada tiene que estar"
    assert window.composer.selector.itemText(index) == "local + consultar a nube"


def test_choose_consulting_sends_none_dest_and_consulting_true(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _home, cloud = _install_consultation(engine)
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    window.composer.selector.setCurrentIndex(window.composer.selector.findData(CONSULT))
    assert window.composer.current_provider() == CONSULT

    on_engine: list[tuple[str | None, bool]] = []
    send_for_real = engine.send

    def _send_spyed(conv_id: int, text: str, provider_ident: str | None, *, consult: bool = False) -> None:
        on_engine.append((provider_ident, consult))
        send_for_real(conv_id, text, provider_ident, consult=consult)

    monkeypatch.setattr(engine, "send", _send_spyed)

    to_header: list[str | None] = []
    start_for_real = window.chat.begin_response

    def _start_spying(provider: str | None) -> None:
        to_header.append(provider)
        start_for_real(provider)

    monkeypatch.setattr(window.chat, "begin_response", _start_spying)

    window.composer.box.setPlainText("pregúntale a la nube")
    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        window.composer.button.click()

    assert on_engine == [(None, True)], (
        "«consultar» tiene que llegar al motor como destino None y consultar=True, nunca como el id reservado"
    )
    assert to_header == [None]
    assert cloud.calls == 1, "la consulta salio de verdad"


def test_the_query_is_narrated_live_while_arriving(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None

    window.chat.begin_response(None)
    engine.consultation_started.emit(conv, "nube")
    assert "Consultando a nube" in window.chat.accumulated_text

    engine.consultation_done.emit(conv, DONE_ITEM)
    running_total = window.chat.accumulated_text
    assert "Salió del equipo" in running_total
    assert "nube" in running_total
    assert "sesión" in running_total, (
        "en vivo la linea lleva el gasto del mes -- un dato del momento -- que el "
        "bloque persistido NO lleva: en un mensaje viejo seria una cifra falsa"
    )
    assert running_total.endswith("\n\n"), "la linea no puede pegarse al texto que venga detras"

    window.chat.add_fragment("según nube, 42")
    assert "\n\nsegún nube, 42" in window.chat.accumulated_text


def test_another_conversation_consultation_does_not_touch_current(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None

    window.chat.begin_response(None)
    engine.consultation_started.emit(conv + 999, "ajena")
    engine.consultation_done.emit(conv + 999, DONE_ITEM)

    assert window.chat.accumulated_text == ""


def test_ending_a_consulted_turn_refreshes_the_view_with_its_anchor(qtbot: QtBot, engine: Engine) -> None:
    _home, _cloud = _install_consultation(engine)
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    window.composer.selector.setCurrentIndex(window.composer.selector.findData(CONSULT))

    window.composer.box.setPlainText("pregúntale a la nube")
    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        window.composer.button.click()

    assert f"{render.EXPAND_SCHEME}:" in window.chat.document().toHtml(), (
        "recargada la conversacion, la consulta se pinta con su ancla desplegable"
    )
    text = window.chat.toPlainText()
    assert render.EXPAND_TEXT in text
    assert "Salió del equipo" in text
    assert "según nube, 42" in text, "la respuesta del local sigue en pantalla"
    assert "Consultando a nube" not in text, "la narracion en vivo la sustituye el bloque persistido: no se duplican"
    assert "sesión" not in text, (
        "y el bloque persistido NO lleva el gasto del mes, que la linea en vivo si "
        "lleva: releido manana seria una cifra falsa atribuida a este turno"
    )
    assert window.composer.state() is ComposerState.READY


def test_the_reload_does_not_advance_to_persistence_even_if_the_stream_late_in_closing(
    qtbot: QtBot, engine: Engine
) -> None:
    _home, _cloud = _install_consultation(engine, delayed_closing=0.05)
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    window.composer.selector.setCurrentIndex(window.composer.selector.findData(CONSULT))

    window.composer.box.setPlainText("pregúntale a la nube")
    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        window.composer.button.click()

    text = window.chat.toPlainText()
    assert "según nube, 42" in text, "la recarga no puede dejar la conversacion sin respuesta"
    assert "pregúntale a la nube" in text
    assert "Salió del equipo" in text
    assert f"{render.EXPAND_SCHEME}:" in window.chat.document().toHtml()


def test_a_failure_after_consultation_does_not_reload_and_keeps_rendered(qtbot: QtBot, engine: Engine) -> None:
    from proyecto_y.domain.streaming import Done, Usage

    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None

    window.chat.begin_response(None)
    engine.consultation_done.emit(conv, DONE_ITEM)
    window._on_failure(conv, AuthFailed("roto"))

    assert "Salió del equipo" in window.chat.toPlainText()

    window._on_finish(conv, Done(usage=Usage(input_tokens=1, output_tokens=1), stop_reason="end_turn"))
    assert "Salió del equipo" in window.chat.toPlainText(), (
        "el marcador tenia que quedar limpio: este terminado no recarga nada"
    )


def test_cancelled_consultation_does_not_reload_in_next_turn(qtbot: QtBot, engine: Engine) -> None:
    from proyecto_y.domain.streaming import Done, Usage

    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None

    window.chat.begin_response(None)
    engine.consultation_done.emit(conv, DONE_ITEM)
    window._on_cancel(conv)
    assert "Salió del equipo" in window.chat.toPlainText()

    window._on_finish(conv, Done(usage=Usage(input_tokens=1, output_tokens=1), stop_reason="end_turn"))
    assert "Salió del equipo" in window.chat.toPlainText(), (
        "el marcador tenia que quedar limpio al cancelar: este terminado no recarga nada"
    )


def test_a_bridge_failure_on_reload_leaves_live_view_active(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from proyecto_y.domain.streaming import Done, Usage

    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None

    def _bursts(_conv_id: int) -> list[object]:
        raise TimeoutError("el motor no respondio a tiempo")

    monkeypatch.setattr(engine, "history", _bursts)

    dialogs: list[str] = []
    monkeypatch.setattr(QMessageBox, "exec", lambda self: dialogs.append(self.text()))

    window.chat.begin_response(None)
    engine.consultation_done.emit(conv, DONE_ITEM)
    window._on_finish(conv, Done(usage=Usage(input_tokens=1, output_tokens=1), stop_reason="end_turn"))

    assert "Salió del equipo" in window.chat.toPlainText(), (
        "si la recarga falla, la vista se queda con lo pintado en vivo"
    )
    assert dialogs == [], "una senal del motor no abre modales"
    assert window.composer.state() is ComposerState.READY, (
        "y el fin de turno ya habia corrido: la interfaz no se queda bloqueada"
    )


def test_a_bridge_failure_when_requesting_spending_does_not_kill_the_line(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None

    def _bursts(*_args: object, **_kwargs: object) -> float:
        raise TimeoutError("el motor no respondio a tiempo")

    monkeypatch.setattr(engine, "spending", _bursts)

    window.chat.begin_response(None)
    engine.consultation_done.emit(conv, DONE_ITEM)

    running_total = window.chat.accumulated_text
    assert "Salió del equipo" in running_total
    assert "sesión" not in running_total, "sin gasto que ensenar, la linea se pinta sin el"


FIRING_MOMENT = datetime(2026, 9, 4, 14, 0, tzinfo=UTC)


FIRING_DETAIL = "jueves 3 de septiembre, 09:00 (UTC), una vez"


def _firing(conv_id: int | None, lost: bool = False) -> FiredEvent:
    return FiredEvent(
        event_id=7,
        conv_id=conv_id,
        kind="recordatorio",
        text="tomar el jarabe",
        detail=FIRING_DETAIL,
        moment=FIRING_MOMENT,
        lost=lost,
    )


def _persisted_firing(lost: bool = False) -> Message:
    return Message(
        role=Role.USER,
        content=(
            EventPart(
                kind="recordatorio",
                text="tomar el jarabe",
                detail=FIRING_DETAIL,
                moment=FIRING_MOMENT,
                for_model="[resultado de sistema:recordatorio — …]",
                lost=lost,
            ),
        ),
        created_at=FIRING_MOMENT,
        status=MessageStatus.COMPLETE,
    )


def _with_tray(engine: Engine) -> MainWindow:
    return MainWindow(engine, has_tray=lambda: True)


def _spy_shutdown(monkeypatch: pytest.MonkeyPatch, engine: Engine) -> list[str]:
    shutdown: list[str] = []
    shut_down_for_real = engine.shut_down

    def _shut_down_spy(*args: object, **kwargs: object) -> None:
        shutdown.append("apagar")
        shut_down_for_real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(engine, "shut_down", _shut_down_spy)
    return shutdown


def _no_exit_truthfully(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    egresses: list[str] = []
    monkeypatch.setattr(
        main_window_module,
        "QApplication",
        type("QApplicationFalsa", (), {"quit": staticmethod(lambda: egresses.append("quit"))}),
    )
    return egresses


def test_with_tray_close_hides_window_and_does_not_shut_down_engine(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    shutdown = _spy_shutdown(monkeypatch, engine)
    window = _with_tray(engine)
    qtbot.addWidget(window)
    window.show()

    closed = window.close()

    assert closed is False, "el cierre tiene que quedar IGNORADO, no aceptado"
    assert window.isHidden()
    assert shutdown == [], "esconder no puede apagar el motor"
    assert engine._live() is not None


def test_without_tray_close_shuts_down_as_always(qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    shutdown = _spy_shutdown(monkeypatch, engine)
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.show()

    assert window.close() is True
    assert shutdown == ["apagar"]


def test_a_tray_that_appears_after_startup_does_not_hide_it(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main_window_module, "has_tray", lambda: True, raising=False)
    shutdown = _spy_shutdown(monkeypatch, engine)
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.show()

    assert window.close() is True, "sin bandeja cableada, la X cierra de verdad"
    assert not window.isVisible()
    assert shutdown == ["apagar"]


def test_the_tray_note_is_left_only_once(qtbot: QtBot, engine: Engine) -> None:
    window = _with_tray(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()

    window.close()
    text = window.chat.toPlainText()
    assert text.count("Sigo en la bandeja") == 1
    assert "Salir" in text

    window.show()
    window.close()
    assert window.chat.toPlainText().count("Sigo en la bandeja") == 1


def test_the_tray_note_waits_for_a_conversation_to_exist(qtbot: QtBot, engine: Engine) -> None:
    window = _with_tray(engine)
    qtbot.addWidget(window)
    assert window._conv is None, "sin conversacion abierta, como en la primera ejecucion"

    window.close()

    assert window.isHidden(), "esconderse en la bandeja no depende de la nota"
    window.show()
    window.items.new_button.click()
    window.close()

    assert window.chat.toPlainText().count("Sigo en la bandeja") == 1


def test_exit_shuts_down_once_and_requests_process_end(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    shutdown = _spy_shutdown(monkeypatch, engine)
    egresses = _no_exit_truthfully(monkeypatch)
    window = _with_tray(engine)
    qtbot.addWidget(window)
    window.show()

    window.exit_app()

    assert shutdown == ["apagar"]
    assert egresses == ["quit"]
    assert window._leaving is False, "la bandera se baja pase lo que pase"


def test_if_shut_down_blows_up_exit_does_not_end_process(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    egresses = _no_exit_truthfully(monkeypatch)
    shut_down_for_real = engine.shut_down

    def _shut_down_that_blows_up(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("el hilo motor no termino en 5000 ms")

    monkeypatch.setattr(engine, "shut_down", _shut_down_that_blows_up)
    notices: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: notices.append(str(a[2])))
    window = _with_tray(engine)
    qtbot.addWidget(window)
    window.show()
    try:
        window.exit_app()
        assert egresses == [], "con el hilo motor vivo no se sale del proceso"
        assert notices, "y se avisa, como hace la X sin bandeja"
        assert window._leaving is False
    finally:
        monkeypatch.setattr(engine, "shut_down", shut_down_for_real)
        shut_down_for_real()


def test_an_event_in_the_open_conversation_is_rendered_live(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None

    engine.fired_event.emit(conv, _firing(conv, lost=True))

    control = ChatView()
    qtbot.addWidget(control)
    control.load([_persisted_firing(lost=True)])
    assert window.chat.toHtml() == control.toHtml()
    assert "⏰ tomar el jarabe" in window.chat.toPlainText()
    assert "Sistema" in window.chat.toPlainText()


def test_an_event_from_another_conversation_marks_the_bar_and_does_not_render(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    another = window.items.active_conversation()
    assert another is not None
    window.items.new_button.click()
    opened = window.items.active_conversation()
    assert opened is not None and opened != another

    engine.fired_event.emit(another, _firing(another))

    assert "tomar el jarabe" not in window.chat.toPlainText()
    assert sum(window.items.marks(c).new for c in (another, opened)) == 1  # type: ignore[union-attr]


def test_an_event_without_a_conversation_does_not_touch_the_window(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    before = window.chat.toHtml()

    engine.fired_event.emit(-1, _firing(None))

    assert window.chat.toHtml() == before


def test_opening_a_conversation_removes_its_notices(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    retired_items: list[int] = []
    monkeypatch.setattr(engine, "retire_notices", retired_items.append)
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    first = window.items.active_conversation()
    assert first is not None
    window.items.new_button.click()
    second = window.items.active_conversation()
    assert second is not None

    assert retired_items, "abrir una conversación tiene que retirar sus avisos"
    assert retired_items[-1] == second
    window.items.choose(first)
    assert retired_items[-1] == first


def test_an_failure_to_retire_notices_does_not_prevent_opening_the_conversation(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()

    def _bursts(_conv_id: int) -> None:
        raise TimeoutError("el motor no respondio a tiempo")

    monkeypatch.setattr(engine, "retire_notices", _bursts)
    window.items.new_button.click()

    assert window.items.active_conversation() is not None
    assert window.composer.isEnabled()


def test_clicking_a_toast_bring_ups_window_and_opens_its_conversation(qtbot: QtBot, engine: Engine) -> None:
    window = _with_tray(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    first = window.items.active_conversation()
    assert first is not None
    window.items.new_button.click()
    assert window.items.active_conversation() != first
    window.items.set_mark(first)
    window.close()
    assert window.isHidden()

    engine.open_conversation.emit(first)

    assert not window.isHidden()
    assert window.items.active_conversation() == first
    assert not window.items.marks(first).new  # type: ignore[union-attr]


def test_an_opened_conversation_toast_only_unmarks_it(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None
    window.items.set_mark(conv)
    retired_items: list[int] = []
    monkeypatch.setattr(engine, "retire_notices", retired_items.append)

    assert window.items.marks(conv).new  # type: ignore[union-attr]

    engine.open_conversation.emit(conv)

    assert not window.items.marks(conv).new  # type: ignore[union-attr]
    assert retired_items == [conv]


def test_a_halfway_turn_toast_does_not_switch_conversations(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    first = window.items.active_conversation()
    assert first is not None
    window.items.new_button.click()
    opened = window.items.active_conversation()
    window.items.block_it(True)

    engine.open_conversation.emit(first)

    assert window.items.active_conversation() == opened


def test_opening_a_boundary_on_a_chip_teaches_it_already_in_that_chip(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)

    window.open_boundary_at("eventos")

    assert window.boundary.isVisible()
    assert window.boundary.chips["eventos"].isChecked()
    assert window.boundary.table.accessibleName() == EVENTS_TABLE_ACCESSIBLE_NAME
    window.boundary.close()


WITH_VOICE_ON_ANOTHER_KEY = (
    ONLY_LOCAL
    + """
[voz]
tecla = "Ctrl+Shift+H"
"""
)

WITH_AN_IMPOSSIBLE_KEY = (
    ONLY_LOCAL
    + """
[voz]
tecla = "Ctrl+Spce"
"""
)


@pytest.fixture
def voice_engine(
    tmp_path: Path, qapp: object, qtbot: QtBot, without_missing_files: None
) -> Iterator[tuple[Engine, FakeFactory]]:
    factory = FakeFactory(stt=FakeSttEngine(text="hola qué tal"), tts=FakeTtsEngine())
    m = engine_with_voice(tmp_path, factory)
    wait_voice(qtbot, m)
    yield m, factory
    m.shut_down()


def _select(window: MainWindow, text: str, since: int, until: int) -> None:
    box = window.composer.box
    box.setPlainText(text)
    cursor = box.textCursor()
    cursor.setPosition(since)
    cursor.setPosition(until, QTextCursor.MoveMode.KeepAnchor)
    box.setTextCursor(cursor)


def test_what_remains_groups_by_engine_with_its_size() -> None:
    text = voice_missing_text(models.whisper_files("small"))
    assert text == "Faltan modelos de voz: Whisper small (464 MB)"


def test_what_remains_lists_both_engines_when_both_are_missing() -> None:
    missing = models.whisper_files("tiny") + models.piper_files("es_ES-carlfm-x_low")
    text = voice_missing_text(missing)
    assert text.startswith("Faltan modelos de voz: Whisper tiny (")
    assert "Piper es_ES-carlfm-x_low (27 MB)" in text


def test_no_missing_items_no_voice_notice() -> None:
    assert voice_missing_text(()) == ""


def test_a_note_renders_and_survives_re_rendering(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    with_conversation(window)

    window._note("el micrófono se fue")

    assert "el micrófono se fue" in window.chat.toPlainText()
    window.chat._repaint()
    assert "el micrófono se fue" in window.chat.toPlainText()


def test_a_note_with_a_pending_response_waits_until_close(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    with_conversation(window)
    window.chat.begin_response("local")

    window._note("se cortó")

    assert "se cortó" not in window.chat.toPlainText()
    window.chat.close_response(MessageStatus.COMPLETE)
    assert "se cortó" in window.chat.toPlainText()


def test_a_note_does_not_allow_its_text_to_be_markdown(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    with_conversation(window)

    window._note("*hola* # no")

    assert "*hola* # no" in window.chat.toPlainText()


def test_a_too_short_clip_is_not_transcribed_and_says_so(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, _factory = voice_engine
    audio = FakeAudio(pcm(0.2))
    window = window_with_voice(qtbot, engine, audio)
    with_conversation(window)
    requested_items: list[str] = []
    monkeypatch.setattr(engine, "transcribe", lambda *args: requested_items.append("transcribir"))

    speak(window)

    assert requested_items == []
    assert TOO_SHORT_TEXT in window.chat.toPlainText()
    assert window.composer.state() is ComposerState.READY


def test_speaking_in_conversation_sends_the_transcribed_text_and_reads_the_response(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, factory = voice_engine
    install_reader(engine)
    audio = FakeAudio(pcm(1.0))
    window = window_with_voice(qtbot, engine, audio)
    with_conversation(window)
    window.composer.selector.setCurrentIndex(window.composer.selector.findData("lector"))
    on_engine: list[str] = []
    send_for_real = engine.send

    def _send_spyed(conv_id: int, text: str, provider_ident: str | None, *, consult: bool = False) -> None:
        on_engine.append(text)
        send_for_real(conv_id, text, provider_ident, consult=consult)

    monkeypatch.setattr(engine, "send", _send_spyed)
    events: list[str] = []
    engine.audio_ready.connect(lambda *_: events.append("audio"))
    engine.is_finished.connect(lambda *_: events.append("terminado"))

    with qtbot.waitSignal(engine.is_finished, timeout=10000):
        speak(window)

    assert on_engine == ["hola qué tal"], "lo transcrito sale como un turno mas"
    assert "hola qué tal" in window.chat.toPlainText()
    assert factory.stt_fake is not None
    assert [round(a.duration_s, 1) for a in factory.stt_fake.audios] == [1.0]
    assert events.index("audio") < events.index("terminado"), "la lectura no espera al final"
    qtbot.waitUntil(lambda: audio.written() > 0, timeout=5000)


def test_speaking_in_dictation_falls_into_the_box_with_cursor_at_end(
    qtbot: QtBot,
    tmp_path: Path,
    qapp: object,
    without_missing_files: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = FakeFactory(stt=FakeSttEngine(text="haz una lista"), tts=FakeTtsEngine())
    engine = engine_with_voice(tmp_path, factory, WITH_VOICE_IN_DICTATION)
    try:
        wait_voice(qtbot, engine)
        audio = FakeAudio(pcm(1.0))
        window = window_with_voice(qtbot, engine, audio)
        with_conversation(window)
        assert window.composer.current_mode() == DICTATION_MODE, "el modo sale de [voz]"
        sent_items: list[str] = []
        monkeypatch.setattr(engine, "send", lambda *args, **kwargs: sent_items.append("enviar"))

        with qtbot.waitSignal(engine.transcribed, timeout=10000):
            speak(window)

        assert window.composer.box.toPlainText() == "haz una lista"
        assert window.composer.box.textCursor().position() == len("haz una lista")
        assert sent_items == []
    finally:
        engine.shut_down()


def test_an_unintelligible_clip_is_said_instead_of_disappearing(
    qtbot: QtBot, tmp_path: Path, qapp: object, without_missing_files: None
) -> None:
    factory = FakeFactory(stt=FakeSttEngine(text="   "), tts=FakeTtsEngine())
    engine = engine_with_voice(tmp_path, factory)
    try:
        wait_voice(qtbot, engine)
        audio = FakeAudio(pcm(1.0))
        window = window_with_voice(qtbot, engine, audio)
        with_conversation(window)

        with qtbot.waitSignal(engine.transcribed, timeout=10000):
            speak(window)

        assert NOTHING_UNDERSTOOD_TEXT in window.chat.toPlainText()
        assert window.composer.box.toPlainText() == ""
    finally:
        engine.shut_down()


def test_a_transcription_from_another_conversation_does_not_leak(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]
) -> None:
    engine, _factory = voice_engine
    audio = FakeAudio()
    window = window_with_voice(qtbot, engine, audio)
    conv = with_conversation(window)

    engine.transcribed.emit(conv + 1, "esto es de otra charla", DICTATION_MODE)

    assert window.composer.box.toPlainText() == ""


def test_speaking_over_a_turn_puts_text_in_the_box(qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]) -> None:
    engine, _factory = voice_engine
    audio = FakeAudio()
    window = window_with_voice(qtbot, engine, audio)
    conv = with_conversation(window)
    window.composer.put_state(ComposerState.SENDING)

    engine.transcribed.emit(conv, "y otra cosa", CONVERSATION_MODE)

    assert window.composer.box.toPlainText() == "y otra cosa"
    assert TURN_IN_PROGRESS_TEXT in window.chat.toPlainText()


def test_switch_conversation_while_speaking_discards_clip(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, _factory = voice_engine
    audio = FakeAudio(pcm(1.0))
    window = window_with_voice(qtbot, engine, audio)
    conv_a = with_conversation(window)
    conv_b = with_conversation(window)
    assert window.items.choose(conv_a)
    requested_items: list[object] = []
    monkeypatch.setattr(engine, "transcribe", lambda *args: requested_items.append(args))

    window.composer.listening_started.emit()
    assert window.items.choose(conv_b)
    window.composer.listening_finished.emit()

    assert requested_items == [], "lo dicho en A no se transcribe (ni se envia) en B"
    assert OTHER_CONVERSATION_TEXT in window.chat.toPlainText()
    assert window.composer.state() is ComposerState.READY


def test_delete_conversation_while_speaking_discards_clip(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, _factory = voice_engine
    audio = FakeAudio(pcm(1.0))
    window = window_with_voice(qtbot, engine, audio)
    conv = with_conversation(window)
    requested_items: list[object] = []
    monkeypatch.setattr(engine, "transcribe", lambda *args: requested_items.append(args))

    window.composer.listening_started.emit()
    window._really_delete_conversation(conv)
    window.composer.listening_finished.emit()

    assert requested_items == []
    assert OTHER_CONVERSATION_TEXT in window.chat.toPlainText()


def test_releasing_twice_does_not_transcribe_the_same_clip_twice(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, _factory = voice_engine
    audio = FakeAudio(pcm(1.0))
    window = window_with_voice(qtbot, engine, audio)
    with_conversation(window)
    requested_items: list[object] = []
    monkeypatch.setattr(engine, "transcribe", lambda *args: requested_items.append(args))

    window.composer.listening_started.emit()
    window.composer.listening_finished.emit()
    window.composer.listening_finished.emit()

    assert len(requested_items) == 1


def test_speaking_over_a_turn_does_not_step_on_typing(qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]) -> None:
    engine, _factory = voice_engine
    window = window_with_voice(qtbot, engine, FakeAudio())
    conv = with_conversation(window)
    window.composer.put_state(ComposerState.SENDING)
    window.composer.box.setPlainText("lo que estaba escribiendo")
    window.composer.box.moveCursor(QTextCursor.MoveOperation.End)

    engine.transcribed.emit(conv, "y otra cosa", CONVERSATION_MODE)

    assert window.composer.box.toPlainText() == "lo que estaba escribiendo y otra cosa"
    assert TURN_IN_PROGRESS_TEXT in window.chat.toPlainText()


def test_speaking_twice_in_row_sums_the_two_transcriptions(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]
) -> None:
    engine, _factory = voice_engine
    window = window_with_voice(qtbot, engine, FakeAudio())
    conv = with_conversation(window)
    window.composer.put_state(ComposerState.IS_LISTENING)

    engine.transcribed.emit(conv, "lo primero", CONVERSATION_MODE)
    engine.transcribed.emit(conv, "y lo segundo", CONVERSATION_MODE)

    assert window.composer.box.toPlainText() == "lo primero y lo segundo"
    assert TURN_IN_PROGRESS_TEXT not in window.chat.toPlainText()


def test_speak_with_selected_text_does_not_consume_it(qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]) -> None:
    engine, _factory = voice_engine
    window = window_with_voice(qtbot, engine, FakeAudio())
    conv = with_conversation(window)
    window.composer.put_state(ComposerState.SENDING)
    _select(window, "hola mundo", 0, 4)

    engine.transcribed.emit(conv, "XXX", CONVERSATION_MODE)

    assert window.composer.box.toPlainText() == "hola XXX mundo"

    _select(window, "hola mundo", 4, 0)

    engine.transcribed.emit(conv, "XXX", CONVERSATION_MODE)

    assert window.composer.box.toPlainText() == "hola XXX mundo"


def test_sixty_second_limit_is_stated(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, _factory = voice_engine
    window = window_with_voice(qtbot, engine, FakeAudio(pcm(1.0)))
    conv = with_conversation(window)
    requested_items: list[tuple[object, ...]] = []
    monkeypatch.setattr(engine, "transcribe", lambda *args: requested_items.append(args))

    window.composer.listening_started.emit()
    window.recorder.limit.emit()
    assert window.composer.state() is ComposerState.IS_LISTENING
    window.composer.listening_finished.emit()

    assert VOICE_LIMIT_TEXT in window.chat.toPlainText()
    assert "60 s" in VOICE_LIMIT_TEXT
    assert [args[0] for args in requested_items] == [conv], "lo grabado hasta el tope se transcribe"
    assert TOO_SHORT_TEXT not in window.chat.toPlainText()


def test_microphone_that_never_opens_states_it_but_does_not_leave_window_listening(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]
) -> None:
    engine, _factory = voice_engine
    audio = FakeAudio(names=())
    window = window_with_voice(qtbot, engine, audio)
    with_conversation(window)

    window.composer.listening_started.emit()
    window.composer.listening_finished.emit()

    text = window.chat.toPlainText()
    assert text.count(NO_MICROPHONE) == 1
    assert TOO_SHORT_TEXT not in text
    assert window.composer.state() is ComposerState.READY


def test_click_microphone_silences_what_is_being_read(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, _factory = voice_engine
    audio = FakeAudio(pcm(1.0))
    window = window_with_voice(qtbot, engine, audio)
    conv = with_conversation(window)
    silenced: list[str] = []
    monkeypatch.setattr(engine, "silence", lambda: silenced.append("motor"))
    engine.audio_ready.emit(conv, chunk())
    qtbot.waitUntil(lambda: audio.written() > 0, timeout=5000)

    window.composer.listening_started.emit()

    assert audio.egresses[0].silent is True
    assert silenced == ["motor"]


def test_other_conversation_audio_is_not_enqueued(qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]) -> None:
    engine, _factory = voice_engine
    audio = FakeAudio()
    window = window_with_voice(qtbot, engine, audio)
    conv = with_conversation(window)

    engine.audio_ready.emit(conv + 1, chunk())

    assert not window.player.speaking()
    assert audio.egresses == []


def test_switch_conversation_silences_current_reading(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, _factory = voice_engine
    audio = FakeAudio()
    window = window_with_voice(qtbot, engine, audio)
    conv_a = with_conversation(window)
    conv_b = with_conversation(window)
    assert window.items.choose(conv_a)
    engine.audio_ready.emit(conv_a, chunk())
    qtbot.waitUntil(lambda: audio.written() > 0, timeout=5000)
    silenced: list[str] = []
    monkeypatch.setattr(engine, "silence", lambda: silenced.append("motor"))

    assert window.items.choose(conv_b)

    assert audio.egresses[0].silent is True
    assert silenced == ["motor"]


def test_create_a_new_conversation_silences_what_is_being_read(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, _factory = voice_engine
    audio = FakeAudio()
    window = window_with_voice(qtbot, engine, audio)
    conv = with_conversation(window)
    engine.audio_ready.emit(conv, chunk())
    qtbot.waitUntil(lambda: audio.written() > 0, timeout=5000)
    silenced: list[str] = []
    monkeypatch.setattr(engine, "silence", lambda: silenced.append("motor"))

    window.items.new_button.click()

    assert window.items.active_conversation() != conv
    assert audio.egresses[0].silent is True
    assert silenced == ["motor"]


def test_the_first_of_all_conversations_does_not_silence_anyone(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, _factory = voice_engine
    audio = FakeAudio()
    window = window_with_voice(qtbot, engine, audio)
    silenced: list[str] = []
    monkeypatch.setattr(engine, "silence", lambda: silenced.append("motor"))

    window.items.new_button.click()

    assert window.items.active_conversation() is not None
    assert silenced == []
    assert audio.egresses == []


def test_delete_conversation_being_read_mutes_it(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, _factory = voice_engine
    audio = FakeAudio()
    window = window_with_voice(qtbot, engine, audio)
    conv = with_conversation(window)
    engine.audio_ready.emit(conv, chunk())
    qtbot.waitUntil(lambda: audio.written() > 0, timeout=5000)
    silenced: list[str] = []
    monkeypatch.setattr(engine, "silence", lambda: silenced.append("motor"))

    window._really_delete_conversation(conv)

    assert audio.egresses[0].silent is True
    assert silenced == ["motor"]


def test_the_voice_egress_line_appears_outside_the_turn(qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]) -> None:
    engine, _factory = voice_engine
    window = window_with_voice(qtbot, engine, FakeAudio())
    conv = with_conversation(window)
    done_item = VoiceDone(destination="openai", action="transcribir", seconds=1.2, characters=0, usd_cost=0.0001)

    engine.voice_done.emit(conv, done_item)

    text = window.chat.toPlainText()
    assert "Salió del equipo" in text
    assert "1,2 s" in text


def test_the_voice_egress_line_enters_the_current_response(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]
) -> None:
    engine, _factory = voice_engine
    window = window_with_voice(qtbot, engine, FakeAudio())
    conv = with_conversation(window)
    window.chat.begin_response("local")
    done_item = VoiceDone(destination="openai", action="hablar", seconds=2.0, characters=140, usd_cost=None)

    engine.voice_done.emit(conv, done_item)
    window.chat.close_response(MessageStatus.COMPLETE)

    text = window.chat.toPlainText()
    assert "140 caracteres" in text
    assert "sin tarifa" in text


def test_a_voice_failure_is_rendered(qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]) -> None:
    engine, _factory = voice_engine
    window = window_with_voice(qtbot, engine, FakeAudio())
    conv = with_conversation(window)

    engine.voice_failed.emit(conv, "el motor de hablar no arrancó")

    assert "el motor de hablar no arrancó" in window.chat.toPlainText()


def test_voice_engine_reason_arrives_neutralized_to_chat(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]
) -> None:
    engine, _factory = voice_engine
    window = window_with_voice(qtbot, engine, FakeAudio())
    conv = with_conversation(window)

    engine.voice_failed.emit(conv, "openai respondi\u00f3 500: \u202egpj.exe\u200b")

    text = window.chat.toPlainText()
    assert "\u202e" not in text
    assert "\u200b" not in text
    assert "openai respondi\u00f3 500:" in text


def test_a_loudspeaker_that_does_not_open_is_rendered(qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]) -> None:
    engine, _factory = voice_engine
    audio = FakeAudio()
    audio.output_factory.error = NO_LOUDSPEAKER
    window = window_with_voice(qtbot, engine, audio)
    conv = with_conversation(window)

    with qtbot.waitSignal(window.player.failure, timeout=5000):
        engine.audio_ready.emit(conv, chunk())

    assert NO_LOUDSPEAKER in window.chat.toPlainText()


def test_with_remote_tts_post_turn_silence_explained(
    qtbot: QtBot, tmp_path: Path, qapp: object, without_missing_files: None
) -> None:
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())
    engine = engine_with_voice(tmp_path, factory, WITH_REMOTE_VOICE)
    try:
        _install(engine, FakeProvider(deltas=["ho", "la"], delta_delay=0.01, name="rapido"))
        window = window_with_voice(qtbot, engine, FakeAudio())
        with_conversation(window)
        window.composer.selector.setCurrentIndex(window.composer.selector.findData("rapido"))

        window.composer.box.setPlainText("hola")
        with qtbot.waitSignal(engine.is_finished, timeout=10000):
            window.composer.button.click()

        assert PREPARING_VOICE_TEXT in window.chat.toPlainText()
    finally:
        engine.shut_down()


def test_with_silence_on_does_not_announce_a_voice_that_will_not_play(
    qtbot: QtBot, tmp_path: Path, qapp: object, without_missing_files: None
) -> None:
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())
    engine = engine_with_voice(tmp_path, factory, WITH_REMOTE_VOICE)
    try:
        _install(engine, FakeProvider(deltas=["ho", "la"], delta_delay=0.01, name="rapido"))
        window = window_with_voice(qtbot, engine, FakeAudio())
        with_conversation(window)
        window.composer.selector.setCurrentIndex(window.composer.selector.findData("rapido"))
        window.composer.mute_button.setChecked(True)

        window.composer.box.setPlainText("hola")
        with qtbot.waitSignal(engine.is_finished, timeout=10000):
            window.composer.button.click()

        assert PREPARING_VOICE_TEXT not in window.chat.toPlainText()
    finally:
        engine.shut_down()


def _simulated_turn(window: MainWindow, conv: int, response: str) -> None:
    from proyecto_y.domain.streaming import Done, Usage

    window.chat.begin_response("local")
    window.chat.add_fragment(response)
    window._on_finish(conv, Done(usage=Usage(input_tokens=1, output_tokens=1), stop_reason="stop"))


def test_a_normal_turn_with_remote_tts_announces_voice_if_it_speaks(
    qtbot: QtBot, tmp_path: Path, qapp: object, without_missing_files: None
) -> None:
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())
    engine = engine_with_voice(tmp_path, factory, WITH_REMOTE_VOICE)
    try:
        wait_voice(qtbot, engine)
        window = window_with_voice(qtbot, engine, FakeAudio())
        conv = with_conversation(window)

        _simulated_turn(window, conv, "Hola, qué tal.")

        assert PREPARING_VOICE_TEXT in window.chat.toPlainText()
    finally:
        engine.shut_down()


def test_a_boundary_denial_does_not_announce_a_voice_that_will_not_sound(
    qtbot: QtBot, tmp_path: Path, qapp: object, without_missing_files: None
) -> None:
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())
    engine = engine_with_voice(tmp_path, factory, WITH_REMOTE_VOICE)
    try:
        wait_voice(qtbot, engine)
        window = window_with_voice(qtbot, engine, FakeAudio())
        conv = with_conversation(window)
        window.chat.begin_response("local")
        window.chat.add_fragment("Hola, qué tal.")
        engine.voice_done.emit(
            conv,
            VoiceDone(
                destination="openai",
                action="hablar",
                seconds=0.0,
                characters=14,
                usd_cost=None,
                denied=True,
                reason="Frontera: no se envió",
            ),
        )
        from proyecto_y.domain.streaming import Done, Usage

        window._on_finish(conv, Done(usage=Usage(input_tokens=1, output_tokens=1), stop_reason="stop"))

        assert PREPARING_VOICE_TEXT not in window.chat.toPlainText()
    finally:
        engine.shut_down()


def test_a_response_with_nothing_to_say_does_not_announce_voice(
    qtbot: QtBot, tmp_path: Path, qapp: object, without_missing_files: None
) -> None:
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())
    engine = engine_with_voice(tmp_path, factory, WITH_REMOTE_VOICE)
    try:
        wait_voice(qtbot, engine)
        window = window_with_voice(qtbot, engine, FakeAudio())
        conv = with_conversation(window)

        _simulated_turn(window, conv, "```python\nprint(1)\n```")

        assert PREPARING_VOICE_TEXT not in window.chat.toPlainText()
    finally:
        engine.shut_down()


def test_no_speaking_engine_voice_not_announced(
    qtbot: QtBot, tmp_path: Path, qapp: object, without_missing_files: None
) -> None:
    factory = FakeFactory(stt=FakeSttEngine(), tts=None)
    engine = engine_with_voice(tmp_path, factory, WITH_REMOTE_VOICE)
    try:
        wait_voice(qtbot, engine)
        assert engine.reading_available() is False
        window = window_with_voice(qtbot, engine, FakeAudio())
        conv = with_conversation(window)

        _simulated_turn(window, conv, "Hola, qué tal.")

        assert PREPARING_VOICE_TEXT not in window.chat.toPlainText()
    finally:
        engine.shut_down()


def test_a_bridge_failure_when_asking_about_reading_does_not_kill_the_turn_end(
    qtbot: QtBot,
    tmp_path: Path,
    qapp: object,
    without_missing_files: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())
    engine = engine_with_voice(tmp_path, factory, WITH_REMOTE_VOICE)
    try:
        wait_voice(qtbot, engine)
        window = window_with_voice(qtbot, engine, FakeAudio())
        conv = with_conversation(window)
        monkeypatch.setattr(engine, "reading_available", lambda: (_ for _ in ()).throw(TimeoutError("plazo")))

        _simulated_turn(window, conv, "Hola, qué tal.")

        assert PREPARING_VOICE_TEXT not in window.chat.toPlainText()
    finally:
        engine.shut_down()


def test_the_configured_key_does_the_same_as_the_button(qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]) -> None:
    engine, _factory = voice_engine
    window = window_with_voice(qtbot, engine, FakeAudio(pcm(1.0)))
    with_conversation(window)
    window.show()
    window.composer.box.setFocus()

    with qtbot.waitSignal(window.composer.listening_started, timeout=1000):
        qtbot.keyPress(window.composer.box, Qt.Key.Key_Space, Qt.KeyboardModifier.ControlModifier)
    assert window.composer.microphone_button.isDown()
    assert window.composer.state() is ComposerState.IS_LISTENING

    with qtbot.waitSignal(window.composer.listening_finished, timeout=1000):
        qtbot.keyRelease(window.composer.box, Qt.Key.Key_Space, Qt.KeyboardModifier.ControlModifier)
    assert not window.composer.microphone_button.isDown()
    assert window.composer.box.toPlainText() == "", "la tecla no escribe en la caja"


def test_the_repeated_key_when_held_down_does_not_restart_recording(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]
) -> None:
    engine, _factory = voice_engine
    window = window_with_voice(qtbot, engine, FakeAudio(pcm(1.0)))
    with_conversation(window)

    repeated = QKeyEvent(
        QEvent.Type.KeyPress,
        Qt.Key.Key_Space,
        Qt.KeyboardModifier.ControlModifier,
        0,
        0,
        0,
        " ",
        True,
    )
    with qtbot.assertNotEmitted(window.composer.listening_started):
        QApplication.sendEvent(window, repeated)
    assert window.composer.state() is ComposerState.READY


def test_the_key_exits_configuration_and_is_not_set(
    qtbot: QtBot, tmp_path: Path, qapp: object, without_missing_files: None
) -> None:
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())
    engine = engine_with_voice(tmp_path, factory, WITH_VOICE_ON_ANOTHER_KEY)
    try:
        wait_voice(qtbot, engine)
        window = window_with_voice(qtbot, engine, FakeAudio(pcm(1.0)))
        with_conversation(window)

        with qtbot.assertNotEmitted(window.composer.listening_started):
            qtbot.keyPress(window, Qt.Key.Key_Space, Qt.KeyboardModifier.ControlModifier)
        with qtbot.waitSignal(window.composer.listening_started, timeout=1000):
            qtbot.keyPress(
                window,
                Qt.Key.Key_H,
                Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
            )
    finally:
        engine.shut_down()


def test_a_nonexistent_voice_key_is_said(
    qtbot: QtBot, tmp_path: Path, qapp: object, without_missing_files: None
) -> None:
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())
    engine = engine_with_voice(tmp_path, factory, WITH_AN_IMPOSSIBLE_KEY)
    try:
        wait_voice(qtbot, engine)
        window = window_with_voice(qtbot, engine, FakeAudio())
        with_conversation(window)
        window.show()

        assert window.voice_notice.isVisible()
        assert invalid_key_text("Ctrl+Spce") in window.voice_notice.text()
        assert "Ctrl+Spce" in window.voice_notice.text()
        assert window.composer.microphone_button.isEnabled()
    finally:
        engine.shut_down()


def test_no_voice_key_does_nothing(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    with_conversation(window)
    assert not window.composer.microphone_button.isEnabled()

    with qtbot.assertNotEmitted(window.composer.listening_started):
        qtbot.keyPress(window, Qt.Key.Key_Space, Qt.KeyboardModifier.ControlModifier)


def test_voice_section_microphone_explains_why(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    with_conversation(window)

    assert not window.composer.microphone_button.isEnabled()
    assert "Configura [voz]" in window.composer.microphone_button.toolTip()
    assert not window.voice_notice.isVisible()


def test_no_conversation_microphone_shuts_down_with_rest(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]
) -> None:
    engine, _factory = voice_engine
    window = window_with_voice(qtbot, engine, FakeAudio())

    assert not window.composer.isEnabled()
    assert not window.composer.microphone_button.isEnabled()
    assert window.composer.microphone_button.toolTip() == MICROPHONE_HELP_TEXT


def test_the_mode_and_the_silence_arrive_at_the_engine(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, _factory = voice_engine
    modes: list[str] = []
    silences: list[bool] = []
    monkeypatch.setattr(engine, "put_mode", modes.append)
    monkeypatch.setattr(engine, "put_silence", silences.append)
    window = window_with_voice(qtbot, engine, FakeAudio())
    with_conversation(window)
    assert modes == [], "el refresco del catalogo NO devuelve el modo al Motor"

    window.composer.mode_button.setChecked(False)
    window.composer.mute_button.setChecked(True)

    assert modes == [DICTATION_MODE]
    assert silences == [True]

    window._refresh_catalog()

    assert window.composer.current_mode() == DICTATION_MODE, "el selector no vuelve al TOML"
    assert modes == [DICTATION_MODE], "y el Motor no recibe ningun modo nuevo"


def test_missing_models_are_named_with_size_and_can_be_downloaded(
    qtbot: QtBot, tmp_path: Path, qapp: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROYECTO_Y_MODELOS_VOZ", str(tmp_path / "modelos"))
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())
    engine = engine_with_voice(tmp_path, factory)
    try:
        qtbot.waitUntil(lambda: engine.voice_missing() != (), timeout=10000)
        window = window_with_voice(qtbot, engine, FakeAudio())
        window.show()
        downloads: list[str] = []
        monkeypatch.setattr(engine, "download_voice_models", lambda: downloads.append("descargar"))

        assert window.voice_notice.isVisible()
        assert "Whisper small (464 MB)" in window.voice_notice.text()
        assert window.download_voice_button.isVisible()
        assert not window.composer.microphone_button.isEnabled()

        window.download_voice_button.click()

        assert downloads == ["descargar"]
        assert factory.calls == [], "nada se construye mientras falten modelos"
    finally:
        engine.shut_down()


def test_download_progress_is_visible_and_notice_disappears_when_done(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]
) -> None:
    engine, _factory = voice_engine
    window = window_with_voice(qtbot, engine, FakeAudio())
    window.show()

    engine.download_progress.emit("12 / 464 MB")

    assert window.voice_notice.isVisible()
    assert window.voice_notice.text() == "12 / 464 MB"

    engine.download_progress.emit(PROGRESS_READY)

    assert not window.voice_notice.isVisible()
    assert window.voice_notice.text() == ""


def test_download_failure_stays_written_with_button_on_side(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]
) -> None:
    engine, _factory = voice_engine
    window = window_with_voice(qtbot, engine, FakeAudio())
    window.show()

    engine.download_progress.emit("sin conexión con huggingface.co")

    assert window.voice_notice.text() == "sin conexión con huggingface.co"
    assert window.download_voice_button.isVisible()


def test_a_bridge_failure_at_download_completion_does_not_kill_the_slot(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, _factory = voice_engine
    window = window_with_voice(qtbot, engine, FakeAudio())
    window.show()
    engine.download_progress.emit("sin conexión con huggingface.co")

    def _bursts() -> str | None:
        raise TimeoutError("el puente no contesto a tiempo")

    monkeypatch.setattr(engine, "problem", _bursts)

    engine.download_progress.emit(PROGRESS_READY)

    assert window.isVisible()
    assert window.voice_notice.text() == "sin conexión con huggingface.co"


def test_hide_in_tray_without_interrupting_read(qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]) -> None:
    engine, _factory = voice_engine
    audio = FakeAudio()
    window = window_with_voice(qtbot, engine, audio, has_tray=True)
    conv = with_conversation(window)
    window.show()
    engine.audio_ready.emit(conv, chunk())
    qtbot.waitUntil(lambda: audio.written() > 0, timeout=5000)
    already_written = audio.written()

    window.close()

    assert window.isHidden()
    engine.audio_ready.emit(conv, chunk())
    qtbot.waitUntil(lambda: audio.written() > already_written, timeout=5000)
    assert audio.egresses[0].silent is False


def test_hide_in_tray_while_loosely_holding_microphone(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, _factory = voice_engine
    audio = FakeAudio(pcm(1.0))
    window = window_with_voice(qtbot, engine, audio, has_tray=True)
    with_conversation(window)
    window.show()
    requested_items: list[str] = []
    monkeypatch.setattr(engine, "transcribe", lambda *args: requested_items.append("transcribir"))
    window.composer.listening_started.emit()
    assert window.composer.state() is ComposerState.IS_LISTENING

    window.close()
    window.composer.listening_finished.emit()

    assert audio.entry.stops == 1
    assert requested_items == []
    assert window.composer.state() is ComposerState.READY


def test_real_shut_down_silences_loudspeaker_and_releases_microphone(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]
) -> None:
    engine, _factory = voice_engine
    audio = FakeAudio(pcm(1.0))
    window = window_with_voice(qtbot, engine, audio)
    conv = with_conversation(window)
    window.composer.listening_started.emit()
    engine.audio_ready.emit(conv, chunk())
    qtbot.waitUntil(lambda: audio.written() > 0, timeout=5000)

    assert window.close() is True

    assert audio.egresses[0].silent is True
    assert audio.entry.stops == 1


def test_an_end_of_turn_with_the_microphone_pressed_does_not_release_it(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]
) -> None:
    engine, _factory = voice_engine
    window = window_with_voice(qtbot, engine, FakeAudio(pcm(1.0)))
    with_conversation(window)
    window.show()
    window.composer.put_state(ComposerState.SENDING)
    window.composer.listening_started.emit()

    window._end_of_turn()

    assert window.composer.state() is ComposerState.IS_LISTENING
    assert window.composer.level.isVisible()
    window.composer.listening_finished.emit()
    assert window.composer.state() is ComposerState.READY


def test_the_microphone_level_reaches_the_bar(qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]) -> None:
    engine, _factory = voice_engine
    window = window_with_voice(qtbot, engine, FakeAudio(pcm(1.0)))
    with_conversation(window)
    window.composer.listening_started.emit()

    window.recorder.level.emit(0.42)

    assert window.composer.level.value() == 42


def test_stop_silence_and_also_what_remains_playing(qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]) -> None:
    engine, _factory = voice_engine
    audio = FakeAudio()
    window = window_with_voice(qtbot, engine, audio)
    conv = with_conversation(window)
    engine.audio_ready.emit(conv, chunk())
    qtbot.waitUntil(lambda: audio.written() > 0, timeout=5000)

    window.composer.stopped.emit()

    assert audio.egresses[0].silent is True


INVALID_VOICE_MODE = (
    ONLY_LOCAL
    + """
[voz]
modo = "gritando"
"""
)


def test_with_voice_section_broken_window_opens_same(qtbot: QtBot, tmp_path: Path, qapp: object) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(INVALID_VOICE_MODE, encoding="utf-8")
    engine = Engine(tmp_path / "t.db", config)
    engine.start_up()
    try:
        window = MainWindow(engine)
        qtbot.addWidget(window)

        assert "[voz]" in window.notice.text()
        assert not window.composer.isEnabled()
        assert not window.composer.microphone_button.isEnabled()
        assert window.composer.current_mode() == CONVERSATION_MODE
        assert not window.voice_notice.isVisible()
    finally:
        engine.shut_down()


USED_MEMORY = MemoryPart(
    memories=(SeenMemory(number=14, origin="usuario", date="01/09/2026", text="alérgico"),),
    fragments=(SeenFragment(title="Nóminas", date="02/09/2026", excerpt="…"),),
)


def _done() -> Done:
    return Done(usage=Usage(input_tokens=1, output_tokens=1), stop_reason="end_turn")


def test_memory_button_opens_window_not_modal(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)

    window.memory_button.click()

    assert window.memory.isVisible()
    assert not window.memory.isModal(), "la Memoria convive con el chat, no lo bloquea"
    assert window.memory.parent() is window
    window.memory.close()


def test_the_memory_line_is_rendered_live_and_without_anchor(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    window.chat.begin_response("local")

    engine.used_memory.emit(conv, USED_MEMORY)
    line = render.memory_line(1, 1, 0, no_vectors=False, trimmed_items=0)
    qtbot.waitUntil(lambda: line in window.chat.toPlainText(), timeout=1000)

    assert window.chat.accumulated_text == ""
    assert "1 recuerdo" in window.chat.toPlainText()
    assert "href=" not in window.chat.toHtml(), "en vivo no hay ancla"


MEMORY_WITH_DOCUMENTS = MemoryPart(
    memories=(SeenMemory(number=14, origin="usuario", date="01/09/2026", text="alérgico"),),
    fragments=(SeenFragment(title="Nóminas", date="02/09/2026", excerpt="…"),),
    documents=(
        SeenChunk(7, "contrato.pdf", "p. 3", "la fianza", "Fianza"),
        SeenChunk(7, "contrato.pdf", "p. 4", "el plazo", "Plazo"),
    ),
)


def test_live_line_counts_documents_too(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    window.chat.begin_response("local")

    engine.used_memory.emit(conv, MEMORY_WITH_DOCUMENTS)
    line = render.memory_line(1, 1, 1)
    qtbot.waitUntil(lambda: line in window.chat.toPlainText(), timeout=1000)

    assert window.chat.accumulated_text == ""
    assert "1 recuerdo · 1 fragmento · 1 documento" in window.chat.toPlainText()
    assert "href=" not in window.chat.toHtml(), "en vivo no hay ancla"


def test_memory_of_another_conversation_does_not_touch_current(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    window.chat.begin_response("local")

    before = window.chat.toPlainText()

    engine.used_memory.emit(conv + 999, USED_MEMORY)
    qtbot.wait(120)

    assert window.chat.accumulated_text == ""
    assert window.chat.toPlainText() == before
    assert window._memory_in_turn is None


def test_ending_a_turn_with_memory_refreshes_the_view(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    window.chat.begin_response("local")
    engine.used_memory.emit(conv, USED_MEMORY)
    reloads: list[int] = []
    monkeypatch.setattr(window.chat, "load", lambda messages: reloads.append(len(messages)))

    window._on_finish(conv, _done())

    assert len(reloads) == 1


def test_empty_memory_does_not_reload_or_erase_live_rendered_content(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    window.chat.begin_response("local")
    engine.used_memory.emit(conv, MemoryPart(memories=(), fragments=()))
    assert window.chat.accumulated_text == ""
    qtbot.wait(120)
    assert "🧠" not in window.chat.toPlainText(), "una memoria vacia no pinta linea"
    reloads: list[int] = []
    monkeypatch.setattr(window.chat, "load", lambda messages: reloads.append(len(messages)))

    window._on_finish(conv, _done())

    assert reloads == []
    assert window._memory_in_turn is None


def test_a_turn_without_memory_reloads_nothing(qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    window.chat.begin_response("local")
    reloads: list[int] = []
    monkeypatch.setattr(window.chat, "load", lambda messages: reloads.append(len(messages)))

    window._on_finish(conv, _done())

    assert reloads == []


def test_tool_and_memory_in_same_turn_reload_once(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    window.chat.begin_response("local")
    engine.used_memory.emit(conv, USED_MEMORY)
    engine.consultation_done.emit(conv, DONE_ITEM)
    reloads: list[int] = []
    monkeypatch.setattr(window.chat, "load", lambda messages: reloads.append(len(messages)))

    window._on_finish(conv, _done())

    assert len(reloads) == 1


def test_memory_of_another_turn_is_not_lost_when_this_ends(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    window._memory_in_turn = conv + 999
    reloads: list[int] = []
    monkeypatch.setattr(window.chat, "load", lambda messages: reloads.append(len(messages)))

    window._on_finish(conv, _done())

    assert reloads == []
    assert window._memory_in_turn == conv + 999


def test_a_failure_and_a_cancellation_clear_the_memory_marking(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)

    window.chat.begin_response("local")
    window._memory_in_turn = conv
    window._on_failure(conv, AuthFailed("local", "sin clave"))
    assert window._memory_in_turn is None

    window.chat.begin_response("local")
    window._memory_in_turn = conv
    window._on_cancel(conv)
    assert window._memory_in_turn is None


def test_an_end_of_turn_refreshes_the_open_memory_window(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from proyecto_y.domain.errors import ProviderUnavailable

    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)

    refreshments: list[str] = []
    monkeypatch.setattr(window.memory, "refresh_if_visible", lambda: refreshments.append("refresco"))

    engine.is_finished.emit(conv, _done())
    engine.failure.emit(conv, ProviderUnavailable("x", "un fallo cualquiera"))
    engine.cancelled.emit(conv)

    assert len(refreshments) == 3


def test_refresh_memory_failure_does_not_kill_slot(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)

    def _bursts() -> None:
        raise TimeoutError("el motor no respondió en 5 s")

    monkeypatch.setattr(window.memory, "refresh_if_visible", _bursts)

    window._refresh_memory()


def test_blacklist_receives_private_conversations(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    settings: list[frozenset[int]] = []
    monkeypatch.setattr(engine, "private_items", lambda: frozenset({7}))
    monkeypatch.setattr(
        window.items,
        "put_grouped",
        lambda _rows, _active, private_items=frozenset(), **_k: settings.append(private_items),
    )

    window._refresh_conversations()

    assert settings == [frozenset({7})]


def test_mark_private_reaches_engine_and_reloads_active(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    marked_items: list[tuple[int, bool]] = []
    monkeypatch.setattr(engine, "mark_private", lambda c, p: marked_items.append((c, p)))
    reloads: list[int] = []
    monkeypatch.setattr(window.chat, "load", lambda messages: reloads.append(len(messages)))

    window.items.requested_private.emit(conv, True)

    assert marked_items == [(conv, True)]
    assert len(reloads) == 1


def test_mark_private_another_conversation_does_not_reload_chat(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    monkeypatch.setattr(engine, "mark_private", lambda _c, _p: None)
    reloads: list[int] = []
    monkeypatch.setattr(window.chat, "load", lambda messages: reloads.append(len(messages)))

    window.items.requested_private.emit(conv + 999, True)

    assert reloads == []


def test_mark_private_failure_notifies_without_trace(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    notices: list[str] = []
    monkeypatch.setattr(window, "_with_notice", lambda function, what: notices.append(what))

    window.items.requested_private.emit(conv, True)

    assert notices == ["marcar la conversación como privada"]


def test_undo_record_reaches_the_engine_and_crosses_out_the_line(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    undone: list[int] = []
    monkeypatch.setattr(engine, "undo_remember", lambda n: undone.append(n))
    strikethroughs: list[tuple[str, int]] = []
    monkeypatch.setattr(window.chat, "mark_undone", lambda o, n: strikethroughs.append((o, n)))

    window.chat.undo_request.emit("recordar", 14)

    assert undone == [14]
    assert strikethroughs == [("recordar", 14)]


def test_undo_forget_calls_the_other_half(qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    remember: list[int] = []
    forget: list[int] = []
    monkeypatch.setattr(engine, "undo_remember", lambda n: remember.append(n))
    monkeypatch.setattr(engine, "undo_forget", lambda n: forget.append(n))
    strikethroughs: list[tuple[str, int]] = []
    monkeypatch.setattr(window.chat, "mark_undone", lambda o, n: strikethroughs.append((o, n)))

    window.chat.undo_request.emit("olvidar", 12)

    assert forget == [12]
    assert remember == []
    assert strikethroughs == [("olvidar", 12)]


def test_a_failure_when_undoing_it_notifies_and_does_not_strike_through(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)

    def _bursts(_number: int) -> None:
        raise TimeoutError("el motor no respondió en 5 s")

    monkeypatch.setattr(engine, "undo_remember", _bursts)
    strikethroughs: list[tuple[str, int]] = []
    monkeypatch.setattr(window.chat, "mark_undone", lambda o, n: strikethroughs.append((o, n)))
    boxes: list[QMessageBox] = []
    monkeypatch.setattr(QMessageBox, "exec", lambda self: boxes.append(self))

    window.chat.undo_request.emit("recordar", 14)

    assert strikethroughs == []
    assert boxes and "deshacer" in boxes[0].text()


ECHO = MemoryActionDone(operation="recordar", number=14, text="Soy alérgico a las nueces", reason="")


def test_the_echo_of_a_reminding_is_rendered_live_without_anchor(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    window.chat.begin_response("local")

    engine.memory_action.emit(conv, ECHO)

    running_total = window.chat.accumulated_text
    assert (
        running_total
        == render.memory_action_line("recordar", 14, "Soy alérgico a las nueces", "", neutralize=True) + "\n\n"
    )
    assert "Recordado #14" in running_total
    assert "deshacer:" not in running_total, "en vivo no hay ancla"


def test_live_echo_marks_the_turn_and_reload_bring_the_anchor(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    window.chat.begin_response("local")
    engine.memory_action.emit(conv, ECHO)
    assert window._memory_in_turn == conv
    reloads: list[int] = []
    monkeypatch.setattr(window.chat, "load", lambda messages: reloads.append(len(messages)))

    window._on_finish(conv, _done())

    assert len(reloads) == 1


def test_live_echo_allows_no_live_links_or_controls(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    window.chat.begin_response("local")

    engine.memory_action.emit(
        conv,
        MemoryActionDone(operation="recordar", number=7, text="pulsa [x](http://e)\x07 aquí", reason=""),
    )

    running_total = window.chat.accumulated_text
    assert "[x](http://e)" not in running_total, "el enlace se escapa"
    assert "\x07" not in running_total, "los controles no sobreviven"
    assert "pulsa" in running_total and "aquí" in running_total


def test_an_echo_from_another_conversation_does_not_touch_the_current_one(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    window.chat.begin_response("local")

    engine.memory_action.emit(conv + 999, ECHO)

    assert window.chat.accumulated_text == ""
    assert window._memory_in_turn is None


def test_the_reload_condition_is_the_same_as_the_anchor(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    is_empty = MemoryPart(memories=(), fragments=())

    assert render.anchored_memory(is_empty) is False
    assert "](" not in render.collapsible_block_markdown((is_empty,), False, 0)
    window.chat.begin_response("local")
    engine.used_memory.emit(conv, is_empty)
    assert window._memory_in_turn is None

    assert render.anchored_memory(USED_MEMORY) is True
    assert "](" in render.collapsible_block_markdown((USED_MEMORY,), False, 0)
    engine.used_memory.emit(conv, USED_MEMORY)
    assert window._memory_in_turn == conv


def _footer(window: MainWindow) -> list[object]:
    for candidate in window.boundary_button.parentWidget().findChildren(QHBoxLayout):
        widgets = [candidate.itemAt(i).widget() for i in range(candidate.count())]
        if window.boundary_button in widgets:
            return widgets
    raise AssertionError("no se encontro el pie")


def test_footer_icons_go_in_their_order(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)

    row = _footer(window)

    assert row.index(window.documents_button) == row.index(window.settings_button) + 1
    assert row.index(window.memory_button) == row.index(window.documents_button) + 1
    assert row.index(window.boundary_button) == row.index(window.memory_button) + 1


def test_mark_private_repaints_lock_bar(qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    monkeypatch.setattr(engine, "mark_private", lambda _c, _p: None)
    monkeypatch.setattr(engine, "private_items", lambda: frozenset({conv}))

    window.items.requested_private.emit(conv, True)

    assert window.items.marks(conv).private  # type: ignore[union-attr]
    assert window.items.private_button.isChecked()


def test_mark_private_failure_repaints_bar_equally(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)

    def _bursts(_c: int, _p: bool) -> None:
        raise RuntimeError("La memoria no está disponible: revisa proveedores.toml")

    monkeypatch.setattr(engine, "mark_private", _bursts)
    window.items.private_button.setChecked(True)
    boxes: list[QMessageBox] = []
    monkeypatch.setattr(QMessageBox, "exec", lambda self: boxes.append(self))

    window.items.requested_private.emit(conv, True)

    assert boxes, "el fallo se dice"
    assert not window.items.private_button.isChecked(), "y el boton vuelve a la verdad"
    assert not window.items.marks(conv).private  # type: ignore[union-attr]


def test_a_denied_echo_does_not_reload_the_conversation(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    window.chat.begin_response("local")

    engine.memory_action.emit(
        conv,
        MemoryActionDone(operation="recordar", number=0, text="", reason="ya lo tenías"),
    )

    assert "No recordado" in window.chat.accumulated_text, "la linea SI se pinta"
    assert window._memory_in_turn is None
    reloads: list[int] = []
    monkeypatch.setattr(window.chat, "load", lambda messages: reloads.append(len(messages)))

    window._on_finish(conv, _done())

    assert reloads == []


def test_mark_private_refreshes_open_memory_window(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    monkeypatch.setattr(engine, "mark_private", lambda _c, _p: None)
    refreshments: list[str] = []
    monkeypatch.setattr(window.memory, "refresh_if_visible", lambda: refreshments.append("refresco"))

    window.items.requested_private.emit(conv, True)

    assert refreshments == ["refresco"]


def test_undo_refreshes_open_memory_window(qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    monkeypatch.setattr(engine, "undo_remember", lambda _n: None)
    monkeypatch.setattr(window.chat, "mark_undone", lambda _o, _n: None)
    refreshments: list[str] = []
    monkeypatch.setattr(window.memory, "refresh_if_visible", lambda: refreshments.append("refresco"))

    window.chat.undo_request.emit("recordar", 14)

    assert refreshments == ["refresco"]


def test_the_two_gestures_reach_the_memory_window_for_real(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    monkeypatch.setattr(engine, "mark_private", lambda _c, _p: None)
    monkeypatch.setattr(engine, "undo_forget", lambda _n: None)
    window.memory.show()
    questions: list[str] = []
    monkeypatch.setattr(engine, "memories", lambda: questions.append("recuerdos") or [])
    monkeypatch.setattr(engine, "memory_state", lambda: questions.append("estado") or dict(MEMORY_STATE))

    window.items.requested_private.emit(conv, True)
    assert questions == ["recuerdos", "estado"]

    questions.clear()
    window.chat.undo_request.emit("olvidar", 12)
    assert questions == ["recuerdos", "estado"]

    window.memory.close()


MEMORY_STATE: dict[str, object] = {
    "model": "bge-m3",
    "dims": 1024,
    "fragments": 3,
    "pending_ones": 0,
    "error": "",
    "vectors": True,
    "vectores_error": None,
}


def test_documents_button_opens_window_not_modal(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)

    window.documents_button.click()

    assert window.documents.isVisible()
    assert not window.documents.isModal(), "los Documentos conviven con el chat"
    assert window.documents.parent() is window
    assert window.documents.windowTitle() == "Documentos"
    assert window.documents.footer.text().startswith("Índice:")
    window.documents.close()


def test_an_end_of_turn_refreshes_the_open_documents_window(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from proyecto_y.domain.errors import ProviderUnavailable

    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)

    refreshments: list[str] = []
    monkeypatch.setattr(window.documents, "refresh_if_visible", lambda: refreshments.append("refresco"))

    engine.is_finished.emit(conv, _done())
    engine.failure.emit(conv, ProviderUnavailable("x", "un fallo cualquiera"))
    engine.cancelled.emit(conv)

    assert len(refreshments) == 3


def test_an_failure_to_refresh_documents_does_not_kill_the_slot(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)

    def _bursts() -> None:
        raise TimeoutError("el motor no respondió en 5 s")

    monkeypatch.setattr(window.documents, "refresh_if_visible", _bursts)

    window._refresh_documents()


def test_open_anchor_opens_path_given_by_engine(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    document = tmp_path / "contrato.pdf"
    document.write_bytes(b"%PDF-1.4\n")
    requested_items: list[int] = []
    opened: list[QUrl] = []
    monkeypatch.setattr(engine, "document_path", lambda id_: requested_items.append(id_) or document)
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url))

    window.chat.open_request.emit(7)

    assert requested_items == [7]
    assert [url.toLocalFile() for url in opened] == [document.as_posix()]


def test_open_anchor_with_none_notifies_and_opens_nothing(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    with_conversation(window)
    opened: list[QUrl] = []
    monkeypatch.setattr(engine, "document_path", lambda _id: None)
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url))

    window.chat.open_request.emit(7)

    assert opened == []
    assert DOCUMENT_WONT_OPEN_TEXT in window.chat.toPlainText()
    assert "Documentos" in DOCUMENT_WONT_OPEN_TEXT, "y dice donde mirarlo"
    assert "permiso" in DOCUMENT_WONT_OPEN_TEXT, "y los DOS motivos, no uno"
    assert "índice" in DOCUMENT_WONT_OPEN_TEXT


def test_engine_failure_on_opening_document_does_not_kill_slot(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    notified_items: list[str] = []
    monkeypatch.setattr(window, "_with_notice", lambda function, what: notified_items.append(what))

    window.chat.open_request.emit(7)

    assert notified_items == ["abrir el documento"]


@pytest.fixture
def verified_engine(tmp_path: Path, qapp: object, qtbot: QtBot) -> Iterator[Engine]:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    m = Engine(tmp_path / "t.db", config)
    with qtbot.waitSignal(m.reasoning_checked, timeout=10000):
        m.start_up()
    yield m
    m.shut_down()


def _spy_reasoning(
    monkeypatch: pytest.MonkeyPatch,
    engine: Engine,
    responses: dict[str | None, tuple[bool, str]],
) -> list[str | None]:
    questions: list[str | None] = []

    def _spy(provider_ident: str | None) -> tuple[bool, str]:
        questions.append(provider_ident)
        return responses[provider_ident]

    monkeypatch.setattr(engine, "reasoning_available", _spy)
    return questions


def _help_with(reason: str) -> str:
    return f"{reason}\n{THINK_HELP_TEXT}"


def test_on_opening_and_changing_selector_it_asks_with_the_turn_destination(
    qtbot: QtBot, verified_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = verified_engine
    _install_consultation(engine)
    questions = _spy_reasoning(
        monkeypatch,
        engine,
        {
            None: (True, ""),
            "casa": (False, REASON_UNKNOWN),
            "nube": (False, REASON_ONLY_LOCAL),
        },
    )
    window = MainWindow(engine)
    qtbot.addWidget(window)
    selector = window.composer.selector
    button = window.composer.think_button

    assert window.composer.current_provider() == AUTO
    assert questions == [None], "al abrir, una sola pregunta, con «auto» como None"
    assert button.isEnabledTo(window.composer)
    assert button.toolTip() == THINK_HELP_TEXT

    selector.setCurrentIndex(selector.findData("casa"))
    assert questions[-1] == "casa"
    assert not button.isEnabledTo(window.composer)
    assert button.toolTip() == _help_with(REASON_UNKNOWN)

    selector.setCurrentIndex(selector.findData(CONSULT))
    assert questions[-1] is None, "«consultar» responde el local: None, como en _enviar"
    assert button.isEnabledTo(window.composer)
    assert button.toolTip() == THINK_HELP_TEXT

    selector.setCurrentIndex(selector.findData("nube"))
    assert questions[-1] == "nube"
    assert button.toolTip() == _help_with(REASON_ONLY_LOCAL)

    selector.setCurrentIndex(selector.findData(AUTO))
    assert questions[-1] is None
    assert button.isEnabledTo(window.composer)
    assert questions == [None, "casa", None, "nube", None], "una pregunta por cambio"


def test_verified_reasoning_asks_again_even_if_read_doesnt_change(
    qtbot: QtBot, verified_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = verified_engine
    responses: dict[str | None, tuple[bool, str]] = {None: (False, REASON_CHECKING)}
    questions = _spy_reasoning(monkeypatch, engine, responses)
    window = MainWindow(engine)
    qtbot.addWidget(window)
    button = window.composer.think_button
    assert button.toolTip() == _help_with(REASON_CHECKING)

    engine._on_engine(engine.reasoning_checked.emit)
    qtbot.waitUntil(lambda: len(questions) == 2, timeout=3000)
    assert button.toolTip() == _help_with(REASON_CHECKING)

    responses[None] = (True, "")
    engine._on_engine(engine.reasoning_checked.emit)
    qtbot.waitUntil(lambda: button.isEnabledTo(window.composer), timeout=3000)
    assert button.toolTip() == THINK_HELP_TEXT
    assert questions == [None, None, None]


def test_an_check_that_ends_during_the_first_read_is_not_lost(
    qtbot: QtBot, verified_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = verified_engine
    questions: list[str | None] = []

    def _spy(provider_ident: str | None) -> tuple[bool, str]:
        questions.append(provider_ident)
        if len(questions) == 1:
            engine._on_engine(engine.reasoning_checked.emit)
            return False, REASON_CHECKING
        return True, ""

    monkeypatch.setattr(engine, "reasoning_available", _spy)
    window = MainWindow(engine)
    qtbot.addWidget(window)
    button = window.composer.think_button
    assert not button.isEnabledTo(window.composer), "la primera lectura era la vieja"

    qtbot.waitUntil(lambda: button.isEnabledTo(window.composer), timeout=3000)
    assert questions == [None, None]


def test_refresh_catalog_asks_again(qtbot: QtBot, verified_engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    engine = verified_engine
    responses: dict[str | None, tuple[bool, str]] = {None: (False, REASON_FAILED)}
    questions = _spy_reasoning(monkeypatch, engine, responses)
    window = MainWindow(engine)
    qtbot.addWidget(window)
    assert questions == [None]

    responses[None] = (True, "")
    window._refresh_catalog()

    assert questions == [None, None]
    assert window.composer.think_button.isEnabledTo(window.composer)


def test_without_chosen_provider_button_remains_disabled_and_no_reasoning_occurs(
    qtbot: QtBot, verified_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = verified_engine
    _install(engine, FakeProvider(name="rapido"))
    questions = _spy_reasoning(monkeypatch, engine, {None: (True, ""), "rapido": (True, "")})
    window = MainWindow(engine)
    qtbot.addWidget(window)
    selector = window.composer.selector
    selector.setCurrentIndex(selector.findData("rapido"))
    window.composer.think_button.setChecked(True)
    assert window.composer.think() is True
    before = len(questions)

    _install(engine, FakeProvider(name="otro"))
    window._refresh_catalog()

    assert window.composer.current_provider() is None
    assert len(questions) == before, "sin destino no se pregunta a nadie"
    assert not window.composer.think_button.isEnabledTo(window.composer)
    assert window.composer.think_button.toolTip() == THINK_HELP_TEXT
    assert window.composer.think() is False


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("el motor no respondio a tiempo"),
        RuntimeError("el motor no esta arrancado"),
    ],
    ids=["plazo", "puente"],
)
def test_if_question_fails_button_shuts_down_without_modal(
    qtbot: QtBot, verified_engine: Engine, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    engine = verified_engine
    questions: list[str | None] = []

    def _bursts(provider_ident: str | None) -> tuple[bool, str]:
        questions.append(provider_ident)
        raise error

    monkeypatch.setattr(engine, "reasoning_available", _bursts)
    dialogs: list[str] = []

    def _fake_exec(self: QMessageBox) -> int:
        dialogs.append(self.text())
        return int(QMessageBox.StandardButton.Ok)

    monkeypatch.setattr(QMessageBox, "exec", _fake_exec)

    window = MainWindow(engine)
    qtbot.addWidget(window)
    button = window.composer.think_button
    assert not button.isEnabledTo(window.composer)
    assert button.toolTip() == _help_with(REASON_FAILED)

    button.setToolTip("")
    engine._on_engine(engine.reasoning_checked.emit)
    qtbot.waitUntil(lambda: len(questions) == 2, timeout=3000)
    assert button.toolTip() == _help_with(REASON_FAILED)

    button.setToolTip("")
    window.composer.selector.setCurrentIndex(window.composer.selector.findData("local"))
    assert questions == [None, None, "local"]
    assert button.toolTip() == _help_with(REASON_FAILED)
    assert not button.isEnabledTo(window.composer)
    assert dialogs == []


def test_send_with_thinking_marked_requests_reasoning_and_without_marking_does_not_pass_it(
    qtbot: QtBot, verified_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from proyecto_y.providers.catalog import ProviderCatalog

    engine = verified_engine
    local = FakeProvider(name="local", deltas=["hola"], reasons=True)
    clumsy = FakeProvider(name="torpe", deltas=["hola"], reasons=False)
    catalog = ProviderCatalog({"local": local, "torpe": clumsy})
    engine._on_engine(lambda: engine.services.use_catalog(catalog))
    engine._on_engine_async(engine.services.check_reasoning)
    assert engine.reasoning_available(None) == (True, "")

    window = MainWindow(engine)
    qtbot.addWidget(window)
    with_conversation(window)
    button = window.composer.think_button
    assert button.isEnabled()
    assert not button.isChecked(), "arranca apagado"

    calls: list[dict[str, object]] = []
    send_for_real = engine.send

    def _send_spyed(conv_id: int, text: str, provider_ident: str | None, **kwargs: bool) -> None:
        calls.append(dict(kwargs))
        send_for_real(conv_id, text, provider_ident, **kwargs)

    monkeypatch.setattr(engine, "send", _send_spyed)

    button.setChecked(True)
    window.composer.box.setPlainText("piensa esto")
    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        window.composer.button.click()
    assert calls == [{"consult": False, "think": True}]
    assert local.reason_per_call == [True]

    selector = window.composer.selector
    selector.setCurrentIndex(selector.findData("torpe"))
    assert not button.isEnabled()
    assert button.isChecked(), "la marca se queda para cuando se vuelva"
    window.composer.box.setPlainText("este no sabe")
    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        window.composer.button.click()
    assert calls[-1] == {"consult": False}, "marcado, pero el destino no sabe pensar"
    assert clumsy.reason_per_call == [False]

    selector.setCurrentIndex(selector.findData(AUTO))
    button.setChecked(False)
    window.composer.box.setPlainText("y esto no")
    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        window.composer.button.click()
    assert calls[-1] == {"consult": False}, "sin marcar, ni siquiera razonar=False"
    assert local.reason_per_call == [True, False]


def test_with_engine_shutdown_a_late_signal_does_not_ask(
    qtbot: QtBot, verified_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = verified_engine
    questions = _spy_reasoning(monkeypatch, engine, {None: (True, "")})
    window = MainWindow(engine)
    qtbot.addWidget(window)
    assert questions == [None]

    engine.shut_down()
    engine.reasoning_checked.emit()
    window.composer.selector.setCurrentIndex(window.composer.selector.findData("local"))

    assert questions == [None]
    assert window.composer.think_button.isEnabledTo(window.composer)


REASONED_LIVE = ReasoningPart("pienso en el café", 17.2)


def test_the_reasoning_of_the_open_conversation_is_seen_thinking_and_folding(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    window.chat.begin_response("local")

    engine.reasoning.emit(conv, "pienso en el café")
    qtbot.waitUntil(lambda: "pienso en el café" in window.chat.toPlainText(), timeout=1000)
    assert "💭 Pensando…" in window.chat.toPlainText()

    engine.reasoning_done.emit(conv, REASONED_LIVE)
    qtbot.waitUntil(lambda: "💭 Pensó 17 s" in window.chat.toPlainText(), timeout=1000)
    assert "Pensando" not in window.chat.toPlainText()
    assert window.chat.accumulated_text == ""


def test_the_zone_of_another_conversation_does_not_render_anything(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    window.chat.begin_response("local")
    before = window.chat.toPlainText()

    engine.reasoning.emit(conv + 999, "ajeno")
    engine.reasoning_done.emit(conv + 999, REASONED_LIVE)
    engine.used_memory.emit(conv + 999, USED_MEMORY)
    qtbot.wait(120)

    assert window.chat.toPlainText() == before
    assert not window.chat._counter.isActive()
    window.chat.add_fragment("la respuesta")
    window.chat.close_response(MessageStatus.COMPLETE)
    assert window.chat._messages[-1].content[:-1] == (), "ninguna parte ajena en el mensaje"


def test_foreign_reasoning_does_not_leak_into_self(qtbot: QtBot, engine: Engine) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    window.chat.begin_response("local")
    engine.reasoning.emit(conv, "propio")
    engine.reasoning.emit(conv + 999, " ajeno")
    qtbot.waitUntil(lambda: "propio" in window.chat.toPlainText(), timeout=1000)
    assert "ajeno" not in window.chat.toPlainText()

    engine.reasoning_done.emit(conv, REASONED_LIVE)
    engine.reasoning_done.emit(conv + 999, ReasoningPart("ajeno", 99.0))
    qtbot.waitUntil(lambda: "Pensó 17 s" in window.chat.toPlainText(), timeout=1000)
    assert "Pensó 99 s" not in window.chat.toPlainText()


def test_used_memory_goes_to_zone_and_not_to_text(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    window.chat.begin_response("local")
    settings: list[MemoryPart] = []
    monkeypatch.setattr(window.chat, "put_memory", settings.append)

    engine.used_memory.emit(conv, USED_MEMORY)

    assert settings == [USED_MEMORY]
    assert window.chat.accumulated_text == ""
    assert window._memory_in_turn == conv


def test_a_turn_that_reasons_deploys_without_reload(
    qtbot: QtBot, verified_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = verified_engine
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    ids: list[int] = []
    history = engine.history

    def _spy(conv_id: int) -> list[Message]:
        ids.append(conv_id)
        return history(conv_id)

    monkeypatch.setattr(engine, "history", _spy)
    window.chat.begin_response("local")
    engine.reasoning.emit(conv, "pienso en el café")
    engine.reasoning_done.emit(conv, REASONED_LIVE)
    engine.fragment.emit(conv, "la respuesta")

    window._on_finish(conv, _done())

    index = len(window.chat._messages) - 1
    assert window.chat._messages[index].content == (
        REASONED_LIVE,
        TextPart("la respuesta"),
    )
    assert f'href="plegar:{index}"' in window.chat.toHtml()
    window.chat.anchorClicked.emit(QUrl(f"plegar:{index}"))
    assert "pienso en el café" in window.chat.toPlainText()
    assert ids == []


def test_reasoning_does_not_add_any_reload(qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    window.chat.begin_response("local")
    engine.reasoning.emit(conv, "pienso")
    engine.reasoning_done.emit(conv, REASONED_LIVE)
    reloads: list[int] = []
    monkeypatch.setattr(window.chat, "load", lambda messages: reloads.append(len(messages)))

    window._on_finish(conv, _done())

    assert reloads == []


def test_reasoning_and_memory_with_anchor_reload_once(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    conv = with_conversation(window)
    window.chat.begin_response("local")
    engine.used_memory.emit(conv, USED_MEMORY)
    engine.reasoning.emit(conv, "pienso")
    engine.reasoning_done.emit(conv, REASONED_LIVE)
    reloads: list[int] = []
    monkeypatch.setattr(window.chat, "load", lambda messages: reloads.append(len(messages)))

    window._on_finish(conv, _done())

    assert len(reloads) == 1
