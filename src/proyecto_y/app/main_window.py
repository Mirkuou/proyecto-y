"""La ventana principal."""

from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, time, timedelta

from PySide6.QtCore import QEvent, QEventLoop, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QCloseEvent,
    QDesktopServices,
    QKeyEvent,
    QKeySequence,
    QShortcut,
    QShowEvent,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from proyecto_y.app import render
from proyecto_y.app.assistant_state import StateCoordinator
from proyecto_y.app.audio import (
    SECONDS_LIMIT,
    InputFactory,
    OutputFactory,
    Player,
    Recorder,
)
from proyecto_y.app.boundary_window import BoundaryWindow
from proyecto_y.app.bridge import PROGRESS_READY, Engine
from proyecto_y.app.chat_view import ChatView
from proyecto_y.app.composer import (
    AUTO,
    CONSULT,
    CONVERSATION_MODE,
    DICTATION_MODE,
    Composer,
    ComposerState,
)
from proyecto_y.app.confirm_dialog import ConfirmDialog
from proyecto_y.app.conversation_list import ConversationList, now_local
from proyecto_y.app.documents_window import DocumentsWindow
from proyecto_y.app.icons import IconButton
from proyecto_y.app.mcp_permission_dialog import McpPermissionDialog
from proyecto_y.app.memory_window import MemoryWindow
from proyecto_y.app.permission_dialog import PermissionDialog
from proyecto_y.app.services import REASON_FAILED
from proyecto_y.app.settings_dialog import (
    SettingsDialog,
    create_theme_notice,
    month_start,
    render_theme_notices,
)
from proyecto_y.app.status_line import StatusLine, TrimmedLabel
from proyecto_y.app.theme import ThemeManager
from proyecto_y.appearance import ConversationRow
from proyecto_y.boundary.policy import (
    ConfirmationRequest,
    ConfirmationResponse,
    UserDecision,
)
from proyecto_y.domain.errors import ProviderError
from proyecto_y.domain.messages import (
    MemoryPart,
    Message,
    MessageStatus,
    ReasoningPart,
    Role,
    TextPart,
)
from proyecto_y.domain.streaming import (
    SPEAK_ACTION,
    ConsultationDone,
    Done,
    FiredEvent,
    MemoryActionDone,
    VoiceDone,
    indicates_cut,
    with_reasoning,
)
from proyecto_y.events.text import neutralize
from proyecto_y.mcp.mcp_guardian import McpPermissionDecision, McpPermissionRequest, McpPermissionResponse
from proyecto_y.permissions.guardian import PermissionDecision, PermissionRequest, PermissionResponse
from proyecto_y.state import Snapshot, line_text_of
from proyecto_y.voice.engines import AudioChunk, ModelFile
from proyecto_y.voice.models import megabytes
from proyecto_y.voice.spoken_text import for_speaking

CLOSE_MS = 5000

IN_TRAY_TEXT = "Sigo en la bandeja; «Salir» está en su menú"

MIN_LISTENING_S = 0.3

TOO_SHORT_TEXT = "Demasiado corto"
NOTHING_UNDERSTOOD_TEXT = "No he entendido nada"
VOICE_LIMIT_TEXT = f"Se cortó a los {int(SECONDS_LIMIT)} s"
TURN_IN_PROGRESS_TEXT = "Hay un turno en curso: lo que has dicho queda en la caja"
OTHER_CONVERSATION_TEXT = "Cambiaste de conversación mientras hablabas: lo dicho se descarta"
DOCUMENT_WONT_OPEN_TEXT = (
    "No se puede abrir ese documento: ya no está en el índice, o su carpeta perdió el permiso. Míralo en «Documentos»."
)
PREPARING_VOICE_TEXT = "Preparando la voz…"

DOWNLOAD_VOICE_LABEL = "Descargar"

WIDTH_BELOW = 784
BAR_WIDTH = 260
MIDNIGHT_MARGIN = 5000


def until_midnight(now: datetime) -> timedelta:
    midnight = datetime.combine(now.date() + timedelta(days=1), time(0), tzinfo=now.tzinfo)
    return midnight.astimezone(UTC) - now.astimezone(UTC)


VOICE_REASON_LIMIT = render.EVENT_TEXT_LIMIT


def invalid_key_text(key: str) -> str:
    return f"La tecla de voz «{key}» no es una combinación válida"


def voice_missing_text(missing: Sequence[ModelFile]) -> str:
    if not missing:
        return ""
    sizes: dict[str, int] = {}
    for file in missing:
        sizes[file.engine] = sizes.get(file.engine, 0) + file.bytes
    parts = [f"{_model_name(engine)} ({megabytes(size)} MB)" for engine, size in sizes.items()]
    return f"Faltan modelos de voz: {', '.join(parts)}"


def _model_name(engine: str) -> str:
    family, _, variant = engine.partition(":")
    return f"{family.capitalize()} {variant}".strip()


def _selector_target(provider: str) -> tuple[str | None, bool]:
    consult = provider == CONSULT
    destination = None if provider in (AUTO, CONSULT) else provider
    return destination, consult


class MainWindow(QMainWindow):
    state_changed = Signal(object)

    def __init__(
        self,
        engine: Engine,
        parent: QWidget | None = None,
        *,
        has_tray: Callable[[], bool] = lambda: False,
        input_factory: InputFactory | None = None,
        output_factory: OutputFactory | None = None,
        theme: ThemeManager | None = None,
        clock: Callable[[], datetime] = now_local,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Proyecto Y")
        self._engine = engine
        self._theme = theme
        self._clock = clock
        self._grouped_day: date | None = None
        self._conv: int | None = None
        self._discarded_voice: int | None = None
        self._titles: dict[int, str] = {}
        self._has_tray = has_tray
        self._leaving = False
        self._tray_note_given = False
        self._consultation_in_turn: int | None = None
        self._memory_in_turn: int | None = None

        self.items = ConversationList()
        self.chat = ChatView()
        self.composer = Composer()
        self.title = TrimmedLabel()
        self.title.setObjectName("conversationTitle")
        self.title.setAccessibleName("Título de la conversación")
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.settings_button = IconButton("settings", "Ajustes")
        self.documents_button = IconButton("file-text", "Documentos")
        self.memory_button = IconButton("brain", "Memoria")
        self.boundary_button = IconButton("shield", "Frontera")
        self.notice = QLabel()
        self.notice.setObjectName("notice")
        self.notice.setAccessibleName("Aviso")
        self.notice.setWordWrap(True)
        self.notice.setTextFormat(Qt.TextFormat.PlainText)
        self.create_config_button = QPushButton("Crear proveedores.toml desde el ejemplo")
        self.create_config_button.setObjectName("noticeButton")
        self.voice_notice = QLabel()
        self.voice_notice.setObjectName("voiceNotice")
        self.voice_notice.setAccessibleName("Aviso de voz")
        self.voice_notice.setWordWrap(True)
        self.voice_notice.setTextFormat(Qt.TextFormat.PlainText)
        self.download_voice_button = QPushButton(DOWNLOAD_VOICE_LABEL)
        self.download_voice_button.setObjectName("noticeButton")
        self.voice_notice.setVisible(False)
        self.download_voice_button.setVisible(False)
        self.theme_notice = create_theme_notice()
        self.status_line = StatusLine()
        self.status_line.setAccessibleName("Estado del asistente")
        self.status_line.follow(
            self.composer.text_indent,
            (self.composer.box, self.composer.box.viewport()),
        )
        self.status_line.hide()

        self.footer = QFrame()
        self.footer.setObjectName("sidebarFooter")
        footer_row = QHBoxLayout(self.footer)
        footer_row.setContentsMargins(10, 6, 10, 8)
        footer_row.setSpacing(2)
        for button in (
            self.settings_button,
            self.documents_button,
            self.memory_button,
            self.boundary_button,
        ):
            footer_row.addWidget(button)
        footer_row.addStretch(1)
        self.bar = QFrame()
        self.bar.setObjectName("sidebar")
        self.bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        bar_column = QVBoxLayout(self.bar)
        bar_column.setContentsMargins(0, 12, 0, 0)
        bar_column.setSpacing(6)
        bar_column.addWidget(self.items, stretch=1)
        bar_column.addWidget(self.footer)

        self.header = QFrame()
        self.header.setObjectName("chatHeader")
        self.header.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        header_row = QHBoxLayout(self.header)
        header_row.setContentsMargins(22, 6, 14, 6)
        header_row.addWidget(self.title, stretch=1)
        header_row.addWidget(self.items.conversation_actions)

        self.notices_strip = QWidget()
        self.notices_strip.setObjectName("noticesStrip")
        notices_column = QWidget()
        notices_column.setMaximumWidth(WIDTH_BELOW)
        notices = QVBoxLayout(notices_column)
        notices.setContentsMargins(0, 0, 0, 0)
        notices.setSpacing(6)
        for notice in (
            self.notice,
            self.create_config_button,
            self.voice_notice,
            self.download_voice_button,
            self.theme_notice,
        ):
            notices.addWidget(notice)
        for notice_button in (self.create_config_button, self.download_voice_button):
            notices.setAlignment(notice_button, Qt.AlignmentFlag.AlignLeft)
        notices_row = QHBoxLayout(self.notices_strip)
        notices_row.setContentsMargins(16, 8, 16, 0)
        notices_row.addStretch(1)
        notices_row.addWidget(notices_column, stretch=100)
        notices_row.addStretch(1)

        below = QVBoxLayout()
        below.setContentsMargins(16, 4, 16, 14)
        below.setSpacing(6)
        for widget in (self.status_line, self.composer):
            widget.setMaximumWidth(WIDTH_BELOW)
            row = QHBoxLayout()
            row.addStretch(1)
            row.addWidget(widget, stretch=100)
            row.addStretch(1)
            below.addLayout(row)

        panel = QWidget()
        panel.setObjectName("chatPanel")
        panel.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        right_side = QVBoxLayout(panel)
        right_side.setContentsMargins(0, 0, 0, 0)
        right_side.setSpacing(0)
        right_side.addWidget(self.header)
        right_side.addWidget(self.notices_strip)
        right_side.addWidget(self.chat, stretch=1)
        right_side.addLayout(below)

        divider = QSplitter()
        divider.setHandleWidth(1)
        divider.setChildrenCollapsible(False)
        divider.addWidget(self.bar)
        divider.addWidget(panel)
        divider.setStretchFactor(1, 1)
        divider.setSizes([BAR_WIDTH, 920])
        self.setCentralWidget(divider)
        self.resize(1180, 760)

        self.boundary = BoundaryWindow(self._engine, self)
        self.memory = MemoryWindow(self._engine, self)
        self.documents = DocumentsWindow(self._engine, self)
        self._boundary_dialog: tuple[int, ConfirmDialog] | None = None
        self._permission_dialog: tuple[int, PermissionDialog] | None = None
        self._mcp_permission_dialog: tuple[int, McpPermissionDialog] | None = None

        self._voice_key = QKeySequence()
        self._listening_conv: int | None = None
        self._voice_spoken_in_turn = False
        self._voice_mode_applied = False
        self._tts_voice = ""
        self.recorder = Recorder(input_factory, microphone=self._engine.voice_config().microphone, parent=self)
        self.player = Player(output_factory, parent=self)
        self._state = StateCoordinator(self)
        self._state.changed.connect(self._render_state)
        self.player.speaking_changed.connect(self._state.voice)

        self.items.selected.connect(self._open_conversation)
        self.items.new_requested.connect(self._new_conversation)
        self.items.requested_deletion.connect(self._delete_conversation)
        self.items.requested_private.connect(self._mark_private)
        self.chat.undo_request.connect(self._undo_memory)
        self.chat.open_request.connect(self._open_document)
        self.composer.sent.connect(self._send)
        self.composer.stopped.connect(self._engine.halt)
        self.composer.provider_changed.connect(self._refresh_think)
        self.settings_button.clicked.connect(self._open_settings)
        self.boundary_button.clicked.connect(self._open_boundary)
        self.memory_button.clicked.connect(self._open_memory)
        self.documents_button.clicked.connect(self._open_documents)
        self.create_config_button.clicked.connect(self._create_config)
        self.download_voice_button.clicked.connect(self._download_voice_models)
        self.stop_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self.stop_shortcut.activated.connect(self.composer.halt_if_turn)
        self.new_shortcut = QShortcut(QKeySequence(QKeySequence.StandardKey.New), self)
        self.new_shortcut.activated.connect(self._new_shortcut)
        self.stop_shortcut.setAutoRepeat(False)
        self.new_shortcut.setAutoRepeat(False)
        self._midnight = QTimer(self)
        self._midnight.setSingleShot(True)
        self._midnight.setTimerType(Qt.TimerType.PreciseTimer)
        self._midnight.timeout.connect(self._on_day_change)
        self._arm_midnight()

        self.composer.listening_started.connect(self._begin_listening)
        self.composer.listening_finished.connect(self._finish_listening)
        self.composer.mode_changed.connect(self._engine.put_mode)
        self.composer.silence_changed.connect(self._engine.put_silence)
        self.composer.stopped.connect(self.player.silence)
        self.recorder.level.connect(self.composer.put_level)
        self.recorder.failure.connect(self._on_microphone_failure)
        self.recorder.limit.connect(self._on_voice_limit)
        self.player.failure.connect(self._note)
        self.player.failure.connect(lambda _reason: self._state.voice_failed())

        engine.transcribed.connect(self._on_transcribe)
        engine.transcription_finished.connect(self._on_finishing_transcription)
        engine.audio_ready.connect(self._on_audio)
        engine.voice_done.connect(self._on_voice_done)
        engine.voice_failed.connect(self._on_voice_failure)
        engine.download_progress.connect(self._on_download_progress)

        engine.fragment.connect(self._on_fragment)
        engine.reasoning.connect(self._on_reasoning)
        engine.reasoning_done.connect(self._on_reasoning_done)
        engine.is_finished.connect(self._on_finish)
        engine.failure.connect(self._on_failure)
        engine.cancelled.connect(self._on_cancel)
        engine.rerouted.connect(self._on_reroute)
        engine.consultation_started.connect(self._on_consultation_started)
        engine.consultation_done.connect(self._on_consultation_made)
        engine.requested_confirmation.connect(self._on_request_confirmation)
        engine.expired_confirmation.connect(self._on_confirmation_expiry)
        engine.requested_permission.connect(self._on_request_permission)
        engine.expired_permission.connect(self._on_permission_expiry)
        engine.requested_mcp_permission.connect(self._on_request_mcp_permission)
        engine.expired_mcp_permission.connect(self._on_mcp_permission_expiry)
        engine.fired_event.connect(self._on_fire_event)
        engine.open_conversation.connect(self._on_opening_from_outside)
        engine.used_memory.connect(self._on_memory_used)
        engine.memory_action.connect(self._on_memory_action)
        engine.reasoning_checked.connect(self._refresh_think)
        engine.is_finished.connect(lambda *_: self._refresh_boundary())
        engine.failure.connect(lambda *_: self._refresh_boundary())
        engine.cancelled.connect(lambda *_: self._refresh_boundary())
        engine.rerouted.connect(lambda *_: self._refresh_boundary())
        engine.consultation_done.connect(lambda *_: self._refresh_boundary())
        engine.is_finished.connect(lambda *_: self._refresh_memory())
        engine.failure.connect(lambda *_: self._refresh_memory())
        engine.cancelled.connect(lambda *_: self._refresh_memory())
        engine.is_finished.connect(lambda *_: self._refresh_documents())
        engine.failure.connect(lambda *_: self._refresh_documents())
        engine.cancelled.connect(lambda *_: self._refresh_documents())

        if self._theme is not None:
            self._theme.changed_notices.connect(self._render_theme_notices)
        self._render_theme_notices()

        self._refresh_catalog()
        if self._theme is None:
            self._refresh_conversations()

    def open_conversations(self) -> None:
        self._refresh_conversations()

    def _refresh_catalog(self) -> None:
        problem = self._engine.problem()
        self.notice.setText(problem or "")
        self.notice.setVisible(bool(problem))
        self.create_config_button.setVisible(bool(problem) and not self._engine.has_config())
        self.composer.put_providers(self._engine.providers(), consultant=self._engine.consultant())
        self._refresh_think()
        self._refresh_voice()
        self._update_availability()

    def _refresh_think(self) -> None:
        if not self._engine.isRunning():
            return
        provider = self.composer.current_provider()
        if provider is None:
            self.composer.put_reasoning_available(False, "")
            return
        destination, _consult = _selector_target(provider)
        try:
            available, reason = self._engine.reasoning_available(destination)
        except Exception:
            available, reason = False, REASON_FAILED
        self.composer.put_reasoning_available(available, reason)

    def _refresh_voice(self) -> None:
        available, reason = self._engine.voice_available()
        self.composer.put_voice_available(available, reason)
        config = self._engine.voice_config()
        if not self._voice_mode_applied:
            self.composer.put_mode(config.mode)
            self._voice_mode_applied = True
        self._voice_key = QKeySequence(config.key)
        self._tts_voice = config.tts
        broken_key = config.key if config.key and not self._voice_key.toString() else ""
        self._put_voice_notice(self._engine.voice_missing(), broken_key)

    def _put_voice_notice(self, missing: Sequence[ModelFile], broken_key: str) -> None:
        text_models = voice_missing_text(missing)
        text_key = invalid_key_text(broken_key) if broken_key else ""
        lines = [line for line in (text_models, text_key) if line]
        self.voice_notice.setText("\n".join(lines))
        self.voice_notice.setVisible(bool(lines))
        self.download_voice_button.setVisible(bool(text_models))

    def _refresh_conversations(self, *, quiet: bool = False) -> None:
        rows = [
            ConversationRow(conv_id, title, activity)
            for conv_id, title, activity in self._engine.list_conversations_with_activity()
        ]
        now = self._clock()
        self._titles = {row.id: row.title for row in rows}
        if self._conv is None and rows:
            self._load_conversation(rows[0].id)
        self.items.put_grouped(rows, self._conv, private_items=self._engine.private_items(), now=now, quiet=quiet)
        self._grouped_day = now.date()
        self._update_availability()

    def _update_availability(self) -> None:
        self.composer.setEnabled(
            self._engine.problem() is None and self._conv is not None and self.composer.current_provider() is not None
        )

    def _open_conversation(self, conv_id: int) -> None:
        self._with_notice(lambda: self._load_conversation(conv_id), "abrir la conversación")

    def _load_conversation(self, conv_id: int) -> None:
        if conv_id != self._conv:
            self._silence_voice()
            self._state.conversation_changed()
        self._conv = conv_id
        self.title.put(self._titles.get(conv_id, ""))
        self.chat.load(self._engine.history(conv_id))
        self._update_availability()
        self.items.uncheck(conv_id)
        self._retire_notices(conv_id)

    def _silence_voice(self) -> None:
        self.player.silence()
        self._engine.silence()

    def _retire_notices(self, conv_id: int) -> None:
        try:
            self._engine.retire_notices(conv_id)
        except Exception:
            return

    def _new_conversation(self) -> None:
        self._with_notice(self._create_new_conversation, "crear la conversación")

    def _new_shortcut(self) -> None:
        if not self.items.blocked:
            self._new_conversation()

    def _create_new_conversation(self) -> None:
        new = self._engine.create_conversation(render.PROVISIONAL_TITLE)
        if self._conv is not None:
            self._silence_voice()
            self._state.conversation_changed()
        self._conv = new
        self._refresh_conversations()
        self._load_conversation(self._conv)

    def _delete_conversation(self, conv_id: int) -> None:
        self._with_notice(lambda: self._really_delete_conversation(conv_id), "borrar la conversación")

    def _really_delete_conversation(self, conv_id: int) -> None:
        if self._engine.busy():
            return
        self._engine.delete_conversation(conv_id)
        quiet = self._conv != conv_id
        if self._conv == conv_id:
            self._silence_voice()
            self._state.conversation_changed()
            self._conv = None
            self.chat.load([])
            self.title.put("")
        self._refresh_conversations(quiet=quiet)

    def _send(self, text: str, provider: str) -> None:
        self._with_notice(lambda: self._process_sending(text, provider), "enviar el mensaje")

    def _process_sending(self, text: str, provider: str) -> None:
        if self._conv is None:
            return
        conv = self._conv
        destination, consult = _selector_target(provider)
        no_name = self._titles.get(conv) == render.PROVISIONAL_TITLE

        self.chat.add_message(
            Message(
                role=Role.USER,
                content=(TextPart(text),),
                created_at=datetime.now(UTC),
            )
        )
        self.composer.put_state(ComposerState.SENDING)
        self._voice_spoken_in_turn = False
        self._state.turn(True)
        self.player.new_turn()
        self._discarded_voice = None
        self.items.block_it(True)
        self.settings_button.setEnabled(False)
        self.chat.begin_response(destination)
        self._engine.send(conv, text, destination, consult=consult, **with_reasoning(self.composer.think()))

        if no_name:
            title = render.title_from(text)
            self._engine.rename_conversation(conv, title)
            self._titles[conv] = title
            self.items.rename(conv, title)
            self.title.put(title)

    def _end_of_turn(self) -> None:
        self.composer.put_state(ComposerState.READY)
        self.items.block_it(False)
        self.settings_button.setEnabled(True)
        self._reorder_bar()

    def _arm_midnight(self) -> None:
        missing_part = until_midnight(self._clock())
        self._midnight.start(max(0, int(missing_part.total_seconds() * 1000)) + MIDNIGHT_MARGIN)

    def _on_day_change(self) -> None:
        if not self.items.blocked:
            self._reorder_bar(quiet=True)
        self._arm_midnight()

    def _on_return(self) -> None:
        if self._clock().date() != self._grouped_day and not self.items.blocked:
            self._reorder_bar(quiet=True)
            self._arm_midnight()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._on_return()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange:
            self._on_return()

    def _reorder_bar(self, *, quiet: bool = False) -> None:
        if self._engine.isRunning():
            try:
                self._refresh_conversations(quiet=quiet)
            except Exception:
                return

    def _on_fragment(self, conv_id: int, text: str) -> None:
        if conv_id == self._conv:
            self.chat.add_fragment(text)

    def _on_reasoning(self, conv_id: int, text: str) -> None:
        if conv_id != self._conv:
            return
        self._state.reasoning(True)
        self.chat.add_reasoning(text)

    def _on_reasoning_done(self, conv_id: int, part: ReasoningPart) -> None:
        if conv_id != self._conv:
            return
        self._state.reasoning(False)
        self.chat.close_reasoning(part)

    def _on_finish(self, conv_id: int, event: Done) -> None:
        if conv_id != self._conv:
            return
        self._state.turn(False)
        state = MessageStatus.TRUNCADO if indicates_cut(event.stop_reason) else MessageStatus.COMPLETE
        response = self.chat.accumulated_text
        self.chat.close_response(state)
        self._end_of_turn()
        self._reload_if_blocked(conv_id)
        self._notify_remote_voice(response)

    def _reload_if_blocked(self, conv_id: int) -> None:
        had_consultation = self._consultation_in_turn == conv_id
        had_memory = self._memory_in_turn == conv_id
        if had_consultation:
            self._consultation_in_turn = None
        if had_memory:
            self._memory_in_turn = None
        if not (had_consultation or had_memory):
            return
        try:
            self.chat.load(self._engine.history(conv_id))
        except Exception:
            return

    def _on_failure(self, conv_id: int, error: ProviderError) -> None:
        if conv_id != self._conv:
            return
        self._state.failed_turn()
        self._discarded_voice = conv_id
        self._silence_voice()
        self._consultation_in_turn = None
        self._memory_in_turn = None
        self.chat.close_response(MessageStatus.FAILED_ITEM, error)
        self._end_of_turn()

    def _on_cancel(self, conv_id: int) -> None:
        if conv_id != self._conv:
            return
        self._state.turn(False)
        self._consultation_in_turn = None
        self._memory_in_turn = None
        self.chat.close_response(MessageStatus.TRUNCADO)
        self._end_of_turn()

    def _on_fire_event(self, _conv_id: int, firing: FiredEvent) -> None:
        if firing.conv_id is None:
            return
        if firing.conv_id == self._conv:
            self.chat.add_apart(render.firing_message(firing))
        else:
            self.items.set_mark(firing.conv_id)
        if not self.items.blocked:
            self._reorder_bar(quiet=True)

    def _on_opening_from_outside(self, conv_id: int) -> None:
        self.show()
        self.raise_()
        self.activateWindow()
        if conv_id == self._conv:
            self.items.uncheck(conv_id)
            self._retire_notices(conv_id)
            return
        if self.items.blocked:
            return
        self.items.choose(conv_id)

    def exit_app(self) -> None:
        self._leaving = True
        try:
            closed = self.close()
        finally:
            self._leaving = False
        if closed:
            QApplication.quit()

    def open_boundary_at(self, chip: str) -> None:
        self._with_notice(lambda: self._really_open_boundary_at(chip), "abrir Frontera")

    def _really_open_boundary_at(self, chip: str) -> None:
        self.boundary.choose_chip(chip)
        self._really_open_boundary()

    def _open_boundary(self) -> None:
        self._with_notice(self._really_open_boundary, "abrir Frontera")

    def _really_open_boundary(self) -> None:
        self.boundary.refresh()
        self.boundary.show()
        self.boundary.raise_()
        self.boundary.activateWindow()

    def _refresh_boundary(self) -> None:
        try:
            self.boundary.refresh_if_visible()
        except Exception:
            return

    def _open_memory(self) -> None:
        self._with_notice(self._really_open_memory, "abrir Memoria")

    def _really_open_memory(self) -> None:
        self.memory.refresh()
        self.memory.show()
        self.memory.raise_()
        self.memory.activateWindow()

    def _refresh_memory(self) -> None:
        try:
            self.memory.refresh_if_visible()
        except Exception:
            return

    def _open_documents(self) -> None:
        self._with_notice(self._really_open_documents, "abrir Documentos")

    def _really_open_documents(self) -> None:
        self.documents.refresh()
        self.documents.show()
        self.documents.raise_()
        self.documents.activateWindow()

    def _refresh_documents(self) -> None:
        try:
            self.documents.refresh_if_visible()
        except Exception:
            return

    def _open_document(self, document_id: int) -> None:
        self._with_notice(lambda: self._really_open_document(document_id), "abrir el documento")

    def _really_open_document(self, document_id: int) -> None:
        path = self._engine.document_path(document_id)
        if path is None:
            self._note(DOCUMENT_WONT_OPEN_TEXT)
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _on_memory_used(self, conv_id: int, part: MemoryPart) -> None:
        if conv_id != self._conv:
            return
        self.chat.put_memory(part)
        if render.anchored_memory(part):
            self._memory_in_turn = conv_id

    def _on_memory_action(self, conv_id: int, done_item: MemoryActionDone) -> None:
        if conv_id != self._conv:
            return
        line = render.memory_action_line(
            done_item.operation, done_item.number, done_item.text, done_item.reason, neutralize=True
        )
        self.chat.add_fragment(f"{line}\n\n")
        if render.anchored_memory_action(done_item.number, done_item.reason):
            self._memory_in_turn = conv_id

    def _mark_private(self, conv_id: int, private: bool) -> None:
        self._with_notice(
            lambda: self._really_mark_private(conv_id, private),
            "marcar la conversación como privada",
        )

    def _really_mark_private(self, conv_id: int, private: bool) -> None:
        try:
            self._engine.mark_private(conv_id, private)
        finally:
            self._refresh_conversations(quiet=True)
        if conv_id == self._conv:
            self.chat.load(self._engine.history(conv_id))
        self._refresh_memory()

    def _undo_memory(self, operation: str, number: int) -> None:
        self._with_notice(
            lambda: self._really_undo_memory(operation, number),
            "deshacer la acción de memoria",
        )

    def _really_undo_memory(self, operation: str, number: int) -> None:
        if operation == "recordar":
            self._engine.undo_remember(number)
        else:
            self._engine.undo_forget(number)
        self.chat.mark_undone(operation, number)
        self._refresh_memory()

    def _on_reroute(self, conv_id: int, reason: str) -> None:
        if conv_id != self._conv:
            return
        self.chat.add_fragment(f"*{reason}*\n\n")

    def _on_consultation_started(self, conv_id: int, destination: str) -> None:
        if conv_id != self._conv:
            return
        self._state.consultation(destination)
        self.chat.add_fragment(f"*Consultando a {destination}…*\n\n")

    def _on_consultation_made(self, conv_id: int, done_item: ConsultationDone) -> None:
        if conv_id != self._conv:
            return
        self._state.consultation(None)
        line = render.line_from_done(done_item, session_spending=self._monthly_spending(), neutralize=True)
        self.chat.add_fragment(f"{line}\n\n")
        self._consultation_in_turn = conv_id

    def _monthly_spending(self) -> float | None:
        try:
            return self._engine.spending(since=month_start())
        except Exception:
            return None

    def _on_request_confirmation(self, conv_id: int, request: ConfirmationRequest) -> None:
        if self._boundary_dialog is not None:
            self._engine.answer_confirmation(conv_id, ConfirmationResponse(UserDecision.CANCEL))
            return
        dialog = ConfirmDialog(request, self)
        self._boundary_dialog = (conv_id, dialog)
        dialog.finished.connect(lambda _result, c=conv_id, d=dialog: self._on_confirmation_close(c, d))
        self._state.confirmation("frontera", True)
        dialog.open()

    def _on_confirmation_close(self, conv_id: int, dialog: ConfirmDialog) -> None:
        self._state.confirmation("frontera", False)
        if self._boundary_dialog is None:
            dialog.deleteLater()
            return
        self._boundary_dialog = None
        self._engine.answer_confirmation(conv_id, dialog.response())
        dialog.deleteLater()

    def _on_confirmation_expiry(self, conv_id: int) -> None:
        if self._boundary_dialog is None or self._boundary_dialog[0] != conv_id:
            return
        _conv, dialog = self._boundary_dialog
        self._boundary_dialog = None
        dialog.reject()

    def _on_request_permission(self, conv_id: int, request: PermissionRequest) -> None:
        if self._permission_dialog is not None:
            self._engine.answer_permission(conv_id, PermissionResponse(PermissionDecision.DENY))
            return
        dialog = PermissionDialog(request, self)
        self._permission_dialog = (conv_id, dialog)
        dialog.finished.connect(lambda _result, c=conv_id, d=dialog: self._on_permission_close(c, d))
        self._state.confirmation("permiso", True)
        dialog.open()

    def _on_permission_close(self, conv_id: int, dialog: PermissionDialog) -> None:
        self._state.confirmation("permiso", False)
        if self._permission_dialog is None:
            dialog.deleteLater()
            return
        self._permission_dialog = None
        self._engine.answer_permission(conv_id, dialog.response())
        dialog.deleteLater()

    def _on_permission_expiry(self, conv_id: int) -> None:
        if self._permission_dialog is None or self._permission_dialog[0] != conv_id:
            return
        _conv, dialog = self._permission_dialog
        self._permission_dialog = None
        dialog.reject()

    def _on_request_mcp_permission(self, conv_id: int, request: McpPermissionRequest) -> None:
        if self._mcp_permission_dialog is not None:
            self._engine.answer_mcp_permission(conv_id, McpPermissionResponse(McpPermissionDecision.DENY))
            return
        dialog = McpPermissionDialog(request, self)
        self._mcp_permission_dialog = (conv_id, dialog)
        dialog.finished.connect(lambda _result, c=conv_id, d=dialog: self._on_mcp_permission_close(c, d))
        self._state.confirmation("permiso_mcp", True)
        dialog.open()

    def _on_mcp_permission_close(self, conv_id: int, dialog: McpPermissionDialog) -> None:
        self._state.confirmation("permiso_mcp", False)
        if self._mcp_permission_dialog is None:
            dialog.deleteLater()
            return
        self._mcp_permission_dialog = None
        self._engine.answer_mcp_permission(conv_id, dialog.response())
        dialog.deleteLater()

    def _on_mcp_permission_expiry(self, conv_id: int) -> None:
        if self._mcp_permission_dialog is None or self._mcp_permission_dialog[0] != conv_id:
            return
        _conv, dialog = self._mcp_permission_dialog
        self._mcp_permission_dialog = None
        dialog.reject()

    @property
    def current_state(self) -> Snapshot:
        return self._state.current

    def _render_state(self, inst: Snapshot) -> None:
        text = line_text_of(inst)
        self.status_line.put(text)
        self.status_line.setVisible(bool(text))
        self.state_changed.emit(inst)

    def _note(self, text: str) -> None:
        self._markdown_note(render.as_literal_text(text))

    def _markdown_note(self, markdown: str) -> None:
        self.chat.add_apart(render.system_note(markdown))

    def _begin_listening(self) -> None:
        self._state.listening(True)
        self._silence_voice()
        self._listening_conv = self._conv
        self.composer.put_state(ComposerState.IS_LISTENING)
        self.recorder.begin()

    def _finish_listening(self) -> None:
        if self.composer.state() is not ComposerState.IS_LISTENING:
            return
        conv = self._conv
        audio = self.recorder.halt()
        if audio.duration_s < MIN_LISTENING_S:
            self._note(TOO_SHORT_TEXT)
        elif conv is None or conv != self._listening_conv:
            self._note(OTHER_CONVERSATION_TEXT)
        else:
            self._state.transcription(True)
            self._engine.transcribe(conv, audio, self.composer.current_mode())
        self.composer.finish_listening()
        self._state.listening(False)

    def _on_microphone_failure(self, reason: str) -> None:
        self._note(reason)
        self.composer.finish_listening()
        self._state.listening(False)

    def _on_voice_limit(self) -> None:
        self._note(VOICE_LIMIT_TEXT)

    def _on_transcribe(self, conv_id: int, text: str, mode: str) -> None:
        if conv_id != self._conv:
            return
        if not text.strip():
            self._note(NOTHING_UNDERSTOOD_TEXT)
            return
        if mode == DICTATION_MODE:
            self._a_to_the_box(text)
            return
        if self.composer.state() is ComposerState.SENDING:
            self._add_to_box(text)
            self._note(TURN_IN_PROGRESS_TEXT)
            return
        if self.composer.state() is ComposerState.IS_LISTENING:
            self._add_to_box(text)
            return
        self._send(text, self.composer.current_provider() or AUTO)

    def _on_finishing_transcription(self, _conv_id: int) -> None:
        self._state.transcription(False)

    def _a_to_the_box(self, text: str) -> None:
        box = self.composer.box
        box.setPlainText(text)
        box.moveCursor(QTextCursor.MoveOperation.End)
        box.setFocus()

    def _add_to_box(self, text: str) -> None:
        box = self.composer.box
        cursor = box.textCursor()
        cursor.setPosition(cursor.selectionEnd())
        in_front = box.toPlainText()[: cursor.position()]
        separator = " " if in_front and not in_front[-1].isspace() else ""
        cursor.insertText(f"{separator}{text}")
        box.setTextCursor(cursor)
        box.setFocus()

    def _on_audio(self, conv_id: int, chunk: AudioChunk) -> None:
        if conv_id != self._conv:
            return
        if conv_id == self._discarded_voice:
            return
        self.player.enqueue(conv_id, chunk)

    def _on_voice_done(self, conv_id: int, done_item: VoiceDone) -> None:
        if conv_id != self._conv:
            return
        if done_item.action == SPEAK_ACTION:
            self._voice_spoken_in_turn = True
        line = render.voice_line(done_item, self._monthly_spending())
        if self.chat.open_response():
            self.chat.add_fragment(f"{line}\n\n")
            return
        self._markdown_note(line)

    def _on_voice_failure(self, conv_id: int, reason: str) -> None:
        if conv_id != self._conv:
            return
        self._state.voice_failed()
        self._note(neutralize(reason, VOICE_REASON_LIMIT))

    def _notify_remote_voice(self, response: str) -> None:
        if self._tts_voice != "openai":
            return
        if self.composer.current_mode() != CONVERSATION_MODE or self.composer.muted():
            return
        if self._voice_spoken_in_turn:
            return
        if not for_speaking(response).strip():
            return
        try:
            if not self._engine.reading_available():
                return
        except Exception:
            return
        self._note(PREPARING_VOICE_TEXT)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if self._is_voice_key(event):
            self.composer.microphone_button.setDown(True)
            self.composer.listening_started.emit()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if self._is_voice_key(event):
            self.composer.microphone_button.setDown(False)
            self.composer.listening_finished.emit()
            return
        super().keyReleaseEvent(event)

    def _is_voice_key(self, event: QKeyEvent) -> bool:
        if event.isAutoRepeat():
            return False
        if not self.composer.microphone_button.isEnabled():
            return False
        return QKeySequence(event.keyCombination()) == self._voice_key

    def _download_voice_models(self) -> None:
        self._engine.download_voice_models()

    def _on_download_progress(self, text: str) -> None:
        if text == PROGRESS_READY:
            try:
                self._refresh_catalog()
            except Exception:
                return
            return
        self.voice_notice.setText(text)
        self.voice_notice.setVisible(True)
        self.download_voice_button.setVisible(True)

    def _with_notice(self, function: Callable[[], None], what: str) -> None:
        try:
            function()
        except Exception as error:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Critical)
            box.setTextFormat(Qt.TextFormat.PlainText)
            box.setWindowTitle("Proyecto Y")
            box.setText(f"No se pudo {what}:\n\n{error}")
            box.setStandardButtons(QMessageBox.StandardButton.Ok)
            try:
                box.exec()
            finally:
                box.deleteLater()

    def _open_settings(self) -> None:
        self._with_notice(self._really_open_settings, "abrir Ajustes")

    def _really_open_settings(self) -> None:
        dialog = SettingsDialog(self._engine, self._conv, self, theme=self._theme)
        dialog.changed_catalog.connect(self._refresh_catalog)
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()

    def _render_theme_notices(self) -> None:
        render_theme_notices(self.theme_notice, self._theme)

    def _create_config(self) -> None:
        try:
            self._engine.create_config()
        except Exception as error:
            QMessageBox.critical(self, "Proyecto Y", f"No se pudo crear el fichero:\n\n{error}")
            return
        self._refresh_catalog()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._leaving and self._has_tray():
            self._hide_to_tray()
            event.ignore()
            return
        self._shut_down_and_close(event)

    def _hide_to_tray(self) -> None:
        self.hide()
        self._release_microphone()
        if self._tray_note_given or self._conv is None:
            return
        self._tray_note_given = True
        self.chat.add_apart(render.system_note(IN_TRAY_TEXT))

    def _release_microphone(self) -> None:
        if self.composer.state() is not ComposerState.IS_LISTENING:
            return
        self.recorder.halt()
        self.composer.finish_listening()
        self._state.listening(False)

    def _shut_down_and_close(self, event: QCloseEvent) -> None:
        self._release_microphone()
        self.setEnabled(False)
        self._silence_voice()
        self.recorder.close()
        self._engine.cancel_confirmations()
        self._engine.cancel_permissions()
        self._engine.cancel_mcp_permissions()
        if self._engine.busy():
            wait_time = QEventLoop()
            QTimer.singleShot(CLOSE_MS, wait_time.quit)
            self._engine.is_finished.connect(wait_time.quit)
            self._engine.failure.connect(wait_time.quit)
            self._engine.cancelled.connect(wait_time.quit)
            self._engine.halt()
            wait_time.exec()
        try:
            self._engine.shut_down()
        except RuntimeError as error:
            QMessageBox.warning(
                self,
                "Proyecto Y",
                "El turno en curso no ha terminado a tiempo y la ventana no "
                f"se puede cerrar sin arriesgar los datos:\n\n{error}\n\n"
                "Espera unos segundos e intentalo de nuevo.",
            )
            event.ignore()
            return
        super().closeEvent(event)
