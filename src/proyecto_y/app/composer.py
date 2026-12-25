"""Caja de texto, selector de modelo y botones."""

from enum import StrEnum

from PySide6 import QtGui
from PySide6.QtCore import QEvent, QPoint, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QFocusEvent, QKeyEvent, QResizeEvent
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QMenu,
    QPlainTextEdit,
    QProgressBar,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from proyecto_y.app.icons import IconButton

AUTO = "auto"

CONSULT = "consultar"

SEND_LABEL = "Enviar"
STOP_LABEL = "Parar"
LINES_LIMIT = 8
MAX_CHIP_WIDTH = 220
NO_PROVIDER_TEXT = "Sin proveedor"
CHIP_NAME = "Proveedor"

CONVERSATION_MODE = "conversacion"
DICTATION_MODE = "dictado"
MICROPHONE_LABEL = "Micrófono"
MUTE_LABEL = "Silencio"
MODE_LABEL = "Modo conversación"
MICROPHONE_HELP_TEXT = "Mantén pulsado para hablar (o la tecla configurada)."
SILENCE_HELP_TEXT = "Silenciar la lectura en voz alta"
CONVERSATION_MODE_HELP_TEXT = "Modo conversación: al soltar el micrófono se envía y se responde en voz alta"
DICTATION_MODE_HELP_TEXT = "Modo dictado: lo que dices va a la caja (pulsa para volver a conversación)"
LEVEL_WIDTH = 140
VOICE_NOT_CONFIGURED_TEXT = "Voz no configurada"

THINK_LABEL = "Pensar"
THINK_NAME = "Pensar antes de responder"
THINK_HELP_TEXT = "Piensa antes de responder: tarda más"


class ComposerState(StrEnum):
    READY = "listo"
    SENDING = "enviando"
    IS_LISTENING = "escuchando"


def button_label(state: ComposerState, turn_in_progress: bool = False) -> str:
    if state is ComposerState.SENDING:
        return STOP_LABEL
    if state is ComposerState.IS_LISTENING and turn_in_progress:
        return STOP_LABEL
    return SEND_LABEL


def active_selector(state: ComposerState) -> bool:
    return state is ComposerState.READY


def sending_allowed(state: ComposerState, text: str, has_provider: bool) -> bool:
    return state is ComposerState.READY and bool(text.strip()) and has_provider


def _no_shortcut(text: str) -> str:
    return text.replace("&", "&&")


class _TextBox(QPlainTextEdit):
    send_request = Signal()
    focus_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("box")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.document().setDocumentMargin(2)
        self.document().documentLayout().documentSizeChanged.connect(self._adjust)
        self._adjust()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        is_enter = event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        with_shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if is_enter and not with_shift:
            self.send_request.emit()
            return
        super().keyPressEvent(event)

    def focusInEvent(self, event: QFocusEvent) -> None:
        super().focusInEvent(event)
        self.focus_changed.emit(True)

    def focusOutEvent(self, event: QFocusEvent) -> None:
        super().focusOutEvent(event)
        if event.reason() != Qt.FocusReason.PopupFocusReason:
            self.focus_changed.emit(False)

    def _adjust(self, *_: object) -> None:
        document = self.document()
        margin = document.documentMargin()
        first = document.begin()
        height = self.blockBoundingRect(first).height()
        layer = first.layout()
        line = layer.lineAt(0).height() if layer.lineCount() else self.fontMetrics().lineSpacing()
        limit = LINES_LIMIT * line + margin
        block = first.next()
        while block.isValid() and height <= limit + 1:
            height += self.blockBoundingRect(block).height()
            block = block.next()
        height = max(height, line + margin)
        policy = Qt.ScrollBarPolicy.ScrollBarAlwaysOff if height <= limit + 1 else Qt.ScrollBarPolicy.ScrollBarAsNeeded
        if policy != self.verticalScrollBarPolicy():
            self.setVerticalScrollBarPolicy(policy)
        margins = self.contentsMargins()
        fixed = round(min(height, limit) + 2 * margin + margins.top() + margins.bottom())
        if fixed != self.height():
            self.setFixedHeight(fixed)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._adjust()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            self._adjust()


BOX_HELP_TEXT = "Escribe aquí. Enter envía, Shift+Enter hace salto de línea."
BOX_PLACEHOLDER_TEXT = "Escribe un mensaje"


class Composer(QFrame):
    sent = Signal(str, str)

    stopped = Signal()
    listening_started = Signal()
    listening_finished = Signal()
    mode_changed = Signal(str)
    silence_changed = Signal(bool)
    provider_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("composer")
        self.setProperty("foco", False)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._state = ComposerState.READY
        self._previous_state = ComposerState.READY
        self._thinking_available = False

        self.selector = QComboBox(self)
        self.selector.setAccessibleName("Proveedor")
        self.selector.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.selector.hide()
        self.provider_chip = IconButton("cpu", CHIP_NAME, side=15, flat=False, with_arrow=True)
        self.provider_chip.setObjectName("providerChip")
        self.provider_chip.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.provider_chip.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.provider_chip.setMaximumWidth(MAX_CHIP_WIDTH)
        self._menu = QMenu(self.provider_chip)
        self.provider_chip.setMenu(self._menu)
        self._actions = QActionGroup(self)
        self._actions.setExclusive(True)

        self.think_button = IconButton("lightbulb", THINK_NAME, side=15, flat=False)
        self.think_button.setObjectName("think")
        self.think_button.setText(THINK_LABEL)
        self.think_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.think_button.setCheckable(True)
        self.think_button.setEnabled(False)
        self.think_button.setToolTip(THINK_HELP_TEXT)

        self.level = QProgressBar()
        self.level.setObjectName("level")
        self.level.setRange(0, 100)
        self.level.setTextVisible(False)
        self.level.setMaximumWidth(LEVEL_WIDTH)
        self.level.setVisible(False)
        self.level.setAccessibleName("Nivel de voz")
        self.mode_button = IconButton("audio-lines", MODE_LABEL)
        self.mode_button.setCheckable(True)
        self.mode_button.setChecked(True)
        self.mode_button.setToolTip(CONVERSATION_MODE_HELP_TEXT)
        self.mute_button = IconButton("volume-2", MUTE_LABEL, marking="volume-x")
        self.mute_button.setCheckable(True)
        self.mute_button.setToolTip(SILENCE_HELP_TEXT)
        self.microphone_button = IconButton("mic", MICROPHONE_LABEL)
        self.microphone_button.setEnabled(False)
        self.microphone_button.setToolTip(VOICE_NOT_CONFIGURED_TEXT)
        self.button = IconButton("arrow-up", SEND_LABEL, side=16, flat=False)
        self.button.setObjectName("send")
        self.button.setProperty("estado", "enviar")

        self.box = _TextBox()
        self.box.setPlaceholderText(BOX_PLACEHOLDER_TEXT)
        self.box.setToolTip(BOX_HELP_TEXT)
        self.box.setAccessibleName("Mensaje")
        self.box.setTabChangesFocus(True)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        row.addWidget(self.provider_chip)
        row.addWidget(self.think_button)
        row.addStretch(1)
        row.addWidget(self.level, stretch=1)
        row.addWidget(self.mode_button)
        row.addWidget(self.mute_button)
        row.addWidget(self.microphone_button)
        row.addSpacing(2)
        row.addWidget(self.button)
        column = QVBoxLayout(self)
        column.setContentsMargins(14, 10, 10, 10)
        column.setSpacing(6)
        column.addWidget(self.box)
        column.addLayout(row)

        self.setFocusProxy(self.box)
        self.box.send_request.connect(self._try_to_send)
        self.box.focus_changed.connect(self._on_focus_change)
        self.button.clicked.connect(self._on_click)
        self.microphone_button.pressed.connect(self.listening_started.emit)
        self.microphone_button.released.connect(self.listening_finished.emit)
        self.mode_button.toggled.connect(self._on_mode_change)
        self.mute_button.toggled.connect(self.silence_changed.emit)
        self.selector.currentIndexChanged.connect(self._render_chip)
        self.selector.currentIndexChanged.connect(self.provider_changed)
        self._actions.triggered.connect(self._on_choose_on_chip)
        self._redo_menu()

    def state(self) -> ComposerState:
        return self._state

    def put_state(self, state: ComposerState) -> None:
        if state is ComposerState.IS_LISTENING:
            if self._state is not ComposerState.IS_LISTENING:
                self._previous_state = self._state
            self._apply_state(state)
            return
        self._previous_state = state
        if self._state is ComposerState.IS_LISTENING:
            self._render_button()
            return
        self._apply_state(state)

    def _apply_state(self, state: ComposerState) -> None:
        self._state = state
        self._render_button()
        self.selector.setEnabled(active_selector(state))
        self.provider_chip.setEnabled(active_selector(state))
        self.think_button.setEnabled(self._thinking_available and active_selector(state))
        self.level.setVisible(state is ComposerState.IS_LISTENING)
        if state is not ComposerState.IS_LISTENING:
            self.level.setValue(0)

    def _render_button(self) -> None:
        turn_in_progress = self._previous_state is ComposerState.SENDING
        label = button_label(self._state, turn_in_progress=turn_in_progress)
        self.button.setText(label)
        self.button.setToolTip(label)
        self.button.setAccessibleName(label)
        halt = label == STOP_LABEL
        self._push_back(self.button, "estado", "parar" if halt else "enviar")
        self.button.put_icon("square" if halt else "arrow-up", filler=halt)
        self.button.setEnabled(self._state is not ComposerState.IS_LISTENING or turn_in_progress)

    def finish_listening(self) -> None:
        self._apply_state(self._previous_state)

    def put_voice_available(self, available: bool, reason: str = "") -> None:
        self.microphone_button.setEnabled(available)
        self.microphone_button.setToolTip(MICROPHONE_HELP_TEXT if available else reason)

    def put_level(self, value: float) -> None:
        bounded = max(0.0, min(1.0, value))
        self.level.setValue(round(bounded * 100))

    def put_mode(self, mode: str) -> None:
        if mode not in (CONVERSATION_MODE, DICTATION_MODE):
            raise ValueError(f"modo de voz desconocido: {mode!r}")
        previous = self.mode_button.blockSignals(True)
        self.mode_button.setChecked(mode == CONVERSATION_MODE)
        self.mode_button.blockSignals(previous)
        self._render_mode()

    def current_mode(self) -> str:
        return CONVERSATION_MODE if self.mode_button.isChecked() else DICTATION_MODE

    def muted(self) -> bool:
        return self.mute_button.isChecked()

    def _render_mode(self) -> None:
        conversation = self.mode_button.isChecked()
        self.mode_button.setToolTip(CONVERSATION_MODE_HELP_TEXT if conversation else DICTATION_MODE_HELP_TEXT)

    def _on_mode_change(self, _marking: bool) -> None:
        self._render_mode()
        self.mode_changed.emit(self.current_mode())

    def put_reasoning_available(self, available: bool, reason: str) -> None:
        self._thinking_available = available
        self.think_button.setEnabled(available and active_selector(self._state))
        if available or not reason:
            self.think_button.setToolTip(THINK_HELP_TEXT)
        else:
            self.think_button.setToolTip(f"{reason}\n{THINK_HELP_TEXT}")

    def think(self) -> bool:
        return self._thinking_available and self.think_button.isChecked()

    def put_providers(self, providers: list[tuple[str, bool]], consultant: str | None = None) -> None:
        previous = self.current_provider()
        previous_block = self.selector.blockSignals(True)
        try:
            self.selector.clear()
            self.selector.addItem("auto · reglas", AUTO)
            if consultant is not None:
                self.selector.addItem(f"local + consultar a {consultant}", CONSULT)
            for identifier, remote in providers:
                label = f"{identifier} · remoto" if remote else identifier
                self.selector.addItem(label, identifier)
            if previous is not None:
                self.selector.setCurrentIndex(self.selector.findData(previous))
        finally:
            self.selector.blockSignals(previous_block)
            self._redo_menu()

    def current_provider(self) -> str | None:
        data = self.selector.currentData()
        return None if data is None else str(data)

    def _on_click(self) -> None:
        if self.halt_if_turn():
            return
        self._try_to_send()

    def _try_to_send(self) -> None:
        text = self.box.toPlainText()
        provider = self.current_provider()
        if not sending_allowed(self._state, text, provider is not None):
            return
        assert provider is not None
        self.box.clear()
        self.sent.emit(text.strip(), provider)

    def halt_if_turn(self) -> bool:
        turn_in_progress_on_listen = (
            self._state is ComposerState.IS_LISTENING and self._previous_state is ComposerState.SENDING
        )
        if self._state is ComposerState.SENDING or turn_in_progress_on_listen:
            self.stopped.emit()
            return True
        return False

    def text_indent(self) -> int:
        return self.box.viewport().mapTo(self, QPoint(0, 0)).x() + round(self.box.document().documentMargin())

    def _on_focus_change(self, focus: bool) -> None:
        self._push_back(self, "foco", focus)

    @staticmethod
    def _push_back(widget: QWidget, property_: str, value: object) -> None:
        if widget.property(property_) == value:
            return
        widget.setProperty(property_, value)
        widget.style().unpolish(widget)
        widget.style().polish(widget)
        widget.update()

    def _redo_menu(self) -> None:
        self._menu.clear()
        for index in range(self.selector.count()):
            action = QAction(_no_shortcut(self.selector.itemText(index)), self._menu)
            action.setCheckable(True)
            action.setData(index)
            self._actions.addAction(action)
            self._menu.addAction(action)
        self._render_chip()

    def _on_choose_on_chip(self, action: QAction) -> None:
        self.selector.setCurrentIndex(int(action.data()))

    def _render_chip(self, *_: object) -> None:
        index = self.selector.currentIndex()
        text = self.selector.currentText() if index >= 0 else NO_PROVIDER_TEXT
        self.provider_chip.setText(_no_shortcut(text))
        self.provider_chip.setToolTip(QtGui.Qt.convertFromPlainText(text))
        self.provider_chip.setAccessibleName(f"{CHIP_NAME}: {text}")
        self.provider_chip.setAccessibleDescription(text)
        for action in self._actions.actions():
            action.setChecked(action.data() == index)
