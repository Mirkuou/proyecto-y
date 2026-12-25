"""Pide permiso para leer una carpeta."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from proyecto_y.app.path_text import wrap_free_text, wrap_path
from proyecto_y.permissions.guardian import PermissionDecision, PermissionRequest, PermissionResponse

TITLE = "El asistente quiere leer"
REMEMBER_TEXT = "No volver a preguntar por esta carpeta"

WATCH_TOOL = "vigilar"

WATCHING_TITLE = "El asistente quiere vigilar"

INDEX_TOOL = "indexar"

INDEX_TITLE = "Indexar esta carpeta"

INDEX_READING_TEXT = (
    "«Permitir siempre» concede la lectura permanente de esa carpeta y de sus "
    "subcarpetas: el asistente podrá indexar lo que haya dentro y leer esos "
    "documentos sin volver a preguntar. Lo indexado se queda en tu equipo y "
    "nunca sale hacia un proveedor remoto."
)

WATCH_READING_TEXT = (
    "«Permitir siempre» concede también la lectura permanente de esa carpeta y "
    "de sus subcarpetas: a partir de ahí el asistente podrá leer lo que haya "
    "dentro sin volver a preguntar."
)

MAX_WIDTH = 960


class PermissionDialog(QDialog):
    def __init__(self, request: PermissionRequest, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._durable = request.tool in (WATCH_TOOL, INDEX_TOOL)
        self.setWindowTitle(_title(request))
        self.setMaximumWidth(MAX_WIDTH)
        self._decision = PermissionDecision.DENY
        self._always_grantable = request.always_grantable

        self.body = QLabel(_body(request))
        self.body.setWordWrap(True)
        self.body.setTextFormat(Qt.TextFormat.PlainText)

        self.reason = QLabel(request.not_grantable_reason)
        self.reason.setWordWrap(True)
        self.reason.setTextFormat(Qt.TextFormat.PlainText)

        self.checkbox = QCheckBox(REMEMBER_TEXT)
        self.checkbox.setAccessibleName(REMEMBER_TEXT)

        self.once_button = QPushButton("Permitir esta vez")
        self.once_button.setAutoDefault(False)
        self.once_button.setAccessibleName("Permitir esta vez")

        self.always_button = QPushButton("Permitir siempre esta carpeta y sus subcarpetas")
        self.always_button.setAutoDefault(False)
        self.always_button.setAccessibleName("Permitir siempre esta carpeta y sus subcarpetas")

        self.deny_button = QPushButton("Denegar")
        self.deny_button.setDefault(True)
        self.deny_button.setAccessibleName("Denegar")

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.once_button)
        buttons.addWidget(self.always_button)
        buttons.addWidget(self.deny_button)

        column = QVBoxLayout(self)
        column.addWidget(self.body)
        column.addWidget(self.reason)
        column.addWidget(self.checkbox)
        column.addLayout(buttons)

        self.reason.setVisible(not request.always_grantable)
        self.always_button.setEnabled(request.always_grantable)
        self.once_button.setVisible(not self._durable)
        self.checkbox.setVisible(not self._durable)

        self.checkbox.toggled.connect(lambda _marked: self._update_allow())
        self.once_button.clicked.connect(lambda: self._decide(PermissionDecision.ONE_TIME))
        self.always_button.clicked.connect(lambda: self._decide(PermissionDecision.ALWAYS))
        self.deny_button.clicked.connect(lambda: self._decide(PermissionDecision.DENY))

    def _update_allow(self) -> None:
        marked = self.checkbox.isChecked()
        self.once_button.setEnabled(not marked)
        self.always_button.setEnabled(not marked and self._always_grantable)

    def _decide(self, decision: PermissionDecision) -> None:
        if decision is PermissionDecision.ALWAYS and not self._always_grantable:
            decision = PermissionDecision.ONE_TIME
        if self._durable and decision is PermissionDecision.ONE_TIME:
            decision = PermissionDecision.DENY
        self._decision = decision
        if decision is PermissionDecision.DENY:
            self.reject()
        else:
            self.accept()

    def response(self) -> PermissionResponse:
        remember = not self._durable and self.checkbox.isChecked() and self._decision is PermissionDecision.DENY
        return PermissionResponse(self._decision, remember_denial=remember)


def _title(request: PermissionRequest) -> str:
    if request.tool == WATCH_TOOL:
        return WATCHING_TITLE
    if request.tool == INDEX_TOOL:
        return INDEX_TITLE
    return TITLE


def _body(request: PermissionRequest) -> str:
    if request.tool == INDEX_TOOL:
        return f"Se va a indexar esta carpeta: {wrap_path(request.folder)}\n\n{INDEX_READING_TEXT}"
    if request.tool == WATCH_TOOL:
        return f"El asistente quiere vigilar: {wrap_path(request.folder)}\n\n{WATCH_READING_TEXT}"
    lines = [
        f"Herramienta: {request.tool}",
        f"Carpeta: {wrap_path(request.folder)}",
    ]
    if request.files:
        lines.append("Ficheros: " + ", ".join(wrap_free_text(f) for f in request.files))
    return "\n".join(lines)
