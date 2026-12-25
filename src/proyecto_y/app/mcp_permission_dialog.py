"""Pide permiso para usar un servidor MCP."""

import secrets

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from proyecto_y.app.mcp_text import (
    DIFF_TEXT,
    SERVER_NOTICE,
    command_text,
    destructive_text,
    diff_text,
    tools_text,
)
from proyecto_y.app.path_text import wrap_path
from proyecto_y.mcp.mcp_guardian import McpPermissionDecision, McpPermissionRequest, McpPermissionResponse

TEMPLATE_TITLE = "El asistente quiere usar {id}"
REMEMBER_TEXT = "No volver a preguntar por este servidor"

MAX_WIDTH = 960


class McpPermissionDialog(QDialog):
    def __init__(self, request: McpPermissionRequest, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(TEMPLATE_TITLE.format(id=request.id))
        self.setMaximumWidth(MAX_WIDTH)
        self._decision = McpPermissionDecision.DENY

        self.mark = secrets.token_hex(4)

        self.command = QLabel(wrap_path(command_text(request.resolved_command)))
        self.command.setWordWrap(True)
        self.command.setTextFormat(Qt.TextFormat.PlainText)

        self.notice = QLabel(SERVER_NOTICE)
        self.notice.setWordWrap(True)
        self.notice.setTextFormat(Qt.TextFormat.PlainText)

        self.destructive = QPlainTextEdit(destructive_text(request.destructive))
        self.destructive.setReadOnly(True)
        self.destructive.setMaximumHeight(70)
        self.destructive.setStyleSheet(
            "QPlainTextEdit {"
            " background-color: #fdecea;"
            " color: #7a1f1f;"
            " border: 1px solid #d64545;"
            " font-weight: bold;"
            " }"
        )

        self.tools = QPlainTextEdit(tools_text(request.tools, self.mark))
        self.tools.setReadOnly(True)
        self.tools.setMaximumHeight(220)

        self.diff_title = QLabel(DIFF_TEXT)
        self.diff_title.setTextFormat(Qt.TextFormat.PlainText)

        self.diff = QPlainTextEdit(diff_text(request.diff))
        self.diff.setReadOnly(True)
        self.diff.setMaximumHeight(160)

        self.checkbox = QCheckBox(REMEMBER_TEXT)
        self.checkbox.setAccessibleName(REMEMBER_TEXT)

        self.once_button = QPushButton("Permitir esta vez")
        self.once_button.setAutoDefault(False)
        self.once_button.setAccessibleName("Permitir esta vez")

        self.always_button = QPushButton("Permitir siempre este servidor")
        self.always_button.setAutoDefault(False)
        self.always_button.setAccessibleName("Permitir siempre este servidor")

        self.deny_button = QPushButton("Denegar")
        self.deny_button.setDefault(True)
        self.deny_button.setAccessibleName("Denegar")

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.once_button)
        buttons.addWidget(self.always_button)
        buttons.addWidget(self.deny_button)

        column = QVBoxLayout(self)
        column.addWidget(self.command)
        column.addWidget(self.notice)
        column.addWidget(self.destructive)
        column.addWidget(self.tools)
        column.addWidget(self.diff_title)
        column.addWidget(self.diff)
        column.addWidget(self.checkbox)
        column.addLayout(buttons)

        self.destructive.setVisible(bool(request.destructive))
        self.diff_title.setVisible(bool(request.diff))
        self.diff.setVisible(bool(request.diff))

        self.checkbox.toggled.connect(lambda _marked: self._update_allow())
        self.once_button.clicked.connect(lambda: self._decide(McpPermissionDecision.ONE_TIME))
        self.always_button.clicked.connect(lambda: self._decide(McpPermissionDecision.ALWAYS))
        self.deny_button.clicked.connect(lambda: self._decide(McpPermissionDecision.DENY))

    def _update_allow(self) -> None:
        marked = self.checkbox.isChecked()
        self.once_button.setEnabled(not marked)
        self.always_button.setEnabled(not marked)

    def _decide(self, decision: McpPermissionDecision) -> None:
        self._decision = decision
        if decision is McpPermissionDecision.DENY:
            self.reject()
        else:
            self.accept()

    def response(self) -> McpPermissionResponse:
        remember = self.checkbox.isChecked() and self._decision is McpPermissionDecision.DENY
        return McpPermissionResponse(self._decision, remember_denial=remember)
