"""Pregunta antes de enviar algo sensible a un modelo remoto."""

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

from proyecto_y.boundary.policy import (
    ConfirmationRequest,
    ConfirmationResponse,
    UserDecision,
)

REMEMBER_TEXT = "No volver a preguntar por esto"
REMEMBER_DETAIL_TEXT = "Responder siempre en local cuando aparezca un dato de tipo {kinds}."


class ConfirmDialog(QDialog):
    def __init__(self, request: ConfirmationRequest, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Antes de enviar a {request.destination}")
        self._decision = UserDecision.CANCEL

        self.body = QLabel(_body(request))
        self.body.setWordWrap(True)
        self.body.setTextFormat(Qt.TextFormat.PlainText)

        self.meta = QLabel(_meta(request))
        self.meta.setWordWrap(True)
        self.meta.setTextFormat(Qt.TextFormat.PlainText)

        self.checkbox = QCheckBox(REMEMBER_TEXT)
        self.checkbox.setAccessibleName("No volver a preguntar")

        kinds = " o ".join(sorted({m.kind for m in request.marks}))
        self.detail_checkbox = QLabel(REMEMBER_DETAIL_TEXT.format(kinds=kinds))
        self.detail_checkbox.setWordWrap(True)
        self.detail_checkbox.setTextFormat(Qt.TextFormat.PlainText)
        self.detail_checkbox.setContentsMargins(20, 0, 0, 0)

        self.send_button = QPushButton("Enviar")
        self.send_button.setAutoDefault(False)
        self.send_button.setAccessibleName("Enviar")
        self.local_button = QPushButton("Responder en local")
        self.local_button.setDefault(True)
        self.local_button.setAccessibleName("Responder en local")
        self.cancel_button = QPushButton("Cancelar")
        self.cancel_button.setAutoDefault(False)
        self.cancel_button.setAccessibleName("Cancelar")

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.send_button)
        buttons.addWidget(self.local_button)
        buttons.addWidget(self.cancel_button)

        column = QVBoxLayout(self)
        column.addWidget(self.body)
        column.addWidget(self.meta)
        column.addWidget(self.checkbox)
        column.addWidget(self.detail_checkbox)
        column.addLayout(buttons)

        self.checkbox.setVisible(request.allows_remembering)
        self.detail_checkbox.setVisible(request.allows_remembering)

        self.checkbox.toggled.connect(lambda marked: self.send_button.setEnabled(not marked))
        self.send_button.clicked.connect(lambda: self._decide(UserDecision.SEND))
        self.local_button.clicked.connect(lambda: self._decide(UserDecision.LOCAL))
        self.cancel_button.clicked.connect(lambda: self._decide(UserDecision.CANCEL))

    def _decide(self, decision: UserDecision) -> None:
        self._decision = decision
        if decision is UserDecision.CANCEL:
            self.reject()
        else:
            self.accept()

    def response(self) -> ConfirmationResponse:
        remember = self.checkbox.isChecked() and self._decision is not UserDecision.SEND
        return ConfirmationResponse(self._decision, remember=remember)


def _type_label(kind: str) -> str:
    if kind == "clasificador":
        return "dato sensible (según el clasificador local)"
    if kind == "clasificador_caido":
        return "contexto sin clasificar (el clasificador local no respondió)"
    if kind.startswith("regex:"):
        return f"tu regla «{kind.removeprefix('regex:')}»"
    return kind


def _body(request: ConfirmationRequest) -> str:
    kinds = ", ".join(
        f"{_type_label(m.kind)} ({m.hidden_datum})" if m.hidden_datum else _type_label(m.kind) for m in request.marks
    )
    where = f", en tu mensaje de las {request.message_time}" if request.message_time else ""
    lines = [f"El contexto que va a salir contiene: {kinds}{where}."]
    lines.extend(m.excerpt for m in request.marks if m.excerpt)
    return "\n\n".join(lines)


def _meta(request: ConfirmationRequest) -> str:
    reasons = "; ".join(m.reason for m in request.marks)
    return (
        f"Mensajes que saldrían: {request.n_messages} (~{request.estimated_tokens} tokens). Detectado por: {reasons}."
    )
