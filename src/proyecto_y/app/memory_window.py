"""Ventana para ver y corregir los recuerdos."""

from collections.abc import Callable
from datetime import datetime
from typing import Protocol

from PySide6.QtCore import Qt
from PySide6.QtGui import QCursor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from proyecto_y.app import render
from proyecto_y.domain.memory import MEMORY_LIMIT, USER_ORIGIN
from proyecto_y.events.text import neutralize
from proyecto_y.mcp.text import visible


class _MemorySource(Protocol):
    def memories(self) -> list[dict[str, object]]: ...
    def add_memory(self, text: str) -> int: ...
    def edit_memory(self, memory_id: int, text: str) -> None: ...
    def delete_memory(self, memory_id: int) -> None: ...
    def activate_memory(self, memory_id: int, active: bool) -> None: ...
    def memory_state(self) -> dict[str, object]: ...
    def reindex(self) -> None: ...
    def memory_notices(self) -> tuple[str, ...]: ...


COLUMNS = ["#", "Activa", "Origen", "Fecha", "Texto"]

ACTIVE_COLUMN = 1

TABLE_ACCESSIBLE_NAME = "Recuerdos"

DATE_FORMAT = "%d/%m %H:%M"

NO_MODEL = "sin modelo"

ONLY_TEXT = "solo texto"

DELETION_CONFIRMATION_TEXT = (
    "¿Borrar el recuerdo #{number}?\n\n«{text}»\n\n"
    "El asistente dejará de tenerlo en cuenta. No se puede deshacer.\n\n"
    "Si solo quieres apagarlo un rato, desmarca su casilla «Activa»."
)

REINDEX_CONFIRMATION_TEXT = (
    "¿Volver a calcular todos los vectores? El índice es UNO solo, así que esto "
    "reencola también todos los pasajes de tus documentos: con muchos, son minutos "
    "u horas. Y a los recuerdos les QUITA el vector sin devolvérselo — para eso, "
    "edítalos. La búsqueda funciona solo por texto mientras tanto."
)

ADD_TITLE = "Añadir un recuerdo"
EDIT_TITLE = "Editar el recuerdo"

NOTICE_LIMIT = render.EVENT_TEXT_LIMIT

EXCEEDED_COUNTER_STYLE = "color: #c0392b; font-weight: bold;"

MAX_DETAIL_WIDTH = 960


class MemoryWindow(QWidget):
    def __init__(self, engine: _MemorySource, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Memoria")
        self._engine = engine
        self._rows: list[dict[str, object]] = []
        self._occupied = False

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setAccessibleName(TABLE_ACCESSIBLE_NAME)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.itemChanged.connect(self._on_checkbox_change)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        self.table.cellDoubleClicked.connect(self._on_double_click)

        self.footer = QLabel()
        self.footer.setWordWrap(True)
        self.footer.setTextFormat(Qt.TextFormat.PlainText)
        self.footer.setAccessibleName("Estado del índice")

        self.add_button = QPushButton("Añadir")
        self.add_button.setAccessibleName("Añadir un recuerdo")
        self.edit_button = QPushButton("Editar")
        self.edit_button.setAccessibleName("Editar el recuerdo seleccionado")
        self.delete_button = QPushButton("Borrar")
        self.delete_button.setAccessibleName("Borrar el recuerdo seleccionado")
        self.reindex_button = QPushButton("Reindexar")
        self.reindex_button.setAccessibleName("Volver a calcular los vectores del historial y de los documentos")

        buttons_row = QHBoxLayout()
        buttons_row.addWidget(self.add_button)
        buttons_row.addWidget(self.edit_button)
        buttons_row.addWidget(self.delete_button)
        buttons_row.addStretch(1)
        buttons_row.addWidget(self.reindex_button)

        column = QVBoxLayout(self)
        column.addWidget(self.table, stretch=1)
        column.addWidget(self.footer)
        column.addLayout(buttons_row)
        self.resize(760, 460)

        self.edit_button.setEnabled(False)
        self.delete_button.setEnabled(False)
        self.add_button.clicked.connect(self._add)
        self.edit_button.clicked.connect(self._edit)
        self.delete_button.clicked.connect(self._delete)
        self.reindex_button.clicked.connect(self._reindex)

    def refresh(self) -> None:
        self._rows = self._engine.memories()
        self._render()
        self._render_footer()
        self._update_buttons()

    def refresh_if_visible(self) -> None:
        if self.isVisible():
            self.refresh()

    def _render(self) -> None:
        previous = self.table.blockSignals(True)
        try:
            self.table.setRowCount(len(self._rows))
            for index, row in enumerate(self._rows):
                checkbox = QTableWidgetItem()
                checkbox.setFlags(checkbox.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                checkbox.setCheckState(Qt.CheckState.Checked if row["activa"] else Qt.CheckState.Unchecked)
                self.table.setItem(index, ACTIVE_COLUMN, checkbox)
                for col, value in (
                    (0, str(row["id"])),
                    (2, _who(row["origen"])),
                    (3, _when(row["fecha"])),
                    (4, visible(str(row["texto"]))),
                ):
                    self.table.setItem(index, col, QTableWidgetItem(value))
        finally:
            self.table.blockSignals(previous)

    def _render_footer(self) -> None:
        lines = [_state_text(self._engine.memory_state())]
        lines += [f"⚠ {neutralize(notice, NOTICE_LIMIT)}" for notice in self._engine.memory_notices()]
        self.footer.setText("\n".join(lines))

    def _chosen_memory(self) -> dict[str, object] | None:
        row = self.table.currentRow()
        if not 0 <= row < len(self._rows):
            return None
        return self._rows[row]

    def _update_buttons(self) -> None:
        has_row = self._chosen_memory() is not None
        self.add_button.setEnabled(not self._occupied)
        self.reindex_button.setEnabled(not self._occupied)
        self.edit_button.setEnabled(has_row and not self._occupied)
        self.delete_button.setEnabled(has_row and not self._occupied)

    def _add(self) -> None:
        text = self._request_text(ADD_TITLE)
        if not text:
            return
        self._act_while_waiting(lambda: self._engine.add_memory(text), "guardar el recuerdo")

    def _edit(self) -> None:
        row = self._chosen_memory()
        if row is None:
            return
        memory_id = int(str(row["id"]))
        text = self._request_text(EDIT_TITLE, str(row["texto"]))
        if not text:
            return
        self._act_while_waiting(lambda: self._engine.edit_memory(memory_id, text), "guardar el recuerdo")

    def _delete(self) -> None:
        row = self._chosen_memory()
        if row is None:
            return
        if not self._confirm_deletion(row):
            return
        memory_id = int(str(row["id"]))
        self._act(lambda: self._engine.delete_memory(memory_id), "borrar el recuerdo")

    def _reindex(self) -> None:
        if not self._confirm_reindex():
            return
        self._act(self._engine.reindex, "reindexar la memoria")

    def _on_checkbox_change(self, element: QTableWidgetItem) -> None:
        if element.column() != ACTIVE_COLUMN:
            return
        index = element.row()
        if not 0 <= index < len(self._rows):
            return
        memory_id = int(str(self._rows[index]["id"]))
        active = element.checkState() == Qt.CheckState.Checked
        self._act(lambda: self._engine.activate_memory(memory_id, active), "cambiar el recuerdo")

    def _on_double_click(self, _row: int, column: int) -> None:
        if column == ACTIVE_COLUMN:
            return
        self._edit()

    def _act(self, action: Callable[[], object], what: str) -> None:
        try:
            try:
                action()
            finally:
                self.refresh()
        except Exception as error:
            self._notify_failure(what, error)

    def _act_while_waiting(self, action: Callable[[], object], what: str) -> None:
        self._occupied = True
        self._update_buttons()
        QApplication.setOverrideCursor(QCursor(Qt.CursorShape.WaitCursor))
        try:
            self._act(action, what)
        finally:
            QApplication.restoreOverrideCursor()
            self._occupied = False
            self._update_buttons()

    def _text_dialog(self, title: str, initial: str = "") -> "_TextDialog":
        return _TextDialog(title, initial, self)

    def _request_text(self, title: str, initial: str = "") -> str | None:
        dialog = self._text_dialog(title, initial)
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return None
            return dialog.text()
        finally:
            dialog.deleteLater()

    def _deletion_dialog(self, row: dict[str, object]) -> QMessageBox:
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setWindowTitle("Borrar recuerdo")
        dialog.setText(DELETION_CONFIRMATION_TEXT.format(number=row["id"], text=str(row["texto"])))
        dialog.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        dialog.button(QMessageBox.StandardButton.Yes).setText("Borrar")
        dialog.button(QMessageBox.StandardButton.No).setText("Cancelar")
        dialog.setDefaultButton(QMessageBox.StandardButton.No)
        dialog.setMaximumWidth(MAX_DETAIL_WIDTH)
        return dialog

    def _confirm_deletion(self, row: dict[str, object]) -> bool:
        dialog = self._deletion_dialog(row)
        try:
            return dialog.exec() == QMessageBox.StandardButton.Yes
        finally:
            dialog.deleteLater()

    def _reindex_dialog(self) -> QMessageBox:
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setWindowTitle("Reindexar")
        dialog.setText(REINDEX_CONFIRMATION_TEXT)
        dialog.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        dialog.button(QMessageBox.StandardButton.Yes).setText("Reindexar")
        dialog.button(QMessageBox.StandardButton.No).setText("Cancelar")
        dialog.setDefaultButton(QMessageBox.StandardButton.No)
        return dialog

    def _confirm_reindex(self) -> bool:
        dialog = self._reindex_dialog()
        try:
            return dialog.exec() == QMessageBox.StandardButton.Yes
        finally:
            dialog.deleteLater()

    def _build_failure_box(self, what: str, error: Exception) -> QMessageBox:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle("Memoria")
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(f"No se pudo {what}:\n\n{neutralize(str(error), NOTICE_LIMIT)}")
        box.setStandardButtons(QMessageBox.StandardButton.Ok)
        box.setMaximumWidth(MAX_DETAIL_WIDTH)
        return box

    def _notify_failure(self, what: str, error: Exception) -> None:
        box = self._build_failure_box(what, error)
        try:
            box.exec()
        finally:
            box.deleteLater()


class _TextDialog(QDialog):
    def __init__(self, title: str, initial: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)

        self.box = QPlainTextEdit()
        self.box.setAccessibleName("Texto del recuerdo")
        self.counter = QLabel()
        self.counter.setAccessibleName("Caracteres escritos")
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        self.save_button = self.buttons.button(QDialogButtonBox.StandardButton.Save)
        self.save_button.setText("Guardar")
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Cancelar")
        self.save_shortcut = QShortcut(QKeySequence("Ctrl+Return"), self)

        column = QVBoxLayout(self)
        column.addWidget(self.box, stretch=1)
        column.addWidget(self.counter)
        column.addWidget(self.buttons)
        self.resize(480, 220)

        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.save_shortcut.activated.connect(self._save_with_shortcut)
        self.box.textChanged.connect(self._on_write)
        self.box.setPlainText(initial)

    def text(self) -> str:
        return self.box.toPlainText().strip()

    def _save_with_shortcut(self) -> None:
        if self.save_button.isEnabled():
            self.accept()

    def _on_write(self) -> None:
        how_many = len(self.box.toPlainText())
        fits = how_many <= MEMORY_LIMIT
        self.counter.setText(f"{how_many}/{MEMORY_LIMIT}")
        self.counter.setStyleSheet("" if fits else EXCEEDED_COUNTER_STYLE)
        self.save_button.setEnabled(fits)


def _who(origin: object) -> str:
    return "tú" if origin == USER_ORIGIN else "asistente"


def _when(moment: object) -> str:
    if not isinstance(moment, datetime):
        return str(moment)
    return moment.astimezone().strftime(DATE_FORMAT)


def _thousands(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def _state_text(state: dict[str, object]) -> str:
    model = str(state.get("model") or NO_MODEL)
    dims = state.get("dims")
    name = f"{model} ({dims})" if dims else model
    parts = [
        f"Índice: {name}",
        f"{_thousands(int(str(state['fragments'])))} fragmentos",
        f"{_thousands(int(str(state['pending_ones'])))} pendientes",
    ]
    if not state.get("vectors"):
        parts.append(ONLY_TEXT)
    in_front = [
        f"⚠ {neutralize(str(text), NOTICE_LIMIT)}" for text in (state.get("error"), state.get("vectores_error")) if text
    ]
    return " · ".join([*in_front, *parts])
