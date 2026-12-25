"""Ventana de carpetas indexadas."""

from collections.abc import Callable
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Protocol

from PySide6.QtCore import Qt
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from proyecto_y.app import render
from proyecto_y.app.permission_dialog import INDEX_TOOL, PermissionDialog
from proyecto_y.app.services import NO_PERMISSION
from proyecto_y.events.text import neutralize
from proyecto_y.mcp.text import visible
from proyecto_y.permissions.guardian import PermissionDecision, PermissionRequest, PermissionResponse
from proyecto_y.tools.events import ALWAYS_NEEDED_REASON


class _DocumentsSource(Protocol):
    def documents_folders(self) -> list[dict[str, object]]: ...
    def add_folder(self, folder: str) -> None: ...
    def remove_folder(self, folder: str) -> None: ...
    def reindex_folder(self, folder: Path) -> None: ...
    def documents_state(self) -> dict[str, object]: ...
    def documents_notices(self) -> tuple[str, ...]: ...
    def reason_not_to_grant(self, folder: str) -> str: ...
    def grant_folder(self, folder: str) -> None: ...


COLUMNS = ["Carpeta", "Estado", "Indexados", "Pendientes", "Problemas", "Último barrido"]

FOLDER_COLUMN = 0
STATE_COLUMN = 1

TABLE_ACCESSIBLE_NAME = "Carpetas"

DATE_FORMAT = "%d/%m %H:%M"

NO_SWEEP = "—"

NO_PERMISSION_NOTE = "lo indexado sigue guardado"

NO_PERMISSION_HELP = (
    "Esta carpeta está declarada pero el Guardián no deja leerla, así que no se "
    "barre, no se vigila y sus documentos no entran en ningún turno. El motivo "
    "está en la columna «Motivo». Lo que ya estaba indexado sigue en el índice y "
    "«Quitar» lo borra. Si el motivo es que falta el permiso, volver a añadir la "
    "carpeta y permitirla la devuelve al servicio; si es que está protegida o que "
    "la denegaste, eso se cambia en «[permisos]» de la configuración."
)

REMOVAL_CONFIRMATION_TEXT = (
    "¿Quitar «{folder}» de los documentos?\n\n"
    "Se borran del índice sus documentos con sus trozos ({indexed_items} "
    "indexados, {pending_ones} pendientes, {problems} con problemas).\n\n"
    "Los ficheros NO se tocan: siguen en el disco. Si vuelves a añadir la "
    "carpeta, habrá que indexarla otra vez."
)

REINDEX_CONFIRMATION_TEXT = (
    "¿Volver a recorrer «{folder}»?\n\n"
    "Se revisan todos sus ficheros otra vez y se reindexa lo que haya cambiado. "
    "Tarda lo que tarde el disco y va de fondo: puedes seguir hablando mientras."
)

NO_GRANT_TEXT = (
    "«{folder}» queda en la lista, pero todavía no se va a indexar: {reason}.\n\n"
    "Su fila dirá «sin permiso» hasta entonces. Para volver a intentarlo, pulsa "
    "otra vez «Añadir carpeta» y elige la misma carpeta; para dejarlo, «Quitar» "
    "la saca de la lista."
)

CHOOSE_TITLE = "Elige una carpeta para indexar"
REMOVE_TITLE = "Quitar carpeta"
REINDEX_TITLE = "Reindexar carpeta"
PERMISSION_TITLE = "Documentos"

ADD_TASK = "añadir la carpeta"
ALLOW_TASK = "permitir la carpeta"
REMOVE_TASK = "quitar la carpeta"
REINDEX_TASK = "reindexar la carpeta"

NO_MODEL = "sin modelo"
ONLY_TEXT = "solo texto"

NOTICE_LIMIT = render.EVENT_TEXT_LIMIT

MAX_DETAIL_WIDTH = 960


class DocumentsWindow(QWidget):
    def __init__(self, engine: _DocumentsSource, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Documentos")
        self._engine = engine
        self._rows: list[dict[str, object]] = []
        self._occupied = False

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setAccessibleName(TABLE_ACCESSIBLE_NAME)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.itemSelectionChanged.connect(self._update_buttons)

        self.footer = QLabel()
        self.footer.setWordWrap(True)
        self.footer.setTextFormat(Qt.TextFormat.PlainText)
        self.footer.setAccessibleName("Estado del índice")

        self.add_button = QPushButton("Añadir carpeta")
        self.add_button.setAccessibleName("Añadir una carpeta")
        self.remove_button = QPushButton("Quitar")
        self.remove_button.setAccessibleName("Quitar la carpeta seleccionada")
        self.reindex_button = QPushButton("Reindexar carpeta")
        self.reindex_button.setAccessibleName("Volver a recorrer la carpeta seleccionada")

        buttons_row = QHBoxLayout()
        buttons_row.addWidget(self.add_button)
        buttons_row.addWidget(self.remove_button)
        buttons_row.addStretch(1)
        buttons_row.addWidget(self.reindex_button)

        column = QVBoxLayout(self)
        column.addWidget(self.table, stretch=1)
        column.addWidget(self.footer)
        column.addLayout(buttons_row)
        self.resize(860, 460)

        self.remove_button.setEnabled(False)
        self.reindex_button.setEnabled(False)
        self.add_button.clicked.connect(self._add)
        self.remove_button.clicked.connect(self._remove)
        self.reindex_button.clicked.connect(self._reindex)

    def refresh(self) -> None:
        self._rows = self._engine.documents_folders()
        self._render()
        self._render_footer()
        self._update_buttons()

    def refresh_if_visible(self) -> None:
        if self.isVisible():
            self.refresh()

    def _render(self) -> None:
        self.table.setRowCount(len(self._rows))
        for index, row in enumerate(self._rows):
            state = QTableWidgetItem(_folder_state_text(row))
            if _missing_permission(row):
                state.setToolTip(NO_PERMISSION_HELP)
            self.table.setItem(index, STATE_COLUMN, state)
            for col, value in (
                (FOLDER_COLUMN, visible(str(row["carpeta"]))),
                (2, str(row["indexados"])),
                (3, str(row["pendientes"])),
                (4, str(row["problemas"])),
                (5, _when(row["barrido"])),
            ):
                self.table.setItem(index, col, QTableWidgetItem(value))

    def _render_footer(self) -> None:
        lines = [_index_state_text(self._engine.documents_state())]
        lines += [f"⚠ {neutralize(notice, NOTICE_LIMIT)}" for notice in self._engine.documents_notices()]
        self.footer.setText("\n".join(lines))

    def _chosen_folder(self) -> dict[str, object] | None:
        row = self.table.currentRow()
        if not 0 <= row < len(self._rows):
            return None
        return self._rows[row]

    def _update_buttons(self) -> None:
        has_row = self._chosen_folder() is not None
        self.add_button.setEnabled(not self._occupied)
        self.remove_button.setEnabled(has_row and not self._occupied)
        self.reindex_button.setEnabled(has_row and not self._occupied)

    def _add(self) -> None:
        chosen = self._choose_folder()
        if not chosen:
            return
        if not self._act_while_waiting(lambda: self._engine.add_folder(chosen), ADD_TASK):
            return
        if self._granted(chosen):
            return
        self._request_grant(chosen)

    def _remove(self) -> None:
        row = self._chosen_folder()
        if row is None:
            return
        if not self._confirm_removal(row):
            return
        folder = str(row["carpeta"])
        self._act_while_waiting(lambda: self._engine.remove_folder(folder), REMOVE_TASK)

    def _reindex(self) -> None:
        row = self._chosen_folder()
        if row is None:
            return
        if not self._confirm_reindex(row):
            return
        folder = Path(str(row["carpeta"]))
        self._act(lambda: self._engine.reindex_folder(folder), REINDEX_TASK)

    def _granted(self, folder: str) -> bool:
        for row in self._rows:
            if PureWindowsPath(str(row["carpeta"])) == PureWindowsPath(folder):
                return str(row["estado"]) != NO_PERMISSION
        return False

    def _request_grant(self, folder: str) -> None:
        try:
            reason = self._engine.reason_not_to_grant(folder)
        except Exception as error:
            self._notify_failure(ALLOW_TASK, error)
            return
        if self._request_permission(folder, reason).decision is not PermissionDecision.ALWAYS:
            self._notify_without_grant(folder)
            return
        self._act_while_waiting(lambda: self._engine.grant_folder(folder), ALLOW_TASK)

    def _choose_folder(self) -> str:
        chosen = QFileDialog.getExistingDirectory(self, CHOOSE_TITLE, "", QFileDialog.Option.ShowDirsOnly)
        if not chosen:
            return ""
        return str(Path(chosen))

    def _permission_dialog(self, folder: str, reason: str) -> PermissionDialog:
        return PermissionDialog(
            PermissionRequest(
                tool=INDEX_TOOL,
                folder=folder,
                files=(),
                always_grantable=not reason,
                not_grantable_reason=reason,
            ),
            self,
        )

    def _request_permission(self, folder: str, reason: str) -> PermissionResponse:
        dialog = self._permission_dialog(folder, reason)
        try:
            dialog.exec()
            return dialog.response()
        finally:
            dialog.deleteLater()

    def _act(self, action: Callable[[], object], what: str) -> bool:
        try:
            try:
                action()
            finally:
                self.refresh()
        except Exception as error:
            self._notify_failure(what, error)
            return False
        return True

    def _act_while_waiting(self, action: Callable[[], object], what: str) -> bool:
        self._occupied = True
        self._update_buttons()
        QApplication.setOverrideCursor(QCursor(Qt.CursorShape.WaitCursor))
        try:
            return self._act(action, what)
        finally:
            QApplication.restoreOverrideCursor()
            self._occupied = False
            self._update_buttons()

    def _removal_dialog(self, row: dict[str, object]) -> QMessageBox:
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setWindowTitle(REMOVE_TITLE)
        dialog.setText(
            REMOVAL_CONFIRMATION_TEXT.format(
                folder=visible(str(row["carpeta"])),
                indexed_items=row["indexados"],
                pending_ones=row["pendientes"],
                problems=row["problemas"],
            )
        )
        dialog.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        dialog.button(QMessageBox.StandardButton.Yes).setText("Quitar")
        dialog.button(QMessageBox.StandardButton.No).setText("Cancelar")
        dialog.setDefaultButton(QMessageBox.StandardButton.No)
        dialog.setMaximumWidth(MAX_DETAIL_WIDTH)
        return dialog

    def _confirm_removal(self, row: dict[str, object]) -> bool:
        dialog = self._removal_dialog(row)
        try:
            return dialog.exec() == QMessageBox.StandardButton.Yes
        finally:
            dialog.deleteLater()

    def _reindex_dialog(self, row: dict[str, object]) -> QMessageBox:
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Question)
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setWindowTitle(REINDEX_TITLE)
        dialog.setText(REINDEX_CONFIRMATION_TEXT.format(folder=visible(str(row["carpeta"]))))
        dialog.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        dialog.button(QMessageBox.StandardButton.Yes).setText("Reindexar")
        dialog.button(QMessageBox.StandardButton.No).setText("Cancelar")
        dialog.setDefaultButton(QMessageBox.StandardButton.No)
        dialog.setMaximumWidth(MAX_DETAIL_WIDTH)
        return dialog

    def _confirm_reindex(self, row: dict[str, object]) -> bool:
        dialog = self._reindex_dialog(row)
        try:
            return dialog.exec() == QMessageBox.StandardButton.Yes
        finally:
            dialog.deleteLater()

    def _build_box_without_grant(self, folder: str) -> QMessageBox:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle(PERMISSION_TITLE)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(NO_GRANT_TEXT.format(folder=visible(folder), reason=ALWAYS_NEEDED_REASON))
        box.setStandardButtons(QMessageBox.StandardButton.Ok)
        box.setMaximumWidth(MAX_DETAIL_WIDTH)
        return box

    def _notify_without_grant(self, folder: str) -> None:
        box = self._build_box_without_grant(folder)
        try:
            box.exec()
        finally:
            box.deleteLater()

    def _build_failure_box(self, what: str, error: Exception) -> QMessageBox:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle(PERMISSION_TITLE)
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


def _missing_permission(row: dict[str, object]) -> bool:
    return str(row["estado"]) == NO_PERMISSION


def _folder_state_text(row: dict[str, object]) -> str:
    state = visible(str(row["estado"]))
    reason = neutralize(str(row["motivo"]), NOTICE_LIMIT)
    if reason:
        state = f"{state}: {reason}"
    if _missing_permission(row) and any(int(str(row[key])) for key in ("indexados", "pendientes", "problemas")):
        state = f"{state} · {NO_PERMISSION_NOTE}"
    return state


def _when(moment: object) -> str:
    if moment is None:
        return NO_SWEEP
    if not isinstance(moment, datetime):
        return str(moment)
    return moment.astimezone().strftime(DATE_FORMAT)


def _thousands(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def _index_state_text(state: dict[str, object]) -> str:
    model = str(state.get("model") or NO_MODEL)
    dims = state.get("dims")
    name = f"{model} ({dims})" if dims else model
    parts = [
        f"Índice: {name}",
        f"{_thousands(int(str(state['fragments'])))} trozos",
        f"{_thousands(int(str(state['pending_ones'])))} pendientes",
    ]
    if not state.get("vectors"):
        parts.append(ONLY_TEXT)
    in_front = [
        f"⚠ {neutralize(str(text), NOTICE_LIMIT)}" for text in (state.get("error"), state.get("vectores_error")) if text
    ]
    return " · ".join([*in_front, *parts])
