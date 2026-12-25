"""Ventana con lo que ha salido de la PC y por qué."""

from collections.abc import Callable
from datetime import datetime
from typing import Protocol

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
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
from proyecto_y.app.path_text import wrap_path
from proyecto_y.app.settings_dialog import month_start
from proyecto_y.events.text import neutralize
from proyecto_y.mcp.text import visible
from proyecto_y.orchestration.policy_gate import AUDIO_MARK


class _BoundarySource(Protocol):
    def boundary_rows(self, boundary_limit: int = 200) -> list[dict[str, object]]: ...
    def action_rows(self, boundary_limit: int = 200) -> list[dict[str, object]]: ...
    def spending(self, conv_id: int | None = None, since: datetime | None = None) -> float: ...
    def discarded_permissions(self) -> tuple[str, ...]: ...
    def mcp_notices(self) -> tuple[str, ...]: ...
    def event_rows(self, boundary_limit: int = 200) -> list[dict[str, object]]: ...
    def cancel_event(self, event_ident: int) -> bool: ...
    def reactivate_event(self, event_ident: int) -> bool: ...
    def events_notices(self) -> tuple[str, ...]: ...
    def voice_notices(self) -> tuple[str, ...]: ...


COLUMNS = ["Cuándo", "Conversación", "Destino", "Por qué", "Marcas", "Decisión"]

ACTION_COLUMNS = ["Cuándo", "Conversación", "Herramienta", "Ruta", "Resultado", "Fuente"]

EVENTS_COLUMNS = ["Cuándo", "Conversación", "Tipo", "Qué", "Estado", "Próximo"]

CHIPS = ("todo", "salio", "se quedo", "habria preguntado", "empates", "acciones", "eventos")

_CHIP_LABELS = {
    "todo": "Todo",
    "salio": "Salió",
    "se quedo": "Se quedó",
    "habria preguntado": "Habría preguntado",
    "empates": "Empates",
    "acciones": "Acciones",
    "eventos": "Eventos",
}

TABLE_ACCESSIBLE_NAME = "Decisiones de la frontera"
ACTIONS_TABLE_ACCESSIBLE_NAME = "Acciones locales del asistente"
EVENTS_TABLE_ACCESSIBLE_NAME = "Recordatorios y vigilancias"

EVENT_TEXT_LIMIT = render.EVENT_TEXT_LIMIT

_TYPE_LABEL: dict[str, str] = {
    "recordatorio": "recordatorio",
    "carpeta": "carpeta",
    "usb": "USB",
    "energia": "energía",
}

SCRIPT = "—"

MAX_DETAIL_WIDTH = 960


def category(decision: str) -> str:
    return "salio" if decision in ("enviado", "observado") else "se quedo"


class BoundaryWindow(QWidget):
    def __init__(self, engine: _BoundarySource, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Frontera")
        self._engine = engine
        self._rows: list[dict[str, object]] = []
        self._action_rows: list[dict[str, object]] = []
        self._event_rows: list[dict[str, object]] = []
        self._filter = "todo"

        self.chips: dict[str, QPushButton] = {}
        chips_row = QHBoxLayout()
        for chip in CHIPS:
            button = QPushButton(_CHIP_LABELS[chip])
            button.setCheckable(True)
            button.setChecked(chip == "todo")
            button.setAccessibleName(f"Filtro: {_CHIP_LABELS[chip]}")
            button.clicked.connect(lambda _=False, c=chip: self._apply_filter(c))
            self.chips[chip] = button
            chips_row.addWidget(button)
        chips_row.addStretch(1)
        self.spending = QLabel()
        self.spending.setAccessibleName("Gasto del mes")
        chips_row.addWidget(self.spending)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setAccessibleName(TABLE_ACCESSIBLE_NAME)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.cellDoubleClicked.connect(self._on_double_click)

        self.permissions_notice = QLabel()
        self.permissions_notice.setWordWrap(True)
        self.permissions_notice.setTextFormat(Qt.TextFormat.PlainText)
        self.permissions_notice.setAccessibleName("Aviso de carpetas de permisos descartadas")
        self.permissions_notice.setVisible(False)

        self.mcp_notice = QLabel()
        self.mcp_notice.setWordWrap(True)
        self.mcp_notice.setTextFormat(Qt.TextFormat.PlainText)
        self.mcp_notice.setAccessibleName("Aviso de servidores MCP")
        self.mcp_notice.setVisible(False)

        self.events_notice = QLabel()
        self.events_notice.setWordWrap(True)
        self.events_notice.setTextFormat(Qt.TextFormat.PlainText)
        self.events_notice.setAccessibleName("Aviso de recordatorios y vigilancias")
        self.events_notice.setVisible(False)

        self.voice_notice = QLabel()
        self.voice_notice.setWordWrap(True)
        self.voice_notice.setTextFormat(Qt.TextFormat.PlainText)
        self.voice_notice.setAccessibleName("Aviso de voz")
        self.voice_notice.setVisible(False)

        self.cancel_event_button = QPushButton("Cancelar")
        self.cancel_event_button.setAccessibleName("Cancelar el evento seleccionado")
        self.reactivate_event_button = QPushButton("Reactivar")
        self.reactivate_event_button.setAccessibleName("Reactivar el evento seleccionado")
        buttons_row = QHBoxLayout()
        buttons_row.addStretch(1)
        buttons_row.addWidget(self.cancel_event_button)
        buttons_row.addWidget(self.reactivate_event_button)

        column = QVBoxLayout(self)
        column.addLayout(chips_row)
        column.addWidget(self.permissions_notice)
        column.addWidget(self.mcp_notice)
        column.addWidget(self.events_notice)
        column.addWidget(self.voice_notice)
        column.addWidget(self.table, stretch=1)
        column.addLayout(buttons_row)
        self.resize(860, 420)

        self.cancel_event_button.setVisible(False)
        self.reactivate_event_button.setVisible(False)
        self.cancel_event_button.setEnabled(False)
        self.reactivate_event_button.setEnabled(False)
        self.table.itemSelectionChanged.connect(self._update_events_buttons)
        self.cancel_event_button.clicked.connect(self._on_event_cancel)
        self.reactivate_event_button.clicked.connect(self._on_reactivate_event)

    def refresh(self) -> None:
        self._rows = self._engine.boundary_rows()
        self._action_rows = self._engine.action_rows()
        self._event_rows = self._engine.event_rows()
        spending = self._engine.spending(since=month_start())
        self.spending.setText(f"gasto del mes: {spending:.2f} USD")
        self._render_permissions_notice()
        self._render_mcp_notice()
        self._render_events_notice()
        self._render_voice_notice()
        self._render()

    def _render_permissions_notice(self) -> None:
        discarded_items = self._engine.discarded_permissions()
        if discarded_items:
            n = len(discarded_items)
            plural = "carpeta" if n == 1 else "carpetas"
            paths = ", ".join(wrap_path(r) for r in discarded_items)
            self.permissions_notice.setText(f"⚠ {n} {plural} de [permisos] no resuelven y se ignoran: {paths}")
        self.permissions_notice.setVisible(bool(discarded_items))

    def _render_mcp_notice(self) -> None:
        notices = self._engine.mcp_notices()
        if notices:
            self.mcp_notice.setText("\n".join(f"⚠ {notice}" for notice in notices))
        self.mcp_notice.setVisible(bool(notices))

    def _render_events_notice(self) -> None:
        notices = self._engine.events_notices()
        if notices:
            self.events_notice.setText("\n".join(f"⚠ {notice}" for notice in notices))
        self.events_notice.setVisible(bool(notices))

    def _render_voice_notice(self) -> None:
        notices = self._engine.voice_notices()
        if notices:
            self.voice_notice.setText("\n".join(f"⚠ {neutralize(notice, EVENT_TEXT_LIMIT)}" for notice in notices))
        self.voice_notice.setVisible(bool(notices))

    def refresh_if_visible(self) -> None:
        if self.isVisible():
            self.refresh()

    def choose_chip(self, chip: str) -> None:
        self._apply_filter(chip)

    def _apply_filter(self, filter_: str) -> None:
        self._filter = filter_
        for chip, button in self.chips.items():
            button.setChecked(chip == filter_)
        from_events = filter_ == "eventos"
        self.cancel_event_button.setVisible(from_events)
        self.reactivate_event_button.setVisible(from_events)
        self._render()
        self._update_events_buttons()

    def _visible_items(self) -> list[dict[str, object]]:
        if self._filter == "todo":
            return self._rows
        if self._filter == "empates":
            return [f for f in self._rows if "| empate:" in str(f["disparador"])]
        if self._filter == "habria preguntado":
            return [f for f in self._rows if f["decision"] == "observado"]
        return [f for f in self._rows if category(str(f["decision"])) == self._filter]

    def _render(self) -> None:
        if self._filter == "acciones":
            self._render_actions()
            return
        if self._filter == "eventos":
            self._render_events()
            return
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setAccessibleName(TABLE_ACCESSIBLE_NAME)
        visible_items = self._visible_items()
        self.table.setRowCount(len(visible_items))
        for index, row in enumerate(visible_items):
            values = (
                _when(str(row["creado_en"])),
                "(borrada)" if row["titulo"] is None else str(row["titulo"]),
                str(row["destino"]),
                str(row["disparador"]),
                str(row["marcas"] or "—"),
                _decision(row),
            )
            for col, value in enumerate(values):
                self.table.setItem(index, col, QTableWidgetItem(value))

    def _render_actions(self) -> None:
        self.table.setHorizontalHeaderLabels(ACTION_COLUMNS)
        self.table.setAccessibleName(ACTIONS_TABLE_ACCESSIBLE_NAME)
        rows = self._action_rows
        self.table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            values = (
                _when(str(row["creado_en"])),
                "(borrada)" if row["titulo"] is None else str(row["titulo"]),
                str(row["herramienta"]),
                _action_path(row),
                str(row["resultado"]),
                str(row["fuente"]),
            )
            for col, value in enumerate(values):
                self.table.setItem(index, col, QTableWidgetItem(value))

    def _render_events(self) -> None:
        self.table.setHorizontalHeaderLabels(EVENTS_COLUMNS)
        self.table.setAccessibleName(EVENTS_TABLE_ACCESSIBLE_NAME)
        rows = self._event_rows
        self.table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            values = (
                _when(str(row["creado_en"])),
                "(borrada)" if row["titulo"] is None else str(row["titulo"]),
                _type_of_event(row),
                _which_event(row),
                str(row["estado"]),
                _when_optional(row["proximo_en"]),
            )
            for col, value in enumerate(values):
                self.table.setItem(index, col, QTableWidgetItem(value))
        self._update_events_buttons()

    def _chosen_event(self) -> dict[str, object] | None:
        if self._filter != "eventos":
            return None
        row = self.table.currentRow()
        if not 0 <= row < len(self._event_rows):
            return None
        return self._event_rows[row]

    def _update_events_buttons(self) -> None:
        row = self._chosen_event()
        state = "" if row is None else str(row["estado"])
        self.cancel_event_button.setEnabled(state in ("armado", "silenciado"))
        self.reactivate_event_button.setEnabled(state == "silenciado")

    def _on_event_cancel(self) -> None:
        self._act_on_event(self._engine.cancel_event, "cancelar el evento")

    def _on_reactivate_event(self) -> None:
        self._act_on_event(self._engine.reactivate_event, "reactivar el evento")

    def _act_on_event(self, action: Callable[[int], bool], what: str) -> None:
        row = self._chosen_event()
        if row is None:
            return
        try:
            action(int(str(row["id"])))
            self.refresh()
        except Exception as error:
            self._notify_failure(what, error)

    def _build_failure_box(self, what: str, error: Exception) -> QMessageBox:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle("Frontera")
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(f"No se pudo {what}:\n\n{error}")
        box.setStandardButtons(QMessageBox.StandardButton.Ok)
        box.setMaximumWidth(MAX_DETAIL_WIDTH)
        return box

    def _notify_failure(self, what: str, error: Exception) -> None:
        box = self._build_failure_box(what, error)
        try:
            box.exec()
        finally:
            box.deleteLater()

    def detail_of(self, visible_row: int) -> str:
        if self._filter == "acciones":
            return self._action_detail(self._action_rows[visible_row])
        if self._filter == "eventos":
            return self._event_detail(self._event_rows[visible_row])
        row = self._visible_items()[visible_row]
        return (
            f"Cuándo: {_when(str(row['creado_en']))}\n"
            f"Destino: {row['destino']}\n"
            f"Disparador: {row['disparador']}\n"
            f"Marcas: {row['marcas'] or '—'}\n"
            f"Decisión: {row['decision']} (modo {row['modo']})\n\n"
            f"Extracto: {row['extracto'] or '—'}"
        )

    def _action_detail(self, row: dict[str, object]) -> str:
        requested = visible(str(row["ruta_pedida"]))
        resolved = visible(str(row["ruta_resuelta"]))
        divergence_mark = " (¡DIFIERE de la pedida!)" if resolved and resolved != requested else ""
        return (
            f"Cuándo: {_when(str(row['creado_en']))}\n"
            f"Conversación: {'(borrada)' if row['titulo'] is None else row['titulo']}\n"
            f"Herramienta: {row['herramienta']}\n"
            f"Ruta pedida: {wrap_path(requested)}\n"
            f"Ruta resuelta: {wrap_path(resolved) if resolved else '—'}{divergence_mark}\n"
            f"Resultado: {row['resultado']} (fuente: {row['fuente']})\n\n"
            f"Detalle: {row['detalle'] or '—'}"
        )

    def _event_detail(self, row: dict[str, object]) -> str:
        return (
            f"Cuándo: {_when(str(row['creado_en']))}\n"
            f"Conversación: {'(borrada)' if row['titulo'] is None else row['titulo']}\n"
            f"Tipo: {_type_of_event(row)}\n"
            f"Qué: {_which_event(row)}\n"
            f"Estado: {row['estado']}\n"
            f"Próximo: {_when_optional(row['proximo_en'])}\n"
            f"Último disparo: {_when_optional(row['ultimo_disparo'])}"
        )

    def _build_box(self, text: str) -> QMessageBox:
        box = QMessageBox(self)
        box.setWindowTitle("Frontera")
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(text)
        box.setStandardButtons(QMessageBox.StandardButton.Ok)
        box.setMaximumWidth(MAX_DETAIL_WIDTH)
        return box

    def _on_double_click(self, row: int, _column: int) -> None:
        box = self._build_box(self.detail_of(row))
        try:
            box.exec()
        finally:
            box.deleteLater()


def _decision(row: dict[str, object]) -> str:
    decision = str(row["decision"])
    marks = str(row["marcas"] or "")
    if decision == "observado" and "->denegar" in marks:
        return "observado (habría denegado)"
    if decision == "enviado" and marks == AUDIO_MARK:
        return "enviado (sin preguntar)"
    return decision


def _action_path(row: dict[str, object]) -> str:
    resolved = str(row["ruta_resuelta"])
    return resolved if resolved else str(row["ruta_pedida"])


def _type_of_event(row: dict[str, object]) -> str:
    kind = str(row["tipo"])
    return f"{render.type_icon_of(kind)} {_TYPE_LABEL.get(kind, kind)}"


def _which_event(row: dict[str, object]) -> str:
    text = str(row["texto"]) or str(row.get("descripcion", ""))
    return neutralize(text, EVENT_TEXT_LIMIT) or SCRIPT


def _when_optional(iso: object) -> str:
    return SCRIPT if iso is None else _when(str(iso))


def _when(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%d/%m %H:%M")
    except ValueError:
        return iso
