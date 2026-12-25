"""Ajustes: claves, gasto y apariencia."""

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from PySide6.QtCore import QSize, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from proyecto_y.appearance import (
    DEFAULT_THEME,
    FileNotAllowed,
    Mode,
    error_reason,
    measure_without_following,
)

if TYPE_CHECKING:
    from proyecto_y.app.bridge import Engine
    from proyecto_y.app.theme import ThemeManager

COLUMNS = ["Proveedor", "Modelo", "Contexto", "Dónde", "Clave"]
NO_DATUM = "—"

YOURS_LABEL = " (tuyo)"
APPEARANCES = (("Sistema", Mode.SYSTEM), ("Claro", Mode.LIGHT), ("Oscuro", Mode.DARK))

USABLE_ROLE = int(Qt.ItemDataRole.UserRole)
REMOTE_ROLE = USABLE_ROLE + 1

EMPTY_KEY_TEXT = "No se guardó nada: la clave estaba en blanco."

WITHDRAWAL_CONFIRMATION_TEXT = (
    "¿Retirar la clave de «{provider}»?\n\n"
    "Dejará de poder usarse hasta que la vuelvas a poner. Recuperarla no es "
    "deshacer un clic: hay que volver a generarla en el proveedor.\n\n"
    "No se puede deshacer."
)


def month_start() -> datetime:
    now = datetime.now(UTC)
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def create_theme_notice() -> QLabel:
    notice = QLabel()
    notice.setObjectName("themeNotice")
    notice.setTextFormat(Qt.TextFormat.PlainText)
    notice.setWordWrap(True)
    notice.setAccessibleName("Aviso del tema")
    notice.setVisible(False)
    return notice


def render_theme_notices(notice: QLabel, manager: "ThemeManager | None") -> None:
    if manager is None:
        return
    text = "\n".join(manager.notices())
    notice.setText(text)
    notice.setAccessibleDescription(text)
    notice.setVisible(bool(text))


class SettingsDialog(QDialog):
    changed_catalog = Signal()

    def __init__(
        self,
        engine: "Engine",
        conv_id: int | None,
        parent: QWidget | None = None,
        *,
        theme: "ThemeManager | None" = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Ajustes")
        self.engine = engine
        self._conv_id = conv_id
        self._theme = theme

        self.notice = QLabel()
        self.notice.setWordWrap(True)
        self.notice.setVisible(False)
        self.notice.setTextFormat(Qt.TextFormat.PlainText)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setAccessibleName("Proveedores")
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

        self.set_button = QPushButton("Poner clave…")
        self.set_button.setAccessibleName("Poner clave")
        self.retire_button = QPushButton("Retirar clave")
        self.retire_button.setAccessibleName("Retirar clave")
        self.open_button = QPushButton("Abrir proveedores.toml")
        self.open_button.setAccessibleName("Abrir fichero de proveedores")
        self.reload_button = QPushButton("Recargar")
        self.reload_button.setAccessibleName("Recargar catálogo de proveedores")
        self.spending = QLabel()
        self.path = QLabel(str(engine.config_path()))
        self.path.setWordWrap(True)
        self.path.setTextFormat(Qt.TextFormat.PlainText)
        self.path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        conversation_actions = QHBoxLayout()
        conversation_actions.addWidget(self.set_button)
        conversation_actions.addWidget(self.retire_button)
        conversation_actions.addStretch(1)
        conversation_actions.addWidget(self.open_button)
        conversation_actions.addWidget(self.reload_button)

        column = QVBoxLayout(self)
        column.addWidget(QLabel("<b>Proveedores</b>"))
        column.addWidget(self.notice)
        column.addWidget(self.table, stretch=1)
        column.addLayout(conversation_actions)
        column.addWidget(QLabel("<b>Gasto</b>"))
        column.addWidget(self.spending)
        self._build_appearance(column)
        column.addWidget(QLabel("<b>Fichero de proveedores</b>"))
        column.addWidget(self.path)

        self.set_button.clicked.connect(self.put_key)
        self.retire_button.clicked.connect(self.retire_key)
        self.open_button.clicked.connect(self._open_file)
        self.reload_button.clicked.connect(self.reload)
        self.table.itemSelectionChanged.connect(self._update_buttons)

        self._refresh()
        self._connect_appearance()
        self.resize(self.sizeHint())

    def _refresh(self) -> None:
        chosen = self._chosen_provider()

        usables = self.engine.providers()
        omitted = self.engine.omitted()
        self.table.setRowCount(len(usables) + len(omitted))

        for row, (identifier, remote) in enumerate(usables):
            info = self.engine.detail(identifier)
            model, context = (info[0], f"{info[1]:,}".replace(",", ".")) if info else (NO_DATUM, NO_DATUM)
            self._put_row(
                row,
                identifier,
                model,
                context,
                "remoto" if remote else "local",
                "guardada" if remote else "no necesita",
                usable=True,
                remote=remote,
            )

        for index, identifier in enumerate(omitted):
            self._put_row(
                len(usables) + index,
                identifier,
                NO_DATUM,
                NO_DATUM,
                NO_DATUM,
                "falta la clave",
                usable=False,
                remote=False,
            )

        self._restore_selection(chosen)
        self._refresh_spending()
        self._refresh_notice()
        self._update_buttons()

    def sizeHint(self) -> QSize:
        own_one = super().sizeHint()
        column = self.layout()
        margins = column.contentsMargins() if column is not None else None
        sides = margins.left() + margins.right() if margins is not None else 0
        width = max(own_one.width(), self._table_width() + sides)
        return QSize(min(width, self._screen_width()), own_one.height())

    def _table_width(self) -> int:
        header = self.table.horizontalHeader()
        return (
            self.table.verticalHeader().sizeHint().width()
            + header.defaultSectionSize() * header.count()
            + 2 * self.table.frameWidth()
            + self.table.verticalScrollBar().sizeHint().width()
        )

    def _screen_width(self) -> int:
        return self.screen().availableGeometry().width()

    def _put_row(
        self,
        row: int,
        identifier: str,
        model: str,
        context: str,
        where: str,
        key: str,
        *,
        usable: bool,
        remote: bool,
    ) -> None:
        for column, text in enumerate((identifier, model, context, where, key)):
            self.table.setItem(row, column, QTableWidgetItem(text))
        cell_id = self.table.item(row, 0)
        assert cell_id is not None
        cell_id.setData(USABLE_ROLE, usable)
        cell_id.setData(REMOTE_ROLE, remote)

    def _restore_selection(self, chosen: str | None) -> None:
        if chosen is not None:
            for row in range(self.table.rowCount()):
                cell = self.table.item(row, 0)
                if cell is not None and cell.text() == chosen:
                    self.table.setCurrentCell(row, 0)
                    return
        self.table.setCurrentCell(-1, -1)

    def _refresh_spending(self) -> None:
        from_this = self.engine.spending(conv_id=self._conv_id) if self._conv_id is not None else 0.0
        of_the_month = self.engine.spending(since=month_start())
        historical = self.engine.spending()
        self.spending.setText(
            f"Esta conversación: {from_this:.4f} USD<br>"
            f"Este mes: {of_the_month:.4f} USD<br>"
            f"Histórico completo: {historical:.4f} USD"
        )

    def _refresh_notice(self) -> None:
        problem = self.engine.problem()
        self.notice.setText(problem or "")
        self.notice.setVisible(problem is not None)

    def _build_appearance(self, column: QVBoxLayout) -> None:
        self.appearance = QWidget()
        self.theme_selector = QComboBox()
        self.theme_selector.setAccessibleName("Tema")
        self.appearance_selector = QComboBox()
        self.appearance_selector.setAccessibleName("Apariencia")
        for text, mode in APPEARANCES:
            self.appearance_selector.addItem(text, mode.value)
        self.themes_folder_button = QPushButton("Abrir carpeta de temas")
        self.themes_folder_button.setAccessibleName("Abrir carpeta de temas")
        self.duplicate_theme_button = QPushButton("Duplicar este tema")
        self.duplicate_theme_button.setAccessibleName("Duplicar este tema")
        self.theme_notice = create_theme_notice()
        row = QHBoxLayout()
        row.addWidget(QLabel("Tema"))
        row.addWidget(self.theme_selector, stretch=1)
        row.addWidget(QLabel("Apariencia"))
        row.addWidget(self.appearance_selector)
        buttons = QHBoxLayout()
        buttons.addWidget(self.themes_folder_button)
        buttons.addWidget(self.duplicate_theme_button)
        buttons.addStretch(1)
        inside = QVBoxLayout(self.appearance)
        inside.setContentsMargins(0, 0, 0, 0)
        inside.addWidget(QLabel("<b>Apariencia</b>"))
        inside.addLayout(row)
        inside.addLayout(buttons)
        inside.addWidget(self.theme_notice)
        column.addWidget(self.appearance)
        self.appearance.setVisible(self._theme is not None)

    def _connect_appearance(self) -> None:
        if self._theme is None:
            return
        self._theme.rediscover()
        self._fill_themes()
        self.theme_selector.currentIndexChanged.connect(self._on_choose_appearance)
        self.appearance_selector.currentIndexChanged.connect(self._on_choose_appearance)
        self.themes_folder_button.clicked.connect(self._open_theme_folder)
        self.duplicate_theme_button.clicked.connect(self._duplicate_theme)
        self._theme.changed_notices.connect(self._render_theme_notices)
        self._render_theme_notices()

    def _fill_themes(self) -> None:
        if self._theme is None:
            return
        preference = self._theme.preference()
        combos = (self.theme_selector, self.appearance_selector)
        before = [combo.blockSignals(True) for combo in combos]
        try:
            self.theme_selector.clear()
            for theme in self._theme.themes():
                label = theme.name if theme.builtin else f"{theme.name}{YOURS_LABEL}"
                self.theme_selector.addItem(label, theme.id)
            index = self.theme_selector.findData(preference.theme)
            if index < 0:
                index = self.theme_selector.findData(DEFAULT_THEME)
            self.theme_selector.setCurrentIndex(index)
            self.appearance_selector.setCurrentIndex(self.appearance_selector.findData(preference.mode.value))
        finally:
            for combo, is_blocked in zip(combos, before, strict=True):
                combo.blockSignals(is_blocked)

    def _on_choose_appearance(self, _index: int) -> None:
        theme_id = self.theme_selector.currentData()
        mode = self.appearance_selector.currentData()
        if self._theme is None or theme_id is None or mode is None:
            return
        self._theme.use(str(theme_id), Mode(str(mode)))

    def _open_theme_folder(self) -> None:
        if self._theme is None:
            return
        folder = self._theme.user_folder()
        try:
            measure_without_following(folder)
        except FileNotAllowed as error:
            self._critical_notice(f"La carpeta de temas {error}:\n{folder}")
            return
        except OSError as error:
            self._critical_notice(f"No se pudo mirar la carpeta de temas:\n{folder}\n{error_reason(error)}")
            return
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            self._critical_notice(f"No se pudo crear la carpeta de temas:\n{folder}\n{error_reason(error)}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _duplicate_theme(self) -> None:
        if self._theme is None:
            return
        try:
            self._theme.duplicate()
        except OSError as error:
            if error.strerror is None:
                self._critical_notice(str(error))
            else:
                folder = self._theme.user_folder()
                self._critical_notice(f"No se pudo duplicar el tema en {folder}:\n{error.strerror}")
            return
        self._fill_themes()

    def _render_theme_notices(self) -> None:
        render_theme_notices(self.theme_notice, self._theme)

    def _update_buttons(self) -> None:
        row = self.table.currentRow()
        has_selection = row >= 0
        self.set_button.setEnabled(has_selection and self._accepts_key(row))
        self.retire_button.setEnabled(has_selection and self._has_key(row))

    def _category(self, row: int) -> tuple[bool, bool]:
        cell = self.table.item(row, 0)
        if cell is None:
            return False, False
        return bool(cell.data(USABLE_ROLE)), bool(cell.data(REMOTE_ROLE))

    def _accepts_key(self, row: int) -> bool:
        usable, remote = self._category(row)
        return (not usable) or remote

    def _has_key(self, row: int) -> bool:
        usable, remote = self._category(row)
        return usable and remote

    def _chosen_provider(self) -> str | None:
        row = self.table.currentRow()
        if row < 0:
            return None
        cell = self.table.item(row, 0)
        return None if cell is None else cell.text()

    def put_key(self) -> None:
        row = self.table.currentRow()
        if row < 0 or not self._accepts_key(row):
            return
        provider = self._chosen_provider()
        if provider is None:
            return
        typed_key = self._request_key(provider)
        if typed_key is None:
            return
        key = typed_key.strip()
        if not key:
            QMessageBox.warning(self, "Ajustes", EMPTY_KEY_TEXT)
            return
        try:
            self.engine.save_key(provider, key)
        except Exception as error:
            self._critical_notice(f"No se pudo guardar la clave de «{provider}»:\n{error}")
            return
        self._refresh()
        self.changed_catalog.emit()

    def retire_key(self) -> None:
        row = self.table.currentRow()
        if row < 0 or not self._has_key(row):
            return
        provider = self._chosen_provider()
        if provider is None:
            return
        if not self._confirm_withdrawal(provider):
            return
        try:
            self.engine.retire_key(provider)
        except Exception as error:
            self._critical_notice(f"No se pudo retirar la clave de «{provider}»:\n{error}")
            return
        self._refresh()
        self.changed_catalog.emit()

    def reload(self) -> None:
        try:
            self.engine.reload_catalog()
        except Exception as error:
            self._critical_notice(f"No se pudo recargar el catálogo:\n{error}")
            return
        self._refresh()
        self.changed_catalog.emit()

    def _critical_notice(self, text: str) -> None:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Critical)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setWindowTitle("Ajustes")
        box.setText(text)
        box.setStandardButtons(QMessageBox.StandardButton.Ok)
        try:
            box.exec()
        finally:
            box.deleteLater()

    def _request_key(self, provider: str) -> str | None:
        key, accepted = QInputDialog.getText(
            self,
            "Clave de API",
            f"Clave para «{provider}». Se guarda en el Credential Manager de Windows,\n"
            "nunca en un fichero ni en la base de datos.",
            QLineEdit.EchoMode.Password,
        )
        return key if accepted else None

    def _withdrawal_dialog(self, provider: str) -> QMessageBox:
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setWindowTitle("Retirar clave")
        dialog.setText(WITHDRAWAL_CONFIRMATION_TEXT.format(provider=provider))
        dialog.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        dialog.button(QMessageBox.StandardButton.Yes).setText("Retirar")
        dialog.button(QMessageBox.StandardButton.No).setText("Cancelar")
        dialog.setDefaultButton(QMessageBox.StandardButton.No)
        return dialog

    def _confirm_withdrawal(self, provider: str) -> bool:
        dialog = self._withdrawal_dialog(provider)
        try:
            return dialog.exec() == QMessageBox.StandardButton.Yes
        finally:
            dialog.deleteLater()

    def _open_file(self) -> None:
        path = self.engine.config_path()
        if not path.exists():
            QMessageBox.information(self, "Ajustes", f"Todavía no existe:\n{path}\n\nCiérrame y créalo desde el aviso.")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
