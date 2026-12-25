"""Barra lateral de conversaciones."""

from collections.abc import Sequence
from datetime import UTC, datetime, tzinfo
from functools import cache
from typing import NamedTuple

from PySide6 import QtGui
from PySide6.QtCore import (
    QModelIndex,
    QPersistentModelIndex,
    QPoint,
    QPointF,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QFont, QIcon, QMouseEvent, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from proyecto_y.app import icons
from proyecto_y.app.icons import IconButton
from proyecto_y.app.theme_properties import color_property
from proyecto_y.appearance import ConversationRow, group_items
from proyecto_y.events.event_time import UnknownZone, system_zone, zone

ID_ROLE = int(Qt.ItemDataRole.UserRole)
PRIVATE_ROLE = ID_ROLE + 1
NEW_ROLE = ID_ROLE + 2
GROUP_ROLE = ID_ROLE + 3

CONFIRMATION_TEXT = (
    "¿Borrar «{title}»?\n\nSe irán también sus mensajes. Tu registro de gasto "
    "se conserva, sin la conversación.\n\nNo se puede deshacer."
)

PRIVATE_TEXT = (
    "¿Marcar «{title}» como privada?\n\nSus rondas salen del índice de la memoria y el "
    "asistente dejará de recordar y de recuperar en ella. Puedes desmarcarla cuando quieras."
)

EMPTY_TEXT = "Aún no hay conversaciones"
NEW_TEXT_LABEL = "Nueva conversación"
NEW_HELP = "Nueva conversación (Ctrl+N)"
MAKE_PRIVATE_TEXT = "Hacer privada"
MAKE_NORMAL_TEXT = "Hacer normal"
DELETE_TEXT = "Borrar"

HEADER_HEIGHT = 30
HEADER_POINTS = 8.0
MARK_SIDE = 14

LIST_DEFAULTS: dict[str, object] = {
    "markColor": QColor("#5c6570"),
    "newColor": QColor("#2f6bdc"),
    "chosenMarkColor": QColor("#1f2328"),
}


class Marks(NamedTuple):
    private: bool
    new: bool


def _help_of(title: str) -> str:
    return QtGui.Qt.convertFromPlainText(title) if title else ""


@cache
def _local_zone() -> tzinfo:
    try:
        return zone(system_zone())
    except UnknownZone:
        return datetime.now().astimezone().tzinfo or UTC


def now_local() -> datetime:
    return datetime.now(_local_zone())


_TOWARD = {
    QAbstractItemView.CursorAction.MoveHome: 1,
    QAbstractItemView.CursorAction.MovePageDown: 1,
    QAbstractItemView.CursorAction.MoveEnd: -1,
    QAbstractItemView.CursorAction.MovePageUp: -1,
}


class ConversationListView(QListWidget):
    markColor = color_property("markColor")
    newColor = color_property("newColor")
    chosenMarkColor = color_property("chosenMarkColor")

    def __init__(self, parent: QWidget | None = None) -> None:
        self._theme: dict[str, object] = dict(LIST_DEFAULTS)
        self._drawings: dict[tuple[Marks, str, str, str], QIcon] = {}
        super().__init__(parent)
        self.setObjectName("conversations")
        self.setIconSize(QSize(2 * MARK_SIDE + 4, MARK_SIDE))
        self.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setItemDelegate(_MarksOnTheRight(self))
        self._repaint = QTimer(self)
        self._repaint.setSingleShot(True)
        self._repaint.setInterval(0)
        self._repaint.timeout.connect(self.render_marks)

    def _theme_changed(self, _name: str) -> None:
        self._drawings.clear()
        self._repaint.start()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if event.buttons() & Qt.MouseButton.RightButton:
            event.accept()
            return
        super().mouseMoveEvent(event)

    def moveCursor(self, action: QAbstractItemView.CursorAction, modifiers: Qt.KeyboardModifier) -> QModelIndex:
        index = super().moveCursor(action, modifiers)
        toward = _TOWARD.get(action)
        if toward is None or not index.isValid() or self._eligible(index.row()):
            return index
        for step in (toward, -toward):
            row = index.row() + step
            while 0 <= row < self.count():
                if self._eligible(row):
                    return self.model().index(row, 0)
                row += step
        return index

    def _eligible(self, row: int) -> bool:
        element = self.item(row)
        return element is not None and bool(element.flags() & Qt.ItemFlag.ItemIsEnabled)

    def icon_of(self, marks: Marks) -> QIcon:
        if not marks.private and not marks.new:
            return QIcon()
        key = (
            marks,
            QColor(self._theme["markColor"]).name(QColor.NameFormat.HexArgb),
            QColor(self._theme["newColor"]).name(QColor.NameFormat.HexArgb),
            QColor(self._theme["chosenMarkColor"]).name(QColor.NameFormat.HexArgb),
        )
        if key not in self._drawings:
            self._drawings[key] = _marks_drawing(*key)
        return self._drawings[key]

    def render_marks(self) -> None:
        for row in range(self.count()):
            element = self.item(row)
            if element is not None and element.data(ID_ROLE) is not None:
                marks = Marks(bool(element.data(PRIVATE_ROLE)), bool(element.data(NEW_ROLE)))
                element.setIcon(self.icon_of(marks))


def _marks_drawing(marks: Marks, mark: str, new: str, chosen: str) -> QIcon:
    icon = QIcon()
    for dpr in icons.DPRS:
        icon.addPixmap(_scaled_marks(marks, mark, new, dpr))
        icon.addPixmap(_scaled_marks(marks, chosen, chosen, dpr), QIcon.Mode.Selected)
    return icon


def _scaled_marks(marks: Marks, mark: str, new: str, dpr: float) -> QPixmap:
    width, height = 2 * MARK_SIDE + 4, MARK_SIDE
    canvas = QPixmap(round(width * dpr), round(height * dpr))
    canvas.fill(Qt.GlobalColor.transparent)
    canvas.setDevicePixelRatio(dpr)
    painter = QPainter(canvas)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    if marks.new:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(new))
        painter.drawEllipse(QPointF(MARK_SIDE / 2, height / 2), 3.5, 3.5)
    if marks.private:
        lock = icons.pixmap("lock", QColor(mark), MARK_SIDE, dpr)
        painter.drawPixmap(QRectF(MARK_SIDE + 4, 0, MARK_SIDE, MARK_SIDE), lock, QRectF(lock.rect()))
    painter.end()
    return canvas


class _MarksOnTheRight(QStyledItemDelegate):
    def initStyleOption(self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex) -> None:
        super().initStyleOption(option, index)
        option.decorationPosition = QStyleOptionViewItem.Position.Right
        if option.state & QStyle.StateFlag.State_Selected:
            option.state |= QStyle.StateFlag.State_Enabled


class ConversationActions(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("conversationActions")
        self.private_button = IconButton("lock-open", "Conversación privada", marking="lock")
        self.private_button.setCheckable(True)
        self.private_button.setEnabled(False)
        self.delete_button = IconButton("trash", "Borrar conversación")
        self.delete_button.setEnabled(False)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        row.addWidget(self.private_button)
        row.addWidget(self.delete_button)


class ConversationList(QWidget):
    selected = Signal(int)
    new_requested = Signal()
    requested_deletion = Signal(int)
    requested_private = Signal(int, bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._blocked = False
        self._titles: dict[int, str] = {}
        self._marked_items: set[int] = set()
        self._private_items: frozenset[int] = frozenset()

        self.mark = QLabel("Proyecto Y")
        self.mark.setObjectName("brand")
        self.new_button = IconButton("square-pen", NEW_TEXT_LABEL)
        self.new_button.setToolTip(NEW_HELP)
        self.conversation_actions = ConversationActions()
        self.delete_button = self.conversation_actions.delete_button
        self.private_button = self.conversation_actions.private_button
        self.items = ConversationListView()
        self.items.setAccessibleName("Conversaciones")
        self.items.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.empty = QWidget()
        self.empty.setObjectName("emptyState")
        self.empty_text = QLabel(EMPTY_TEXT)
        self.empty_text.setObjectName("emptyConversations")
        self.empty_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_new_button = QPushButton(NEW_TEXT_LABEL)
        self.empty_new_button.setObjectName("emptyNewButton")
        empty_column = QVBoxLayout(self.empty)
        empty_column.addStretch(1)
        empty_column.addWidget(self.empty_text)
        empty_column.addWidget(self.empty_new_button, alignment=Qt.AlignmentFlag.AlignHCenter)
        empty_column.addStretch(2)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.items)
        self.stack.addWidget(self.empty)

        above = QHBoxLayout()
        above.setContentsMargins(14, 0, 10, 0)
        above.addWidget(self.mark)
        above.addStretch(1)
        above.addWidget(self.new_button)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)
        column.addLayout(above)
        column.addWidget(self.stack, stretch=1)

        self.new_button.clicked.connect(self.new_requested.emit)
        self.empty_new_button.clicked.connect(self.new_requested.emit)
        self.delete_button.clicked.connect(self.request_deletion)
        self.private_button.clicked.connect(self.request_private)
        self.items.currentRowChanged.connect(self._on_row_change)
        self.items.customContextMenuRequested.connect(self._on_request_menu)
        self._fill([], None)

    def put(
        self,
        conversations: Sequence[tuple[int, str]],
        active: int | None,
        private_items: frozenset[int] = frozenset(),
    ) -> None:
        self._private_items = private_items
        self._fill([(None, list(conversations))], active)

    def put_grouped(
        self,
        rows: Sequence[ConversationRow],
        active: int | None,
        private_items: frozenset[int] = frozenset(),
        *,
        now: datetime | None = None,
        quiet: bool = False,
    ) -> None:
        self._private_items = private_items
        groups = group_items(rows, now if now is not None else now_local())
        self._fill([(g.title, [(f.id, f.title) for f in g.rows]) for g in groups], active, quiet=quiet)

    def _fill(
        self,
        groups: Sequence[tuple[str | None, Sequence[tuple[int, str]]]],
        active: int | None,
        *,
        quiet: bool = False,
    ) -> None:
        self._titles = {conv_id: title for _group, rows in groups for conv_id, title in rows}
        self._marked_items &= set(self._titles)
        offset = self.items.verticalScrollBar().value()
        previous = self.items.blockSignals(True)
        try:
            self.items.clear()
            for group, rows in groups:
                if group is not None:
                    self.items.addItem(self._header(group))
                for conv_id, title in rows:
                    element = QListWidgetItem(title)
                    element.setData(ID_ROLE, conv_id)
                    element.setToolTip(_help_of(title))
                    self._put_marks(element, conv_id)
                    self.items.addItem(element)
                    if conv_id == active:
                        self.items.setCurrentItem(element)
        finally:
            self.items.blockSignals(previous)
        if quiet:
            self.items.doItemsLayout()
            self.items.verticalScrollBar().setValue(offset)
        self.stack.setCurrentWidget(self.items if self._titles else self.empty)
        self._update_buttons()
        self._sync_private()

    def _header(self, group: str) -> QListWidgetItem:
        element = QListWidgetItem(group.upper())
        element.setFlags(Qt.ItemFlag.NoItemFlags)
        element.setData(GROUP_ROLE, group)
        element.setSizeHint(QSize(0, HEADER_HEIGHT))
        letter = QFont(self.items.font())
        letter.setPointSizeF(HEADER_POINTS)
        letter.setWeight(QFont.Weight.DemiBold)
        element.setFont(letter)
        return element

    def _put_marks(self, element: QListWidgetItem, conv_id: int) -> None:
        marks = Marks(conv_id in self._private_items, conv_id in self._marked_items)
        element.setData(PRIVATE_ROLE, marks.private)
        element.setData(NEW_ROLE, marks.new)
        element.setIcon(self.items.icon_of(marks))

    def _conversations(self) -> list[QListWidgetItem]:
        return [
            element
            for row in range(self.items.count())
            if (element := self.items.item(row)) is not None and element.data(ID_ROLE) is not None
        ]

    def titles(self) -> list[str]:
        return [element.text() for element in self._conversations()]

    def ids(self) -> list[int]:
        return [int(element.data(ID_ROLE)) for element in self._conversations()]

    def headers(self) -> list[str]:
        return [
            str(element.data(GROUP_ROLE))
            for row in range(self.items.count())
            if (element := self.items.item(row)) is not None and element.data(GROUP_ROLE) is not None
        ]

    def marks(self, conv_id: int) -> Marks | None:
        element = self._element_of(conv_id)
        if element is None:
            return None
        return Marks(bool(element.data(PRIVATE_ROLE)), bool(element.data(NEW_ROLE)))

    @property
    def blocked(self) -> bool:
        return self._blocked

    def set_mark(self, conv_id: int) -> bool:
        self._marked_items.add(conv_id)
        if conv_id not in self._titles:
            return False
        self._repaint_marks(conv_id)
        return True

    def uncheck(self, conv_id: int) -> None:
        self._marked_items.discard(conv_id)
        if conv_id in self._titles:
            self._repaint_marks(conv_id)

    def rename(self, conv_id: int, title: str) -> None:
        element = self._element_of(conv_id)
        if element is None:
            return
        self._titles[conv_id] = title
        element.setText(title)
        element.setToolTip(_help_of(title))

    def choose(self, conv_id: int) -> bool:
        element = self._element_of(conv_id)
        if element is None:
            return False
        self.items.setCurrentItem(element)
        return True

    def _repaint_marks(self, conv_id: int) -> None:
        element = self._element_of(conv_id)
        if element is not None:
            self._put_marks(element, conv_id)

    def _element_of(self, conv_id: int) -> QListWidgetItem | None:
        for element in self._conversations():
            if int(element.data(ID_ROLE)) == conv_id:
                return element
        return None

    def active_conversation(self) -> int | None:
        element: QListWidgetItem | None = self.items.currentItem()
        if element is None or element.data(ID_ROLE) is None:
            return None
        return int(element.data(ID_ROLE))

    def block_it(self, blocked: bool) -> None:
        self._blocked = blocked
        self.items.setEnabled(not blocked)
        self.new_button.setEnabled(not blocked)
        self.empty_new_button.setEnabled(not blocked)
        self._update_buttons()

    def _update_buttons(self) -> None:
        has_selection = self.active_conversation() is not None
        self.delete_button.setEnabled(not self._blocked and has_selection)
        self.private_button.setEnabled(not self._blocked and has_selection)

    def request_deletion(self) -> None:
        conv_id = self.active_conversation()
        if conv_id is not None:
            self.request_deletion_of(conv_id)

    def request_deletion_of(self, conv_id: int) -> None:
        if conv_id not in self._titles:
            return
        if not self._confirm_deletion(self._titles[conv_id]):
            return
        self.requested_deletion.emit(conv_id)

    def _deletion_dialog(self, title: str) -> QMessageBox:
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setWindowTitle("Borrar conversación")
        dialog.setText(CONFIRMATION_TEXT.format(title=title))
        dialog.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        dialog.button(QMessageBox.StandardButton.Yes).setText("Borrar")
        dialog.button(QMessageBox.StandardButton.No).setText("Cancelar")
        dialog.setDefaultButton(QMessageBox.StandardButton.No)
        return dialog

    def _confirm_deletion(self, title: str) -> bool:
        dialog = self._deletion_dialog(title)
        try:
            return dialog.exec() == QMessageBox.StandardButton.Yes
        finally:
            dialog.deleteLater()

    def _sync_private(self) -> None:
        conv_id = self.active_conversation()
        self.private_button.setChecked(conv_id is not None and conv_id in self._private_items)

    def request_private(self, marked: bool) -> None:
        conv_id = self.active_conversation()
        if conv_id is None or not self.request_private_of(conv_id, marked):
            self._sync_private()

    def request_private_of(self, conv_id: int, marked: bool) -> bool:
        if conv_id not in self._titles:
            return False
        if marked and not self._confirm_private(self._titles[conv_id]):
            return False
        self.requested_private.emit(conv_id, marked)
        return True

    def _private_dialog(self, title: str) -> QMessageBox:
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setWindowTitle("Conversación privada")
        dialog.setText(PRIVATE_TEXT.format(title=title))
        dialog.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        dialog.button(QMessageBox.StandardButton.Yes).setText("Marcar")
        dialog.button(QMessageBox.StandardButton.No).setText("Cancelar")
        dialog.setDefaultButton(QMessageBox.StandardButton.No)
        return dialog

    def _confirm_private(self, title: str) -> bool:
        dialog = self._private_dialog(title)
        try:
            return dialog.exec() == QMessageBox.StandardButton.Yes
        finally:
            dialog.deleteLater()

    def menu_of(self, conv_id: int) -> QMenu | None:
        if self._blocked or conv_id not in self._titles:
            return None
        menu = QMenu(self)
        private = conv_id in self._private_items
        change = menu.addAction(MAKE_NORMAL_TEXT if private else MAKE_PRIVATE_TEXT)
        change.triggered.connect(lambda: self.request_private_of(conv_id, not private))
        menu.addSeparator()
        delete = menu.addAction(DELETE_TEXT)
        delete.triggered.connect(lambda: self.request_deletion_of(conv_id))
        return menu

    def _on_request_menu(self, point: QPoint) -> None:
        element = self.items.itemAt(point)
        if element is None or element.data(ID_ROLE) is None:
            return
        menu = self.menu_of(int(element.data(ID_ROLE)))
        if menu is None:
            return
        try:
            QMenu.exec(menu.actions(), self.items.viewport().mapToGlobal(point), None, self)
        finally:
            menu.deleteLater()

    def _on_row_change(self, row: int) -> None:
        self._update_buttons()
        self._sync_private()
        if row < 0:
            return
        element = self.items.item(row)
        if element is not None and element.data(ID_ROLE) is not None:
            self.selected.emit(int(element.data(ID_ROLE)))
