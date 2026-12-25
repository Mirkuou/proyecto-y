"""El historial de la conversación."""

import time
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from typing import cast

from PySide6 import QtGui
from PySide6.QtCore import QByteArray, QEvent, QPoint, QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QContextMenuEvent,
    QDesktopServices,
    QFont,
    QGuiApplication,
    QImage,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPalette,
    QResizeEvent,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
    QTextDocumentFragment,
    QTextFormat,
    QTextFrame,
    QTextTable,
    QWheelEvent,
)
from PySide6.QtWidgets import QMenu, QTextBrowser, QWidget

from proyecto_y.app import chat_document, icons, render
from proyecto_y.app.theme_properties import color_property, integer_property, text_property
from proyecto_y.domain.errors import ProviderError
from proyecto_y.domain.messages import (
    MemoryPart,
    Message,
    MessageStatus,
    ReasoningPart,
    Role,
    TextPart,
)
from proyecto_y.mcp.text import visible, visible_in_block

STICKY_MARGIN = 4

MARKDOWN = chat_document.MARKDOWN

DUMP_INTERVAL = 50

DUMP_FACTOR = 4

DUMP_LIMIT = 1000

MAX_QUEUE = 32 * 1024

MAX_QUEUE_LINES = 1000

MAX_QUEUE_CELLS = 1500

COUNTER_INTERVAL = 1000

ALLOWED_SCHEMES = chat_document.ALLOWED_SCHEMES

NO_CONVERSATION_TEXT = "Crea una conversación con «Nueva conversación» o Ctrl+N"


CHAT_DEFAULTS: dict[str, object] = {
    "userBackground": QColor("#f1f3f5"),
    "dimmedText": QColor("#5f6873"),
    "link": QColor("#2b64d0"),
    "codeBackground": QColor("#f6f8fa"),
    "codeBorder": QColor("#e3e5e8"),
    "inlineCodeBackground": QColor("#eff1f4"),
    "citationBar": QColor("#d0d7de"),
    "tableBorder": QColor("#dde1e6"),
    "tableHeaderBackground": QColor("#f6f8fa"),
    "errorColor": QColor("#cf222e"),
    "highlightStyle": "default",
    "codeFont": "Cascadia Mono, Consolas",
    "readingWidth": 760,
    "radius": 12,
    "sideMargin": 24,
}

EMBEDDED = frozenset(
    {
        "dimmedText",
        "link",
        "inlineCodeBackground",
        "tableBorder",
        "tableHeaderBackground",
        "errorColor",
        "highlightStyle",
        "codeFont",
    }
)

LETTER_WAIT = 180

FROM_COLUMN = frozenset({"readingWidth", "sideMargin"})

MIN_WIDTH = 200
DOCUMENT_MARGIN = 8
CITATION_BAR_INDENT = 14
CITATION_BAR_WIDTH = 3
COPY_CODE_TEXT = "Copiar bloque de código"


def families(text: str) -> tuple[str, ...]:
    return tuple(name.strip().strip("\"'") for name in text.split(",") if name.strip())


class ChatView(QTextBrowser):
    undo_request = Signal(str, int)

    open_request = Signal(int)

    userBackground = color_property("userBackground")
    dimmedText = color_property("dimmedText")
    link = color_property("link")
    codeBackground = color_property("codeBackground")
    codeBorder = color_property("codeBorder")
    inlineCodeBackground = color_property("inlineCodeBackground")
    citationBar = color_property("citationBar")
    tableBorder = color_property("tableBorder")
    tableHeaderBackground = color_property("tableHeaderBackground")
    errorColor = color_property("errorColor")
    highlightStyle = text_property("highlightStyle", chat_document.style_exists)
    codeFont = text_property("codeFont", lambda text: bool(families(text)))
    readingWidth = integer_property("readingWidth", 320, 4000)
    radius = integer_property("radius", 0, 40)
    sideMargin = integer_property("sideMargin", 0, 400)

    def __init__(self, parent: QWidget | None = None) -> None:
        self._theme: dict[str, object] = dict(CHAT_DEFAULTS)
        self._is_built = False
        super().__init__(parent)
        self.setAccessibleName("Conversación")
        self.setPlaceholderText(NO_CONVERSATION_TEXT)
        self.setOpenLinks(False)
        self.anchorClicked.connect(self._on_click_link)
        self.highlighted.connect(self._on_hover)
        self._mark: int | None = None
        self._running_total = ""
        self._pending = ""
        self._messages: list[Message] = []
        self._expanded_items: set[int] = set()
        self._open_collapsibles: set[int] = set()
        self._undone: set[tuple[str, int]] = set()
        self._pending_repaint = False
        self._provisional: Message | None = None
        self._sections: list[Message] = []
        self._timer = QTimer(self)
        self._timer.setInterval(DUMP_INTERVAL)
        self._stopwatch: Callable[[], float] = time.perf_counter
        self._timer.timeout.connect(self._on_timer)
        self._text_mark: int | None = None
        self._memory_zone: MemoryPart | None = None
        self._reasoning_zone: list[str] = []
        self._done_zone: ReasoningPart | None = None
        self._start_zone = 0.0
        self._dirty_zone = False
        self._clock: Callable[[], float] = time.monotonic
        self._counter = QTimer(self)
        self._counter.setInterval(COUNTER_INTERVAL)
        self._counter.timeout.connect(self._repaint_zone)
        self._beginning: int | None = None
        self._done_until = 0
        self._frozen = 0
        self._plain_until: int | None = None
        self._pending_theme = False
        self._reading: tuple[bool, int] | None = None
        self._redo_theme = QTimer(self)
        self._redo_theme.setSingleShot(True)
        self._redo_theme.setInterval(0)
        self._redo_theme.timeout.connect(self._on_theme_change)
        self._signed = self._signature()
        self.document().setDocumentMargin(DOCUMENT_MARGIN)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setLineWrapMode(QTextBrowser.LineWrapMode.FixedPixelWidth)
        self._is_built = True
        self._reposition()

    @property
    def accumulated_text(self) -> str:
        return self._running_total

    def _color(self, name: str) -> QColor:
        return QColor(cast("QColor", self._theme[name]))

    def _whole(self, name: str) -> int:
        return cast("int", self._theme[name])

    def _style(self) -> chat_document.Style:
        return chat_document.Style(
            source=QFont(self.font()),
            dimmed=self._color("dimmedText"),
            link=self._color("link"),
            inline_code_background=self._color("inlineCodeBackground"),
            table_border=self._color("tableBorder"),
            table_header_background=self._color("tableHeaderBackground"),
            error_color=self._color("errorColor"),
            code_fonts=families(str(self._theme["codeFont"])),
            highlighting=str(self._theme["highlightStyle"]),
        )

    def _theme_changed(self, name: str) -> None:
        if not self._is_built:
            return
        if name in FROM_COLUMN:
            self._reposition()
        elif name in EMBEDDED:
            self._request_redo()
        else:
            self.viewport().update()

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.FontChange and self._is_built:
            self._request_redo(LETTER_WAIT)
        super().changeEvent(event)

    def _request_redo(self, wait_time: int = 0) -> None:
        if self._reading is None:
            self._reading = self._where_it_is_read()
        self._redo_theme.start(wait_time)

    def _where_it_is_read(self) -> tuple[bool, int]:
        return self._is_at_bottom(), self.cursorForPosition(QPoint(0, 0)).position()

    def _signature(self) -> tuple[object, ...]:
        return (QFont(self.font()), *(self._theme[name] for name in sorted(EMBEDDED)))

    def _on_theme_change(self) -> None:
        if self._mark is not None:
            self._pending_theme = True
            self._reading = None
            return
        if self._signature() == self._signed:
            self._reading = None
            return
        self._redo_keeping_reading()

    def _redo_keeping_reading(self) -> None:
        glued, anchor = self._reading if self._reading is not None else self._where_it_is_read()
        self._reading = None
        self.clear()
        self._render_history()
        if glued:
            self._go_to_bottom()
            return
        block = self.document().findBlock(anchor)
        if not block.isValid():
            return
        above = self.document().documentLayout().blockBoundingRect(block).top()
        line_text = block.layout().lineForTextPosition(anchor - block.position())
        if line_text.isValid():
            above += line_text.y()
        self.verticalScrollBar().setValue(round(above))

    def _on_click_link(self, url: QUrl) -> None:
        if url.scheme() == render.EXPAND_SCHEME:
            self._toggle_detail(url.path())
            return
        if url.scheme() == render.COLLAPSIBLE_SCHEME:
            self._toggle_collapsible(url.path())
            return
        if url.scheme() == render.UNDO_SCHEME:
            self._request_undo(url.path())
            return
        if url.scheme() == render.OPEN_SCHEME:
            self._request_open(url.path())
            return
        if url.scheme() in ALLOWED_SCHEMES:
            QDesktopServices.openUrl(url)

    def _toggle_detail(self, index: str) -> None:
        if self._mark is not None:
            return
        try:
            position = int(index)
        except ValueError:
            return
        self._expanded_items ^= {position}
        self._repaint()

    def _toggle_collapsible(self, index: str) -> None:
        if self._mark is not None:
            return
        try:
            position = int(index)
        except ValueError:
            return
        self._open_collapsibles ^= {position}
        self._repaint()

    def _request_undo(self, path: str) -> None:
        operation, _, number = path.partition(":")
        if not number.isdecimal():
            return
        try:
            requested = int(number)
        except ValueError:
            return
        if (operation, requested) not in render.memory_actions(self._messages):
            return
        self.undo_request.emit(operation, requested)

    def _request_open(self, identifier: str) -> None:
        if not identifier.isdecimal():
            return
        try:
            requested = int(identifier)
        except ValueError:
            return
        if requested not in render.document_actions(self._messages):
            return
        self.open_request.emit(requested)

    def mark_undone(self, operation: str, number: int) -> None:
        self._undone.add((operation, number))
        if self._mark is not None:
            self._pending_repaint = True
            return
        self._repaint()

    def _on_hover(self, url: QUrl) -> None:
        destination = visible(url.toString()) if not url.isEmpty() else ""
        self.setToolTip(QtGui.Qt.convertFromPlainText(destination) if destination else "")

    def load(self, messages: list[Message]) -> None:
        self._timer.stop()
        self._counter.stop()
        self._redo_theme.stop()
        self._reading = None
        self._pending_theme = False
        self.clear()
        self._mark = None
        self._text_mark = None
        self._beginning = None
        self._done_until = 0
        self._frozen = 0
        self._running_total = ""
        self._pending = ""
        self._plain_until = None
        self._provisional = None
        self._forget_zone()
        self._sections = []
        self._messages = list(messages)
        self._expanded_items = set()
        self._open_collapsibles = set()
        self._undone = set()
        self._pending_repaint = False
        self._render_history()
        self._go_to_bottom()

    def _render_history(self) -> None:
        self._signed = self._signature()
        now = datetime.now(UTC)
        for index, message in enumerate(self._messages):
            self._render_message(index, message, now)

    def _repaint(self) -> None:
        bar = self.verticalScrollBar()
        position = bar.value()
        self.clear()
        self._render_history()
        bar.setValue(position)

    def _render_message(self, index: int, message: Message, now: datetime | None) -> None:
        chat_document.insert(self._on_final(), self._message_doc(index, message, now))

    def _message_doc(self, index: int, message: Message, now: datetime | None) -> QTextDocument:
        meta, body = render.body_in_parts(
            message,
            index in self._expanded_items,
            index,
            frozenset(self._undone),
            open_collapsible=index in self._open_collapsibles,
        )
        return chat_document.message(
            render.header(message, now),
            meta,
            body,
            self._style(),
            user=message.role is Role.USER and not render.is_firing(message),
            dimmed=render.is_missed_firing(message),
            foreign=render.foreign_text(message),
        )

    def add_message(self, message: Message, now: datetime | None = None) -> None:
        self._messages.append(message)
        self._render_message(len(self._messages) - 1, message, now)
        self._go_to_bottom()

    def add_apart(self, message: Message) -> None:
        if self._mark is None:
            self.add_message(message)
            return
        self._sections.append(message)

    def open_response(self) -> bool:
        return self._mark is not None

    def begin_response(self, provider: str | None) -> None:
        if self._mark is not None:
            self.close_response(MessageStatus.TRUNCADO)
        provisional = Message(
            role=Role.ASSISTANT,
            content=(),
            created_at=datetime.now(UTC),
            provider=provider,
        )
        cursor = self._on_final()
        chat_document.open_block(cursor)
        self._beginning = cursor.block().position()
        cursor.insertFragment(
            QTextDocumentFragment(chat_document.lone_header(render.header(provisional), self._style()))
        )
        self._mark = cursor.position()
        self._done_until = 0
        self._frozen = 0
        self._plain_until = None
        self._timer.setInterval(DUMP_INTERVAL)
        cursor.insertBlock(QTextBlockFormat(), QTextCharFormat())
        self._text_mark = self._mark
        self._provisional = provisional
        self._running_total = ""
        self._pending = ""
        self._go_to_bottom()

    def add_fragment(self, text: str) -> None:
        if self._mark is None:
            return
        self._running_total += text
        self._pending += text
        if not self._timer.isActive():
            self._timer.start()

    def add_reasoning(self, text: str) -> None:
        if self._mark is None or self._done_zone is not None:
            return
        if not self._reasoning_zone:
            self._start_zone = self._clock()
            self._counter.start()
        self._reasoning_zone.append(text)
        self._dirty_the_zone()

    def close_reasoning(self, part: ReasoningPart) -> None:
        if self._mark is None:
            return
        self._done_zone = part
        self._reasoning_zone = []
        self._counter.stop()
        self._dirty_the_zone()

    def put_memory(self, part: MemoryPart) -> None:
        if self._mark is None:
            return
        self._memory_zone = part
        self._dirty_the_zone()

    def _dirty_the_zone(self) -> None:
        self._dirty_zone = True
        if not self._timer.isActive():
            self._timer.start()

    def _forget_zone(self) -> None:
        self._memory_zone = None
        self._reasoning_zone = []
        self._done_zone = None

    def _zone_lines(self) -> list[tuple[str, bool]]:
        collapsed = render.collapsible_line(self._done_zone, self._memory_zone)
        lines = [(collapsed, False)] if collapsed else []
        if self._reasoning_zone:
            seconds = self._clock() - self._start_zone
            lines.append((render.thinking_line(seconds), False))
            lines.append((visible_in_block("".join(self._reasoning_zone)), True))
        return lines

    def _redo_zone(self) -> None:
        if self._mark is None or self._text_mark is None:
            return
        is_reading = self.verticalScrollBar().value()
        cursor = self._delete(self._mark, self._text_mark)
        style = self._style()
        for text, is_reasoning in self._zone_lines():
            cursor.insertBlock(chat_document.meta_line_format(), QTextCharFormat())
            fmt = chat_document.reasoning_format(style) if is_reasoning else chat_document.meta_format(style)
            cursor.insertText(text, fmt)
        self._text_mark = cursor.position()
        self._dirty_zone = False
        self.verticalScrollBar().setValue(is_reading)

    def _repaint_zone(self) -> None:
        glued = self._is_at_bottom()
        self._redo_zone()
        if glued:
            self._go_to_bottom()

    def _on_timer(self) -> None:
        if not self._pending and not self._dirty_zone:
            self._timer.stop()
            self._timer.setInterval(DUMP_INTERVAL)
            return
        glued = self._is_at_bottom()
        if self._dirty_zone:
            self._redo_zone()
        if self._pending:
            begun = self._stopwatch()
            self._dump_text()
            cost = self._stopwatch() - begun
            self._timer.setInterval(min(DUMP_LIMIT, max(DUMP_INTERVAL, round(DUMP_FACTOR * cost * 1000))))
        self._pending = ""
        if glued:
            self._go_to_bottom()

    def _dump_text(self) -> None:
        if self._text_mark is None:
            return
        is_reading = self.verticalScrollBar().value()
        style = self._style()
        cut = chat_document.safe_boundary(self._running_total)
        if self._plain_until is not None and cut <= self._done_until:
            self._on_final().insertText(self._running_total[self._plain_until :], QTextCharFormat())
            self._plain_until = len(self._running_total)
            self.verticalScrollBar().setValue(is_reading)
            return
        self._plain_until = None
        cursor = self._delete(self._text_mark + self._frozen, None)
        if cut > self._done_until:
            closed = self._running_total[self._done_until : cut]
            if not chat_document.without_text(closed):
                before = cursor.position()
                self._insert_chunk(cursor, closed, style)
                self._frozen += cursor.position() - before
            self._done_until = cut
        queue = self._running_total[self._done_until :]
        if not chat_document.without_text(queue):
            if self._insert_chunk(cursor, queue, style):
                self._plain_until = len(self._running_total)
        elif not self._frozen:
            cursor.insertBlock(QTextBlockFormat(), QTextCharFormat())
        self.verticalScrollBar().setValue(is_reading)

    def _insert_chunk(self, cursor: QTextCursor, text: str, style: chat_document.Style) -> bool:
        if len(text) > MAX_QUEUE or text.count("\n") > MAX_QUEUE_LINES or text.count("|") > MAX_QUEUE_CELLS:
            chat_document.insert_plain(cursor, text)
            return True
        cursor.insertFragment(QTextDocumentFragment(chat_document.chunk(text, style)))
        return False

    def close_response(self, state: MessageStatus, error: ProviderError | None = None) -> None:
        self._timer.stop()
        self._counter.stop()
        provisional = self._provisional
        beginning = self._beginning
        if self._mark is None or provisional is None or beginning is None:
            return
        text = self._running_total
        if error is not None:
            explanation = render.error_body_markdown(error)
            text = f"{text}\n\n{explanation}" if text else explanation
        memory = () if self._memory_zone is None else (self._memory_zone,)
        done = () if self._done_zone is None else (self._done_zone,)
        closed = replace(provisional, content=(*memory, *done, TextPart(text)), status=state)
        index = len(self._messages)
        bar = self.verticalScrollBar()
        glued = self._is_at_bottom()
        is_reading = bar.value()
        cursor = self._delete(beginning, None)
        cursor.insertFragment(QTextDocumentFragment(self._message_doc(index, closed, None)))
        self._messages.append(closed)
        self._provisional = None
        self._mark = None
        self._text_mark = None
        self._beginning = None
        self._done_until = 0
        self._frozen = 0
        self._forget_zone()
        self._running_total = ""
        self._pending = ""
        self._plain_until = None
        sections, self._sections = self._sections, []
        for section in sections:
            self.add_message(section)
        if glued:
            self._go_to_bottom()
        else:
            bar.setValue(is_reading)
        theme = self._pending_theme and self._signature() != self._signed
        self._pending_theme = False
        if theme:
            self._pending_repaint = False
            self._redo_keeping_reading()
        elif self._pending_repaint:
            self._pending_repaint = False
            self._repaint()

    def _reposition(self) -> None:
        util = self.width() - 2 * self.frameWidth() - self.verticalScrollBar().sizeHint().width()
        margin = self._whole("sideMargin")
        setting = max(MIN_WIDTH, min(self._whole("readingWidth"), util - 2 * margin))
        if self.lineWrapColumnOrWidth() != setting:
            self.setLineWrapColumnOrWidth(setting)
        side = max(0, (util - setting) // 2)
        if self.viewportMargins().left() != side:
            self.setViewportMargins(side, 0, side, 0)

    def resizeEvent(self, event: QResizeEvent) -> None:
        self._reposition()
        super().resizeEvent(event)

    def event(self, event: QEvent) -> bool:
        if isinstance(event, QWheelEvent):
            self.wheelEvent(event)
            return True
        return super().event(event)

    def _decorated_frames(self) -> list[QTextFrame]:
        frames: list[QTextFrame] = []
        for frame in self.document().rootFrame().childFrames():
            if isinstance(frame, QTextTable):
                continue
            frames.append(frame)
            frames.extend(child for child in frame.childFrames() if not isinstance(child, QTextTable))
        return frames

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        dx = self.horizontalScrollBar().value()
        dy = self.verticalScrollBar().value()
        painter.translate(-dx, -dy)
        visible = QRectF(event.rect()).translated(dx, dy)
        self._render_backgrounds(painter, visible)
        self._render_citations(painter, visible)
        painter.end()
        super().paintEvent(event)

    def _render_backgrounds(self, painter: QPainter, visible: QRectF) -> None:
        layout = self.document().documentLayout()
        radius = float(self._whole("radius"))
        for frame in self._decorated_frames():
            fmt = frame.frameFormat()
            decoration = fmt.intProperty(chat_document.PROP_DECOR)
            if not decoration:
                continue
            box = layout.frameBoundingRect(frame)
            if box.bottom() < visible.top() or box.top() > visible.bottom():
                continue
            box = box.adjusted(
                fmt.leftMargin(),
                fmt.topMargin(),
                -fmt.rightMargin(),
                -fmt.bottomMargin(),
            )
            path_taken = QPainterPath()
            if decoration == chat_document.USER_DECOR:
                path_taken.addRoundedRect(box, radius, radius)
                painter.fillPath(path_taken, self._color("userBackground"))
            else:
                path_taken.addRoundedRect(box.adjusted(0.5, 0.5, -0.5, -0.5), radius * 0.66, radius * 0.66)
                painter.fillPath(path_taken, self._color("codeBackground"))
                painter.setPen(self._color("codeBorder"))
                painter.drawPath(path_taken)

    def _render_citations(self, painter: QPainter, visible: QRectF) -> None:
        layout = self.document().documentLayout()
        bar = self._color("citationBar")
        open_it: dict[int, tuple[float, float, float]] = {}

        def close(since: int) -> None:
            for which in [c for c in open_it if c >= since]:
                x, above, below = open_it.pop(which)
                painter.fillRect(QRectF(x, above, CITATION_BAR_WIDTH, below - above), bar)

        block = self.cursorForPosition(QPoint(0, 0)).block()
        if block.previous().isValid():
            block = block.previous()
        while block.isValid():
            box = layout.blockBoundingRect(block)
            if box.top() > visible.bottom():
                break
            level = block.blockFormat().intProperty(QTextFormat.Property.BlockQuoteLevel)
            if not level and block.length() == 1:
                block = block.next()
                continue
            frame = chat_document.code_frame(QTextCursor(block)) if level else None
            if frame is None:
                border, above, below = box.left(), box.top(), box.bottom()
            else:
                outer = layout.frameBoundingRect(frame)
                fmt = frame.frameFormat()
                border = outer.left()
                above = outer.top() + fmt.topMargin()
                below = outer.bottom() - fmt.bottomMargin()
            close(level + 1)
            for which in range(1, level + 1):
                if which in open_it:
                    x, since, until = open_it[which]
                    open_it[which] = (x, since, max(until, below))
                else:
                    x = border + chat_document.CITATION_INDENT * which - CITATION_BAR_INDENT
                    open_it[which] = (x, above, below)
            block = block.next()
        close(1)

    def context_menu(self, point: QPoint) -> QMenu:
        bars = QPoint(self.horizontalScrollBar().value(), self.verticalScrollBar().value())
        menu = self.createStandardContextMenu(point + bars)
        frame = chat_document.code_frame(self.cursorForPosition(point))
        if frame is None:
            return menu
        code = chat_document.code_text(frame)
        color = self.palette().color(QPalette.ColorRole.Text)
        action = QAction(icons.simple_icon("copy", color), COPY_CODE_TEXT, menu)
        action.triggered.connect(lambda: QGuiApplication.clipboard().setText(code))
        conversation_actions = menu.actions()
        if conversation_actions:
            menu.insertAction(conversation_actions[0], action)
            menu.insertSeparator(conversation_actions[0])
        else:
            menu.addAction(action)
        return menu

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        menu = self.context_menu(event.pos())
        try:
            QMenu.exec(menu.actions(), event.globalPos(), None, self)
        finally:
            menu.deleteLater()

    def loadResource(self, kind: int, name: QUrl | str, /) -> object:
        if kind == QTextDocument.ResourceType.ImageResource:
            return QImage()
        return QByteArray()

    def doSetSource(
        self,
        name: QUrl | str,
        /,
        kind: QTextDocument.ResourceType = QTextDocument.ResourceType.UnknownResource,
    ) -> None:
        pass

    def _delete(self, since: int, until: int | None) -> QTextCursor:
        cursor = QTextCursor(self.document())
        cursor.setPosition(since)
        fmt = QTextBlockFormat(cursor.blockFormat())
        letter = QTextCharFormat(cursor.blockCharFormat())
        if until is None:
            cursor.movePosition(QTextCursor.MoveOperation.End, QTextCursor.MoveMode.KeepAnchor)
        else:
            cursor.setPosition(until, QTextCursor.MoveMode.KeepAnchor)
        cursor.removeSelectedText()
        cursor.setBlockFormat(fmt)
        cursor.setBlockCharFormat(letter)
        return cursor

    def _on_final(self) -> QTextCursor:
        cursor = QTextCursor(self.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        return cursor

    def _is_at_bottom(self) -> bool:
        bar = self.verticalScrollBar()
        return bar.value() >= bar.maximum() - STICKY_MARGIN

    def _go_to_bottom(self) -> None:
        bar = self.verticalScrollBar()
        bar.setValue(bar.maximum())
