from collections.abc import Callable, Sequence

from PySide6 import QtGui
from PySide6.QtCore import QEvent, QObject, QPointF, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QResizeEvent
from PySide6.QtWidgets import QLabel, QSizePolicy, QWidget

from proyecto_y.app.theme_properties import color_property

DOT_INDENT = 16
DOT_RADIUS = 3.0

LINE_DEFAULTS: dict[str, object] = {"dotColor": QColor("#2f6bdc")}


class TrimmedLabel(QLabel):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._complete = ""
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def put(self, text: str) -> None:
        self._complete = text
        self.setToolTip(QtGui.Qt.convertFromPlainText(text) if text else "")
        self.setAccessibleDescription(text)
        self._trim()

    def full_text(self) -> str:
        return self._complete

    def sizeHint(self) -> QSize:
        return QSize(super().sizeHint().width(), self._height_of_a_line())

    def minimumSizeHint(self) -> QSize:
        return QSize(super().minimumSizeHint().width(), self._height_of_a_line())

    def _height_of_a_line(self) -> int:
        metrics = self.fontMetrics()
        margins = self.contentsMargins()
        return max(metrics.height(), metrics.lineSpacing()) + margins.top() + margins.bottom() + 2 * self.frameWidth()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._trim()

    def _trim(self) -> None:
        width = max(0, self.contentsRect().width())
        self.setText(self.fontMetrics().elidedText(self._complete, Qt.TextElideMode.ElideRight, width))


class StatusLine(TrimmedLabel):
    dotColor = color_property("dotColor")

    def __init__(self, parent: QWidget | None = None) -> None:
        self._theme: dict[str, object] = dict(LINE_DEFAULTS)
        self._x_point: int | None = None
        self._measure: Callable[[], int] | None = None
        self._watched_paths: tuple[QWidget, ...] = ()
        super().__init__(parent)
        self.setObjectName("statusLine")
        self.setContentsMargins(DOT_INDENT, 0, 0, 0)
        policy = self.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.setSizePolicy(policy)

    def align_point(self, x: int) -> None:
        self._x_point = x
        self.setContentsMargins(x + round(DOT_INDENT / 2 + DOT_RADIUS), 0, 0, 0)

    def follow(self, measure: Callable[[], int], watched_paths: Sequence[QWidget]) -> None:
        self._measure = measure
        self._watched_paths = tuple(watched_paths)
        for widget in self._watched_paths:
            widget.installEventFilter(self)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if self._measure is not None and event.type() in (
            QEvent.Type.Move,
            QEvent.Type.Resize,
        ):
            x = self._measure()
            if x != self._x_point:
                self.align_point(x)
        return super().eventFilter(obj, event)

    def _theme_changed(self, _name: str) -> None:
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(self._theme["dotColor"]))
        center = self.contentsRect().left() - DOT_INDENT / 2
        painter.drawEllipse(QPointF(center, self.height() / 2), DOT_RADIUS, DOT_RADIUS)
        painter.end()
