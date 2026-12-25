"""El icono junto al reloj."""

from PySide6.QtCore import QObject, QPointF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

from proyecto_y.state import Activity, Snapshot, tray_text

NAME = "Proyecto Y"
OPEN_TEXT = "Abrir"
EXIT_TEXT = "Salir"
BACKGROUND_COLOR = "#3b6ea5"
ATTENTION_COLOR = "#e0a100"

_SIZES = (16, 32)


def has_tray() -> bool:
    return QSystemTrayIcon.isSystemTrayAvailable()


def events_text(n_armed: int) -> str:
    plural = "armado" if n_armed == 1 else "armados"
    return f"Eventos ({n_armed} {plural})"


def tray_icon(attention: bool = False) -> QIcon:
    icon = QIcon()
    for side in _SIZES:
        pixmap = QPixmap(side, side)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(BACKGROUND_COLOR))
            radius = side / 4
            painter.drawRoundedRect(0, 0, side, side, radius, radius)
            source = QFont()
            source.setBold(True)
            source.setPixelSize(int(side * 0.7))
            painter.setFont(source)
            painter.setPen(QColor(Qt.GlobalColor.white))
            painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "Y")
            if attention:
                mark = side * 0.22
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(ATTENTION_COLOR))
                painter.drawEllipse(QPointF(side - mark, side - mark), mark, mark)
        finally:
            painter.end()
        icon.addPixmap(pixmap)
    return icon


class Tray(QSystemTrayIcon):
    open_ = Signal()
    open_events = Signal()
    exit_app = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._icons = {False: tray_icon(), True: tray_icon(attention=True)}
        self.setIcon(self._icons[False])
        self.setToolTip(NAME)
        # Se guarda aquí porque `setContextMenu` no lo retiene y Python lo borraría.
        self.menu = QMenu()
        self.open_action = self.menu.addAction(OPEN_TEXT)
        self.events_action = self.menu.addAction(events_text(0))
        self.menu.addSeparator()
        self.exit_action = self.menu.addAction(EXIT_TEXT)
        self.setContextMenu(self.menu)

        self.open_action.triggered.connect(lambda _marked=False: self.open_.emit())
        self.events_action.triggered.connect(lambda _marked=False: self.open_events.emit())
        self.exit_action.triggered.connect(lambda _marked=False: self.exit_app.emit())
        self.activated.connect(self._on_activate)

    def update(self, n_armed: int) -> None:
        self.events_action.setText(events_text(n_armed))

    def put_state(self, inst: Snapshot) -> None:
        self.setToolTip(tray_text(inst, NAME))
        self.setIcon(self._icons[inst.activity is Activity.AWAITING_CONFIRMATION])

    def _on_activate(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.open_.emit()
