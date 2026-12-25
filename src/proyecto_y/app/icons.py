from functools import cache
from importlib import resources
from typing import NamedTuple

from PySide6.QtCore import QByteArray, QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPainter, QPaintEvent, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QToolButton, QWidget

from proyecto_y.app.theme_properties import color_property

NAMES = (
    "arrow-up",
    "square",
    "mic",
    "audio-lines",
    "volume-2",
    "volume-x",
    "lightbulb",
    "cpu",
    "chevron-down",
    "square-pen",
    "settings",
    "file-text",
    "brain",
    "shield",
    "lock",
    "lock-open",
    "trash",
    "copy",
    "ellipsis",
)

DPRS = (1.0, 1.25, 1.5, 2.0)
SIDE = 18
ARROW_SIDE = 12


class IconColors(NamedTuple):
    normal: QColor
    active: QColor
    marking: QColor
    is_off: QColor


ICON_DEFAULTS: dict[str, object] = {
    "iconColor": QColor("#57606a"),
    "activeIconColor": QColor("#1f2328"),
    "markedIconColor": QColor("#2f6bdc"),
    "offIconColor": QColor("#b8bec5"),
}


def _known_one(name: str) -> None:
    if name not in NAMES:
        raise ValueError(f"icono desconocido: {name!r}")


@cache
def svg(name: str) -> str:
    _known_one(name)
    file = resources.files("proyecto_y.app") / "icons" / f"{name}.svg"
    return file.read_text(encoding="utf-8")


def colored_svg(name: str, color: QColor, *, filler: bool = False) -> bytes:
    hex_color = color.name(QColor.NameFormat.HexRgb)
    text = svg(name).replace("currentColor", hex_color)
    if filler:
        text = text.replace('fill="none"', f'fill="{hex_color}"', 1)
    return text.encode("utf-8")


def pixmap(name: str, color: QColor, side: int, dpr: float, *, filler: bool = False) -> QPixmap:
    render = QSvgRenderer(QByteArray(colored_svg(name, color, filler=filler)))
    physical = round(side * dpr)
    result = QPixmap(physical, physical)
    result.fill(Qt.GlobalColor.transparent)
    painter = QPainter(result)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    render.render(painter, QRectF(0, 0, physical, physical))
    if color.alpha() < 255:
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
        painter.fillRect(result.rect(), QColor(0, 0, 0, color.alpha()))
    painter.end()
    result.setDevicePixelRatio(dpr)
    return result


def create_icon(
    name: str,
    colors: IconColors,
    side: int = SIDE,
    *,
    marking: str | None = None,
    filler: bool = False,
) -> QIcon:
    result = QIcon()
    other = marking or name
    for dpr in DPRS:
        for mode, state, which, color in (
            (QIcon.Mode.Normal, QIcon.State.Off, name, colors.normal),
            (QIcon.Mode.Active, QIcon.State.Off, name, colors.active),
            (QIcon.Mode.Disabled, QIcon.State.Off, name, colors.is_off),
            (QIcon.Mode.Normal, QIcon.State.On, other, colors.marking),
            (QIcon.Mode.Active, QIcon.State.On, other, colors.marking),
            (QIcon.Mode.Disabled, QIcon.State.On, other, colors.is_off),
        ):
            result.addPixmap(pixmap(which, color, side, dpr, filler=filler), mode, state)
    return result


def simple_icon(name: str, color: QColor, side: int = 16) -> QIcon:
    return create_icon(name, IconColors(color, color, color, color), side)


class IconButton(QToolButton):
    iconColor = color_property("iconColor")
    activeIconColor = color_property("activeIconColor")
    markedIconColor = color_property("markedIconColor")
    offIconColor = color_property("offIconColor")

    def __init__(
        self,
        icon: str,
        name: str,
        parent: QWidget | None = None,
        *,
        marking: str | None = None,
        side: int = SIDE,
        flat: bool = True,
        filler: bool = False,
        with_arrow: bool = False,
    ) -> None:
        if not name.strip():
            raise ValueError("un IconButton necesita nombre: es su tooltip y lo que dice el lector de pantalla")
        _known_one(icon)
        if marking is not None:
            _known_one(marking)
        self._theme: dict[str, object] = dict(ICON_DEFAULTS)
        super().__init__(parent)
        self._icon = icon
        self._marked_icon = marking
        self._side = side
        self._filler = filler
        self._with_arrow = with_arrow
        self._arrow: tuple[tuple[str, float], QPixmap] | None = None
        self._redo = QTimer(self)
        self._redo.setSingleShot(True)
        self._redo.setInterval(0)
        self._redo.timeout.connect(self._render_icon)
        self.setAutoRaise(flat)
        self.setProperty("plano", flat)
        self.setIconSize(QSize(side, side))
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.setText(name)
        self.setToolTip(name)
        self.setAccessibleName(name)
        self._render_icon()

    def colors(self) -> IconColors:
        return IconColors(
            QColor(self._theme["iconColor"]),
            QColor(self._theme["activeIconColor"]),
            QColor(self._theme["markedIconColor"]),
            QColor(self._theme["offIconColor"]),
        )

    def put_icon(self, icon: str, marking: str | None = None, *, filler: bool = False) -> None:
        if (icon, marking, filler) == (self._icon, self._marked_icon, self._filler):
            return
        _known_one(icon)
        if marking is not None:
            _known_one(marking)
        self._icon = icon
        self._marked_icon = marking
        self._filler = filler
        self._render_icon()

    def _theme_changed(self, _name: str) -> None:
        self._redo.start()

    def _render_icon(self) -> None:
        self._redo.stop()
        self.setIcon(
            create_icon(
                self._icon,
                self.colors(),
                self._side,
                marking=self._marked_icon,
                filler=self._filler,
            )
        )

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        if not self._with_arrow:
            return
        color = self.colors().normal if self.isEnabled() else self.colors().is_off
        key = (color.name(QColor.NameFormat.HexArgb), self.devicePixelRatioF())
        if self._arrow is None or self._arrow[0] != key:
            self._arrow = (key, pixmap("chevron-down", color, ARROW_SIDE, key[1]))
        arrow = self._arrow[1]
        painter = QPainter(self)
        painter.drawPixmap(QPointF(self.width() - ARROW_SIDE - 8, (self.height() - ARROW_SIDE) / 2), arrow)
        painter.end()
