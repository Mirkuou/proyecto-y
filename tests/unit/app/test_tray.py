import ast
from pathlib import Path

import pytest
from PySide6.QtCore import QSize
from PySide6.QtGui import QColor, QIcon, QImage
from PySide6.QtWidgets import QSystemTrayIcon
from pytestqt.qtbot import QtBot

from proyecto_y.app import tray as tray_module
from proyecto_y.app.tray import (
    ATTENTION_COLOR,
    BACKGROUND_COLOR,
    EXIT_TEXT,
    OPEN_TEXT,
    Tray,
    events_text,
    tray_icon,
)
from proyecto_y.state import Activity, Snapshot, line_text_of


@pytest.fixture
def tray(qapp: object) -> Tray:
    return Tray()


def test_constructs_without_being_taught(tray: Tray) -> None:
    assert not tray.isVisible()
    assert not tray.icon().isNull()
    assert tray.toolTip() == "Proyecto Y"


def test_the_menu_takes_open_events_and_exit(tray: Tray) -> None:
    conversation_actions = [a for a in tray.contextMenu().actions() if not a.isSeparator()]
    assert [a.text() for a in conversation_actions] == [OPEN_TEXT, events_text(0), EXIT_TEXT]
    assert tray.contextMenu() is tray.menu


def test_update_account_arms_with_plural(tray: Tray) -> None:
    tray.update(3)
    assert tray.events_action.text() == "Eventos (3 armados)"
    tray.update(1)
    assert tray.events_action.text() == "Eventos (1 armado)"
    tray.update(0)
    assert tray.events_action.text() == "Eventos (0 armados)"


def test_each_action_emits_its_signal(qtbot: QtBot, tray: Tray) -> None:
    with qtbot.waitSignal(tray.open_, timeout=1000):
        tray.open_action.trigger()
    with qtbot.waitSignal(tray.open_events, timeout=1000):
        tray.events_action.trigger()
    with qtbot.waitSignal(tray.exit_app, timeout=1000):
        tray.exit_action.trigger()


def test_click_icon_opens_and_context_menu_no(qtbot: QtBot, tray: Tray) -> None:
    with qtbot.waitSignal(tray.open_, timeout=1000):
        tray.activated.emit(QSystemTrayIcon.ActivationReason.DoubleClick)
    with qtbot.waitSignal(tray.open_, timeout=1000):
        tray.activated.emit(QSystemTrayIcon.ActivationReason.Trigger)
    with qtbot.assertNotEmitted(tray.open_):
        tray.activated.emit(QSystemTrayIcon.ActivationReason.Context)


def test_the_module_does_not_show_balloons_or_teach_alone() -> None:
    source = Path(tray_module.__file__).read_text(encoding="utf-8")
    assert "showMessage" not in source
    forbidden = {"show", "showMessage", "setVisible", "showNormal", "raise_", "activateWindow"}
    calls = [
        node.func.attr
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in forbidden
    ]
    assert calls == [], calls


SIDES = (16, 32)


def _image(icon: QIcon, side: int) -> QImage:
    image = icon.pixmap(QSize(side, side), 1.0).toImage()
    assert (image.width(), image.height()) == (side, side)
    return image


def _mark_center(side: int) -> int:
    return int(side - side * 0.22)


def _color(image: QImage, x: int, y: int) -> str:
    return image.pixelColor(x, y).name()


@pytest.mark.parametrize("side", SIDES)
def test_normal_icon_is_always_the_one(qapp: object, side: int) -> None:
    normal = _image(tray_icon(), side)
    assert normal == _image(tray_icon(attention=False), side)
    center = _mark_center(side)
    assert _color(normal, center, center) == QColor(BACKGROUND_COLOR).name()


@pytest.mark.parametrize("side", SIDES)
def test_attention_icon_bears_mark_in_corner(qapp: object, side: int) -> None:
    normal = _image(tray_icon(), side)
    marking = _image(tray_icon(attention=True), side)
    center = _mark_center(side)
    assert _color(marking, center, center) == QColor(ATTENTION_COLOR).name()
    radius = side * 0.22
    middle = side - radius
    amber = QColor(ATTENTION_COLOR).name()
    corner = int(side - 2 * radius)
    for y in range(side):
        for x in range(side):
            if x < corner or y < corner:
                assert marking.pixel(x, y) == normal.pixel(x, y), (x, y)
            if (x + 0.5 - middle) ** 2 + (y + 0.5 - middle) ** 2 <= (radius - 1) ** 2:
                assert _color(marking, x, y) == amber, (x, y)


def test_freshly_built_carries_unmarked_icon(tray: Tray) -> None:
    for side in SIDES:
        assert _image(tray.icon(), side) == _image(tray_icon(), side)


def test_at_rest_the_tooltip_is_the_name_and_the_icon_is_normal(tray: Tray) -> None:
    tray.put_state(Snapshot(Activity.IDLE))
    assert tray.toolTip() == "Proyecto Y"
    assert _image(tray.icon(), 16) == _image(tray_icon(), 16)


def test_spoken_said_in_tooltip_without_mark(tray: Tray) -> None:
    tray.put_state(Snapshot(Activity.SPEAKING))
    assert tray.toolTip() == "Proyecto Y — 🔊 Hablando"
    assert _image(tray.icon(), 16) == _image(tray_icon(), 16)


def test_wait_for_confirmation_marks_icon_and_removes_it_on_idle(tray: Tray) -> None:
    tray.put_state(Snapshot(Activity.AWAITING_CONFIRMATION))
    assert tray.toolTip() == "Proyecto Y — ⏳ Esperando tu confirmación"
    for side in SIDES:
        assert _image(tray.icon(), side) == _image(tray_icon(attention=True), side)
    tray.put_state(Snapshot(Activity.IDLE))
    assert tray.toolTip() == "Proyecto Y"
    for side in SIDES:
        assert _image(tray.icon(), side) == _image(tray_icon(), side)


@pytest.mark.parametrize("activity", list(Activity))
def test_tooltip_is_name_plus_same_line(tray: Tray, activity: Activity) -> None:
    inst = Snapshot(activity, "fuente_x")
    tray.put_state(inst)
    line = line_text_of(inst)
    assert tray.toolTip() == (f"Proyecto Y — {line}" if line else "Proyecto Y")
    marked = activity is Activity.AWAITING_CONFIRMATION
    assert _image(tray.icon(), 16) == _image(tray_icon(attention=marked), 16)


def test_sets_state_does_not_repaint_icons(tray: Tray, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[bool] = []

    def count(attention: bool = False) -> QIcon:
        calls.append(attention)
        return QIcon()

    monkeypatch.setattr(tray_module, "tray_icon", count)
    for activity in (Activity.AWAITING_CONFIRMATION, Activity.SPEAKING, Activity.IDLE):
        tray.put_state(Snapshot(activity))
    assert calls == []
    assert not tray.icon().isNull()
