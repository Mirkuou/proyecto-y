import pytest
from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtGui import QAccessible, QColor, QTextDocumentFragment
from PySide6.QtWidgets import QSizePolicy, QWidget
from pytestqt.qtbot import QtBot

from proyecto_y.app.status_line import (
    DOT_INDENT,
    DOT_RADIUS,
    StatusLine,
    TrimmedLabel,
)
from unit.app.window_helpers import point_columns

LENGTH = "⇗ Consultando a a<b>" + "x" * 250 + "…"


def _bay(qtbot: QtBot, width: int) -> StatusLine:
    line = StatusLine()
    qtbot.addWidget(line)
    line.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    line.resize(width, 30)
    line.show()
    QCoreApplication.processEvents()
    return line


def _tooltip_read(line: StatusLine) -> str:
    return QTextDocumentFragment.fromHtml(line.toolTip()).toPlainText()


def test_is_plain_text_and_its_width_does_not_count_in_layout(qtbot: QtBot) -> None:
    line = StatusLine()
    qtbot.addWidget(line)

    assert line.textFormat() == Qt.TextFormat.PlainText
    assert line.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Ignored


def test_text_that_fits_is_shown_whole(qtbot: QtBot) -> None:
    line = _bay(qtbot, 400)

    line.put("✎ Respondiendo…")

    assert line.text() == "✎ Respondiendo…"
    assert line.full_text() == "✎ Respondiendo…"


def test_long_text_is_trimmed_and_remains_whole_in_tooltip(qtbot: QtBot) -> None:
    line = _bay(qtbot, 200)

    line.put(LENGTH)

    assert line.text().endswith("…")
    assert len(line.text()) < len(LENGTH)
    assert line.fontMetrics().horizontalAdvance(line.text()) <= line.contentsRect().width()
    assert line.full_text() == LENGTH
    assert _tooltip_read(line) == LENGTH


def test_on_width_change_trimming_resumes(qtbot: QtBot) -> None:
    line = _bay(qtbot, 200)
    line.put(LENGTH)
    narrow = len(line.text())

    line.resize(600, 30)
    QCoreApplication.processEvents()

    assert len(line.text()) > narrow
    assert line.full_text() == LENGTH


@pytest.mark.parametrize("width", [0, 1])
def test_no_site_does_not_blow_up_and_saves_text(qtbot: QtBot, width: int) -> None:
    line = _bay(qtbot, width)

    line.put(LENGTH)

    assert line.full_text() == LENGTH
    assert _tooltip_read(line) == LENGTH


def test_empty_doesnt_leave_tooltip(qtbot: QtBot) -> None:
    line = _bay(qtbot, 200)
    line.put(LENGTH)

    line.put("")

    assert line.text() == ""
    assert line.full_text() == ""
    assert line.toolTip() == ""


def _read_description(line: StatusLine) -> str:
    interface = QAccessible.queryAccessibleInterface(line)
    assert interface is not None
    return interface.text(QAccessible.Text.Description)


def test_screen_reader_receives_full_plain_text(qtbot: QtBot) -> None:
    line = _bay(qtbot, 200)
    assert line.accessibleDescription() == ""
    assert _read_description(line) == ""

    line.put(LENGTH)

    assert line.accessibleDescription() == LENGTH
    assert _read_description(line) == LENGTH

    line.put("")

    assert line.accessibleDescription() == ""
    assert _read_description(line) == ""


def test_line_state_is_named_and_saves_its_gap_when_hiding(qtbot: QtBot) -> None:
    line = StatusLine()
    qtbot.addWidget(line)

    assert line.objectName() == "statusLine"
    assert line.sizePolicy().retainSizeWhenHidden()
    assert line.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Ignored


def test_renders_accent_dot_before_text(qtbot: QtBot) -> None:
    line = _bay(qtbot, 200)
    line.resize(200, 20)
    line.setProperty("dotColor", QColor("#ff0000"))
    line.put("✎ Respondiendo…")

    image = line.grab().toImage()

    assert image.pixelColor(DOT_INDENT // 2, 10) == QColor("#ff0000")
    assert line.contentsMargins().left() == DOT_INDENT


def test_aligning_the_point_brings_it_to_that_x_with_the_text_behind(qtbot: QtBot) -> None:
    line = _bay(qtbot, 300)
    line.resize(300, 20)
    line.setProperty("dotColor", QColor("#ff0000"))
    line.put("✎ Respondiendo…")
    gap = DOT_INDENT - max(point_columns(line))

    line.align_point(17)
    QCoreApplication.processEvents()

    columns = point_columns(line)
    assert abs(min(columns) - 17) <= 1
    assert line.contentsMargins().left() - max(columns) == gap
    assert line.text() == "✎ Respondiendo…"


def test_follow_realigns_when_watched_moves_or_changes_size(
    qtbot: QtBot,
) -> None:
    line = _bay(qtbot, 300)
    parent = QWidget()
    qtbot.addWidget(parent)
    parent.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    watched, other = QWidget(parent), QWidget(parent)
    parent.show()
    measure = [17]
    line.follow(lambda: measure[0], [watched])
    in_front = DOT_INDENT // 2 + round(DOT_RADIUS)

    watched.move(5, 0)
    assert line.contentsMargins().left() == 17 + in_front

    measure[0] = 26
    watched.resize(40, 40)
    assert line.contentsMargins().left() == 26 + in_front

    measure[0] = 40
    other.move(9, 0)
    assert line.contentsMargins().left() == 26 + in_front


def test_the_trimmed_label_does_not_have_a_period(qtbot: QtBot) -> None:
    label = TrimmedLabel()
    qtbot.addWidget(label)
    label.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    label.resize(200, 30)
    label.show()
    QCoreApplication.processEvents()

    label.put(LENGTH)

    assert not isinstance(label, StatusLine)
    assert label.textFormat() == Qt.TextFormat.PlainText
    assert label.text().endswith("…")
    assert label.full_text() == LENGTH
    assert label.contentsMargins().left() == 0
    assert not label.sizePolicy().retainSizeWhenHidden()


@pytest.mark.parametrize("category", [StatusLine, TrimmedLabel])
def test_break_doesnt_depend_on_text(qtbot: QtBot, category: type[TrimmedLabel]) -> None:
    label = category()
    qtbot.addWidget(label)
    highs = set()
    for text in ("", "✎ Respondiendo…", "\U0001f4ad Pensando…", "sin nada raro"):
        label.put(text)
        highs.add((label.sizeHint().height(), label.minimumSizeHint().height()))

    assert len(highs) == 1
