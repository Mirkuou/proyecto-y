from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, Qt
from PySide6.QtGui import QAction, QColor, QKeySequence, QTextDocumentFragment
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMenu, QPushButton, QWidget
from pytestqt.qtbot import QtBot

from proyecto_y.app.bridge import Engine
from proyecto_y.app.composer import ComposerState
from proyecto_y.app.conversation_list import Marks
from proyecto_y.app.icons import IconButton
from proyecto_y.app.main_window import MIDNIGHT_MARGIN, WIDTH_BELOW, MainWindow
from proyecto_y.app.status_line import TrimmedLabel
from proyecto_y.domain.messages import Message, Role, TextPart
from proyecto_y.domain.streaming import FiredEvent
from proyecto_y.providers.fake import FakeProvider
from unit.app.window_helpers import choose_provider, install_catalog, point_columns
from unit.voice.doubles import ONLY_LOCAL


@pytest.fixture
def engine(tmp_path: Path, qapp: object) -> Iterator[Engine]:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    m = Engine(tmp_path / "t.db", config)
    m.start_up()
    yield m
    m.shut_down()


def _window(qtbot: QtBot, engine: Engine) -> MainWindow:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    return window


def _bay(qtbot: QtBot, engine: Engine, width: int = 1180, height: int = 760) -> MainWindow:
    window = _window(qtbot, engine)
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.resize(width, height)
    window.show()
    QCoreApplication.processEvents()
    return window


def _new(window: MainWindow) -> int:
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None
    return conv


def test_footer_carries_four_icons(qtbot: QtBot, engine: Engine) -> None:
    window = _window(qtbot, engine)
    row = window.footer.layout()
    assert row is not None
    widgets = [row.itemAt(i).widget() for i in range(row.count())]
    buttons = [w for w in widgets if w is not None]

    assert buttons == [
        window.settings_button,
        window.documents_button,
        window.memory_button,
        window.boundary_button,
    ]
    for button, name in zip(buttons, ("Ajustes", "Documentos", "Memoria", "Frontera"), strict=True):
        assert isinstance(button, IconButton)
        assert button.toolTip() == name
        assert button.accessibleName() == name
    assert window.bar.isAncestorOf(window.footer)
    assert window.bar.isAncestorOf(window.items)


def test_text_buttons_disappear(qtbot: QtBot, engine: Engine) -> None:
    window = _window(qtbot, engine)
    principal = window.centralWidget()
    assert principal is not None

    texts = {button.text() for button in principal.findChildren(QPushButton)}

    for old in ("+ Nueva", "Borrar", "Privada", "Frontera", "Memoria", "Documentos", "Ajustes"):
        assert old not in texts


def test_above_bar_is_name_and_icon_of_new(qtbot: QtBot, engine: Engine) -> None:
    window = _window(qtbot, engine)

    assert window.items.mark.text() == "Proyecto Y"
    assert window.items.new_button.toolTip() == "Nueva conversación (Ctrl+N)"


def test_title_trimmed_remains_whole_in_tooltip(qtbot: QtBot, engine: Engine) -> None:
    length = "Una conversación con un título larguísimo, " * 8 + "y fin"
    engine.create_conversation(length)
    window = _bay(qtbot, engine, width=700)

    assert isinstance(window.title, TrimmedLabel)
    assert window.title.objectName() == "conversationTitle"
    assert window.title.accessibleName() == "Título de la conversación"
    assert window.title.textFormat() == Qt.TextFormat.PlainText
    assert window.title.text().endswith("…")
    assert window.title.full_text() == length
    assert QTextDocumentFragment.fromHtml(window.title.toolTip()).toPlainText() == length


def test_lock_and_trash_can_go_in_header(qtbot: QtBot, engine: Engine) -> None:
    window = _window(qtbot, engine)

    assert window.header.isAncestorOf(window.items.conversation_actions)
    assert window.header.isAncestorOf(window.title)
    assert window.header.objectName() == "chatHeader"


def test_the_header_lock_marks_the_open(qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot, engine)
    conv = _new(window)
    marked_items: list[tuple[int, bool]] = []
    monkeypatch.setattr(engine, "mark_private", lambda c, p: marked_items.append((c, p)))
    monkeypatch.setattr(engine, "private_items", lambda: frozenset({conv}))
    asked: list[str] = []

    def _if(title: str) -> bool:
        asked.append(title)
        return True

    monkeypatch.setattr(window.items, "_confirm_private", _if)

    window.items.private_button.click()

    assert asked == ["Conversación nueva"]
    assert marked_items == [(conv, True)]
    assert window.items.marks(conv) == Marks(private=True, new=False)
    assert window.items.private_button.isChecked()


def test_the_header_trash_deletes_the_opened_one(qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot, engine)
    _new(window)
    monkeypatch.setattr(window.items, "_confirm_deletion", lambda _title: True)

    window.items.delete_button.click()

    assert window.items.ids() == []
    assert window.title.full_text() == ""
    assert window.items.stack.currentWidget() is window.items.empty


def test_delete_another_from_its_menu_leaves_it_open(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = _window(qtbot, engine)
    old = _new(window)
    opened = _new(window)
    monkeypatch.setattr(window.items, "_confirm_deletion", lambda _title: True)
    menu = window.items.menu_of(old)
    assert menu is not None

    (delete,) = [action for action in menu.actions() if action.text() == "Borrar"]
    delete.trigger()

    assert window.items.ids() == [opened]
    assert window.items.active_conversation() == opened
    assert window._conv == opened


def test_notices_remain_under_the_header(qtbot: QtBot, engine: Engine) -> None:
    window = _window(qtbot, engine)
    right_side = window.chat.parentWidget().layout()
    assert right_side is not None

    assert window.notice.objectName() == "notice"
    assert window.voice_notice.objectName() == "voiceNotice"
    for notice in (window.notice, window.voice_notice, window.theme_notice):
        assert window.notices_strip.isAncestorOf(notice)
    assert (
        right_side.indexOf(window.header) < right_side.indexOf(window.notices_strip) < right_side.indexOf(window.chat)
    )


def _in_the_window(window: MainWindow, widget: QWidget) -> tuple[int, int]:
    return widget.mapTo(window, QPoint(0, 0)).x(), widget.width()


@pytest.mark.parametrize("width", [1180, 950], ids=["ancha", "estrecha"])
def test_notice_buttons_have_width_and_go_with_notice(
    qtbot: QtBot, tmp_path: Path, qapp: object, monkeypatch: pytest.MonkeyPatch, width: int
) -> None:
    engine = Engine(tmp_path / "t.db", tmp_path / "proveedores.toml")
    engine.start_up()
    monkeypatch.setattr(engine, "problem", lambda: "No existe el fichero de proveedores.")
    try:
        window = _bay(qtbot, engine, width=width)
        button = window.create_config_button
        assert button.isVisible()
        assert window.notice.isVisible()
        assert window.width() == width
        assert (window.composer.width() < WIDTH_BELOW) == (width < 1180)

        for which in (window.create_config_button, window.download_voice_button):
            assert which.objectName() == "noticeButton"
            column = which.parentWidget().layout()
            assert column is not None
            item = column.itemAt(column.indexOf(which))
            assert item is not None
            assert item.alignment() == Qt.AlignmentFlag.AlignLeft
        assert button.width() == button.sizeHint().width()
        assert button.width() < window.notice.width()
        assert _in_the_window(window, button)[0] == _in_the_window(window, window.notice)[0]
        assert _in_the_window(window, window.notice) == _in_the_window(window, window.composer)
    finally:
        engine.shut_down()


def test_blacklist_reorders_at_turn_end_not_during(qtbot: QtBot, engine: Engine) -> None:
    slow = FakeProvider(name="local", deltas=["ok"], delta_delay=0.3)
    install_catalog(engine, {"local": slow})
    window = _window(qtbot, engine)
    choose_provider(window, "local")
    a = _new(window)
    b = _new(window)
    assert window.items.ids() == [b, a]
    assert window.items.choose(a)

    window.composer.box.setPlainText("hola")
    window.composer.button.click()

    assert window.composer.state() is ComposerState.SENDING
    assert window.items.blocked
    assert window.items.ids() == [b, a]
    assert window.items.titles() == ["Conversación nueva", "hola"]
    assert window.title.full_text() == "hola"

    qtbot.waitUntil(lambda: not window.items.blocked, timeout=5000)

    assert window.items.ids() == [a, b]
    assert window.items.headers() == ["Hoy"]
    assert window.items.active_conversation() == a


def test_an_failure_to_reorder_after_the_turn_does_not_open_a_modal(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = _window(qtbot, engine)
    conv = _new(window)
    window.items.block_it(True)

    def _bursts() -> list[object]:
        raise TimeoutError("el motor no respondio a tiempo")

    monkeypatch.setattr(engine, "list_conversations_with_activity", _bursts)

    window._end_of_turn()

    assert not window.items.blocked
    assert window.items.ids() == [conv]


def test_with_engine_shutdown_end_of_turn_does_not_ask_anything(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = _window(qtbot, engine)
    _new(window)
    questions: list[str] = []
    monkeypatch.setattr(engine, "list_conversations_with_activity", lambda: questions.append("barra") or [])
    engine.shut_down()

    window._end_of_turn()

    assert questions == []
    assert not window.items.blocked


def _old(engine: Engine, title: str) -> int:
    conv = engine.create_conversation(title)
    ago = (datetime.now(UTC) - timedelta(days=60)).isoformat()
    engine._on_engine(
        lambda: engine.services._conn.execute("UPDATE conversaciones SET creada_en = ? WHERE id = ?", (ago, conv))
    )
    return conv


def _skips_an_event(engine: Engine, conv: int) -> None:
    now = datetime.now(UTC) + timedelta(seconds=1)
    block = Message(role=Role.USER, content=(TextPart("tomar el jarabe"),), created_at=now)
    engine._on_engine(lambda: engine.services._messages.append(conv, block))
    firing = FiredEvent(
        event_id=7,
        conv_id=conv,
        kind="recordatorio",
        text="tomar el jarabe",
        detail="hoy, una vez",
        moment=now,
        lost=False,
    )
    engine.fired_event.emit(conv, firing)


def test_an_event_in_another_rises_to_today_with_its_point(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = _old(engine, "vieja")
    window = _window(qtbot, engine)
    opened = _new(window)
    assert window.items.ids() == [opened, old]
    assert len(window.items.headers()) == 2
    reloads: list[int] = []
    monkeypatch.setattr(window.chat, "load", lambda messages: reloads.append(len(messages)))

    with qtbot.assertNotEmitted(window.items.selected):
        _skips_an_event(engine, old)

    assert window.items.ids() == [old, opened]
    assert window.items.headers() == ["Hoy"]
    assert window.items.marks(old) == Marks(private=False, new=True)
    assert window.items.active_conversation() == opened
    assert window._conv == opened
    assert reloads == []


def test_an_event_in_the_open_one_also_rises(qtbot: QtBot, engine: Engine) -> None:
    old = _old(engine, "vieja")
    window = _window(qtbot, engine)
    another = _new(window)
    assert window.items.choose(old)
    assert window.items.ids() == [another, old]

    _skips_an_event(engine, old)

    assert window.items.ids() == [old, another]
    assert window.items.active_conversation() == old
    assert "tomar el jarabe" in window.chat.toPlainText()
    assert not window.items.marks(old).new  # type: ignore[union-attr]


def test_during_a_turn_the_event_does_not_reorder_and_if_finished_yes(qtbot: QtBot, engine: Engine) -> None:
    old = _old(engine, "vieja")
    window = _window(qtbot, engine)
    opened = _new(window)
    window.items.block_it(True)

    _skips_an_event(engine, old)

    assert window.items.ids() == [opened, old]
    assert window.items.marks(old) == Marks(private=False, new=True)

    window._end_of_turn()

    assert window.items.ids() == [old, opened]
    assert window.items.marks(old) == Marks(private=False, new=True)
    assert window.items.active_conversation() == opened


def test_an_event_does_not_move_the_selection_or_the_scroll_of_the_bar(qtbot: QtBot, engine: Engine) -> None:
    conversations = [engine.create_conversation(f"charla {n}") for n in range(60)]
    window = _bay(qtbot, engine, height=400)
    chosen = conversations[5]
    assert window.items.choose(chosen)
    offset = window.items.items.verticalScrollBar()
    assert offset.maximum() > 0, "la barra tiene que poder desplazarse"
    offset.setValue(offset.maximum())
    before = offset.value()

    _skips_an_event(engine, conversations[0])
    QCoreApplication.processEvents()

    assert window.items.ids()[0] == conversations[0]
    assert window.items.active_conversation() == chosen
    assert offset.value() == before


def test_no_conversations_the_bar_shows_the_empty_state(qtbot: QtBot, engine: Engine) -> None:
    window = _window(qtbot, engine)

    assert window.items.stack.currentWidget() is window.items.empty

    window.items.empty_new_button.click()

    assert len(window.items.ids()) == 1
    assert window.items.stack.currentWidget() is window.items.items
    assert window.items.active_conversation() == window._conv


def test_the_state_line_does_not_move_the_chat(qtbot: QtBot, engine: Engine) -> None:
    window = _bay(qtbot, engine)
    before = window.chat.geometry()

    window._state.turn(True)
    QCoreApplication.processEvents()
    assert window.status_line.isVisible()
    assert window.status_line.full_text()
    during = window.chat.geometry()

    window._state.turn(False)
    QCoreApplication.processEvents()
    assert not window.status_line.isVisible()

    assert during == before
    assert window.chat.geometry() == before


def test_line_above_composer_and_both_width_of_column(qtbot: QtBot, engine: Engine) -> None:
    window = _bay(qtbot, engine)
    window._state.turn(True)
    QCoreApplication.processEvents()

    line = window.status_line.geometry()
    box = window.composer.geometry()
    parent = window.status_line.parentWidget()
    assert isinstance(parent, QWidget)
    assert parent is window.composer.parentWidget()

    assert line.bottom() < box.top()
    assert window.status_line.maximumWidth() == WIDTH_BELOW
    assert window.composer.maximumWidth() == WIDTH_BELOW
    assert box.width() <= WIDTH_BELOW
    assert line.width() <= WIDTH_BELOW


def test_the_line_point_goes_with_the_box_text(qtbot: QtBot, engine: Engine) -> None:
    window = _bay(qtbot, engine)
    line = window.status_line
    line.setProperty("dotColor", QColor("#ff0000"))
    window._state.turn(True)
    QCoreApplication.processEvents()
    assert line.isVisible()

    columns = point_columns(line)
    assert columns
    point = line.mapTo(window, QPoint(0, 0)).x() + min(columns)
    box = window.composer.box
    text = box.viewport().mapTo(window, QPoint(0, 0)).x() + round(box.document().documentMargin())

    assert abs(point - text) <= 2, (point, text)


def test_esc_for_the_turn_and_only_during_a_turn(qtbot: QtBot, engine: Engine) -> None:
    window = _window(qtbot, engine)
    _new(window)
    assert window.stop_shortcut.key() == QKeySequence(Qt.Key.Key_Escape)

    with qtbot.assertNotEmitted(window.composer.stopped):
        window.stop_shortcut.activated.emit()

    window.composer.put_state(ComposerState.SENDING)
    with qtbot.waitSignal(window.composer.stopped, timeout=1000):
        window.stop_shortcut.activated.emit()


def test_ctrl_n_opens_a_new_except_during_a_turn(qtbot: QtBot, engine: Engine) -> None:
    window = _window(qtbot, engine)
    assert window.new_shortcut.key() == QKeySequence(QKeySequence.StandardKey.New)

    window.new_shortcut.activated.emit()

    (conv,) = window.items.ids()
    assert window._conv == conv
    assert window.items.active_conversation() == conv

    window.items.block_it(True)
    window.new_shortcut.activated.emit()
    assert window.items.ids() == [conv]


def test_shortcuts_do_not_repeat_when_holding_key(qtbot: QtBot, engine: Engine) -> None:
    window = _window(qtbot, engine)

    assert not window.new_shortcut.autoRepeat()
    assert not window.stop_shortcut.autoRepeat()


def _many(engine: Engine, how_many: int = 60) -> list[int]:
    return [engine.create_conversation(f"charla {n}") for n in range(how_many)]


def _row(window: MainWindow, conv: int) -> QPoint:
    view = window.items.items
    for row in range(view.count()):
        if view.item(row).data(Qt.ItemDataRole.UserRole) == conv:
            return view.visualItemRect(view.item(row)).center()
    raise AssertionError(f"no esta la fila de {conv}")


def test_right_button_over_another_does_not_open_it(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = _old(engine, "vieja")
    window = _bay(qtbot, engine)
    opened = _new(window)
    reloads: list[int] = []
    monkeypatch.setattr(window.chat, "load", lambda messages: reloads.append(len(messages)))
    opened_items: list[list[str]] = []

    def _exec(conversation_actions: list[QAction], *_rest: object) -> None:
        opened_items.append([a.text() for a in conversation_actions if not a.isSeparator()])

    monkeypatch.setattr(QMenu, "exec", staticmethod(_exec))
    view = window.items.items.viewport()
    frame = window.windowHandle()
    assert frame is not None
    clicked = view.mapTo(window, _row(window, old))
    right, nothing = Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier

    with qtbot.assertNotEmitted(window.items.selected):
        QTest.mousePress(frame, right, nothing, clicked)
        QTest.mouseRelease(frame, right, nothing, clicked)

    assert window._conv == opened
    assert window.items.active_conversation() == opened
    assert reloads == []
    assert opened_items == [["Hacer privada", "Borrar"]]


def _action(window: MainWindow, conv: int, text: str) -> QAction:
    menu = window.items.menu_of(conv)
    assert menu is not None
    (action,) = [a for a in menu.actions() if a.text() == text]
    return action


def test_delete_another_from_its_menu_does_not_move_bar_or_reload_chat(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    distant, *_rest = _many(engine)
    window = _bay(qtbot, engine, height=400)
    opened = window._conv
    offset = window.items.items.verticalScrollBar()
    assert offset.maximum() > 0, "la barra tiene que poder desplazarse"
    offset.setValue(offset.maximum() // 2)
    before = offset.value()
    monkeypatch.setattr(window.items, "_confirm_deletion", lambda _title: True)
    reloads: list[int] = []
    monkeypatch.setattr(window.chat, "load", lambda messages: reloads.append(len(messages)))

    _action(window, distant, "Borrar").trigger()

    assert distant not in window.items.ids()
    assert offset.value() == before
    assert window.items.active_conversation() == opened
    assert reloads == []


def test_make_private_another_from_its_menu_does_not_move_the_bar(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    distant, *_rest = _many(engine)
    window = _bay(qtbot, engine, height=400)
    offset = window.items.items.verticalScrollBar()
    assert offset.maximum() > 0, "la barra tiene que poder desplazarse"
    offset.setValue(offset.maximum() // 2)
    before = offset.value()
    monkeypatch.setattr(window.items, "_confirm_private", lambda _title: True)
    monkeypatch.setattr(engine, "mark_private", lambda _c, _p: None)
    monkeypatch.setattr(engine, "private_items", lambda: frozenset({distant}))

    _action(window, distant, "Hacer privada").trigger()

    assert window.items.marks(distant) == Marks(private=True, new=False)
    assert offset.value() == before


MADRID = ZoneInfo("Europe/Madrid")


def _with_clock(qtbot: QtBot, engine: Engine, moment: list[datetime]) -> MainWindow:
    window = MainWindow(engine, clock=lambda: moment[0])
    qtbot.addWidget(window)
    return window


@pytest.mark.parametrize(
    ("now", "until_midnight"),
    [
        (datetime(2026, 9, 25, 23, 59, tzinfo=MADRID), timedelta(minutes=1)),
        (datetime(2026, 9, 25, 10, 0, tzinfo=MADRID), timedelta(hours=14)),
        (datetime(2026, 10, 25, 0, 30, tzinfo=MADRID), timedelta(hours=24, minutes=30)),
    ],
    ids=["un-minuto", "catorce-horas", "cambio-de-hora"],
)
def test_the_midnight_timer_is_set_up_for_the_next(
    qtbot: QtBot, engine: Engine, now: datetime, until_midnight: timedelta
) -> None:
    window = _with_clock(qtbot, engine, [now])

    timer = window._midnight
    assert timer.isActive()
    assert timer.isSingleShot()
    assert timer.timerType() == Qt.TimerType.PreciseTimer
    expected = int(until_midnight.total_seconds() * 1000) + MIDNIGHT_MARGIN
    assert timer.interval() == expected


def test_groups_reform_and_timer_rearmed_at_midnight(qtbot: QtBot, engine: Engine) -> None:
    engine.create_conversation("de hoy")
    moment = [datetime.now(MADRID).replace(hour=12, minute=0, second=0, microsecond=0)]
    window = _with_clock(qtbot, engine, moment)
    assert window.items.headers() == ["Hoy"]

    moment[0] = moment[0] + timedelta(days=1, minutes=1)
    window._on_day_change()

    assert window.items.headers() == ["Ayer"]
    assert window._midnight.isActive()
    assert window._midnight.interval() == (
        int(timedelta(hours=11, minutes=59).total_seconds() * 1000) + MIDNIGHT_MARGIN
    )


def test_no_rescheduling_at_midnight_during_a_turn(qtbot: QtBot, engine: Engine) -> None:
    engine.create_conversation("de hoy")
    moment = [datetime.now(MADRID).replace(hour=12, minute=0, second=0, microsecond=0)]
    window = _with_clock(qtbot, engine, moment)
    window.items.block_it(True)

    moment[0] = moment[0] + timedelta(days=1)
    window._on_day_change()

    assert window.items.headers() == ["Hoy"]
    assert window._midnight.isActive()
    window._end_of_turn()
    assert window.items.headers() == ["Ayer"]


def _returns(window: MainWindow, how: str) -> None:
    if how == "ensenar":
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        window.show()
    else:
        QCoreApplication.sendEvent(window, QEvent(QEvent.Type.ActivationChange))


@pytest.mark.parametrize("how", ["ensenar", "activar"])
def test_after_sleeping_window_rebuilds_groups_on_return(qtbot: QtBot, engine: Engine, how: str) -> None:
    engine.create_conversation("de hoy")
    moment = [datetime.now(MADRID).replace(hour=12, minute=0, second=0, microsecond=0)]
    window = _with_clock(qtbot, engine, moment)
    assert window.items.headers() == ["Hoy"]

    moment[0] = moment[0] + timedelta(days=1, hours=8)
    _returns(window, how)

    assert window.items.headers() == ["Ayer"]
    assert window._midnight.isActive()
    assert window._midnight.interval() == (int(timedelta(hours=4).total_seconds() * 1000) + MIDNIGHT_MARGIN)


@pytest.mark.parametrize("how", ["ensenar", "activar"])
def test_on_returning_on_the_same_day_does_not_reorder(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    engine.create_conversation("de hoy")
    moment = [datetime.now(MADRID).replace(hour=12, minute=0, second=0, microsecond=0)]
    window = _with_clock(qtbot, engine, moment)
    reordered: list[bool] = []
    monkeypatch.setattr(window, "_reorder_bar", lambda **_k: reordered.append(True))

    moment[0] = moment[0] + timedelta(hours=11)
    _returns(window, how)

    assert reordered == []


def test_on_returning_during_a_turn_does_not_reorder(qtbot: QtBot, engine: Engine) -> None:
    engine.create_conversation("de hoy")
    moment = [datetime.now(MADRID).replace(hour=12, minute=0, second=0, microsecond=0)]
    window = _with_clock(qtbot, engine, moment)
    window.items.block_it(True)

    moment[0] = moment[0] + timedelta(days=1)
    _returns(window, "activar")

    assert window.items.headers() == ["Hoy"]
    window._end_of_turn()
    assert window.items.headers() == ["Ayer"]


def test_an_event_in_a_conversation_whose_bar_does_not_know_exits_with_its_point(qtbot: QtBot, engine: Engine) -> None:
    window = _window(qtbot, engine)
    opened = _new(window)
    of_outside = engine.create_conversation("de la terminal")

    _skips_an_event(engine, of_outside)

    assert window.items.ids() == [of_outside, opened]
    assert window.items.headers() == ["Hoy"]
    assert window.items.marks(of_outside) == Marks(private=False, new=True)


def test_during_a_turn_outside_exits_with_its_point_when_finished(qtbot: QtBot, engine: Engine) -> None:
    window = _window(qtbot, engine)
    opened = _new(window)
    of_outside = engine.create_conversation("de la terminal")
    window.items.block_it(True)

    _skips_an_event(engine, of_outside)
    assert window.items.ids() == [opened]

    window._end_of_turn()

    assert window.items.ids() == [of_outside, opened]
    assert window.items.marks(of_outside) == Marks(private=False, new=True)
