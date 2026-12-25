from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from PySide6.QtCore import QPoint, QSize, Qt
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QTextDocumentFragment
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractItemView,
    QListWidget,
    QMenu,
    QMessageBox,
    QStyleOptionViewItem,
)
from pytestqt.qtbot import QtBot

from proyecto_y.app import conversation_list, icons
from proyecto_y.app.conversation_list import (
    CONFIRMATION_TEXT,
    HEADER_HEIGHT,
    ID_ROLE,
    MARK_SIDE,
    PRIVATE_TEXT,
    ConversationList,
    Marks,
)
from proyecto_y.app.icons import IconButton
from proyecto_y.appearance import ConversationRow


@pytest.fixture
def items(qtbot: QtBot) -> ConversationList:
    widget = ConversationList()
    qtbot.addWidget(widget)
    return widget


def test_sets_conversations_and_marks_active(items: ConversationList) -> None:
    items.put([(30, "tercera"), (17, "primera")], active=17)
    assert items.items.count() == 2
    assert items.active_conversation() == 17


def test_choose_other_notifies_with_its_id(qtbot: QtBot, items: ConversationList) -> None:
    items.put([(30, "tercera"), (17, "primera")], active=30)
    with qtbot.waitSignal(items.selected, timeout=1000) as captured:
        items.items.setCurrentRow(1)
    assert captured.args == [17]


def test_set_does_not_fire_the_selection_signal(qtbot: QtBot, items: ConversationList) -> None:
    items.put([(3, "tercera")], active=3)
    with qtbot.assertNotEmitted(items.selected):
        items.put([(3, "renombrada"), (4, "nueva")], active=3)


def test_the_new_button_notifies(qtbot: QtBot, items: ConversationList) -> None:
    with qtbot.waitSignal(items.new_requested, timeout=1000):
        items.new_button.click()


def test_block_disable_everything(items: ConversationList) -> None:
    items.put([(1, "una")], active=1)
    items.block_it(True)
    assert not items.items.isEnabled()
    assert not items.new_button.isEnabled()
    assert not items.delete_button.isEnabled()
    items.block_it(False)
    assert items.items.isEnabled()
    assert items.new_button.isEnabled()
    assert items.delete_button.isEnabled()


def test_delete_asks_confirmation_and_only_notifies_if_present(
    qtbot: QtBot, items: ConversationList, monkeypatch: pytest.MonkeyPatch
) -> None:
    items.put([(7, "se va")], active=7)

    monkeypatch.setattr(items, "_confirm_deletion", lambda _title: False)
    with qtbot.assertNotEmitted(items.requested_deletion):
        items.request_deletion()

    monkeypatch.setattr(items, "_confirm_deletion", lambda _title: True)
    with qtbot.waitSignal(items.requested_deletion, timeout=1000) as captured:
        items.request_deletion()
    assert captured.args == [7]


def test_the_delete_dialog_does_not_promise_more(items: ConversationList) -> None:
    title = "<b>plan</b> de fuga & cia"
    dialog = items._deletion_dialog(title)

    assert dialog.text() == CONFIRMATION_TEXT.format(title=title)
    assert title in dialog.text(), "el titulo debe aparecer literal, etiquetas incluidas"

    assert dialog.textFormat() == Qt.TextFormat.PlainText

    assert dialog.icon() == QMessageBox.Icon.Warning

    assert dialog.defaultButton() == dialog.button(QMessageBox.StandardButton.No)

    assert dialog.button(QMessageBox.StandardButton.Yes).text() == "Borrar"
    assert dialog.button(QMessageBox.StandardButton.No).text() == "Cancelar"


def test_delete_button_requires_lock_and_selection(items: ConversationList) -> None:
    assert not items.delete_button.isEnabled(), "arranca desactivado, sin conversaciones"

    items.put([(1, "una")], active=1)
    assert items.delete_button.isEnabled()

    items.block_it(True)
    assert not items.delete_button.isEnabled()
    items.block_it(False)
    assert items.delete_button.isEnabled()

    items.put([], active=None)
    assert not items.delete_button.isEnabled(), "sin seleccion, aunque no este bloqueada"


def test_widgets_have_accessible_name(items: ConversationList) -> None:
    assert items.items.accessibleName() == "Conversaciones"
    assert items.new_button.accessibleName() == "Nueva conversación"
    assert items.delete_button.accessibleName() == "Borrar conversación"


def test_mark_sets_dot_and_keep_it_conservative(items: ConversationList) -> None:
    items.put([(30, "tercera"), (17, "primera")], active=30)

    assert items.set_mark(17) is True

    assert items.marks(17) == Marks(private=False, new=True)
    assert items.marks(30) == Marks(private=False, new=False)
    assert items.titles() == ["tercera", "primera"]
    items.put([(30, "tercera"), (17, "primera")], active=30)
    assert items.marks(17) == Marks(private=False, new=True)


def test_uncheck_returns_clean_title(items: ConversationList) -> None:
    items.put([(30, "tercera"), (17, "primera")], active=30)
    items.set_mark(17)

    items.uncheck(17)

    assert items.items.item(1).text() == "primera"
    assert not items.marks(17).new
    items.put([(30, "tercera"), (17, "primera")], active=30)
    assert items.items.item(1).text() == "primera"
    assert not items.marks(17).new


def test_mark_a_nonexistent_conversation_does_nothing(items: ConversationList) -> None:
    items.put([(30, "tercera")], active=30)
    assert items.set_mark(99) is False
    items.uncheck(99)
    assert items.marks(30) == Marks(private=False, new=False)
    assert items.marks(99) is None


def test_choose_by_id_selects_row_and_notifies(qtbot: QtBot, items: ConversationList) -> None:
    items.put([(30, "tercera"), (17, "primera")], active=30)

    with qtbot.waitSignal(items.selected, timeout=1000) as captured:
        assert items.choose(17) is True

    assert captured.args == [17]
    assert items.active_conversation() == 17


def test_choose_an_id_that_does_not_exist_changes_nothing(qtbot: QtBot, items: ConversationList) -> None:
    items.put([(30, "tercera")], active=30)
    with qtbot.assertNotEmitted(items.selected):
        assert items.choose(99) is False
    assert items.active_conversation() == 30


def test_choose_already_active_does_not_reemit(qtbot: QtBot, items: ConversationList) -> None:
    items.put([(30, "tercera"), (17, "primera")], active=17)
    with qtbot.assertNotEmitted(items.selected):
        assert items.choose(17) is True


def test_blocked_says_yes_if_turn_in_progress(items: ConversationList) -> None:
    assert items.blocked is False
    items.block_it(True)
    assert items.blocked is True
    items.block_it(False)
    assert items.blocked is False


def test_set_render_private_lock_icon(items: ConversationList) -> None:
    items.put([(1, "abierta"), (2, "íntima")], active=1, private_items=frozenset({2}))

    assert items.marks(1) == Marks(private=False, new=False)
    assert items.marks(2) == Marks(private=True, new=False)
    assert items.titles() == ["abierta", "íntima"]

    items.set_mark(2)
    assert items.marks(2) == Marks(private=True, new=True)
    assert items.titles() == ["abierta", "íntima"]


def test_private_button_stays_active_on_conversation(items: ConversationList) -> None:
    items.put([(1, "abierta"), (2, "íntima")], active=2, private_items=frozenset({2}))
    assert items.private_button.isChecked()

    items.put([(1, "abierta"), (2, "íntima")], active=1, private_items=frozenset({2}))
    assert not items.private_button.isChecked()


def test_set_non_private_marks_none(items: ConversationList) -> None:
    items.put([(1, "abierta"), (2, "íntima")], active=2)

    assert items.items.item(1).text() == "íntima"
    assert not items.marks(2).private
    assert not items.private_button.isChecked()


def test_mark_private_requests_confirmation_and_notifies_with_id(
    qtbot: QtBot, items: ConversationList, monkeypatch: pytest.MonkeyPatch
) -> None:
    items.put([(30, "tercera"), (17, "primera")], active=17)

    monkeypatch.setattr(items, "_confirm_private", lambda _title: False)
    with qtbot.assertNotEmitted(items.requested_private):
        items.private_button.click()
    assert not items.private_button.isChecked(), "cancelar devuelve el boton a donde estaba"

    monkeypatch.setattr(items, "_confirm_private", lambda _title: True)
    with qtbot.waitSignal(items.requested_private, timeout=1000) as captured:
        items.private_button.click()
    assert captured.args == [17, True]


def test_uncheck_private_asks_nothing(qtbot: QtBot, items: ConversationList, monkeypatch: pytest.MonkeyPatch) -> None:
    items.put([(17, "primera")], active=17, private_items=frozenset({17}))
    assert items.private_button.isChecked()
    monkeypatch.setattr(items, "_confirm_private", lambda _title: False)

    with qtbot.waitSignal(items.requested_private, timeout=1000) as captured:
        items.private_button.click()

    assert captured.args == [17, False]


def test_private_button_requires_lock_and_selection(items: ConversationList) -> None:
    assert not items.private_button.isEnabled(), "arranca desactivado, sin conversaciones"

    items.put([(1, "una")], active=1)
    assert items.private_button.isEnabled()

    items.block_it(True)
    assert not items.private_button.isEnabled()
    items.block_it(False)
    assert items.private_button.isEnabled()

    items.put([], active=None)
    assert not items.private_button.isEnabled()


def test_the_private_dialog_explains_what_happens_to_fragments(
    items: ConversationList,
) -> None:
    title = "<b>plan</b> de fuga & cia"

    dialog = items._private_dialog(title)

    assert dialog.text() == PRIVATE_TEXT.format(title=title)
    assert "salen del índice" in dialog.text()
    assert title in dialog.text(), "el titulo debe aparecer literal, etiquetas incluidas"
    assert dialog.textFormat() == Qt.TextFormat.PlainText
    assert dialog.icon() == QMessageBox.Icon.Warning
    assert dialog.defaultButton() == dialog.button(QMessageBox.StandardButton.No)
    assert dialog.button(QMessageBox.StandardButton.Yes).text() == "Marcar"
    assert dialog.button(QMessageBox.StandardButton.No).text() == "Cancelar"


def test_request_private_without_conversation_does_not_notify(qtbot: QtBot, items: ConversationList) -> None:
    with qtbot.assertNotEmitted(items.requested_private):
        items.request_private(True)
    assert not items.private_button.isChecked()


def test_private_button_has_accessible_name(items: ConversationList) -> None:
    assert items.private_button.accessibleName() == "Conversación privada"


NOW = datetime(2026, 9, 25, 10, 0, tzinfo=ZoneInfo("Europe/Madrid"))


def _rows() -> list[ConversationRow]:
    return [
        ConversationRow(4, "de agosto", datetime(2026, 8, 10, 12, 0, tzinfo=UTC)),
        ConversationRow(2, "de hoy temprano", NOW.replace(hour=8)),
        ConversationRow(3, "de ayer", NOW - timedelta(days=1)),
        ConversationRow(1, "de hoy", NOW.replace(hour=9)),
    ]


def _grouped(items: ConversationList, active: int | None = 1, private_items: frozenset[int] = frozenset()) -> None:
    items.put_grouped(_rows(), active, private_items, now=NOW)


def _row_of(items: ConversationList, conv_id: int) -> int:
    for row in range(items.items.count()):
        if items.items.item(row).data(ID_ROLE) == conv_id:
            return row
    raise AssertionError(f"no esta la fila de {conv_id}")


def test_sets_grouped_renders_headers_and_orders_by_activity(
    items: ConversationList,
) -> None:
    _grouped(items)

    assert items.headers() == ["Hoy", "Ayer", "Agosto"]
    assert items.titles() == ["de hoy", "de hoy temprano", "de ayer", "de agosto"]
    assert items.ids() == [1, 2, 3, 4]
    header = items.items.item(0)
    assert header.text() == "HOY"
    assert header.flags() == Qt.ItemFlag.NoItemFlags
    assert header.sizeHint().height() == HEADER_HEIGHT == 30
    assert header.font().pointSizeF() == 8.0
    assert header.font().weight() == QFont.Weight.DemiBold
    assert [items.items.item(f).text() for f in range(items.items.count())] == [
        "HOY",
        "de hoy",
        "de hoy temprano",
        "AYER",
        "de ayer",
        "AGOSTO",
        "de agosto",
    ]
    assert items.active_conversation() == 1


def test_sets_grouped_now_uses_local_time(items: ConversationList) -> None:
    noon = conversation_list.now_local().replace(hour=12, minute=0, second=0, microsecond=0)
    recent = ConversationRow(1, "reciente", noon)

    items.put_grouped([recent], 1)

    assert items.headers() == ["Hoy"]


def test_arrows_skip_the_headers(qtbot: QtBot, items: ConversationList) -> None:
    _grouped(items, active=2)
    items.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    items.show()
    items.items.setFocus()

    with qtbot.waitSignal(items.selected, timeout=1000) as captured:
        qtbot.keyClick(items.items, Qt.Key.Key_Down)

    assert captured.args == [3]
    assert items.active_conversation() == 3


def test_a_header_is_not_a_conversation(qtbot: QtBot, items: ConversationList) -> None:
    _grouped(items)

    with qtbot.assertNotEmitted(items.selected):
        items.items.setCurrentRow(0)

    assert items.active_conversation() is None
    assert not items.delete_button.isEnabled()
    assert not items.private_button.isEnabled()


def test_marks_are_row_data_and_title_is_only_the_title(
    items: ConversationList,
) -> None:
    _grouped(items, private_items=frozenset({2, 3}))
    items.set_mark(2)

    assert items.marks(1) == Marks(private=False, new=False)
    assert items.marks(2) == Marks(private=True, new=True)
    assert items.marks(3) == Marks(private=True, new=False)
    element = items.items.item(_row_of(items, 2))
    assert element.text() == "de hoy temprano"
    assert _read_text(element.toolTip()) == "de hoy temprano"
    assert not element.icon().isNull()
    assert items.items.item(_row_of(items, 1)).icon().isNull()


def _read_text(tooltip: str) -> str:
    return QTextDocumentFragment.fromHtml(tooltip).toPlainText()


TITLES_WITH_LABELS = [
    "compara a < b y c > d en python",
    "por que <script> no va",
    '<img src="//servidor/recurso/x.png"> una foto',
]


def _without_live_tags(tooltip: str) -> bool:
    return not any(alive in tooltip.lower() for alive in ("<img", "<script", "<b "))


@pytest.mark.parametrize("title", TITLES_WITH_LABELS)
def test_row_tooltip_is_plain_text(items: ConversationList, title: str) -> None:
    items.put_grouped([ConversationRow(1, title, NOW)], 1, now=NOW)

    element = items.items.item(_row_of(items, 1))

    assert element.text() == title
    assert _read_text(element.toolTip()) == title
    assert _without_live_tags(element.toolTip())


@pytest.mark.parametrize("title", TITLES_WITH_LABELS)
def test_rename_sets_tooltip_to_plain_text(items: ConversationList, title: str) -> None:
    _grouped(items)

    items.rename(3, title)

    tooltip = items.items.item(_row_of(items, 3)).toolTip()
    assert _read_text(tooltip) == title
    assert _without_live_tags(tooltip)


def test_the_delegate_sets_the_marks_to_the_right(items: ConversationList) -> None:
    _grouped(items, private_items=frozenset({1}))
    option = QStyleOptionViewItem()
    index = items.items.model().index(_row_of(items, 1), 0)

    items.items.itemDelegate().initStyleOption(option, index)  # type: ignore[attr-defined]

    assert option.decorationPosition == QStyleOptionViewItem.Position.Right


def _has_color(icon: QIcon, what: Callable[[QColor], bool], mode: QIcon.Mode = QIcon.Mode.Normal) -> bool:
    image = icon.pixmap(QSize(2 * MARK_SIDE + 4, MARK_SIDE), mode).toImage()
    return any(what(image.pixelColor(x, y)) for x in range(image.width()) for y in range(image.height()))


def _red(color: QColor) -> bool:
    return color.alpha() > 128 and color.red() > 200 and color.green() < 80 and color.blue() < 80


def _green(color: QColor) -> bool:
    return color.alpha() > 128 and color.green() > 200 and color.red() < 80 and color.blue() < 80


def _blue(color: QColor) -> bool:
    return color.alpha() > 128 and color.blue() > 200 and color.red() < 80 and color.green() < 80


def test_brand_colors_are_set_by_the_theme(qtbot: QtBot, items: ConversationList) -> None:
    _grouped(items, private_items=frozenset({1}))
    items.set_mark(1)
    items.items.setStyleSheet("ConversationListView { qproperty-markColor: #ff0000; qproperty-newColor: #00ff00; }")
    items.items.ensurePolished()

    def icon() -> QIcon:
        return items.items.item(_row_of(items, 1)).icon()

    qtbot.waitUntil(lambda: _has_color(icon(), _red), timeout=1000)
    assert _has_color(icon(), _green)


def test_over_chosen_row_marks_take_text_color(qtbot: QtBot, items: ConversationList) -> None:
    _grouped(items, private_items=frozenset({1}))
    items.set_mark(1)
    items.items.setStyleSheet(
        "ConversationListView { qproperty-markColor: #0000ff; qproperty-newColor: #00ff00;"
        " qproperty-chosenMarkColor: #ff0000; }"
    )
    items.items.ensurePolished()

    def icon() -> QIcon:
        return items.items.item(_row_of(items, 1)).icon()

    chosen = QIcon.Mode.Selected
    qtbot.waitUntil(lambda: _has_color(icon(), _red, chosen), timeout=1000)
    assert not _has_color(icon(), _green, chosen), "el punto tambien, del color del texto"
    assert not _has_color(icon(), _blue, chosen)
    assert _has_color(icon(), _blue)
    assert _has_color(icon(), _green)
    assert not _has_color(icon(), _red)


def test_the_brand_drawings_are_from_the_list(
    qtbot: QtBot, items: ConversationList, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert not hasattr(conversation_list._marks_drawing, "cache_info")
    _grouped(items, private_items=frozenset({1}))
    drawn: list[Marks] = []
    original = conversation_list._marks_drawing

    def spy(marks: Marks, mark: str, new: str, chosen: str) -> QIcon:
        drawn.append(marks)
        return original(marks, mark, new, chosen)

    monkeypatch.setattr(conversation_list, "_marks_drawing", spy)
    items.items._drawings.clear()

    items.items.render_marks()
    items.items.render_marks()

    assert drawn == [Marks(private=True, new=False)]
    items.items.setProperty("markColor", QColor("#0000ff"))
    assert items.items._drawings == {}
    qtbot.waitUntil(lambda: _has_color(items.items.item(_row_of(items, 1)).icon(), _blue), timeout=1000)


def test_title_is_trimmed_on_the_right(items: ConversationList) -> None:
    assert items.items.textElideMode() == Qt.TextElideMode.ElideRight


def test_no_conversations_have_an_empty_state(qtbot: QtBot, items: ConversationList) -> None:
    items.put([], active=None)

    assert items.stack.currentWidget() is items.empty
    assert items.empty_text.text() == "Aún no hay conversaciones"
    assert items.empty_new_button.text() == "Nueva conversación"
    with qtbot.waitSignal(items.new_requested, timeout=1000):
        items.empty_new_button.click()

    _grouped(items)
    assert items.stack.currentWidget() is items.items


def test_above_is_name_and_icon_of_new(items: ConversationList) -> None:
    assert items.mark.text() == "Proyecto Y"
    assert isinstance(items.new_button, IconButton)
    assert items.new_button.toolTip() == "Nueva conversación (Ctrl+N)"
    assert items.new_button.accessibleName() == "Nueva conversación"


def _texts(menu: QMenu) -> list[str]:
    return ["-" if action.isSeparator() else action.text() for action in menu.actions()]


def test_the_menu_of_a_row_offers_private_and_delete(items: ConversationList) -> None:
    _grouped(items, private_items=frozenset({2}))

    menu = items.menu_of(1)
    assert menu is not None
    assert _texts(menu) == ["Hacer privada", "-", "Borrar"]
    private = items.menu_of(2)
    assert private is not None
    assert _texts(private) == ["Hacer normal", "-", "Borrar"]


def _action(items: ConversationList, conv_id: int, text: str) -> QAction:
    menu = items.menu_of(conv_id)
    assert menu is not None
    (action,) = [a for a in menu.actions() if a.text() == text]
    return action


def test_delete_from_menu_asks_always(qtbot: QtBot, items: ConversationList, monkeypatch: pytest.MonkeyPatch) -> None:
    _grouped(items, active=1)
    asked: list[str] = []

    def _not(title: str) -> bool:
        asked.append(title)
        return False

    monkeypatch.setattr(items, "_confirm_deletion", _not)
    with qtbot.assertNotEmitted(items.requested_deletion):
        _action(items, 3, "Borrar").trigger()
    assert asked == ["de ayer"]

    monkeypatch.setattr(items, "_confirm_deletion", lambda _title: True)
    with qtbot.waitSignal(items.requested_deletion, timeout=1000) as captured:
        _action(items, 3, "Borrar").trigger()
    assert captured.args == [3]


def test_make_private_from_menu_ask_and_make_normal_does_not(
    qtbot: QtBot, items: ConversationList, monkeypatch: pytest.MonkeyPatch
) -> None:
    _grouped(items, active=1, private_items=frozenset({4}))
    asked: list[str] = []

    def _if(title: str) -> bool:
        asked.append(title)
        return True

    monkeypatch.setattr(items, "_confirm_private", _if)
    with qtbot.waitSignal(items.requested_private, timeout=1000) as captured:
        _action(items, 3, "Hacer privada").trigger()
    assert captured.args == [3, True]
    assert asked == ["de ayer"]

    with qtbot.waitSignal(items.requested_private, timeout=1000) as normal:
        _action(items, 4, "Hacer normal").trigger()
    assert normal.args == [4, False]
    assert asked == ["de ayer"], "desmarcar no pregunta"


def test_make_private_from_menu_cancelled_does_not_notify(
    qtbot: QtBot, items: ConversationList, monkeypatch: pytest.MonkeyPatch
) -> None:
    _grouped(items, active=1)
    monkeypatch.setattr(items, "_confirm_private", lambda _title: False)

    with qtbot.assertNotEmitted(items.requested_private):
        _action(items, 3, "Hacer privada").trigger()


def test_during_the_turn_no_menu_exists(items: ConversationList) -> None:
    _grouped(items)
    items.block_it(True)

    assert items.menu_of(1) is None
    items.block_it(False)
    assert items.menu_of(1) is not None
    assert items.menu_of(99) is None


def test_right_click_opens_menu_over_row_not_header(items: ConversationList, monkeypatch: pytest.MonkeyPatch) -> None:
    _grouped(items)
    opened: list[list[str]] = []

    def _exec(conversation_actions: list[QAction], *_rest: object) -> None:
        opened.append([a.text() for a in conversation_actions if not a.isSeparator()])

    monkeypatch.setattr(QMenu, "exec", staticmethod(_exec))
    items.items.resize(260, 400)
    items.items.doItemsLayout()

    items._on_request_menu(items.items.visualItemRect(items.items.item(0)).center())
    assert opened == []

    items._on_request_menu(items.items.visualItemRect(items.items.item(1)).center())
    assert opened == [["Hacer privada", "Borrar"]]


def test_rename_changes_row_at_its_place(items: ConversationList) -> None:
    _grouped(items)

    items.rename(3, "ayer, con nombre")

    assert items.titles() == ["de hoy", "de hoy temprano", "ayer, con nombre", "de agosto"]
    assert _read_text(items.items.item(_row_of(items, 3)).toolTip()) == "ayer, con nombre"
    items.rename(99, "no esta")
    assert items.ids() == [1, 2, 3, 4]


def test_the_actions_of_the_opened_are_the_lock_and_the_trash_can(
    items: ConversationList,
) -> None:
    buttons = items.conversation_actions.findChildren(IconButton)

    assert items.private_button in buttons
    assert items.delete_button in buttons
    assert items.private_button.isCheckable()
    assert items.private_button.accessibleName() == "Conversación privada"
    assert items.delete_button.accessibleName() == "Borrar conversación"


def test_marks_have_a_screen_scaled_drawn_image(items: ConversationList) -> None:
    _grouped(items, private_items=frozenset({1}))

    icon = items.items.item(_row_of(items, 1)).icon()

    assert len(icon.availableSizes()) == len(icons.DPRS)


def test_no_known_zone_groups_use_current_scroll(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(conversation_list, "system_zone", lambda: "Nada/Inventada")
    conversation_list._local_zone.cache_clear()
    try:
        now = conversation_list.now_local()
    finally:
        conversation_list._local_zone.cache_clear()

    assert now.tzinfo is not None
    assert now.utcoffset() == datetime.now().astimezone().utcoffset()


def _bay(items: ConversationList) -> None:
    items.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    items.resize(260, 400)
    items.show()
    items.items.doItemsLayout()


def _center(items: ConversationList, conv_id: int) -> QPoint:
    return items.items.visualItemRect(items.items.item(_row_of(items, conv_id))).center()


def test_right_button_does_not_select_row_and_opens_menu(
    qtbot: QtBot, items: ConversationList, monkeypatch: pytest.MonkeyPatch
) -> None:
    _grouped(items, active=1, private_items=frozenset({3}))
    _bay(items)
    opened: list[list[str]] = []

    def _exec(conversation_actions: list[QAction], *_rest: object) -> None:
        opened.append([a.text() for a in conversation_actions if not a.isSeparator()])

    monkeypatch.setattr(QMenu, "exec", staticmethod(_exec))
    view = items.items.viewport()
    window = items.windowHandle()
    assert window is not None
    clicked = _center(items, 3)
    another = _center(items, 4)
    right, nothing = Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier

    with qtbot.assertNotEmitted(items.selected):
        QTest.mousePress(window, right, nothing, view.mapTo(items, clicked))
        QTest.mouseMove(window, view.mapTo(items, another))
        QTest.mouseRelease(window, right, nothing, view.mapTo(items, another))

    assert items.active_conversation() == 1
    assert opened == [["Hacer normal", "Borrar"]], "el menu de la fila pulsada (privada)"
    with qtbot.waitSignal(items.selected, timeout=1000) as captured:
        QTest.mouseClick(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, clicked)
    assert captured.args == [3]


@pytest.mark.parametrize(
    ("key", "since", "until"),
    [
        (Qt.Key.Key_Home, 4, 1),
        (Qt.Key.Key_PageUp, 4, 1),
        (Qt.Key.Key_End, 1, 4),
        (Qt.Key.Key_PageDown, 1, 4),
    ],
    ids=["Inicio", "RePag", "Fin", "AvPag"],
)
def test_start_end_and_pages_fall_into_a_conversation(
    qtbot: QtBot, items: ConversationList, key: Qt.Key, since: int, until: int
) -> None:
    _grouped(items, active=since)
    _bay(items)
    items.items.setFocus()

    with qtbot.waitSignal(items.selected, timeout=1000) as captured:
        qtbot.keyClick(items.items, key)

    assert captured.args == [until]


A = QAbstractItemView.CursorAction


@pytest.mark.parametrize(
    ("action", "falls_into", "wait_time"),
    [
        (A.MoveHome, 0, 1),
        (A.MovePageUp, 0, 1),
        (A.MovePageUp, 3, 2),
        (A.MovePageDown, 3, 4),
        (A.MovePageDown, 5, 6),
        (A.MoveEnd, 5, 4),
    ],
    ids=["Inicio", "RePag-arriba", "RePag", "AvPag", "AvPag-2", "Fin"],
)
def test_move_cursor_to_header_falls_into_nearest_conversation(
    items: ConversationList,
    monkeypatch: pytest.MonkeyPatch,
    action: QAbstractItemView.CursorAction,
    falls_into: int,
    wait_time: int,
) -> None:
    _grouped(items)
    monkeypatch.setattr(QListWidget, "moveCursor", lambda view, _action, _mods: view.model().index(falls_into, 0))

    index = items.items.moveCursor(action, Qt.KeyboardModifier.NoModifier)

    assert index.row() == wait_time


def test_mark_a_row_that_is_not_yet_rendered_when_it_arrives(items: ConversationList) -> None:
    items.put([(30, "tercera")], active=30)

    assert items.set_mark(17) is False, "no se ha pintado: la fila no esta"

    items.put([(30, "tercera"), (17, "nueva")], active=30)
    assert items.marks(17) == Marks(private=False, new=True)
    items.set_mark(99)
    items.put([(30, "tercera"), (17, "nueva")], active=30)
    items.put([(30, "tercera"), (17, "nueva"), (99, "tarde")], active=30)
    assert items.marks(99) == Marks(private=False, new=False)


def test_the_chosen_row_from_a_shutdown_list_is_rendered_as_chosen(
    items: ConversationList,
) -> None:
    items.items.setStyleSheet(
        "ConversationListView { qproperty-markColor: #0000ff; qproperty-newColor: #00ff00;"
        " qproperty-chosenMarkColor: #ff0000; }"
    )
    items.put([(1, "una"), (2, "la elegida")], active=2, private_items=frozenset({1, 2}))
    items.resize(260, 200)
    items.items.ensurePolished()
    items.items.render_marks()
    items.block_it(True)
    items.items.doItemsLayout()

    image = items.items.viewport().grab().toImage()

    def colors(conv_id: int) -> set[str]:
        rect = items.items.visualItemRect(items.items.item(_row_of(items, conv_id)))
        seen = set()
        for x in range(rect.left(), rect.right()):
            for y in range(rect.top(), rect.bottom()):
                color = image.pixelColor(x, y)
                if _red(color):
                    seen.add("rojo")
                if _blue(color):
                    seen.add("azul")
        return seen

    assert colors(2) == {"rojo"}, "la elegida, con su dibujo de elegida"
    assert "rojo" not in colors(1), "las demas, apagadas como siempre"
