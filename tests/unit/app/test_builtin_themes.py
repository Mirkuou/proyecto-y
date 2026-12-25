import re
from collections.abc import Callable
from pathlib import Path

import pytest
from pygments.styles import get_all_styles
from PySide6.QtGui import QColor, QIcon, QPalette
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QMainWindow,
    QMenu,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from pytestqt.qtbot import QtBot

from proyecto_y.app import theme_properties
from proyecto_y.app.chat_view import ChatView
from proyecto_y.app.conversation_list import ConversationList, ConversationListView
from proyecto_y.app.icons import IconButton
from proyecto_y.app.status_line import StatusLine
from proyecto_y.app.theme import (
    ImageCopies,
    ThemeManager,
    builtin_themes,
    review_properties,
    review_urls,
)
from proyecto_y.appearance import Mode, Variant, discover, read_qss
from unit.app.theme_helpers import sample_manager

_RULE = re.compile(r"([^{}]+)\{([^{}]*)\}")
_COMMENT = re.compile(r"/\*.*?\*/", re.S)
_QPROPERTY = re.compile(r"qproperty-([A-Za-z_]\w*)")


def rules(text: str) -> dict[str, dict[str, str]]:
    output: dict[str, dict[str, str]] = {}
    for selector, body in _RULE.findall(_COMMENT.sub("", text)):
        declarations = output.setdefault(" ".join(selector.split()), {})
        for chunk in body.split(";"):
            if ":" in chunk:
                name, _, value = chunk.partition(":")
                declarations[name.strip()] = value.strip().strip('"')
    return output


def luminance(hex_color: str) -> float:
    def linear(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5))
    return 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b)


def contrast(one: str, other: str) -> float:
    light, dark = sorted((luminance(one), luminance(other)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


NORMAL, DIMMED = "normal", "atenuado"
COUPLES = [
    ("QWidget", "color", "QMainWindow, QDialog", "background", NORMAL),
    ("ChatView", "color", "ChatView", "background", NORMAL),
    ("ChatView", "color", "ChatView", "qproperty-userBackground", NORMAL),
    ("ChatView", "color", "ChatView", "qproperty-codeBackground", NORMAL),
    ("ChatView", "color", "ChatView", "qproperty-inlineCodeBackground", NORMAL),
    ("ChatView", "color", "ChatView", "qproperty-tableHeaderBackground", NORMAL),
    ("ChatView", "selection-color", "ChatView", "selection-background-color", NORMAL),
    ("ChatView", "qproperty-link", "ChatView", "background", NORMAL),
    ("ChatView", "qproperty-link", "ChatView", "qproperty-userBackground", NORMAL),
    ("ChatView", "qproperty-errorColor", "ChatView", "background", NORMAL),
    ("ChatView", "qproperty-dimmedText", "ChatView", "background", DIMMED),
    ("ChatView", "qproperty-dimmedText", "ChatView", "qproperty-userBackground", DIMMED),
    ("ChatView", "placeholder-text-color", "ChatView", "background", DIMMED),
    ("#brand", "color", "#sidebar", "background", NORMAL),
    ("ConversationListView::item", "color", "#sidebar", "background", NORMAL),
    ("ConversationListView::item", "color", "ConversationListView::item:hover", "background", NORMAL),
    (
        "ConversationListView::item:selected",
        "color",
        "ConversationListView::item:selected",
        "background",
        NORMAL,
    ),
    ("ConversationListView::item:disabled", "color", "#sidebar", "background", DIMMED),
    (
        "ConversationListView",
        "qproperty-chosenMarkColor",
        "ConversationListView::item:selected",
        "background",
        NORMAL,
    ),
    ("#emptyConversations", "color", "#sidebar", "background", DIMMED),
    ("QPushButton#emptyNewButton", "color", "QPushButton#emptyNewButton", "background", NORMAL),
    ("QPushButton#noticeButton", "color", "QPushButton#noticeButton", "background", NORMAL),
    ("QPushButton#noticeButton", "color", "QPushButton#noticeButton:hover", "background", NORMAL),
    ("QPushButton#noticeButton", "color", "QPushButton#noticeButton:pressed", "background", NORMAL),
    ("#conversationTitle", "color", "#chatHeader", "background", NORMAL),
    (
        "QLabel#notice, QLabel#voiceNotice, QLabel#themeNotice",
        "color",
        "QLabel#notice, QLabel#voiceNotice, QLabel#themeNotice",
        "background",
        NORMAL,
    ),
    ("StatusLine", "color", "#chatPanel", "background", DIMMED),
    ("#box", "color", "#composer", "background", NORMAL),
    ("#box", "placeholder-text-color", "#composer", "background", DIMMED),
    (
        "QToolButton#providerChip, QToolButton#think",
        "color",
        "QToolButton#providerChip, QToolButton#think",
        "background",
        NORMAL,
    ),
    ("QToolButton#think:checked", "color", "QToolButton#think:checked", "background", NORMAL),
    ("QMenu", "color", "QMenu", "background", NORMAL),
    ("QMenu::item:selected", "color", "QMenu::item:selected", "background", NORMAL),
    ("QToolTip", "color", "QToolTip", "background", NORMAL),
]
MINIMUMS = {
    "sobrio": {NORMAL: 4.5, DIMMED: 4.5},
    "alto-contraste": {NORMAL: 7.0, DIMMED: 7.0},
}
THEMES = ("sobrio", "alto-contraste")
_HEX_COLOR = re.compile(r"#[0-9a-fA-F]{6}")


def _text(theme: str, variant: Variant) -> str:
    return read_qss(builtin_themes() / theme / f"{variant}.qss")


def _base() -> str:
    return read_qss(builtin_themes() / "base.qss")


def _color(declared_items: dict[str, dict[str, str]], selector: str, property_: str) -> str:
    assert selector in declared_items, f"falta la regla {selector!r}"
    assert property_ in declared_items[selector], f"falta {property_} en {selector!r}"
    value = declared_items[selector][property_]
    assert _HEX_COLOR.fullmatch(value), f"{selector} {{ {property_} }} no es #rrggbb: {value!r}"
    return value


@pytest.mark.parametrize("couple", COUPLES, ids=lambda p: f"{p[0]}.{p[1]}/{p[2]}.{p[3]}")
@pytest.mark.parametrize("variant", list(Variant), ids=str)
@pytest.mark.parametrize("theme", THEMES)
def test_the_contrast_of_each_pair_reaches_its_minimum(
    theme: str, variant: Variant, couple: tuple[str, str, str, str, str]
) -> None:
    declared_items = rules(_text(theme, variant))
    selected_text, prop_text, selected_background, prop_background, category = couple

    measured = contrast(
        _color(declared_items, selected_text, prop_text), _color(declared_items, selected_background, prop_background)
    )

    assert measured >= MINIMUMS[theme][category], f"{measured:.2f}:1"


@pytest.fixture
def new(tmp_path: Path, managers: list[ThemeManager]) -> Callable[[], ThemeManager]:
    def do() -> ThemeManager:
        manager = sample_manager(tmp_path)
        managers.append(manager)
        return manager

    return do


def _window(qtbot: QtBot) -> QMainWindow:
    window = QMainWindow()
    qtbot.addWidget(window)
    center = QWidget()
    window.setCentralWidget(center)
    layer = QVBoxLayout(center)

    def named(widget: QWidget, name: str) -> QWidget:
        widget.setObjectName(name)
        layer.addWidget(widget)
        return widget

    chip = IconButton("cpu", "Proveedor", flat=False, with_arrow=True)
    think = IconButton("lightbulb", "Pensar", flat=False)
    think.setCheckable(True)
    send = IconButton("arrow-up", "Enviar", flat=False)
    named(chip, "providerChip")
    named(think, "pensar")
    named(send, "enviar")
    layer.addWidget(IconButton("settings", "Ajustes"))
    layer.addWidget(ChatView())
    layer.addWidget(StatusLine())
    layer.addWidget(ConversationListView())
    named(QPlainTextEdit(), "caja")
    composer = named(QFrame(), "compositor")
    named(QProgressBar(), "nivel")
    for name in ("sidebar", "sidebarFooter", "chatPanel", "chatHeader"):
        named(QFrame(), name)
    for name in (
        "marca",
        "emptyConversations",
        "conversationTitle",
        "aviso",
        "voiceNotice",
        "themeNotice",
    ):
        named(QLabel(name), name)
    named(QPushButton("Nueva conversación"), "emptyNewButton")
    named(QPushButton("Crear proveedores.toml desde el ejemplo"), "noticeButton")
    layer.addWidget(QSplitter())
    menu = QMenu(window)
    menu.addAction("Borrar")
    for widget in (window, *window.findChildren(QWidget), menu):
        widget.ensurePolished()
    send.setProperty("estado", "parar")
    composer.setProperty("foco", True)
    for widget in (send, composer):
        widget.style().unpolish(widget)
        widget.style().polish(widget)
    return window


@pytest.mark.parametrize("mode", [Mode.LIGHT, Mode.DARK], ids=str)
@pytest.mark.parametrize("theme", THEMES)
def test_each_variant_applies_without_notices(
    new: Callable[[], ThemeManager], qtbot: QtBot, theme: str, mode: Mode
) -> None:
    _window(qtbot)
    manager = new()
    manager.rediscover()
    assert manager.notices() == []

    manager.use(theme, mode)

    assert manager.notices() == []
    assert getattr(manager.active(), "id", None) == theme
    assert manager.variant() is Variant(mode.value)


def _opaque_over(color: QColor, background: str) -> str:
    underneath = QColor(background)
    alpha = color.alphaF()
    mix = [
        round(alpha * above + (1 - alpha) * below)
        for above, below in (
            (color.red(), underneath.red()),
            (color.green(), underneath.green()),
            (color.blue(), underneath.blue()),
        )
    ]
    return QColor(*mix).name()


@pytest.mark.parametrize("mode", [Mode.LIGHT, Mode.DARK], ids=str)
@pytest.mark.parametrize("theme", THEMES)
def test_marks_of_the_chosen_row_are_visible_over_its_background(
    new: Callable[[], ThemeManager], qtbot: QtBot, theme: str, mode: Mode
) -> None:
    bar = ConversationList()
    qtbot.addWidget(bar)
    bar.put([(1, "privada")], active=1, private_items=frozenset({1}))
    manager = new()
    manager.rediscover()

    manager.use(theme, mode)
    bar.items.ensurePolished()
    bar.items.render_marks()

    assert manager.notices() == []
    background = _color(
        rules(_text(theme, Variant(mode.value))),
        "ConversationListView::item:selected",
        "background",
    )
    icon = bar.items.item(0).icon()
    image = icon.pixmap(icon.availableSizes()[0], QIcon.Mode.Selected).toImage()
    pixels = [image.pixelColor(x, y) for x in range(image.width()) for y in range(image.height())]
    lock = max(pixels, key=lambda color: color.alpha())
    assert lock.alpha() > 200

    assert contrast(_opaque_over(lock, background), background) >= 3.0


@pytest.mark.parametrize("mode", [Mode.LIGHT, Mode.DARK], ids=str)
@pytest.mark.parametrize("theme", THEMES)
def test_the_chat_empty_help_text_takes_the_theme_color(
    new: Callable[[], ThemeManager], qtbot: QtBot, theme: str, mode: Mode
) -> None:
    view = ChatView()
    qtbot.addWidget(view)
    manager = new()
    manager.rediscover()

    manager.use(theme, mode)
    view.ensurePolished()

    assert manager.notices() == []
    expected = _color(rules(_text(theme, Variant(mode.value))), "ChatView", "placeholder-text-color")
    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        assert view.palette().color(group, QPalette.ColorRole.PlaceholderText).name(
            QColor.NameFormat.HexArgb
        ) == "#ff" + expected.removeprefix("#")


@pytest.mark.parametrize("mode", [Mode.LIGHT, Mode.DARK], ids=str)
@pytest.mark.parametrize("theme", THEMES)
def test_with_composer_shutdown_help_text_attenuates_like_chip(
    new: Callable[[], ThemeManager], qtbot: QtBot, theme: str, mode: Mode
) -> None:
    box = QPlainTextEdit()
    box.setObjectName("box")
    qtbot.addWidget(box)
    manager = new()
    manager.rediscover()

    manager.use(theme, mode)
    box.ensurePolished()

    assert manager.notices() == []
    declared_items = rules(_text(theme, Variant(mode.value)))
    is_off = _color(declared_items, "QToolButton#providerChip:disabled, QToolButton#think:disabled", "color")
    assert _color(declared_items, "#box:disabled", "placeholder-text-color") == is_off
    palette = box.palette()
    marker = QPalette.ColorRole.PlaceholderText
    assert palette.color(QPalette.ColorGroup.Disabled, marker).name() == is_off
    assert palette.color(QPalette.ColorGroup.Active, marker).name() == _color(
        declared_items, "#box", "placeholder-text-color"
    )


@pytest.mark.parametrize("variant", list(Variant), ids=str)
@pytest.mark.parametrize("theme", THEMES)
def test_the_notice_button_is_styled_whole(theme: str, variant: Variant) -> None:
    declared_items = rules(_text(theme, variant))
    button = "QPushButton#noticeButton"

    for property_ in ("color", "background", "border-color"):
        _color(declared_items, button, property_)
    for state, property_ in (
        (":hover", "background"),
        (":pressed", "background"),
        (":disabled", "color"),
        (":focus", "border-color"),
    ):
        _color(declared_items, button + state, property_)
    assert "border-radius" in rules(_base())[button]


@pytest.mark.parametrize("mode", [Mode.LIGHT, Mode.DARK], ids=str)
@pytest.mark.parametrize("theme", THEMES)
def test_the_notice_button_renders_with_the_theme(
    new: Callable[[], ThemeManager], qtbot: QtBot, theme: str, mode: Mode
) -> None:
    panel = QWidget()
    qtbot.addWidget(panel)
    layer = QVBoxLayout(panel)
    button = QPushButton("Crear proveedores.toml desde el ejemplo")
    button.setObjectName("noticeButton")
    layer.addWidget(button)
    manager = new()
    manager.rediscover()

    manager.use(theme, mode)
    button.ensurePolished()
    button.resize(button.sizeHint())

    assert manager.notices() == []
    declared_items = rules(_text(theme, Variant(mode.value)))
    image = button.grab().toImage()
    middle = image.height() // 2
    assert image.pixelColor(image.width() // 2, 0).name() == _color(
        declared_items, "QPushButton#noticeButton", "border-color"
    )
    assert image.pixelColor(5, middle).name() == _color(declared_items, "QPushButton#noticeButton", "background")


@pytest.mark.parametrize("mode", [Mode.LIGHT, Mode.DARK], ids=str)
@pytest.mark.parametrize("theme", THEMES)
def test_during_a_turn_the_chosen_row_preserves_its_contrast(
    new: Callable[[], ThemeManager], qtbot: QtBot, theme: str, mode: Mode
) -> None:
    bar = ConversationList()
    qtbot.addWidget(bar)
    bar.put([(1, "otra"), (2, "la elegida")], active=2, private_items=frozenset({2}))
    bar.resize(260, 200)
    manager = new()
    manager.rediscover()
    manager.use(theme, mode)
    bar.items.ensurePolished()
    bar.items.render_marks()
    bar.block_it(True)
    bar.items.doItemsLayout()
    assert manager.notices() == []

    image = bar.items.viewport().grab().toImage()
    row = bar.items.visualItemRect(bar.items.item(1))
    background = _color(
        rules(_text(theme, Variant(mode.value))),
        "ConversationListView::item:selected",
        "background",
    )

    def better(since: int, until: int) -> float:
        return max(
            contrast(image.pixelColor(x, y).name(), background)
            for x in range(since, until)
            for y in range(row.top() + 4, row.bottom() - 3)
        )

    half = row.left() + row.width() // 2
    assert better(row.left() + 18, half) >= MINIMUMS[theme][NORMAL], "el titulo"
    assert better(half, row.right() - 17) >= 3.0, "el candado"


def test_the_base_holds_all_qproperties_of_themes_and_they_are_declared() -> None:
    in_the_database = set(_QPROPERTY.findall(_base()))
    for theme in THEMES:
        for variant in Variant:
            missing = set(_QPROPERTY.findall(_text(theme, variant))) - in_the_database
            assert not missing, f"{theme}/{variant}: {sorted(missing)}"
    assert in_the_database <= theme_properties.KINDS.keys(), sorted(in_the_database - theme_properties.KINDS.keys())


def _from_the_base(name: str, value: str) -> object:
    category = theme_properties.KINDS[name].category
    if category == theme_properties.COLOR:
        return QColor(value)
    if category == theme_properties.WHOLE:
        return int(value)
    return value


@pytest.mark.parametrize(
    ("factory", "selector"),
    [
        (ChatView, "ChatView"),
        (lambda: IconButton("cpu", "Proveedor"), "IconButton"),
        (StatusLine, "StatusLine"),
        (ConversationListView, "ConversationListView"),
    ],
    ids=["ChatView", "IconButton", "StatusLine", "ConversationListView"],
)
def test_an_unpolished_widget_has_the_base_values(
    qtbot: QtBot,
    qapp: object,
    factory: Callable[[], QWidget],
    selector: str,
    clean_stylesheet: None,
) -> None:
    widget = factory()
    qtbot.addWidget(widget)
    declared_items = {
        property_.removeprefix("qproperty-"): value
        for property_, value in rules(_base())[selector].items()
        if property_.startswith("qproperty-")
    }
    assert declared_items

    for name, value in declared_items.items():
        assert widget.property(name) == _from_the_base(name, value), name


def test_highlighting_styles_exist() -> None:
    styles = set(get_all_styles())
    texts = [_base(), *(_text(theme, v) for theme in THEMES for v in Variant)]
    for text in texts:
        style = rules(text)["ChatView"].get("qproperty-highlightStyle")
        assert style is None or style in styles, style
    assert rules(_base())["ChatView"]["qproperty-highlightStyle"] == "default"


@pytest.mark.parametrize(
    "file",
    [
        "base.qss",
        "sobrio/claro.qss",
        "sobrio/oscuro.qss",
        "alto-contraste/claro.qss",
        "alto-contraste/oscuro.qss",
    ],
)
def test_the_builtin_pass_their_own_review(file: str, tmp_path: Path) -> None:
    path = builtin_themes() / file
    text = read_qss(path)
    copies = ImageCopies(tmp_path)

    assert review_properties(text) is None
    assert review_urls(text, path.parent, copies) == (text, None)
    assert list(tmp_path.iterdir()) == []


def test_sober_comment_explains_rule_without_using_it() -> None:
    text = _text("sobrio", Variant.LIGHT)

    assert "url(" not in text.lower()
    assert chr(92) not in text
    assert "@import" not in text.lower()
    assert "qproperty-" in text


def test_headers_of_builtin_series(tmp_path: Path) -> None:
    discovery = discover(builtin_themes(), tmp_path)

    assert discovery.notices == []
    assert [(t.id, t.name, t.version) for t in discovery.themes] == [
        ("sobrio", "Sobrio", 1),
        ("alto-contraste", "Alto contraste", 1),
    ]
    for theme in discovery.themes:
        assert theme.file(Variant.LIGHT).name == "claro.qss"
        assert theme.file(Variant.DARK).name == "oscuro.qss"
