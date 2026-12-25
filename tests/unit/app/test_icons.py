import hashlib
import re
from collections import Counter
from collections.abc import Callable
from importlib import resources

import pytest
from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPixmap
from PySide6.QtWidgets import QToolButton, QWidget
from pytestqt.qtbot import QtBot

from proyecto_y.app import icons
from proyecto_y.app.icons import DPRS, NAMES, IconButton, IconColors

SPEC_NAMES = (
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

SHA_256_ICONS = {
    "arrow-up": "831808f5df2f5132f9eb694214f0c0a4d9aea007f20b1e2ad841032a53418529",
    "square": "ee608ebdb410dfeb785e301a7bfbf4458f8844d94a336d8de9077e853aa7d69c",
    "mic": "6d0e5110bd27972abcee4388560ef86fb644f3d7ed50540a087b13afc286d0b5",
    "audio-lines": "0b689a9078fdf2dca588f10f36667ffc027afbc763d6f51211d61b0b01f6c2e5",
    "volume-2": "2ad5454e90ce420c137af6818619987e5a02d123fa306e23aedf61ca755a1439",
    "volume-x": "5ed2c5de361389d1fbaef3e0a8ae3fd564788e71ff1317a35c58e7ae6eb98c19",
    "lightbulb": "5d8071d6bef792be59aa998c5408a60e742c8d4d7a6208d57bf28f73aa450c6b",
    "cpu": "87050f03a1bd4a9879c55aa717b58549cb52a9a26b59baca753c5f236d1480ec",
    "chevron-down": "55b8aeca5b777fd17f0e7a100da6e20ad7305f9ba65b09502c373b795bf5a030",
    "square-pen": "8a6154592279423212d00525d3c5bb2618c149339e7089cb90b0d81ba15f42f9",
    "settings": "f887bd4e496572d61583c045f416e93e27130321a75be857006c6f2cb93d556f",
    "file-text": "54d50abfd4d1ba40e71d01661f5dee7ed65c0b088a53c2e604a56a8296d44a16",
    "brain": "d96a0206b532c333502c533620e6c0743c09ba369f122eab1b6fc67952d5a1e7",
    "shield": "9781c2b5ce99dc5b99ccb1cbfd46f635e3dc7b7f8e84720c740dbe487254c11c",
    "lock": "caff65b287f27e50e7f41b5b773c8aff493df53ce91444904ed88aa4a92fdf46",
    "lock-open": "184186f9355ee00f793fa3b56b88618e15d0aafbeabebbf6b417c5a59bacf5c2",
    "trash": "cacb0b2e694b919f148a0d02298715ca1bbb193dd87d9161a07c96a5f1321943",
    "copy": "d522b8400f8a7e1f0ab05478053f26f890e38a6baa8f4fa9eabc4c7610e48b3f",
    "ellipsis": "75622b4c6d2c42393aabdc07d997d4b0c61798ec3e582c40a47ac8ee16358f8f",
}

FEATHER_NAME = {"ellipsis": "more-horizontal"}

FOUR_COLORS_STYLESHEET = (
    "IconButton {"
    " qproperty-iconColor: #ff0000;"
    " qproperty-activeIconColor: #00ff00;"
    " qproperty-markedIconColor: #0000ff;"
    " qproperty-offIconColor: #888888;"
    " }"
)

MODES = (
    (QIcon.Mode.Normal, QIcon.State.Off, "#ff0000"),
    (QIcon.Mode.Active, QIcon.State.Off, "#00ff00"),
    (QIcon.Mode.Disabled, QIcon.State.Off, "#888888"),
    (QIcon.Mode.Normal, QIcon.State.On, "#0000ff"),
    (QIcon.Mode.Active, QIcon.State.On, "#0000ff"),
    (QIcon.Mode.Disabled, QIcon.State.On, "#888888"),
)


def _folder() -> resources.abc.Traversable:
    return resources.files("proyecto_y.app") / "icons"


def _dominant(pixmap: QPixmap) -> str:
    image = pixmap.toImage()
    account = Counter(
        image.pixelColor(x, y).name()
        for x in range(image.width())
        for y in range(image.height())
        if image.pixelColor(x, y).alpha() == 255
    )
    return account.most_common(1)[0][0]


def _polished(button: IconButton, qtbot: QtBot, stylesheet: str) -> None:
    button.setStyleSheet(stylesheet)
    button.ensurePolished()
    qtbot.wait(20)


def _colors_of(pixmap: QPixmap, zone: QRect) -> set[str]:
    image = pixmap.toImage()
    return {
        image.pixelColor(x, y).name()
        for x in range(zone.left(), zone.right() + 1)
        for y in range(zone.top(), zone.bottom() + 1)
    }


def _spy(monkeypatch: pytest.MonkeyPatch, name: str) -> list[tuple[object, ...]]:
    calls: list[tuple[object, ...]] = []
    original: Callable[..., object] = getattr(icons, name)

    def spy(*args: object, **kwargs: object) -> object:
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(icons, name, spy)
    return calls


def test_names_are_the_19_from_spec() -> None:
    assert NAMES == SPEC_NAMES
    assert len(NAMES) == 19


@pytest.mark.parametrize("name", SPEC_NAMES)
def test_each_svg_is_in_the_package_and_is_the_lucide_one(name: str) -> None:
    file = _folder() / f"{name}.svg"

    assert file.is_file()
    content = file.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(content).hexdigest() == SHA_256_ICONS[name]


def test_in_folder_no_other_svg_exists() -> None:
    svgs = {f.name for f in _folder().iterdir() if f.name.endswith(".svg")}

    assert svgs == {f"{name}.svg" for name in SPEC_NAMES}


def test_the_license_carries_lucide_iscl_and_feather_mit() -> None:
    text = (_folder() / "LICENCIA.txt").read_text(encoding="utf-8")

    assert "ISC License" in text
    assert "Lucide Icons and Contributors" in text
    assert "The MIT License (MIT)" in text
    assert "Cole Bemis" in text


def test_the_license_names_among_six_feather_derivatives() -> None:
    text = (_folder() / "LICENCIA.txt").read_text(encoding="utf-8")
    in_front = text.split("ISC License", 1)[0]
    items = text.split("derived from the Feather project:", 1)[1].split("The MIT License")[0]
    of_feather = {name.strip() for name in items.split(",")}
    derivatives = {n for n in NAMES if FEATHER_NAME.get(n, n) in of_feather}
    words = set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", in_front))

    assert derivatives == {"arrow-up", "chevron-down", "ellipsis", "lock", "square", "trash"}
    for name in derivatives:
        assert name in words, name
        assert FEATHER_NAME.get(name, name) in words, name


def test_recolor_changes_current_color_to_the_color(qapp: object) -> None:
    text = icons.colored_svg("mic", QColor("#123456")).decode("utf-8")

    assert "currentColor" not in text
    assert "#123456" in text
    assert "opacity" not in text


def test_the_colored_svg_does_not_have_alpha(qapp: object) -> None:
    color = QColor("#123456")
    color.setAlpha(128)

    text = icons.colored_svg("mic", color).decode("utf-8")

    assert "opacity" not in text
    assert "#80123456" not in text
    assert "#123456" in text


@pytest.mark.parametrize(("name", "filler"), [("square", True), ("mic", False), ("lock", False), ("cpu", False)])
def test_a_color_with_alpha_does_not_accumulate_where_shapes_overlap(qapp: object, name: str, filler: bool) -> None:
    color = QColor("#123456")
    color.setAlpha(128)

    image = icons.pixmap(name, color, 18, 2.0, filler=filler).toImage()

    alphas = {image.pixelColor(x, y).alpha() for x in range(image.width()) for y in range(image.height())}
    assert abs(max(alphas) - 128) <= 1


def test_with_fill_shapes_are_filled_with_color(qapp: object) -> None:
    text = icons.colored_svg("square", QColor("#123456"), filler=True).decode("utf-8")

    assert 'fill="#123456"' in text
    assert 'fill="none"' not in text


def test_empty_form_leaves_it_hollow(qapp: object) -> None:
    text = icons.colored_svg("square", QColor("#123456")).decode("utf-8")

    assert 'fill="none"' in text


@pytest.mark.parametrize("name", ["no-existe", "../iconos/mic", "mic.svg", ""])
def test_a_name_that_is_no_longer_running_does_not_raise_valueerror(name: str) -> None:
    with pytest.raises(ValueError, match="icono desconocido"):
        icons.svg(name)


def test_create_a_button_with_an_icon_that_does_not_launch_valueerror(qtbot: QtBot) -> None:
    with pytest.raises(ValueError, match="icono desconocido"):
        IconButton("no-existe", "Nada")


@pytest.mark.parametrize("name", ["", "   "])
def test_an_unnamed_button_triggers_valueerror(qtbot: QtBot, name: str) -> None:
    with pytest.raises(ValueError, match="nombre"):
        IconButton("mic", name)


@pytest.mark.parametrize(
    ("icon", "marking", "name"),
    [("no-existe", None, "Nada"), ("volume-2", "no-existe", "Silencio"), ("mic", None, " ")],
)
def test_a_button_that_cannot_be_created_leaves_nothing_in_its_parent(
    qtbot: QtBot, icon: str, marking: str | None, name: str
) -> None:
    parent = QWidget()
    qtbot.addWidget(parent)

    with pytest.raises(ValueError):
        IconButton(icon, name, parent, marking=marking)

    assert parent.findChildren(QToolButton) == []


def test_set_an_icon_that_is_not_running_and_leave_the_previous_one(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    button = IconButton("arrow-up", "Enviar")
    qtbot.addWidget(button)

    with pytest.raises(ValueError, match="icono desconocido"):
        button.put_icon("no-existe")
    with pytest.raises(ValueError, match="icono desconocido"):
        button.put_icon("volume-2", "no-existe")

    calls = _spy(monkeypatch, "create_icon")
    _polished(button, qtbot, FOUR_COLORS_STYLESHEET)
    assert len(calls) == 1
    assert calls[0][0] == "arrow-up"


@pytest.mark.parametrize("dpr", DPRS)
@pytest.mark.parametrize(("mode", "state", "color"), MODES)
def test_each_mode_and_each_dpr_has_its_color_and_size(
    qtbot: QtBot, dpr: float, mode: QIcon.Mode, state: QIcon.State, color: str
) -> None:
    button = IconButton("mic", "Micrófono")
    qtbot.addWidget(button)
    _polished(button, qtbot, FOUR_COLORS_STYLESHEET)

    pixmap = button.icon().pixmap(QSize(18, 18), dpr, mode, state)

    assert abs(pixmap.width() - round(18 * dpr)) <= 1
    assert _dominant(pixmap) == color


@pytest.mark.parametrize("dpr", DPRS)
def test_each_dpr_renders_at_its_size_and_does_not_rescale(qtbot: QtBot, dpr: float) -> None:
    button = IconButton("mic", "Micrófono")
    qtbot.addWidget(button)

    pixmap = button.icon().pixmap(QSize(18, 18), dpr)
    painting = icons.pixmap("mic", button.colors().normal, 18, dpr)

    assert pixmap.toImage().convertToFormat(QImage.Format.Format_ARGB32) == (
        painting.toImage().convertToFormat(QImage.Format.Format_ARGB32)
    )


def test_default_colors_are_from_base(qtbot: QtBot) -> None:
    button = IconButton("mic", "Micrófono")
    qtbot.addWidget(button)

    assert button.colors() == IconColors(QColor("#57606a"), QColor("#1f2328"), QColor("#2f6bdc"), QColor("#b8bec5"))


def test_changing_theme_recolors_only_once(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    button = IconButton("mic", "Micrófono")
    qtbot.addWidget(button)
    calls = _spy(monkeypatch, "create_icon")

    _polished(button, qtbot, FOUR_COLORS_STYLESHEET)

    assert len(calls) == 1
    assert button.colors() == IconColors(QColor("#ff0000"), QColor("#00ff00"), QColor("#0000ff"), QColor("#888888"))


def test_the_same_stylesheet_once_again_does_not_recolor(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    button = IconButton("mic", "Micrófono")
    qtbot.addWidget(button)
    _polished(button, qtbot, FOUR_COLORS_STYLESHEET)
    calls = _spy(monkeypatch, "create_icon")

    _polished(button, qtbot, FOUR_COLORS_STYLESHEET)

    assert calls == []


def test_marking_renders_the_other_icon_on(qtbot: QtBot) -> None:
    button = IconButton("volume-2", "Silencio", marking="volume-x")
    qtbot.addWidget(button)
    _polished(
        button,
        qtbot,
        "IconButton { qproperty-iconColor: #000000; qproperty-activeIconColor: #000000;"
        " qproperty-markedIconColor: #000000; qproperty-offIconColor: #000000; }",
    )

    is_off = button.icon().pixmap(QSize(18, 18), 1.0, QIcon.Mode.Normal, QIcon.State.Off)
    is_on = button.icon().pixmap(QSize(18, 18), 1.0, QIcon.Mode.Normal, QIcon.State.On)

    assert is_off.toImage() != is_on.toImage()
    black = QColor("#000000")
    assert is_on.toImage() == icons.pixmap("volume-x", black, 18, 1.0).toImage()
    assert is_off.toImage() == icons.pixmap("volume-2", black, 18, 1.0).toImage()


def test_sets_icon_changes_icon_and_fill(qtbot: QtBot) -> None:
    button = IconButton("arrow-up", "Enviar")
    qtbot.addWidget(button)

    button.put_icon("square", filler=True)

    pixmap = button.icon().pixmap(QSize(18, 18), 1.0)
    color = button.colors().normal
    expected = icons.pixmap("square", color, 18, 1.0, filler=True)
    assert pixmap.toImage() == expected.toImage()


def test_set_icon_without_redrawing(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    button = IconButton("volume-2", "Silencio", marking="volume-x")
    qtbot.addWidget(button)
    calls = _spy(monkeypatch, "create_icon")

    button.put_icon("volume-2", "volume-x")
    assert calls == []

    button.put_icon("volume-2")
    button.put_icon("volume-2", filler=True)
    button.put_icon("mic", filler=True)
    assert len(calls) == 3


def test_clean_and_then_set_icon_renders_only_once(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    button = IconButton("arrow-up", "Enviar")
    qtbot.addWidget(button)
    calls = _spy(monkeypatch, "create_icon")

    button.setStyleSheet(FOUR_COLORS_STYLESHEET)
    button.ensurePolished()
    button.put_icon("square", filler=True)
    qtbot.wait(20)

    assert len(calls) == 1
    pixmap = button.icon().pixmap(QSize(18, 18), 1.0)
    expected = icons.pixmap("square", QColor("#ff0000"), 18, 1.0, filler=True)
    assert pixmap.toImage() == expected.toImage()


def test_simple_icon_has_the_same_color_in_all_modes(qapp: object) -> None:
    icon = icons.simple_icon("copy", QColor("#ff0000"))

    for mode, state, _color in MODES:
        assert _dominant(icon.pixmap(QSize(16, 16), 1.0, mode, state)) == "#ff0000"


def test_button_has_accessible_name_tooltip_and_hidden_text(qtbot: QtBot) -> None:
    button = IconButton("settings", "Ajustes")
    qtbot.addWidget(button)

    assert button.toolTip() == button.accessibleName() == button.text() == "Ajustes"
    assert button.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
    assert button.property("plano") is True
    assert button.autoRaise() is True


def test_a_non_flat_button_states_it_in_its_property(qtbot: QtBot) -> None:
    button = IconButton("settings", "Ajustes", flat=False)
    qtbot.addWidget(button)

    assert button.property("plano") is False
    assert button.autoRaise() is False


def test_requested_side_is_icon_size(qtbot: QtBot) -> None:
    button = IconButton("settings", "Ajustes", side=16)
    qtbot.addWidget(button)

    assert button.iconSize() == QSize(16, 16)


CHIP_WIDTH = 100
HIGH_CHIP = 26
ARROW_ZONE = QRect(CHIP_WIDTH - 30, 0, 30, HIGH_CHIP)

ARROW_STYLESHEET = "IconButton { qproperty-iconColor: #ff00ff; qproperty-offIconColor: #ffff00; }"


def _chip(qtbot: QtBot, *, with_arrow: bool) -> IconButton:
    button = IconButton("cpu", "Proveedor", with_arrow=with_arrow)
    qtbot.addWidget(button)
    _polished(button, qtbot, ARROW_STYLESHEET)
    button.resize(CHIP_WIDTH, HIGH_CHIP)
    return button


def test_a_chip_with_an_arrow_renders_the_icon_color(qtbot: QtBot) -> None:
    button = _chip(qtbot, with_arrow=True)

    assert "#ff00ff" in _colors_of(button.grab(), ARROW_ZONE)


def test_the_arrow_of_a_disabled_chip_is_shutdown_color(qtbot: QtBot) -> None:
    button = _chip(qtbot, with_arrow=True)
    button.setEnabled(False)

    colors = _colors_of(button.grab(), ARROW_ZONE)

    assert "#ffff00" in colors
    assert "#ff00ff" not in colors


def test_an_arrowless_button_does_not_render_it(qtbot: QtBot) -> None:
    button = _chip(qtbot, with_arrow=False)

    assert "#ff00ff" not in _colors_of(button.grab(), ARROW_ZONE)


def test_the_arrow_renders_once_and_again_when_the_color_changes(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    button = _chip(qtbot, with_arrow=True)
    calls = _spy(monkeypatch, "pixmap")

    def arrows() -> int:
        return sum(1 for args in calls if args[0] == "chevron-down")

    button.grab()
    button.grab()
    assert arrows() == 1

    _polished(button, qtbot, "IconButton { qproperty-iconColor: #00ffff; }")
    capture = button.grab()

    assert arrows() == 2
    assert "#00ffff" in _colors_of(capture, ARROW_ZONE)
