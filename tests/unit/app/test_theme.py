import ast
import gc
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, qWarning
from PySide6.QtGui import QColor, QImage, QImageReader
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QTextBrowser, QWizard
from pytestqt.logging import _QtMessageCapture
from pytestqt.qtbot import QtBot

from proyecto_y.app import theme
from proyecto_y.app.chat_view import ChatView
from proyecto_y.app.theme import (
    RELOAD_WAIT,
    ImageCopies,
    ThemeManager,
    read_preference,
    remove_invalid_values,
    review_properties,
    review_urls,
)
from proyecto_y.appearance import Mode, Variant, catalog
from proyecto_y.config.toml_io import read_toml
from unit.app.theme_helpers import (
    FakeSchemes,
    image,
    sample_manager,
    schemes_of,
    write_theme,
)

BASE = (
    "ChatView { qproperty-userBackground: #f1f3f5; qproperty-link: #2f6bdc;"
    ' qproperty-readingWidth: 760; qproperty-highlightStyle: "default"; }'
)

SOBER_LIGHT = (
    "ChatView { qproperty-userBackground: #111111; qproperty-readingWidth: 900;"
    ' qproperty-highlightStyle: "github-dark"; }'
)
SOBER_DARK = "ChatView { qproperty-userBackground: #121212; }"
HIGH_CONTRAST = "ChatView { qproperty-link: #222222; }"
BROKEN_WITHOUT_CLOSE = "ChatView { qproperty-userBackground: #333333; }\nQLabel { color: red; "

GIF_1X1 = bytes.fromhex("47494638396101000100800000000000ffffff21f90401000000002c00000000010001000002024401003b")
SVG_DISGUISED = (
    '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"'
    ' width="4" height="4"><image xlink:href="//127.0.0.1/r/y.png" width="4" height="4"/>'
    "</svg>"
)
RECALL_ON_DATA_ACCESS = 0x00400000


@pytest.fixture
def builtin_root(tmp_path: Path) -> Path:
    root = tmp_path / "serie"
    write_theme(root, "sobrio", SOBER_LIGHT, SOBER_DARK, name="Sobrio")
    write_theme(root, "alto-contraste", HIGH_CONTRAST, HIGH_CONTRAST, name="Alto contraste")
    return root


@pytest.fixture
def user(tmp_path: Path) -> Path:
    return tmp_path / "usuario"


@pytest.fixture
def registry() -> list[str]:
    return []


@pytest.fixture
def new(
    tmp_path: Path, builtin_root: Path, registry: list[str], managers: list[ThemeManager]
) -> Callable[..., ThemeManager]:
    def do(**extra: object) -> ThemeManager:
        extra.setdefault("builtin_root", builtin_root)
        extra.setdefault("base", BASE)
        extra.setdefault("registry", registry)
        manager = sample_manager(tmp_path, **extra)  # type: ignore[arg-type]
        managers.append(manager)
        return manager

    return do


@pytest.fixture
def manager(new: Callable[..., ThemeManager]) -> ThemeManager:
    created = new()
    created.rediscover()
    return created


@pytest.fixture
def chat(qtbot: QtBot) -> ChatView:
    view = ChatView()
    qtbot.addWidget(view)
    view.ensurePolished()
    return view


@pytest.fixture
def label(qtbot: QtBot) -> QLabel:
    text = QLabel("x")
    qtbot.addWidget(text)
    text.ensurePolished()
    return text


@pytest.fixture
def with_stylesheets(monkeypatch: pytest.MonkeyPatch, qapp: QApplication, registry: list[str]) -> None:
    original = qapp.setStyleSheet

    def spy(stylesheet: str) -> None:
        registry.append("hoja")
        original(stylesheet)

    monkeypatch.setattr(qapp, "setStyleSheet", spy)


def _conn(notices: list[str], *chunks: str) -> list[str]:
    return [notice for notice in notices if all(chunk in notice for chunk in chunks)]


def test_a_property_that_the_theme_does_not_say_defaults_to_the_base_one_and_not_the_previous_one(
    manager: ThemeManager, chat: ChatView
) -> None:
    manager.use("sobrio", Mode.LIGHT)
    manager.use("alto-contraste", Mode.LIGHT)

    assert chat.property("userBackground") == QColor("#f1f3f5")
    assert chat.property("link") == QColor("#222222")


def test_the_theme_oversteps_base(manager: ThemeManager, chat: ChatView) -> None:
    manager.use("sobrio", Mode.LIGHT)

    assert chat.property("userBackground") == QColor("#111111")
    assert chat.property("link") == QColor("#2f6bdc")


def test_a_broken_stylesheet_returns_to_last_good_and_notifies_with_path(
    manager: ThemeManager, chat: ChatView, qapp: QApplication, qtbot: QtBot, user: Path
) -> None:
    broken = write_theme(user, "roto", BROKEN_WITHOUT_CLOSE)
    manager.rediscover()
    manager.use("sobrio", Mode.LIGHT)
    good = qapp.styleSheet()

    with qtbot.assertNotEmitted(manager.applied):
        manager.use("roto", Mode.LIGHT)

    assert qapp.styleSheet() == good
    assert chat.property("userBackground") == QColor("#111111")
    assert _conn(manager.notices(), str(broken / "claro.qss"), "error de sintaxis")
    assert manager.active() is not None
    assert manager.active().id == "sobrio"  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("good_mode", "round_"),
    [(Mode.LIGHT, "pedir:claro"), (Mode.SYSTEM, "soltar")],
)
def test_the_good_round_restores_the_schema_before_its_stylesheet(
    manager: ThemeManager,
    registry: list[str],
    with_stylesheets: None,
    user: Path,
    good_mode: Mode,
    round_: str,
) -> None:
    write_theme(user, "roto", BROKEN_WITHOUT_CLOSE)
    manager.rediscover()
    manager.use("sobrio", good_mode)
    registry.clear()

    manager.use("roto", Mode.DARK)

    assert registry == ["pedir:oscuro", "hoja", round_, "hoja"]


def test_an_unreadable_file_returns_equal_with_its_path_without_touching_the_chat(
    manager: ThemeManager,
    chat: ChatView,
    registry: list[str],
    with_stylesheets: None,
    user: Path,
    qapp: QApplication,
    qtbot: QtBot,
) -> None:
    folder = write_theme(user, "ilegible", "ChatView { qproperty-userBackground: #333333; }")
    (folder / "oscuro.qss").write_bytes("ChatView { qproperty-userBackground: #444444; }".encode("utf-16"))
    manager.rediscover()
    manager.use("sobrio", Mode.LIGHT)
    good = qapp.styleSheet()
    registry.clear()

    with qtbot.assertNotEmitted(manager.applied):
        manager.use("ilegible", Mode.DARK)

    assert registry == ["pedir:oscuro", "pedir:claro", "hoja"]
    assert qapp.styleSheet() == good
    assert chat.property("userBackground") == QColor("#111111")
    assert _conn(manager.notices(), str(folder / "oscuro.qss"))


def test_two_broken_stylesheets_successfully_revert_to_last_good(
    manager: ThemeManager, qapp: QApplication, user: Path
) -> None:
    write_theme(user, "roto", BROKEN_WITHOUT_CLOSE)
    write_theme(user, "roto2", "ChatView { qproperty-userBackground: #666666; }\nQLabel {")
    manager.rediscover()
    manager.use("sobrio", Mode.LIGHT)
    good = qapp.styleSheet()

    manager.use("roto", Mode.LIGHT)
    manager.use("roto2", Mode.LIGHT)

    assert qapp.styleSheet() == good


def test_a_first_broken_theme_leaves_the_base_alone(
    manager: ThemeManager, chat: ChatView, qapp: QApplication, user: Path
) -> None:
    write_theme(user, "roto", BROKEN_WITHOUT_CLOSE)
    manager.rediscover()

    manager.use("roto", Mode.LIGHT)

    assert qapp.styleSheet() == BASE
    assert chat.property("userBackground") == QColor("#f1f3f5")
    assert manager.active() is None


def test_starting_with_chosen_broken_falls_to_sober_and_fixing_it_applies(
    manager: ThemeManager, chat: ChatView, qtbot: QtBot, tmp_path: Path, user: Path
) -> None:
    broken = write_theme(user, "roto", BROKEN_WITHOUT_CLOSE)
    (tmp_path / "interfaz.toml").write_text('tema = "roto"\nmodo = "claro"\n', encoding="utf-8")

    manager.start_up()

    active = manager.active()
    assert active is not None
    assert active.id == "sobrio"
    assert _conn(manager.notices(), str(broken / "claro.qss"), "error de sintaxis")
    assert _conn(manager.notices(), "Se usa «Sobrio»", "«roto»")
    assert manager._watched == broken / "claro.qss"

    _with_retries(
        qtbot,
        lambda: (broken / "claro.qss").write_text(
            "ChatView { qproperty-userBackground: #333333; }", encoding="utf-8", newline="\n"
        ),
    )
    qtbot.waitUntil(lambda: getattr(manager.active(), "id", None) == "roto", timeout=3000)
    assert chat.property("userBackground") == QColor("#333333")


def _spy_of_notices(manager: ThemeManager) -> list[list[str]]:
    seen: list[list[str]] = []
    manager.notice.connect(lambda _text: seen.append(manager.notices()))
    manager.applied.connect(lambda *_signal: seen.append(manager.notices()))
    return seen


def test_starting_with_chosen_broken_breaks_listener_with_full_notices(
    manager: ThemeManager, tmp_path: Path, user: Path
) -> None:
    broken = write_theme(user, "roto", BROKEN_WITHOUT_CLOSE)
    (tmp_path / "interfaz.toml").write_text('tema = "roto"\n', encoding="utf-8")
    seen = _spy_of_notices(manager)
    said_words: list[str] = []
    manager.notice.connect(said_words.append)

    manager.start_up()

    assert len(manager.notices()) == 2
    assert _conn(manager.notices(), str(broken / "claro.qss"))
    assert seen[-1] == manager.notices()
    assert sorted(said_words) == sorted(manager.notices())


def test_only_announces_what_follows_in_the_notices(
    new: Callable[..., ThemeManager], tmp_path: Path, user: Path
) -> None:
    builtin_root = tmp_path / "serie-rota"
    write_theme(builtin_root, "sobrio", BROKEN_WITHOUT_CLOSE, name="Sobrio")
    write_theme(user, "roto", BROKEN_WITHOUT_CLOSE)
    (tmp_path / "interfaz.toml").write_text('tema = "roto"\n', encoding="utf-8")
    manager = new(builtin_root=builtin_root)
    said_words: list[str] = []
    manager.notice.connect(said_words.append)

    manager.start_up()

    assert manager.notices()
    assert sorted(said_words) == sorted(manager.notices())


@pytest.fixture
def bad(manager: ThemeManager, user: Path) -> str:
    write_theme(user, "malo", "ChatView { qproperty-userBackground: nocolor; }")
    manager.rediscover()
    return "malo"


def test_applied_slot_using_another_theme_leaves_the_other_notices(manager: ThemeManager, bad: str) -> None:
    applied: list[str] = []

    def on_apply(theme_id: str, _variant: str) -> None:
        applied.append(theme_id)
        if theme_id == bad:
            manager.use("alto-contraste", Mode.LIGHT)

    manager.applied.connect(on_apply)

    manager.use(bad, Mode.LIGHT)

    assert getattr(manager.active(), "id", None) == "alto-contraste"
    assert applied == [bad, "alto-contraste"]
    assert not _conn(manager.notices(), "nocolor")
    assert len(manager.notices()) == len(set(manager.notices()))


def test_notice_slot_using_another_theme_cuts_what_was_left(manager: ThemeManager, bad: str) -> None:
    applied: list[str] = []
    manager.applied.connect(lambda theme_id, _variant: applied.append(theme_id))

    def on_notify(text: str) -> None:
        if "nocolor" in text:
            manager.use("alto-contraste", Mode.LIGHT)

    manager.notice.connect(on_notify)

    manager.use(bad, Mode.LIGHT)

    assert applied == ["alto-contraste"]
    assert getattr(manager.active(), "id", None) == "alto-contraste"
    assert not _conn(manager.notices(), "nocolor")


def test_notices_changed_exits_when_notices_change_and_only_then(
    manager: ThemeManager, qtbot: QtBot, tmp_path: Path, user: Path
) -> None:
    collision = write_theme(user, "sobrio", "QLabel { color: red; }")
    (tmp_path / "interfaz.toml").write_text('tema = "borrado"\n', encoding="utf-8")
    changes: list[bool] = []
    manager.changed_notices.connect(lambda: changes.append(True))

    manager.start_up()
    assert len(changes) == 1
    assert _conn(manager.notices(), "igual que uno de serie")
    assert _conn(manager.notices(), "«borrado»")

    manager.rediscover()
    assert len(changes) == 1

    (collision / "claro.qss").unlink()
    collision.rmdir()
    manager.rediscover()
    assert len(changes) == 2
    assert not _conn(manager.notices(), "igual que uno de serie")

    manager.use("alto-contraste", Mode.LIGHT)
    assert len(changes) == 3
    assert manager.notices() == []

    manager.use("sobrio", Mode.LIGHT)
    assert len(changes) == 3


def test_reload_while_fallback_keeps_two_notices(
    manager: ThemeManager, qtbot: QtBot, tmp_path: Path, user: Path
) -> None:
    broken = write_theme(user, "roto", BROKEN_WITHOUT_CLOSE)
    (tmp_path / "interfaz.toml").write_text('tema = "roto"\n', encoding="utf-8")
    manager.start_up()
    before = manager.notices()
    assert len(before) == 2

    _with_retries(qtbot, lambda: (broken / "claro.qss").write_text(BROKEN_WITHOUT_CLOSE + " ", encoding="utf-8"))
    manager.reload()

    assert getattr(manager.active(), "id", None) == "sobrio"
    assert _conn(manager.notices(), str(broken / "claro.qss"), "error de sintaxis")
    assert _conn(manager.notices(), "Se usa «Sobrio»", "«roto»")
    assert manager._watched == broken / "claro.qss"


def test_system_change_before_start_does_nothing(
    new: Callable[..., ThemeManager], registry: list[str], with_stylesheets: None, qapp: QApplication
) -> None:
    manager = new()
    schemes = schemes_of(manager)

    schemes.system = Variant.DARK
    schemes.changed.emit()

    assert registry == []
    assert manager.notices() == []
    assert manager.active() is None
    assert qapp.styleSheet() == ""


class _SchemesThatNotify(FakeSchemes):
    def __init__(self, registry: list[str]) -> None:
        super().__init__(registry)
        self._notifying = False

    def release(self) -> None:
        super().release()
        if self._notifying:
            return
        self._notifying = True
        try:
            self.changed.emit()
        finally:
            self._notifying = False


def test_what_the_own_manager_releases_does_not_apply_again(
    new: Callable[..., ThemeManager], registry: list[str], with_stylesheets: None
) -> None:
    manager = new(schemes=_SchemesThatNotify(registry))
    manager.rediscover()
    manager.use("sobrio", Mode.SYSTEM)
    schemes_of(manager).system = Variant.DARK
    registry.clear()

    manager.use("alto-contraste", Mode.SYSTEM)

    assert registry.count("hoja") == 1
    assert getattr(manager.active(), "id", None) == "alto-contraste"


_NO_WIDGETS_SCRIPT = r"""
import json
import sys
from pathlib import Path

from PySide6.QtCore import QTimer, qWarning
from PySide6.QtWidgets import QApplication

app = QApplication([])
inside = [False]
issued_ones = []
original = app.setStyleSheet


def with_foreign(stylesheet):
    message = f"ajeno-a-la-hoja-{len(issued_ones)}"
    issued_ones.append((message, inside[0]))
    qWarning(message)
    original(stylesheet)


app.setStyleSheet = with_foreign

from proyecto_y.app import theme

listening = theme.ThemeManager._apply_while_listening


def marked_listening(self, stylesheet):
    inside[0] = True
    try:
        return listening(self, stylesheet)
    finally:
        inside[0] = False


theme.ThemeManager._apply_while_listening = marked_listening
root = Path(sys.argv[1])
manager = theme.ThemeManager(
    app,
    builtin_root=theme.builtin_themes(),
    user=root / "usuario",
    preference=root / "interfaz.toml",
)
deleted = []
manager._probe.destroyed.connect(lambda: deleted.append(True))
manager.start_up()
active = manager.active()
output = {
    "activo": None if active is None else active.id,
    "avisos": manager.notices(),
    "dentro": [message for message, was_inside in issued_ones if was_inside],
}
QTimer.singleShot(0, app.quit)
app.exec()
output["sonda_borrada"] = bool(deleted)
print(json.dumps(output))
"""


@pytest.mark.timeout(120)
def test_no_widgets_broken_stylesheet_visible(tmp_path: Path) -> None:
    broken = write_theme(tmp_path / "usuario", "roto", BROKEN_WITHOUT_CLOSE)
    (tmp_path / "interfaz.toml").write_text('tema = "roto"\n', encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-B", "-c", _NO_WIDGETS_SCRIPT, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
        timeout=60,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    output = json.loads(result.stdout.strip().splitlines()[-1])
    assert output["activo"] == "sobrio", output
    assert _conn(output["avisos"], str(broken / "claro.qss"), "error de sintaxis"), output
    assert output["dentro"], "ningun setStyleSheet con el manejador puesto"
    for message in output["dentro"]:
        assert message in result.stderr
        assert not _conn(output["avisos"], message)
    assert output["sonda_borrada"] is True


def test_closing_deletes_probe_and_releases_guardian(manager: ThemeManager) -> None:
    probe = manager._probe
    assert probe is not None
    deleted: list[bool] = []
    probe.destroyed.connect(lambda: deleted.append(True))
    manager.start_up()
    assert manager._watchman.files() or manager._watchman.directories()

    manager.close()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    assert manager._probe is None
    assert deleted == [True]
    assert manager._watchman.files() == []
    assert manager._watchman.directories() == []
    manager.close()


def test_close_for_pending_reload(
    manager: ThemeManager, qtbot: QtBot, registry: list[str], with_stylesheets: None
) -> None:
    manager.start_up()
    manager._on_disk_change("")
    assert manager._wait_time.isActive()
    registry.clear()

    manager.close()

    assert not manager._wait_time.isActive()
    qtbot.wait(theme.RELOAD_WAIT * 2)
    assert registry == []


def test_the_probe_does_not_teach(manager: ThemeManager) -> None:
    from PySide6.QtCore import Qt

    probe = manager._probe
    assert probe is not None
    assert probe.testAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    assert not probe.isVisible()


SOURCE_PATH = 'ChatView { qproperty-source: "file://127.0.0.1/r/x.md"; }'
TEXT_PATH = 'QLabel { qproperty-text: "<img src=//127.0.0.1/r/y.png>"; }'
TOOLTIP_PATH = 'QWidget { qproperty-toolTip: "<img src=//127.0.0.1/r/y.png>"; }'


@pytest.mark.parametrize(
    ("text", "property_"),
    [
        (SOURCE_PATH, "source"),
        (TEXT_PATH, "text"),
        (TOOLTIP_PATH, "toolTip"),
        ('ChatView { QPROPERTY-source: "x"; }', "source"),
        ("/* qproperty-text */", "text"),
        ("ChatView { qproperty-noExiste: 3; }", "noExiste"),
    ],
)
def test_a_qproperty_that_is_not_from_themes_is_rejected(text: str, property_: str) -> None:
    reason = review_properties(text)

    assert reason is not None
    assert f"qproperty-{property_}" in reason


@pytest.mark.parametrize(
    "text",
    [
        "ChatView { QPROPERTY-userBackground: #123456; }",
        "/* nada de qproperty- en pseudoestados */",
    ],
)
def test_one_of_the_list_or_an_unnamed_mention_passes(text: str) -> None:
    assert review_properties(text) is None


@pytest.mark.parametrize(
    ("stylesheet", "property_"),
    [(SOURCE_PATH, "source"), (TEXT_PATH, "text"), (TOOLTIP_PATH, "toolTip")],
)
def test_manager_does_not_apply_any_of_the_three_paths(
    manager: ThemeManager,
    chat: ChatView,
    label: QLabel,
    registry: list[str],
    with_stylesheets: None,
    qapp: QApplication,
    qtbot: QtBot,
    user: Path,
    stylesheet: str,
    property_: str,
) -> None:
    folder = write_theme(user, "via", stylesheet)
    manager.rediscover()
    manager.use("sobrio", Mode.LIGHT)
    good = qapp.styleSheet()
    registry.clear()

    with qtbot.assertNotEmitted(manager.applied):
        manager.use("via", Mode.DARK)

    assert qapp.styleSheet() == good
    assert registry == ["pedir:oscuro", "pedir:claro", "hoja"]
    assert _conn(manager.notices(), str(folder / "claro.qss"), f"qproperty-{property_}")
    assert label.text() == "x"
    assert chat.source().isEmpty()


@pytest.fixture
def folder_with_images(tmp_path: Path) -> Path:
    folder = tmp_path / "t"
    image(folder / "img" / "x.png")
    image(folder / "img" / "x.jpeg", "JPEG")
    image(folder / "img" / "x.bmp", "BMP")
    (folder / "img" / "x.gif").write_bytes(GIF_1X1)
    return folder


@pytest.fixture
def copies(tmp_path: Path) -> Iterator[ImageCopies]:
    done_items = ImageCopies(tmp_path)
    yield done_items
    done_items.close()


@pytest.mark.parametrize(
    ("url", "path"),
    [
        ("url(img/x.png)", "img/x.png"),
        ('url("img/x.png")', "img/x.png"),
        ("url(img/x.PNG)", "img/x.PNG"),
        ("url(img/x.jpeg)", "img/x.jpeg"),
        ("url(img/x.bmp)", "img/x.bmp"),
        ("url(img/x.gif)", "img/x.gif"),
    ],
)
def test_a_folder_image_passes_and_becomes_a_copy_of_the_app(
    folder_with_images: Path, copies: ImageCopies, url: str, path: str
) -> None:
    reviewed, reason = review_urls(f"QLabel {{ image: {url}; }}", folder_with_images, copies)

    assert reason is None
    found_item = re.fullmatch(r'QLabel \{ image: url\("(?P<path>[^"]+)"\); \}', reviewed)
    assert found_item is not None, reviewed
    copy = Path(found_item["path"])
    assert copy.parent == copies.folder()
    assert re.fullmatch(r"[0-9a-f]{64}\.png", copy.name)
    assert bytes(QImageReader(str(copy)).format().data()) == b"png"
    source = QImage(str(folder_with_images / path))
    assert QImage(str(copy)).pixelColor(1, 1) == source.pixelColor(1, 1)


@pytest.mark.parametrize(
    "value",
    [
        "//127.0.0.1/r/x.png",
        "file://h/x.png",
        "http://a/b.png",
        "C:/x.png",
        "/x.png",
        "../x.png",
        "./img/x.png",
        "img/../../x.png",
        "img/./x.png",
        "img/x.svg",
        "img/x.svgz",
        "img/x.ico",
        "img/no.png",
        "img",
        "img/disfraz.png",
        "img/vacio.png",
        "img/texto.png",
    ],
)
def test_a_url_that_is_not_an_image_in_the_folder_is_rejected_citing_it(
    folder_with_images: Path, tmp_path: Path, copies: ImageCopies, value: str
) -> None:
    folder = folder_with_images
    image(tmp_path / "x.png")
    for name in ("x.svg", "x.svgz", "x.ico"):
        image(folder / "img" / name)
    (folder / "img" / "disfraz.png").write_text(SVG_DISGUISED, encoding="utf-8")
    (folder / "img" / "vacio.png").write_bytes(b"")
    (folder / "img" / "texto.png").write_text("no soy una imagen", encoding="utf-8")
    text = f"QLabel {{ image: url({value}); }}"

    reviewed, reason = review_urls(text, folder, copies)

    assert reason is not None
    assert f"url({value})" in reason
    assert reviewed == text


def test_a_drive_without_a_bar_is_rejected(folder_with_images: Path, copies: ImageCopies) -> None:
    folder = folder_with_images
    image(folder / "x.png")
    value = f"{folder.drive}x.png"

    _reviewed, reason = review_urls(f"QLabel {{ image: url({value}); }}", folder, copies)

    assert reason is not None
    assert f"url({value})" in reason


def test_only_a_normal_file_is_read_once(
    folder_with_images: Path, copies: ImageCopies, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = folder_with_images
    (folder / "img" / "carpeta.png").mkdir()
    read_items: list[tuple[Path, int | None]] = []
    read = theme.read_without_following

    def spy(path: Path, maximum: int | None = None) -> bytes:
        read_items.append((path, maximum))
        return read(path, maximum)

    monkeypatch.setattr(theme, "read_without_following", spy)

    _reviewed, reason = review_urls("QLabel { image: url(img/carpeta.png); }", folder, copies)
    assert reason is not None
    assert read_items == []

    _reviewed, reason = review_urls("QLabel { image: url(img/x.png); }" * 3, folder, copies)
    assert reason is None
    assert read_items == [(folder / "img" / "x.png", theme.MAX_IMAGE)]


def test_uppercase_url_is_also_checked(folder_with_images: Path, copies: ImageCopies) -> None:
    _text, reason = review_urls("QLabel { image: URL(http://a/b.png); }", folder_with_images, copies)

    assert reason is not None
    assert "http://a/b.png" in reason


@pytest.mark.parametrize(
    ("text", "chunk"),
    [
        ("QLabel { image: url(img" + chr(92) + "x.png); }", "barra invertida"),
        ("@import url(img/x.png);", "@import"),
        ("@IMPORT url(img/x.png);", "@import"),
        ("QLabel { image: url(img/x.png; }", "sin cerrar"),
    ],
)
def test_inverted_bar_import_and_url_without_close_are_denied(
    folder_with_images: Path, copies: ImageCopies, text: str, chunk: str
) -> None:
    reviewed, reason = review_urls(text, folder_with_images, copies)

    assert reason is not None
    assert chunk in reason
    assert reviewed == text


def test_an_union_that_removes_from_the_folder_is_rejected(
    folder_with_images: Path,
    tmp_path: Path,
    copies: ImageCopies,
    join: Callable[[Path, Path], Path],
) -> None:
    outside = tmp_path / "fuera"
    image(outside / "y.png")
    join(outside, folder_with_images / "union")

    _reviewed, reason = review_urls("QLabel { image: url(union/y.png); }", folder_with_images, copies)

    assert reason is not None
    assert "url(union/y.png)" in reason


def test_the_theme_folder_that_is_a_union_is_rejected(
    folder_with_images: Path,
    tmp_path: Path,
    copies: ImageCopies,
    join: Callable[[Path, Path], Path],
) -> None:
    union = tmp_path / "union"
    join(folder_with_images, union)

    _reviewed, reason = review_urls("QLabel { image: url(img/x.png); }", union, copies)

    assert reason is not None


def test_a_cloud_file_is_rejected(
    folder_with_images: Path, copies: ImageCopies, monkeypatch: pytest.MonkeyPatch
) -> None:
    gif = folder_with_images / "img" / "x.gif"
    measure = os.stat

    def in_the_cloud(path: object, *args: object, **kwargs: object) -> object:
        measured = measure(path, *args, **kwargs)  # type: ignore[arg-type]
        if Path(str(path)) != gif:
            return measured
        return SimpleNamespace(
            st_mode=measured.st_mode,
            st_reparse_tag=0,
            st_file_attributes=measured.st_file_attributes | RECALL_ON_DATA_ACCESS,
        )

    monkeypatch.setattr(theme.os, "stat", in_the_cloud)

    _reviewed, reason = review_urls("QLabel { image: url(img/x.gif); }", folder_with_images, copies)

    assert reason is not None
    assert "url(img/x.gif)" in reason


REVIEW_PATHS = {
    "review_urls",
    "_theme_image",
    "_theme_file",
    "_safe_measure",
    "_theme_copy",
}
MEASURE_IN_CATALOG = {"measure_without_following", "_measure", "_check", "read_without_following"}


def test_reviewing_does_not_resolve_or_follow_any_path() -> None:
    forbidden = {"resolve", "realpath", "exists", "is_file", "is_dir", "samefile", "readlink"}
    for module, names in ((theme, REVIEW_PATHS), (catalog, MEASURE_IN_CATALOG)):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        functions = {
            node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in names
        }
        assert set(functions) == names
        for name, function in functions.items():
            used = {node.attr for node in ast.walk(function) if isinstance(node, ast.Attribute)} | {
                node.id for node in ast.walk(function) if isinstance(node, ast.Name)
            }
            assert not used & forbidden, name


def test_manager_does_not_apply_a_network_url(
    manager: ThemeManager,
    label: QLabel,
    registry: list[str],
    with_stylesheets: None,
    qapp: QApplication,
    qtbot: QtBot,
    user: Path,
) -> None:
    folder = write_theme(user, "red", "QLabel { image: url(//127.0.0.1/r/x.png); }")
    manager.rediscover()
    manager.use("sobrio", Mode.LIGHT)
    good = qapp.styleSheet()
    registry.clear()

    with qtbot.assertNotEmitted(manager.applied):
        manager.use("red", Mode.DARK)

    assert qapp.styleSheet() == good
    assert registry == ["pedir:oscuro", "pedir:claro", "hoja"]
    assert _conn(manager.notices(), str(folder / "claro.qss"), "url(//127.0.0.1/r/x.png)")


def test_manager_does_not_apply_a_png_disguised_as_svg(
    manager: ThemeManager, qapp: QApplication, qtbot: QtBot, user: Path
) -> None:
    folder = write_theme(user, "disfraz", "QLabel { image: url(img/disfraz.png); }")
    (folder / "img").mkdir()
    (folder / "img" / "disfraz.png").write_text(SVG_DISGUISED, encoding="utf-8")
    manager.rediscover()
    manager.use("sobrio", Mode.LIGHT)
    good = qapp.styleSheet()

    with qtbot.assertNotEmitted(manager.applied):
        manager.use("disfraz", Mode.LIGHT)

    assert qapp.styleSheet() == good
    assert _conn(manager.notices(), str(folder / "claro.qss"), "url(img/disfraz.png)")


BLUE = QColor("#0000ff")
RED = QColor("#ff0000")


def _painting(path: Path, color: QColor, width: int = 8, height: int = 8) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    painting = QImage(width, height, QImage.Format.Format_RGB32)
    painting.fill(color)
    assert painting.save(str(path), "PNG")
    return path


def _svg_that_loads(outside: Path) -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"'
        f' width="16" height="16"><image xlink:href="{outside.as_posix()}" width="16"'
        ' height="16"/></svg>'
    )


def _color(label: QLabel, color: QColor) -> int:
    was_painted = label.grab().toImage()
    return sum(
        was_painted.pixelColor(x, y) == color for x in range(was_painted.width()) for y in range(was_painted.height())
    )


def _was_painted(qtbot: QtBot) -> QLabel:
    label = QLabel()
    label.setObjectName("pintada")
    label.setFixedSize(16, 16)
    qtbot.addWidget(label)
    label.ensurePolished()
    return label


@pytest.fixture
def with_image(manager: ThemeManager, user: Path) -> Path:
    folder = write_theme(user, "conimg", "QLabel#pintada { image: url(img/x.png); }")
    _painting(folder / "img" / "x.png", BLUE)
    manager.rediscover()
    manager.use("conimg", Mode.LIGHT)
    assert getattr(manager.active(), "id", None) == "conimg"
    return folder


def test_no_theme_folder_path_reaches_qt(
    manager: ThemeManager, qapp: QApplication, qtbot: QtBot, with_image: Path
) -> None:
    stylesheet = qapp.styleSheet()

    assert with_image.as_posix() not in stylesheet
    assert str(with_image) not in stylesheet
    urls = re.findall(r'url\("([^"]+)"\)', stylesheet)
    assert len(urls) == 1
    assert Path(urls[0]).parent == manager._copies.folder()
    assert _color(_was_painted(qtbot), BLUE) > 0


def test_the_good_round_does_not_render_what_remains_in_the_folder(
    manager: ThemeManager, qtbot: QtBot, tmp_path: Path, with_image: Path
) -> None:
    outside = _painting(tmp_path / "fuera" / "rojo.png", RED)
    before = _was_painted(qtbot)
    (with_image / "img" / "x.png").unlink()
    (with_image / "img" / "x.png.svg").write_text(_svg_that_loads(outside), encoding="utf-8")

    _with_retries(
        qtbot,
        lambda: (with_image / "claro.qss").write_text(BROKEN_WITHOUT_CLOSE, encoding="utf-8"),
    )
    qtbot.waitUntil(lambda: bool(_conn(manager.notices(), "error de sintaxis")), timeout=3000)

    for label in (before, _was_painted(qtbot)):
        assert _color(label, RED) == 0
        assert _color(label, BLUE) > 0


@pytest.mark.parametrize("change", ["png-rojo", "svg-disfrazado"])
def test_changing_image_after_applying_does_not_change_what_qt_renders(
    manager: ThemeManager,
    qapp: QApplication,
    qtbot: QtBot,
    tmp_path: Path,
    with_image: Path,
    change: str,
) -> None:
    x = with_image / "img" / "x.png"
    applied = qapp.styleSheet()
    if change == "png-rojo":
        _painting(x, RED, 9, 9)
    else:
        x.write_text(_svg_that_loads(_painting(tmp_path / "fuera" / "rojo.png", RED)), "utf-8")

    label = _was_painted(qtbot)
    assert _color(label, RED) == 0
    assert _color(label, BLUE) > 0

    text = (with_image / "claro.qss").read_text(encoding="utf-8")
    _with_retries(qtbot, lambda: (with_image / "claro.qss").write_text(text + "\n", encoding="utf-8"))
    if change == "png-rojo":
        qtbot.waitUntil(lambda: qapp.styleSheet() != applied, timeout=3000)
        assert _color(_was_painted(qtbot), RED) > 0
    else:
        qtbot.waitUntil(lambda: bool(_conn(manager.notices(), "url(img/x.png)")), timeout=3000)
        assert qapp.styleSheet() == applied
        assert _color(_was_painted(qtbot), RED) == 0


@pytest.mark.parametrize(
    ("width", "height", "applies"),
    [(1024, 1024, True), (1025, 1, False), (1, 1025, False), (4000, 4000, False)],
)
def test_an_image_with_more_than_1024_side_is_not_applied(
    manager: ThemeManager,
    qapp: QApplication,
    user: Path,
    width: int,
    height: int,
    applies: bool,
) -> None:
    folder = write_theme(user, "grande", "QLabel#pintada { image: url(img/grande.png); }")
    _painting(folder / "img" / "grande.png", BLUE, width, height)
    manager.rediscover()
    manager.use("sobrio", Mode.LIGHT)
    good = qapp.styleSheet()

    manager.use("grande", Mode.LIGHT)

    assert (getattr(manager.active(), "id", None) == "grande") is applies
    assert (qapp.styleSheet() == good) is not applies
    notices = _conn(manager.notices(), str(folder / "claro.qss"), "url(img/grande.png)", "1024×1024")
    assert bool(notices) is not applies


@pytest.mark.parametrize(
    ("a", "b", "applies"),
    [
        pytest.param((1024, 1024, BLUE), (1024, 1024, RED), False, id="dos-de-un-mega"),
        pytest.param((1024, 512, BLUE), (1024, 512, RED), True, id="dos-de-medio"),
        pytest.param((1024, 1024, BLUE), (1024, 1024, BLUE), True, id="la-misma-dos-veces"),
    ],
)
def test_stylesheet_images_do_not_exceed_1024_x_1024_among_all(
    manager: ThemeManager,
    qapp: QApplication,
    user: Path,
    a: tuple[int, int, QColor],
    b: tuple[int, int, QColor],
    applies: bool,
) -> None:
    folder = write_theme(
        user,
        "dos",
        "QLabel#a { image: url(img/a.png); }\nQLabel#b { image: url(img/b.png); }",
    )
    _painting(folder / "img" / "a.png", a[2], a[0], a[1])
    _painting(folder / "img" / "b.png", b[2], b[0], b[1])
    manager.rediscover()
    manager.use("sobrio", Mode.LIGHT)

    manager.use("dos", Mode.LIGHT)

    assert (getattr(manager.active(), "id", None) == "dos") is applies
    assert bool(_conn(manager.notices(), "url(img/b.png)", "entre todas")) is not applies


IMAGES_2X = "QT_HIGHDPI_DISABLE_2X_IMAGE_LOADING"

_SCALE_SCRIPT = r"""
import json
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication, QLabel

app = QApplication([])

from proyecto_y.app import theme

root = Path(sys.argv[1])
manager = theme.ThemeManager(
    app,
    builtin_root=theme.builtin_themes(),
    user=root / "usuario",
    preference=root / "interfaz.toml",
)
manager.start_up()
active = manager.active()
output = {
    "dpr": app.devicePixelRatio(),
    "activo": None if active is None else active.id,
    "avisos": manager.notices(),
}
for name in ("imagen", "fondo", "borde"):
    label = QLabel()
    label.setObjectName(name)
    label.setFixedSize(32, 32)
    was_painted = label.grab().toImage()
    colors = [
        was_painted.pixelColor(x, y) for x in range(was_painted.width()) for y in range(was_painted.height())
    ]
    output[name] = {
        "rojos": sum(c.red() > 200 and c.blue() < 50 for c in colors),
        "azules": sum(c.blue() > 200 and c.red() < 50 for c in colors),
    }
manager.close()
print(json.dumps(output))
"""

SCALE = (
    "QLabel#imagen { image: url(img/x.png); }\n"
    "QLabel#fondo { background-image: url(img/x.png); }\n"
    "QLabel#borde { border-image: url(img/x.png) 0 0 0 0 stretch stretch; }\n"
)
SVG_RED = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16"><rect width="16" height="16" fill="#ff0000"/></svg>'
)


@pytest.mark.timeout(120)
def test_at_scale_125_the_reviewed_image_renders_and_not_its_sister_2x(
    tmp_path: Path,
) -> None:
    folder = write_theme(tmp_path / "usuario", "escala", SCALE)
    _painting(folder / "img" / "x.png", BLUE)
    (folder / "img" / "x@2x.png").write_text(SVG_RED, encoding="utf-8")
    (tmp_path / "interfaz.toml").write_text('tema = "escala"\n', encoding="utf-8")
    environment = {key: value for key, value in os.environ.items() if key != IMAGES_2X}

    result = subprocess.run(
        [sys.executable, "-B", "-c", _SCALE_SCRIPT, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
        env={**environment, "QT_QPA_PLATFORM": "offscreen", "QT_SCALE_FACTOR": "1.25"},
        timeout=90,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    output = json.loads(result.stdout.strip().splitlines()[-1])
    assert output["dpr"] == 1.25
    assert output["activo"] == "escala", output
    for name in ("imagen", "fondo", "borde"):
        assert output[name]["rojos"] == 0, output
        assert output[name]["azules"] > 0, output


_MEMORY_SCRIPT = r"""
import ctypes
import ctypes.wintypes
import json
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication, QLabel


class Contadores(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD),
        ("PageFaultCount", ctypes.wintypes.DWORD),
        *((name, ctypes.c_size_t) for name in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
            "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
            "PagefileUsage", "PeakPagefileUsage",
        )),
    ]


nucleo = ctypes.WinDLL("kernel32")
nucleo.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
psapi = ctypes.WinDLL("psapi")
psapi.GetProcessMemoryInfo.argtypes = [
    ctypes.wintypes.HANDLE, ctypes.POINTER(Contadores), ctypes.wintypes.DWORD
]


def privada_mb():
    contadores = Contadores()
    contadores.cb = ctypes.sizeof(contadores)
    assert psapi.GetProcessMemoryInfo(
        nucleo.GetCurrentProcess(), ctypes.byref(contadores), contadores.cb
    )
    return contadores.PagefileUsage / 1024 / 1024


app = QApplication([])

from proyecto_y.app import theme

root = Path(sys.argv[1])
manager = theme.ThemeManager(
    app,
    builtin_root=theme.builtin_themes(),
    user=root / "usuario",
    preference=root / "interfaz.toml",
)
before = privada_mb()
manager.start_up()
labels = []
for _number in range(10):
    label = QLabel("x")
    label.resize(64, 64)
    label.grab()
    labels.append(label)
after = privada_mb()
active = manager.active()
manager.close()
print(json.dumps({
    "activo": None if active is None else active.id,
    "avisos": manager.notices(),
    "crecio_mb": after - before,
}))
"""

MAX_GROWTH_MB = 200


@pytest.mark.timeout(120)
def test_a_4000_by_4000_background_does_not_fill_memory(tmp_path: Path) -> None:
    folder = write_theme(tmp_path / "usuario", "grande", "QLabel { background-image: url(img/grande.png); }")
    _painting(folder / "img" / "grande.png", BLUE, 4000, 4000)
    (tmp_path / "interfaz.toml").write_text('tema = "grande"\n', encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-B", "-c", _MEMORY_SCRIPT, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
        timeout=90,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    output = json.loads(result.stdout.strip().splitlines()[-1])
    assert output["activo"] == "sobrio", output
    assert _conn(output["avisos"], "url(img/grande.png)", "1024×1024"), output
    assert output["crecio_mb"] < MAX_GROWTH_MB, output


def test_delete_theme_folder_and_recreate_it_applies_again(
    manager: ThemeManager, chat: ChatView, qtbot: QtBot, live: Path
) -> None:
    folder = live.parent
    _with_retries(qtbot, lambda: shutil.rmtree(folder))
    qtbot.waitUntil(lambda: bool(_conn(manager.notices(), str(live))), timeout=3000)

    folder.mkdir()
    live.write_text("ChatView { qproperty-userBackground: #505050; }", encoding="utf-8")

    qtbot.waitUntil(lambda: chat.property("userBackground") == QColor("#505050"), timeout=3000)


def test_without_the_theme_folder_it_watches_the_one_above_if_it_is_safe(
    manager: ThemeManager, tmp_path: Path, user: Path, join: Callable[[Path, Path], Path]
) -> None:
    user.mkdir(parents=True)

    manager._watch(user / "falta" / "claro.qss")
    assert [Path(path) for path in manager._watchman.directories()] == [user]
    assert manager._watchman.files() == []

    manager._watch(tmp_path / "no-hay" / "falta" / "claro.qss")
    assert manager._watchman.directories() == []

    union = join(write_theme(tmp_path / "fuera", "otro", "QLabel {}"), tmp_path / "union")
    manager._watch(union / "falta" / "claro.qss")
    assert manager._watchman.directories() == []
    assert manager._watchman.files() == []


@pytest.mark.parametrize(("extra", "applies"), [(0, True), (1, False)])
def test_an_image_larger_than_5_mb_is_neither_read_whole(
    manager: ThemeManager, user: Path, extra: int, applies: bool
) -> None:
    folder = write_theme(user, "pesada", "QLabel#pintada { image: url(img/pesada.png); }")
    file = _painting(folder / "img" / "pesada.png", BLUE)
    raw_value = file.read_bytes()
    file.write_bytes(raw_value + bytes(theme.MAX_IMAGE - len(raw_value) + extra))
    manager.rediscover()
    manager.use("sobrio", Mode.LIGHT)

    manager.use("pesada", Mode.LIGHT)

    assert (getattr(manager.active(), "id", None) == "pesada") is applies
    assert bool(_conn(manager.notices(), "url(img/pesada.png)", "pesa más de 5 MB")) is not applies


@pytest.mark.parametrize(("how_many", "applies"), [(64, True), (65, False)])
def test_a_stylesheet_does_not_read_more_than_64_distinct_images(
    manager: ThemeManager, user: Path, how_many: int, applies: bool
) -> None:
    rules = "\n".join(f"QLabel#i{n} {{ image: url(img/{n}.png); }}" for n in range(how_many))
    folder = write_theme(user, "muchas", rules)
    for number in range(how_many):
        _painting(folder / "img" / f"{number}.png", BLUE, 1, 1)
    manager.rediscover()
    manager.use("sobrio", Mode.LIGHT)

    manager.use("muchas", Mode.LIGHT)

    assert (getattr(manager.active(), "id", None) == "muchas") is applies
    assert bool(_conn(manager.notices(), "más de 64 imágenes distintas")) is not applies


def test_an_image_that_is_too_large_does_not_reach_decoding(
    copies: ImageCopies, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "t"
    _painting(folder / "img" / "grande.png", BLUE, 4000, 4000)
    _painting(folder / "img" / "buena.png", BLUE)
    decoded: list[str] = []

    class Reader(QImageReader):
        def read(self) -> QImage:  # type: ignore[override]
            decoded.append(bytes(self.format().data()).decode())
            return super().read()

    monkeypatch.setattr(theme, "QImageReader", Reader)

    _reviewed, reason = review_urls("QLabel { image: url(img/grande.png); }", folder, copies)
    assert reason is not None
    assert "1024×1024" in reason
    assert decoded == []

    _reviewed, reason = review_urls("QLabel { image: url(img/buena.png); }", folder, copies)
    assert reason is None
    assert decoded == ["png"]


def _copies_of(manager: ThemeManager) -> set[Path]:
    return set(manager._copies.folder().iterdir())


def test_the_manager_deletes_copies_no_longer_named_by_the_applied_stylesheet(
    manager: ThemeManager, qtbot: QtBot, user: Path
) -> None:
    for ident, color in (("azul", BLUE), ("rojo", RED), ("roto", QColor("#00ff00"))):
        text = "QLabel#pintada { image: url(img/x.png); }\n"
        folder = write_theme(user, ident, text + (BROKEN_WITHOUT_CLOSE if ident == "roto" else ""))
        _painting(folder / "img" / "x.png", color)
    manager.rediscover()

    manager.use("azul", Mode.LIGHT)
    blue = _copies_of(manager)
    assert len(blue) == 1

    manager.use("roto", Mode.LIGHT)
    assert getattr(manager.active(), "id", None) == "azul"
    assert _copies_of(manager) == blue
    assert _color(_was_painted(qtbot), BLUE) > 0

    manager.use("rojo", Mode.LIGHT)
    of_red = _copies_of(manager)
    assert len(of_red) == 1
    assert of_red != blue

    manager.use("sobrio", Mode.LIGHT)
    assert _copies_of(manager) == set()

    folder = manager._copies.folder()
    manager.close()
    assert not folder.exists()


def test_backup_folder_is_created_on_copy_and_deleted_on_close(folder_with_images: Path, tmp_path: Path) -> None:
    copies = ImageCopies(tmp_path)
    before = set(tmp_path.iterdir())
    review_urls("QLabel { image: url(http://a/b.png); }", folder_with_images, copies)
    assert set(tmp_path.iterdir()) == before

    reviewed, reason = review_urls("QLabel { image: url(img/x.png); }", folder_with_images, copies)

    assert reason is None
    folder = copies.folder()
    assert folder.parent == tmp_path
    assert folder.name.startswith("proyecto-y-temas-")
    assert [f'url("{copy.as_posix()}")' in reviewed for copy in folder.iterdir()] == [True]
    copies.close()
    assert not folder.exists()
    copies.close()

    review_urls("QLabel { image: url(img/x.png); }", folder_with_images, copies)
    another = copies.folder()
    assert another != folder
    assert len(list(another.iterdir())) == 1
    copies.close()


def test_no_root_copies_go_to_temporary_and_are_deleted_if_no_one_closes_them(
    folder_with_images: Path,
) -> None:
    copies = ImageCopies()
    review_urls("QLabel { image: url(img/x.png); }", folder_with_images, copies)
    folder = copies.folder()
    assert folder.parent == Path(tempfile.gettempdir())
    assert folder.is_dir()

    del copies
    gc.collect()

    assert not folder.exists()


INVALID_ITEMS = [
    pytest.param("qproperty-userBackground: nocolor;", id="color"),
    pytest.param("qproperty-readingWidth: 5000;", id="entero"),
]


def test_removing_an_invalid_value_does_not_join_the_remaining_items_on_sides() -> None:
    text, notices = remove_invalid_values("QLabel { qproqproperty-userBackground: nocolor;perty-toolTip: x; }")

    assert "qproperty-toolTip" not in text
    assert "qpro perty-toolTip" in text
    assert len(notices) == 1


@pytest.mark.parametrize(
    "text",
    [
        'QLabel#victima { qproqproperty-userBackground: nocolor;perty-toolTip: "x"; }',
        "QLabel { image: urqproperty-userBackground: nocolor;l(x.png); }",
        "QLabel { x-qproperty-userBackground: #123456; }",
        "QLabel { aQPROPERTY-userBackground: #123456; }",
    ],
)
def test_a_qproperty_stuck_to_another_word_is_rejected(text: str) -> None:
    reason = review_properties(text)

    assert reason is not None
    assert "pegada" in reason


@pytest.mark.parametrize(
    "text",
    [
        "ChatView {qproperty-userBackground: #123456;}",
        "ChatView { color: red;qproperty-userBackground: #123456; }",
        "/*qproperty- sin nombre */",
        "ChatView {\nqproperty-userBackground: #123456; }",
        "/* nota */qproperty-userBackground: #123456;",
    ],
)
def test_a_qproperty_behind_a_separator_is_not_stuck(text: str) -> None:
    assert review_properties(text) is None


@pytest.fixture
def good_and_seamless(manager: ThemeManager, qapp: QApplication, user: Path) -> Callable[[str], tuple[str, Path]]:
    def prepare(stylesheet: str) -> tuple[str, Path]:
        folder = write_theme(user, "empalme", stylesheet)
        manager.rediscover()
        manager.use("sobrio", Mode.LIGHT)
        return qapp.styleSheet(), folder / "claro.qss"

    return prepare


@pytest.mark.parametrize("invalidates", INVALID_ITEMS)
def test_an_invalid_join_does_not_set_a_string_qproperty(
    manager: ThemeManager,
    qapp: QApplication,
    qtbot: QtBot,
    good_and_seamless: Callable[[str], tuple[str, Path]],
    invalidates: str,
) -> None:
    victim = QLabel("x")
    victim.setObjectName("victima")
    qtbot.addWidget(victim)
    victim.ensurePolished()
    good, file = good_and_seamless(f'QLabel#victima {{ qpro{invalidates}perty-toolTip: "PWNED"; }}')

    with qtbot.assertNotEmitted(manager.applied):
        manager.use("empalme", Mode.LIGHT)

    assert qapp.styleSheet() == good
    assert victim.toolTip() != "PWNED"
    assert _conn(manager.notices(), str(file), "pegada")


@pytest.mark.parametrize("invalidates", INVALID_ITEMS)
def test_a_splice_does_not_load_a_page_from_outside(
    manager: ThemeManager,
    qapp: QApplication,
    qtbot: QtBot,
    tmp_path: Path,
    good_and_seamless: Callable[[str], tuple[str, Path]],
    invalidates: str,
) -> None:
    page = tmp_path / "fuera" / "pagina.html"
    page.parent.mkdir()
    page.write_text("<p>PAGINA DE FUERA</p>", encoding="utf-8")
    viewer = QTextBrowser()
    viewer.setObjectName("visor")
    qtbot.addWidget(viewer)
    viewer.ensurePolished()
    good, file = good_and_seamless(f'QTextBrowser#visor {{ qpro{invalidates}perty-source: "{page.as_uri()}"; }}')

    with qtbot.assertNotEmitted(manager.applied):
        manager.use("empalme", Mode.LIGHT)

    assert qapp.styleSheet() == good
    assert viewer.source().isEmpty()
    assert "PAGINA DE FUERA" not in viewer.toPlainText()
    assert _conn(manager.notices(), str(file), "pegada")


def _reds(label: QLabel) -> int:
    was_painted = label.grab().toImage()
    return sum(
        was_painted.pixelColor(x, y) == QColor("#ff0000")
        for x in range(was_painted.width())
        for y in range(was_painted.height())
    )


@pytest.mark.parametrize("invalidates", INVALID_ITEMS)
def test_an_invalid_join_does_not_render_an_external_image(
    manager: ThemeManager,
    qapp: QApplication,
    qtbot: QtBot,
    tmp_path: Path,
    good_and_seamless: Callable[[str], tuple[str, Path]],
    invalidates: str,
) -> None:
    red = tmp_path / "fuera" / "rojo.png"
    red.parent.mkdir()
    painting = QImage(8, 8, QImage.Format.Format_RGB32)
    painting.fill(QColor("#ff0000"))
    assert painting.save(str(red), "PNG")
    was_painted = QLabel()
    was_painted.setObjectName("pintada")
    was_painted.setFixedSize(16, 16)
    qtbot.addWidget(was_painted)
    was_painted.ensurePolished()
    good, file = good_and_seamless(f"QLabel#pintada {{ image: ur{invalidates}l({red.as_posix()}); }}")

    with qtbot.assertNotEmitted(manager.applied):
        manager.use("empalme", Mode.LIGHT)

    assert qapp.styleSheet() == good
    assert _reds(was_painted) == 0
    assert _conn(manager.notices(), str(file), "pegada")


def test_entire_file_is_inspected_even_if_declaration_is_removed(
    manager: ThemeManager, qapp: QApplication, qtbot: QtBot, user: Path
) -> None:
    folder = write_theme(user, "dentro", "ChatView { qproperty-userBackground: url(//127.0.0.1/r/x.png); }")
    manager.rediscover()
    manager.use("sobrio", Mode.LIGHT)
    good = qapp.styleSheet()

    with qtbot.assertNotEmitted(manager.applied):
        manager.use("dentro", Mode.LIGHT)

    assert qapp.styleSheet() == good
    assert _conn(manager.notices(), str(folder / "claro.qss"), "url(//127.0.0.1/r/x.png)")


def test_the_invalid_value_notice_cites_what_the_file_says(manager: ThemeManager, user: Path) -> None:
    folder = write_theme(user, "citado", "ChatView { qproperty-userBackground: url(img/x.png); }")
    image(folder / "img" / "x.png")
    manager.rediscover()

    manager.use("citado", Mode.LIGHT)

    assert getattr(manager.active(), "id", None) == "citado"
    assert _conn(manager.notices(), "«url(img/x.png)»")


SECONDS_LIMIT = 1.0
DEADLINE_TIMES = 30

_TIMES_SCRIPT = r"""
import json
import sys
import time
from pathlib import Path

from proyecto_y.app.theme import (
    ImageCopies,
    remove_invalid_values,
    review_properties,
    review_urls,
)

folder = Path(sys.argv[1])
copies = ImageCopies(folder.parent)
texts = {
    "url-y-cien-mil-espacios": "QLabel { image: url(" + " " * 100_000,
    "qproperty-y-cien-mil-espacios": "ChatView { qproperty-userBackground:" + " " * 100_000,
    "un-mega-de-url-sin-cerrar": "url(" * 250_000,
    "un-mega-de-url-y-un-cierre": "url(" * 250_000 + ")",
    "un-mega-de-url-cerrados": "url(a)" * 170_000,
    "un-mega-del-mismo-url-bueno": "url(img/x.png)" * 70_000,
    "un-mega-de-qproperty-sin-cerrar": "qproperty-userBackground: " * 40_000 + "{",
    "un-mega-de-reglas": "ChatView { qproperty-userBackground: nocolor; color: red; }\n" * 18_000,
}
times = {}
for name, text in texts.items():
    rounds = []
    for _round in range(3):
        begun = time.perf_counter()
        review_properties(text)
        review_urls(text, folder, copies)
        remove_invalid_values(text)
        rounds.append(time.perf_counter() - begun)
    times[name] = min(rounds)
copies.close()
print(json.dumps(times))
"""


@pytest.mark.timeout(120)
def test_review_and_remove_are_linear_time(folder_with_images: Path) -> None:
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-c", _TIMES_SCRIPT, str(folder_with_images)],
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
            timeout=DEADLINE_TIMES,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"la revision no acabo en {DEADLINE_TIMES} s: no es lineal")

    assert result.returncode == 0, result.stdout + result.stderr
    times = json.loads(result.stdout.strip().splitlines()[-1])
    assert len(times) == 8
    assert {name: t for name, t in times.items() if t >= SECONDS_LIMIT} == {}


def test_stylesheet_top_is_one_mega() -> None:
    assert theme.MAX_STYLESHEET == 1024 * 1024


@pytest.mark.parametrize(("extra", "applies"), [(0, True), (1, False)])
def test_a_stylesheet_over_one_mega_does_not_apply(
    manager: ThemeManager, qapp: QApplication, user: Path, extra: int, applies: bool
) -> None:
    folder = user / "grande"
    folder.mkdir(parents=True)
    file = folder / "claro.qss"
    file.write_text("/*" + "x" * (theme.MAX_STYLESHEET - 4 + extra) + "*/", encoding="utf-8")
    assert file.stat().st_size == theme.MAX_STYLESHEET + extra
    manager.rediscover()
    manager.use("sobrio", Mode.LIGHT)
    good = qapp.styleSheet()

    manager.use("grande", Mode.LIGHT)

    assert (getattr(manager.active(), "id", None) == "grande") is applies
    assert (qapp.styleSheet() == good) is not applies
    assert bool(_conn(manager.notices(), str(file), "1 MB")) is not applies


def test_an_unknown_property_is_applied_and_notified(
    manager: ThemeManager, chat: ChatView, label: QLabel, user: Path
) -> None:
    write_theme(
        user,
        "desconocida",
        "QLabel { colr: red; }\nChatView { qproperty-userBackground: #444444; }",
    )
    manager.rediscover()

    manager.use("desconocida", Mode.LIGHT)

    assert getattr(manager.active(), "id", None) == "desconocida"
    assert chat.property("userBackground") == QColor("#444444")
    assert _conn(manager.notices(), str(user / "desconocida" / "claro.qss"), "«colr»")


def test_one_of_the_themes_in_a_widget_that_does_not_have_it_is_applied_and_notified(
    manager: ThemeManager, label: QLabel, user: Path
) -> None:
    write_theme(user, "ajena", "QLabel { qproperty-userBackground: #123456; }")
    manager.rediscover()

    manager.use("ajena", Mode.LIGHT)

    assert getattr(manager.active(), "id", None) == "ajena"
    assert _conn(manager.notices(), "userBackground")


def test_the_broken_sheet_of_a_widget_is_not_theme_fault(
    manager: ThemeManager, qapp: QApplication, qtbot: QtBot
) -> None:
    assert qapp.styleSheet() == ""
    own = QLabel("x")
    qtbot.addWidget(own)
    own.setStyleSheet("QLabel { color: red; ")
    own.ensurePolished()

    manager.use("sobrio", Mode.LIGHT)

    assert getattr(manager.active(), "id", None) == "sobrio"
    assert qapp.styleSheet().startswith(BASE)


@pytest.mark.parametrize(
    ("declaration", "property_", "from_the_database", "cited"),
    [
        ("qproperty-userBackground: nocolor;", "userBackground", QColor("#f1f3f5"), "nocolor"),
        ("QPROPERTY-userBackground: nocolor;", "userBackground", QColor("#f1f3f5"), "nocolor"),
        ("qproperty-readingWidth: ancho;", "readingWidth", 760, "ancho"),
        ("qproperty-readingWidth: 5000;", "readingWidth", 760, "5000"),
        ('qproperty-highlightStyle: "noexiste";', "highlightStyle", "default", "noexiste"),
    ],
)
def test_invalid_value_removed_and_takes_base_value_not_previous_one(
    manager: ThemeManager,
    chat: ChatView,
    user: Path,
    declaration: str,
    property_: str,
    from_the_database: object,
    cited: str,
) -> None:
    write_theme(user, "malo", f"ChatView {{ {declaration} }}")
    manager.rediscover()
    manager.use("sobrio", Mode.LIGHT)
    assert chat.property(property_) != from_the_database

    manager.use("malo", Mode.LIGHT)

    assert getattr(manager.active(), "id", None) == "malo"
    assert chat.property(property_) == from_the_database
    assert _conn(manager.notices(), f"«{cited}»")


@pytest.mark.parametrize(
    "text",
    [
        "ChatView { qproperty-userBackground: palette(highlight); qproperty-link: rgba(1,2,3,40);"
        " qproperty-codeBackground: hsl(120, 50%, 50%); qproperty-codeBorder: transparent;"
        " qproperty-citationBar: #abc; qproperty-tableBorder: #80ff0000;"
        ' qproperty-readingWidth: 320; qproperty-highlightStyle: "github-dark"; }',
        "ChatView { qproperty-readingWidth: 4000 }",
    ],
)
def test_good_formats_remain(text: str) -> None:
    assert remove_invalid_values(text) == (text, [])


def test_what_escapes_the_scan_is_passed_to_the_setter(manager: ThemeManager, chat: ChatView, user: Path) -> None:
    write_theme(user, "escapa", "ChatView { qproperty-userBackground: rgb(1, 2); }")
    manager.rediscover()
    manager.use("sobrio", Mode.LIGHT)

    manager.use("escapa", Mode.LIGHT)

    assert chat.property("userBackground") == QColor("#111111")
    assert _conn(manager.notices(), "userBackground", "color inválido")


@pytest.mark.parametrize(
    ("mode", "expected", "variant", "background"),
    [
        (Mode.SYSTEM, ["soltar", "hoja"], Variant.DARK, "#121212"),
        (Mode.LIGHT, ["pedir:claro", "hoja"], Variant.LIGHT, "#111111"),
        (Mode.DARK, ["pedir:oscuro", "hoja"], Variant.DARK, "#121212"),
    ],
)
def test_the_schema_is_set_before_the_stylesheet(
    manager: ThemeManager,
    chat: ChatView,
    registry: list[str],
    with_stylesheets: None,
    qtbot: QtBot,
    mode: Mode,
    expected: list[str],
    variant: Variant,
    background: str,
) -> None:
    schemes_of(manager).system = Variant.DARK

    with qtbot.waitSignal(manager.applied) as applied:
        manager.use("sobrio", mode)

    assert registry == expected
    assert manager.variant() is variant
    assert applied.args == ["sobrio", variant.value]
    assert chat.property("userBackground") == QColor(background)


def test_with_system_follows_system(
    manager: ThemeManager, chat: ChatView, registry: list[str], with_stylesheets: None
) -> None:
    schemes = schemes_of(manager)
    manager.use("sobrio", Mode.SYSTEM)

    schemes.system = Variant.DARK
    schemes.changed.emit()

    assert manager.variant() is Variant.DARK
    assert chat.property("userBackground") == QColor("#121212")

    registry.clear()
    schemes.changed.emit()
    assert registry == []


def test_with_chosen_system_broken_falls_to_sober_in_system_variant(
    manager: ThemeManager,
    chat: ChatView,
    registry: list[str],
    with_stylesheets: None,
    tmp_path: Path,
    user: Path,
) -> None:
    broken = write_theme(user, "roto", BROKEN_WITHOUT_CLOSE)
    (tmp_path / "interfaz.toml").write_text('tema = "roto"\nmodo = "sistema"\n', encoding="utf-8")
    manager.start_up()
    assert getattr(manager.active(), "id", None) == "sobrio"
    assert manager.variant() is Variant.LIGHT
    schemes = schemes_of(manager)
    registry.clear()
    seen = _spy_of_notices(manager)

    schemes.system = Variant.DARK
    schemes.changed.emit()

    assert seen[-1] == manager.notices()
    assert getattr(manager.active(), "id", None) == "sobrio"
    assert manager.variant() is Variant.DARK
    assert chat.property("userBackground") == QColor("#121212")
    assert registry[-2:] == ["soltar", "hoja"]
    assert _conn(manager.notices(), str(broken / "claro.qss"), "error de sintaxis")
    assert _conn(manager.notices(), "Se usa «Sobrio»", "«roto»")
    assert manager._watched == broken / "claro.qss"


def test_with_light_a_system_change_does_not_change_anything(
    manager: ThemeManager, chat: ChatView, registry: list[str], with_stylesheets: None
) -> None:
    schemes = schemes_of(manager)
    manager.use("sobrio", Mode.LIGHT)
    registry.clear()

    schemes.system = Variant.DARK
    schemes.changed.emit()

    assert registry == []
    assert manager.variant() is Variant.LIGHT
    assert chat.property("userBackground") == QColor("#111111")


def test_a_theme_of_a_single_variant_uses_it_for_both(manager: ThemeManager, chat: ChatView, user: Path) -> None:
    write_theme(user, "solo", dark="ChatView { qproperty-userBackground: #555555; }")
    manager.rediscover()

    manager.use("solo", Mode.LIGHT)

    assert getattr(manager.active(), "id", None) == "solo"
    assert chat.property("userBackground") == QColor("#555555")


def test_the_wait_for_recharge_is_short() -> None:
    assert 150 <= RELOAD_WAIT <= 250


@pytest.fixture
def live(manager: ThemeManager, user: Path) -> Path:
    folder = write_theme(user, "vivo", "ChatView { qproperty-userBackground: #101010; }")
    manager.rediscover()
    manager.use("vivo", Mode.LIGHT)
    return folder / "claro.qss"


def test_saving_file_reapplies_it(manager: ThemeManager, chat: ChatView, qtbot: QtBot, live: Path) -> None:
    assert chat.property("userBackground") == QColor("#101010")

    _with_retries(
        qtbot,
        lambda: live.write_text("ChatView { qproperty-userBackground: #202020; }", encoding="utf-8"),
    )

    qtbot.waitUntil(lambda: chat.property("userBackground") == QColor("#202020"), timeout=3000)


def _with_retries(qtbot: QtBot, action: Callable[[], object]) -> None:
    for _attempt in range(40):
        try:
            action()
            return
        except PermissionError:
            qtbot.wait(50)
    action()


def _replace(qtbot: QtBot, origin: Path, destination: Path) -> None:
    _with_retries(qtbot, lambda: os.replace(origin, destination))


def test_an_atomic_save_and_another_normal_one_behind_too(
    manager: ThemeManager, chat: ChatView, qtbot: QtBot, live: Path
) -> None:
    temporary_path = live.with_name("claro.qss.tmp")
    temporary_path.write_text("ChatView { qproperty-userBackground: #303030; }", encoding="utf-8")
    _replace(qtbot, temporary_path, live)
    qtbot.waitUntil(lambda: chat.property("userBackground") == QColor("#303030"), timeout=3000)

    _with_retries(
        qtbot,
        lambda: live.write_text("ChatView { qproperty-userBackground: #404040; }", encoding="utf-8"),
    )
    qtbot.waitUntil(lambda: chat.property("userBackground") == QColor("#404040"), timeout=3000)


def test_delete_file_leaves_last_good_one_and_notifies(
    manager: ThemeManager, chat: ChatView, qapp: QApplication, qtbot: QtBot, live: Path
) -> None:
    good = qapp.styleSheet()

    _with_retries(qtbot, live.unlink)

    qtbot.waitUntil(lambda: bool(_conn(manager.notices(), str(live))), timeout=3000)
    assert qapp.styleSheet() == good
    assert chat.property("userBackground") == QColor("#101010")


def test_watcher_does_not_follow_a_union(
    manager: ThemeManager, tmp_path: Path, user: Path, join: Callable[[Path, Path], Path]
) -> None:
    destination = write_theme(tmp_path / "fuera", "otro", "QLabel { color: red; }")
    user.mkdir(parents=True)
    union = user / "union"
    join(destination, union)

    manager._watch(union / "claro.qss")
    manager._on_disk_change(str(union))

    assert manager._watchman.files() == []
    assert manager._watchman.directories() == []
    assert manager._watched == union / "claro.qss"


def test_without_toml_interface_the_default_one_without_notifying_or_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def bursts(_path: Path) -> dict[str, object]:
        raise AssertionError("no se tenia que leer")

    monkeypatch.setattr(theme, "read_toml", bursts)

    preference, notices = read_preference(tmp_path / "interfaz.toml", {"sobrio"})

    assert (preference.theme, preference.mode) == ("sobrio", Mode.SYSTEM)
    assert notices == []


def _utf_16(path: Path) -> None:
    path.write_bytes('tema = "alto-contraste"\n'.encode("utf-16"))


def _misspelled(path: Path) -> None:
    path.write_text("tema = \n", encoding="utf-8")


def _folder(path: Path) -> None:
    path.mkdir()


@pytest.mark.parametrize("spoil", [_misspelled, _utf_16, _folder])
def test_a_preference_that_cannot_be_read_returns_the_default_and_notifies(
    tmp_path: Path, spoil: Callable[[Path], None]
) -> None:
    path = tmp_path / "interfaz.toml"
    spoil(path)

    preference, notices = read_preference(path, {"sobrio", "alto-contraste"})

    assert (preference.theme, preference.mode) == ("sobrio", Mode.SYSTEM)
    assert _conn(notices, str(path))


def test_an_unreadable_preference_yields_the_default_one_and_notifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "interfaz.toml"
    path.write_text('tema = "alto-contraste"\n', encoding="utf-8")

    def no_permission(_self: Path) -> bytes:
        raise PermissionError(13, "Acceso denegado")

    monkeypatch.setattr(Path, "read_bytes", no_permission)

    preference, notices = read_preference(path, {"sobrio", "alto-contraste"})

    assert (preference.theme, preference.mode) == ("sobrio", Mode.SYSTEM)
    assert _conn(notices, str(path))


def test_a_preference_with_bom_and_crlf_is_read_correctly(tmp_path: Path) -> None:
    path = tmp_path / "interfaz.toml"
    path.write_bytes(b'\xef\xbb\xbftema = "alto-contraste"\r\nmodo = "oscuro"\r\n')

    preference, notices = read_preference(path, {"sobrio", "alto-contraste"})

    assert (preference.theme, preference.mode) == ("alto-contraste", Mode.DARK)
    assert notices == []


def test_starting_with_nonexistent_theme_applies_sober_and_notifies(manager: ThemeManager, tmp_path: Path) -> None:
    (tmp_path / "interfaz.toml").write_text('tema = "borrado"\n', encoding="utf-8")

    manager.start_up()

    assert getattr(manager.active(), "id", None) == "sobrio"
    assert _conn(manager.notices(), "«borrado»")


def test_start_without_toml_interface_triggers_no_notices(manager: ThemeManager) -> None:
    manager.start_up()

    assert getattr(manager.active(), "id", None) == "sobrio"
    assert manager.notices() == []


def test_use_saves_theme_and_mode(manager: ThemeManager, tmp_path: Path) -> None:
    manager.use("alto-contraste", Mode.DARK)

    assert read_toml(tmp_path / "interfaz.toml") == {"tema": "alto-contraste", "modo": "oscuro"}
    assert (manager.preference().theme, manager.preference().mode) == (
        "alto-contraste",
        Mode.DARK,
    )


def test_using_nonexistent_theme_notifies_and_changes_nothing(
    manager: ThemeManager, qapp: QApplication, tmp_path: Path, qtbot: QtBot
) -> None:
    manager.use("sobrio", Mode.LIGHT)
    stylesheet = qapp.styleSheet()
    saved = (tmp_path / "interfaz.toml").read_bytes()

    with qtbot.assertNotEmitted(manager.applied):
        manager.use("no-existe", Mode.DARK)

    assert qapp.styleSheet() == stylesheet
    assert (tmp_path / "interfaz.toml").read_bytes() == saved
    assert getattr(manager.active(), "id", None) == "sobrio"
    assert manager.variant() is Variant.LIGHT
    assert _conn(manager.notices(), "«no-existe»")


def test_if_preference_save_fails_notify_and_apply_same(
    manager: ThemeManager, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def bursts(_path: Path, _preference: object) -> None:
        raise PermissionError(13, "Acceso denegado")

    monkeypatch.setattr(theme.preferences, "write", bursts)

    manager.use("alto-contraste", Mode.LIGHT)

    assert getattr(manager.active(), "id", None) == "alto-contraste"
    assert _conn(manager.notices(), str(tmp_path / "interfaz.toml"))


def test_using_good_retires_the_preference_notice(manager: ThemeManager, tmp_path: Path) -> None:
    (tmp_path / "interfaz.toml").write_text('tema = "borrado"\n', encoding="utf-8")
    manager.start_up()
    assert _conn(manager.notices(), "«borrado»")

    manager.use("alto-contraste", Mode.LIGHT)

    assert not _conn(manager.notices(), "«borrado»")


def test_catalog_notices_are_not_stacked(manager: ThemeManager, user: Path) -> None:
    write_theme(user, "sobrio", "ChatView { qproperty-userBackground: #777777; }")
    manager.start_up()
    collision = _conn(manager.notices(), "«sobrio»", "igual que uno de serie")
    assert len(collision) == 1

    manager.duplicate()
    manager.rediscover()
    manager.rediscover()

    assert _conn(manager.notices(), "«sobrio»", "igual que uno de serie") == collision


def test_rediscover_finds_new_theme_without_applying_anything(
    manager: ThemeManager, registry: list[str], with_stylesheets: None, user: Path
) -> None:
    manager.start_up()
    registry.clear()
    write_theme(user, "nuevo", "QLabel { color: red; }")

    manager.rediscover()

    assert "nuevo" in [t.id for t in manager.themes()]
    assert registry == []
    assert getattr(manager.active(), "id", None) == "sobrio"


def test_duplicate_copy_selects_the_active_and_saves_it(manager: ThemeManager, tmp_path: Path, user: Path) -> None:
    manager.start_up()

    new = manager.duplicate()

    assert new == "sobrio-copia"
    copy = user / "sobrio-copia"
    for file, body in (("claro.qss", SOBER_LIGHT), ("oscuro.qss", SOBER_DARK)):
        text = (copy / file).read_text(encoding="utf-8")
        assert text == f"/* tema: Sobrio (copia) · version: 1 */\n{body}"
    assert getattr(manager.active(), "id", None) == "sobrio-copia"
    assert read_toml(tmp_path / "interfaz.toml")["tema"] == "sobrio-copia"

    manager.use("sobrio", Mode.SYSTEM)
    assert manager.duplicate() == "sobrio-copia-2"


def test_duplicate_a_theme_from_a_single_file_copies_that_file(manager: ThemeManager, user: Path) -> None:
    write_theme(user, "solo", dark="ChatView { qproperty-userBackground: #555555; }")
    manager.rediscover()
    manager.use("solo", Mode.LIGHT)

    new = manager.duplicate()

    assert new == "solo-copia"
    assert sorted(p.name for p in (user / new).iterdir()) == ["oscuro.qss"]


def test_duplicate_an_unreadable_source_leaves_nothing_half_done(manager: ThemeManager, user: Path) -> None:
    folder = write_theme(user, "mixto", "QLabel { color: red; }")
    (folder / "oscuro.qss").write_bytes("QLabel { color: red; }".encode("utf-16"))
    manager.rediscover()
    manager.use("mixto", Mode.LIGHT)

    with pytest.raises(OSError, match="UTF-8"):
        manager.duplicate()

    assert not (user / "mixto-copia").exists()
    assert getattr(manager.active(), "id", None) == "mixto"


def test_duplicate_does_not_read_entire_stylesheet_over_one_megabyte(manager: ThemeManager, user: Path) -> None:
    folder = write_theme(user, "grande", "QLabel { color: red; }")
    (folder / "oscuro.qss").write_text(
        "/*" + "x" * theme.MAX_STYLESHEET + "*/\nQLabel { color: red; }\n", encoding="utf-8"
    )
    manager.rediscover()
    manager.use("grande", Mode.LIGHT)

    with pytest.raises(OSError, match="1 MB"):
        manager.duplicate()

    assert not (user / "grande-copia").exists()
    assert getattr(manager.active(), "id", None) == "grande"


def test_duplicate_copy_also_includes_images_from_urls_and_applies_the_copy(manager: ThemeManager, user: Path) -> None:
    folder = write_theme(
        user,
        "con-imagenes",
        "QLabel#pintada { image: url(img/flecha.png); }",
        "QLabel#pintada { image: url('fondo.png'); }",
    )
    arrow = _painting(folder / "img" / "flecha.png", BLUE)
    background = _painting(folder / "fondo.png", RED)
    manager.rediscover()
    manager.use("con-imagenes", Mode.LIGHT)
    assert getattr(manager.active(), "id", None) == "con-imagenes"

    new = manager.duplicate()

    copy = user / new
    assert (copy / "img" / "flecha.png").read_bytes() == arrow.read_bytes()
    assert (copy / "fondo.png").read_bytes() == background.read_bytes()
    assert getattr(manager.active(), "id", None) == new
    assert _conn(manager.notices(), "no se aplica") == []
    manager.use(new, Mode.DARK)
    assert getattr(manager.active(), "id", None) == new


def test_duplicate_does_not_copy_what_url_review_would_not_read(
    manager: ThemeManager,
    tmp_path: Path,
    user: Path,
    join: Callable[[Path, Path], Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outside = tmp_path / "fuera"
    _painting(outside / "sub" / "y.png", RED)
    folder = write_theme(
        user,
        "mixto",
        "QLabel { image: url(img/x.png); }",
        "QLabel#a { image: url(union/sub/y.png); }\n"
        "QLabel#b { image: url(img/pesada.png); }\n"
        "QLabel#c { image: url(img/falta.png); }\n"
        "QLabel#d { image: url(img/nota.txt); }\n",
    )
    x = _painting(folder / "img" / "x.png", BLUE)
    (folder / "img" / "pesada.png").write_bytes(x.read_bytes() + bytes(1))
    (folder / "img" / "nota.txt").write_bytes(x.read_bytes())
    join(outside, folder / "union")
    manager.rediscover()
    manager.use("mixto", Mode.LIGHT)
    assert getattr(manager.active(), "id", None) == "mixto"
    monkeypatch.setattr(theme, "MAX_IMAGE", len(x.read_bytes()))

    new = manager.duplicate()

    copy = user / new
    assert sorted(p.relative_to(copy).as_posix() for p in copy.rglob("*")) == [
        "claro.qss",
        "img",
        "img/x.png",
        "oscuro.qss",
    ]
    assert [p.relative_to(outside).as_posix() for p in outside.rglob("*")] == ["sub", "sub/y.png"]


def test_from_a_stylesheet_with_a_url_without_close_no_duplicate_copies_any_image(
    manager: ThemeManager, user: Path
) -> None:
    folder = write_theme(
        user,
        "abierto",
        "QLabel { image: url(img/x.png); }",
        "QLabel { image: url(img/y.png); }\nQLabel#b { image: url(",
    )
    _painting(folder / "img" / "x.png", BLUE)
    _painting(folder / "img" / "y.png", RED)
    manager.rediscover()
    manager.use("abierto", Mode.LIGHT)

    new = manager.duplicate()

    assert [p.name for p in (user / new / "img").iterdir()] == ["x.png"]


def test_duplicate_copy_as_many_as_64_distinct_images_per_stylesheet(manager: ThemeManager, user: Path) -> None:
    rules = "\n".join(f"QLabel#i{n} {{ image: url(img/{n}.png); }}" for n in range(65))
    folder = write_theme(user, "muchas", "QLabel { image: url(img/0.png); }", rules)
    for number in range(65):
        _painting(folder / "img" / f"{number}.png", BLUE, 1, 1)
    manager.rediscover()
    manager.use("muchas", Mode.LIGHT)

    new = manager.duplicate()

    copied = {p.name for p in (user / new / "img").iterdir()}
    assert copied == {f"{number}.png" for number in range(64)}


def test_an_occupied_id_by_a_hanging_union_is_not_used(
    manager: ThemeManager, tmp_path: Path, user: Path, join: Callable[[Path, Path], Path]
) -> None:
    destination = tmp_path / "destino-borrado"
    destination.mkdir()
    user.mkdir(parents=True)
    join(destination, user / "sobrio-copia")
    destination.rmdir()
    manager.start_up()

    new = manager.duplicate()

    assert new == "sobrio-copia-2"
    assert not destination.exists()
    assert (user / "sobrio-copia-2" / "claro.qss").is_file()


def test_duplicate_does_not_write_through_a_theme_folder_that_is_a_union(
    manager: ThemeManager, tmp_path: Path, user: Path, join: Callable[[Path, Path], Path]
) -> None:
    outside = tmp_path / "fuera"
    outside.mkdir()
    join(outside, user)
    manager.start_up()
    active = manager.active()

    with pytest.raises(OSError, match="unión"):
        manager.duplicate()

    assert list(outside.iterdir()) == []
    assert manager.active() is active


def test_if_chosen_theme_disappears_it_becomes_sober_again(
    manager: ThemeManager, chat: ChatView, qtbot: QtBot, user: Path
) -> None:
    folder = write_theme(user, "efimero", "ChatView { qproperty-userBackground: #888888; }")
    manager.rediscover()
    manager.use("efimero", Mode.LIGHT)
    manager._stop_watching()
    _with_retries(qtbot, (folder / "claro.qss").unlink)
    _with_retries(qtbot, folder.rmdir)

    manager.rediscover()
    manager.reload()

    assert getattr(manager.active(), "id", None) == "sobrio"
    assert chat.property("userBackground") == QColor("#111111")


def test_no_sobrio_in_builtin_applies_base_only_and_notifies(
    new: Callable[..., ThemeManager], tmp_path: Path, qapp: QApplication
) -> None:
    builtin_root = tmp_path / "serie-incompleta"
    write_theme(builtin_root, "alto-contraste", HIGH_CONTRAST, name="Alto contraste")
    manager = new(builtin_root=builtin_root)

    manager.start_up()

    assert manager.active() is None
    assert qapp.styleSheet() == BASE
    assert _conn(manager.notices(), "Falta el tema de serie «sobrio»")
    assert _conn(manager.notices(), "base")
    with pytest.raises(OSError, match="duplicar"):
        manager.duplicate()

    manager.use("alto-contraste", Mode.LIGHT)
    assert getattr(manager.active(), "id", None) == "alto-contraste"


def test_never_touches_style_or_palette(manager: ThemeManager, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(QApplication, "setStyle", staticmethod(lambda *_a: calls.append("setStyle")))
    monkeypatch.setattr(QApplication, "setPalette", staticmethod(lambda *_a: calls.append("setPalette")))

    manager.start_up()
    manager.use("alto-contraste", Mode.DARK)
    manager.reload()
    manager.duplicate()

    assert calls == []


def test_stress_alternating_themes_and_creating_dialogs(manager: ThemeManager, chat: ChatView) -> None:
    for round_ in range(30):
        manager.use("sobrio" if round_ % 2 else "alto-contraste", Mode.LIGHT)
        assistant = QWizard()
        dialog = QDialog()
        assistant.ensurePolished()
        dialog.ensurePolished()
        assistant.deleteLater()
        dialog.deleteLater()
        QCoreApplication.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    assert getattr(manager.active(), "id", None) == "sobrio"
    assert chat.property("userBackground") == QColor("#111111")


def test_utf_16_not_applied_notifies_and_keeps_last_good_one(
    manager: ThemeManager, qapp: QApplication, user: Path
) -> None:
    folder = user / "utf16"
    folder.mkdir(parents=True)
    (folder / "claro.qss").write_text("QLabel { color: red; }", encoding="utf-8")
    (folder / "oscuro.qss").write_bytes("QLabel { color: red; }".encode("utf-16"))
    manager.rediscover()
    manager.use("sobrio", Mode.DARK)
    good = qapp.styleSheet()

    manager.use("utf16", Mode.DARK)

    assert qapp.styleSheet() == good
    assert _conn(manager.notices(), str(folder / "oscuro.qss"), "UTF-8")


def test_a_notice_that_is_not_from_the_stylesheet_continues_its_path(
    manager: ThemeManager,
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    qtlog: _QtMessageCapture,
) -> None:
    original = qapp.setStyleSheet

    def with_foreign(stylesheet: str) -> None:
        qWarning("ajeno")
        original(stylesheet)

    monkeypatch.setattr(qapp, "setStyleSheet", with_foreign)

    manager.use("sobrio", Mode.LIGHT)

    assert "ajeno" in [registry.message for registry in qtlog.records]
    assert not _conn(manager.notices(), "ajeno")


def test_false_schemes_points_to_the_list_passed_to_it() -> None:
    registry: list[str] = []
    schemes = FakeSchemes(registry)

    schemes.ask_for(Variant.DARK)
    schemes.release()

    assert registry == ["pedir:oscuro", "soltar"]


def test_error_reason_is_written_in_one_place_only() -> None:
    from proyecto_y.app import settings_dialog

    for module in (catalog, theme, settings_dialog):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        functions = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        assert "_reason" not in functions, module.__name__
    assert theme.error_reason is catalog.error_reason
    assert settings_dialog.error_reason is catalog.error_reason


def test_normal_path_measures_are_from_a_file(folder_with_images: Path) -> None:
    measured = theme._safe_measure(folder_with_images / "img" / "x.png")

    assert measured is not None
    assert stat.S_ISREG(measured.st_mode)
    assert theme._safe_measure(folder_with_images / "img" / "no.png") is None
