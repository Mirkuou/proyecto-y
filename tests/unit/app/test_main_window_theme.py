from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QPoint, Qt
from PySide6.QtWidgets import QMessageBox
from pytestqt.qtbot import QtBot

from proyecto_y.app.bridge import Engine
from proyecto_y.app.main_window import MainWindow
from proyecto_y.app.settings_dialog import SettingsDialog
from proyecto_y.app.theme import ThemeManager
from proyecto_y.appearance import Mode
from unit.app.theme_helpers import BROKEN, write_theme
from unit.app.window_helpers import point_columns


def _window(qtbot: QtBot, engine: Engine, manager: ThemeManager | None) -> MainWindow:
    window = MainWindow(engine, theme=manager)
    qtbot.addWidget(window)
    return window


def test_the_theme_notice_is_plain_text_with_name_and_hidden_without_notices(
    qtbot: QtBot, engine: Engine, manager: ThemeManager
) -> None:
    window = _window(qtbot, engine, manager)

    assert manager.notices() == []
    assert not window.theme_notice.isVisibleTo(window)
    assert window.theme_notice.objectName() == "themeNotice"
    assert window.theme_notice.textFormat() == Qt.TextFormat.PlainText
    assert window.theme_notice.accessibleName() == "Aviso del tema"
    assert window.theme_notice.wordWrap()


def test_the_theme_notice_goes_below_the_voice(qtbot: QtBot, engine: Engine, manager: ThemeManager) -> None:
    window = _window(qtbot, engine, manager)

    panel = window.download_voice_button.parentWidget()
    assert panel is not None
    column = panel.layout()
    assert column is not None
    assert column.indexOf(window.theme_notice) == column.indexOf(window.download_voice_button) + 1


BORDER = "#composer { border: 4px solid #d5d9de; }\n"
FILLER = "#box { padding-left: 6px; }\n"


@pytest.mark.parametrize(
    ("stylesheet", "offset"),
    [(BORDER, 3), (FILLER, 6), (BORDER + FILLER, 9)],
    ids=["borde", "relleno", "los-dos"],
)
def test_the_point_follows_the_box_text_with_the_theme_border_and_fill(
    qtbot: QtBot,
    engine: Engine,
    manager: ThemeManager,
    tmp_path: Path,
    stylesheet: str,
    offset: int,
) -> None:
    window = _window(qtbot, engine, manager)
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.resize(1180, 760)
    window.show()
    window._state.turn(True)
    write_theme(tmp_path / "usuario", "grueso", stylesheet, name="Grueso")
    manager.rediscover()
    line, box = window.status_line, window.composer.box

    def drift() -> int:
        for _ in range(3):
            QCoreApplication.processEvents()
        columns = point_columns(line)
        assert columns
        point = line.mapTo(window, QPoint(0, 0)).x() + min(columns)
        text = box.viewport().mapTo(window, QPoint(0, 0)).x()
        return point - (text + round(box.document().documentMargin()))

    assert line.isVisible()
    assert abs(drift()) <= 2
    sobrio = window.composer.text_indent()

    manager.use("grueso", Mode.LIGHT)

    assert manager.notices() == []
    assert abs(drift()) <= 2
    assert window.composer.text_indent() == sobrio + offset

    manager.use("sobrio", Mode.LIGHT)

    assert abs(drift()) <= 2
    assert window.composer.text_indent() == sobrio


def test_a_broken_theme_is_seen_with_its_path_and_one_good_removes_it(
    qtbot: QtBot, engine: Engine, manager: ThemeManager, tmp_path: Path
) -> None:
    window = _window(qtbot, engine, manager)
    file = write_theme(tmp_path / "usuario", "roto", BROKEN) / "claro.qss"
    manager.rediscover()

    manager.use("roto", Mode.LIGHT)

    assert window.theme_notice.isVisibleTo(window)
    assert str(file) in window.theme_notice.text()

    manager.use("sobrio", Mode.LIGHT)

    assert not window.theme_notice.isVisibleTo(window)
    assert window.theme_notice.text() == ""


def test_screen_reader_reads_theme_notice(qtbot: QtBot, engine: Engine, manager: ThemeManager, tmp_path: Path) -> None:
    window = _window(qtbot, engine, manager)
    write_theme(tmp_path / "usuario", "roto", BROKEN)
    manager.rediscover()
    assert window.theme_notice.accessibleDescription() == ""

    manager.use("roto", Mode.LIGHT)

    assert window.theme_notice.accessibleDescription() == window.theme_notice.text()
    assert window.theme_notice.accessibleDescription()

    manager.use("sobrio", Mode.LIGHT)

    assert window.theme_notice.accessibleDescription() == ""


def test_a_new_notice_is_added_without_deleting_preference_notices(
    qtbot: QtBot, engine: Engine, non_started_manager: ThemeManager, tmp_path: Path
) -> None:
    (tmp_path / "interfaz.toml").write_text('tema = "borrado"\n', encoding="utf-8")
    non_started_manager.start_up()
    window = _window(qtbot, engine, non_started_manager)
    assert "«borrado»" in window.theme_notice.text()

    non_started_manager.use("no-existe", Mode.LIGHT)

    text = window.theme_notice.text()
    assert "«borrado»" in text
    assert "«no-existe»" in text
    assert text == "\n".join(non_started_manager.notices())
    assert window.theme_notice.isVisibleTo(window)


def _view_settings(monkeypatch: pytest.MonkeyPatch) -> list[tuple[bool, object]]:
    seen: list[tuple[bool, object]] = []

    def exec_(self: SettingsDialog) -> int:
        seen.append((self.appearance.isVisibleTo(self), self.theme_selector.currentData()))
        return 0

    monkeypatch.setattr(SettingsDialog, "exec", exec_)
    return seen


def test_settings_receives_manager(
    qtbot: QtBot, engine: Engine, manager: ThemeManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = _window(qtbot, engine, manager)
    manager.use("alto-contraste", Mode.LIGHT)
    seen = _view_settings(monkeypatch)

    window.settings_button.click()

    assert seen == [(True, "alto-contraste")]


def test_after_closing_settings_theme_notices_stay_with_manager(
    qtbot: QtBot,
    engine: Engine,
    non_started_manager: ThemeManager,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    is_empty = tmp_path / "usuario" / "vacia"
    is_empty.mkdir(parents=True)
    non_started_manager.start_up()
    window = _window(qtbot, engine, non_started_manager)
    assert str(is_empty) in window.theme_notice.text()
    is_empty.rmdir()
    monkeypatch.setattr(SettingsDialog, "exec", lambda _self: 0)

    window.settings_button.click()

    assert non_started_manager.notices() == []
    assert not window.theme_notice.isVisibleTo(window)


@pytest.mark.parametrize("guardian_blows_up_at", ["_fill_themes", "exec"])
def test_if_settings_blows_up_theme_notice_stays_with_manager(
    qtbot: QtBot,
    engine: Engine,
    non_started_manager: ThemeManager,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    guardian_blows_up_at: str,
) -> None:
    is_empty = tmp_path / "usuario" / "vacia"
    is_empty.mkdir(parents=True)
    non_started_manager.start_up()
    window = _window(qtbot, engine, non_started_manager)
    assert str(is_empty) in window.theme_notice.text()
    is_empty.rmdir()

    def bursts(_self: SettingsDialog) -> int:
        raise TimeoutError("el motor no respondio a tiempo")

    monkeypatch.setattr(SettingsDialog, guardian_blows_up_at, bursts)
    texts: list[str] = []

    def fake_exec(box: QMessageBox) -> int:
        texts.append(box.text())
        return int(QMessageBox.StandardButton.Ok)

    monkeypatch.setattr(QMessageBox, "exec", fake_exec)

    window.settings_button.click()

    assert len(texts) == 1
    assert "el motor no respondio a tiempo" in texts[0]
    assert non_started_manager.notices() == []
    assert not window.theme_notice.isVisibleTo(window)


def test_rediscovering_removing_a_notice_repaints_the_window_and_settings_without_closing_it(
    qtbot: QtBot, engine: Engine, non_started_manager: ThemeManager, tmp_path: Path
) -> None:
    is_empty = tmp_path / "usuario" / "vacia"
    is_empty.mkdir(parents=True)
    non_started_manager.start_up()
    window = _window(qtbot, engine, non_started_manager)
    settings = SettingsDialog(engine, None, theme=non_started_manager)
    qtbot.addWidget(settings)
    assert str(is_empty) in window.theme_notice.text()
    assert str(is_empty) in settings.theme_notice.text()
    is_empty.rmdir()

    non_started_manager.rediscover()

    assert non_started_manager.notices() == []
    assert (window.theme_notice.text(), settings.theme_notice.text()) == ("", "")
    assert not window.theme_notice.isVisibleTo(window)
    assert not settings.theme_notice.isVisibleTo(settings)


def test_the_notice_of_the_theme_exists_and_is_hidden(qtbot: QtBot, engine: Engine) -> None:
    window = _window(qtbot, engine, None)

    assert window.theme_notice.objectName() == "themeNotice"
    assert not window.theme_notice.isVisibleTo(window)


def test_no_settings_manager_opens_without_manager(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = _window(qtbot, engine, None)
    seen = _view_settings(monkeypatch)

    window.settings_button.click()

    assert seen == [(False, None)]
    assert not window.theme_notice.isVisibleTo(window)


def test_in_application_order_startup_notices_are_visible(
    qtbot: QtBot, engine: Engine, non_started_manager: ThemeManager, tmp_path: Path
) -> None:
    (tmp_path / "interfaz.toml").write_text('tema = "borrado"\n', encoding="utf-8")
    window = _window(qtbot, engine, non_started_manager)
    assert not window.theme_notice.isVisibleTo(window)

    non_started_manager.start_up()

    assert window.theme_notice.isVisibleTo(window)
    assert "«borrado»" in window.theme_notice.text()


def test_starting_with_chosen_broken_appears_in_window(
    qtbot: QtBot, engine: Engine, non_started_manager: ThemeManager, tmp_path: Path
) -> None:
    file = write_theme(tmp_path / "usuario", "roto", BROKEN) / "claro.qss"
    (tmp_path / "interfaz.toml").write_text('tema = "roto"\nmodo = "claro"\n', encoding="utf-8")
    window = _window(qtbot, engine, non_started_manager)

    non_started_manager.start_up()

    assert getattr(non_started_manager.active(), "id", None) == "sobrio"
    assert window.theme_notice.text() == "\n".join(non_started_manager.notices())
    assert str(file) in window.theme_notice.text()
    assert window.theme_notice.isVisibleTo(window)


def test_with_manager_and_without_opening_conversations_the_bar_fills_when_shown(
    qtbot: QtBot, engine: Engine, manager: ThemeManager
) -> None:
    conv = engine.create_conversation("la de siempre")
    window = _window(qtbot, engine, manager)
    assert window.items.titles() == []
    assert window._grouped_day is None

    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.show()

    assert window.items.titles() == ["la de siempre"]
    assert window.items.active_conversation() == conv
    assert window._grouped_day is not None
