from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PySide6.QtCore import SIGNAL, QCoreApplication, QEvent, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QLineEdit,
    QMessageBox,
    QTableWidget,
    QWidget,
)
from pytestqt.qtbot import QtBot

from proyecto_y.app import settings_dialog
from proyecto_y.app.settings_dialog import (
    EMPTY_KEY_TEXT,
    WITHDRAWAL_CONFIRMATION_TEXT,
    YOURS_LABEL,
    SettingsDialog,
    create_theme_notice,
    month_start,
    render_theme_notices,
)
from proyecto_y.app.theme import ThemeManager
from proyecto_y.appearance import Mode, Preference, Variant
from proyecto_y.config.toml_io import read_toml
from unit.app.theme_helpers import BROKEN, sample_manager, write_theme


class FakeEngine:
    def __init__(self) -> None:
        self.saved_items: list[tuple[str, str]] = []
        self.retired_items: list[str] = []
        self.reloads = 0
        self._available_ones = [("local", False)]
        self._omitted = ["anthropic"]
        self._problem: str | None = None

    def providers(self) -> list[tuple[str, bool]]:
        return list(self._available_ones)

    def omitted(self) -> list[str]:
        return list(self._omitted)

    def detail(self, identifier: str) -> tuple[str, int, bool] | None:
        return "qwen3.5:9b", 32768, False

    def save_key(self, provider: str, key: str) -> None:
        self.saved_items.append((provider, key))
        self._available_ones.append((provider, True))
        self._omitted.remove(provider)
        self.reloads += 1

    def retire_key(self, provider: str) -> None:
        self.retired_items.append(provider)
        self._available_ones = [p for p in self._available_ones if p[0] != provider]
        self._omitted.append(provider)
        self.reloads += 1

    def reload_catalog(self) -> None:
        self.reloads += 1

    def spending(self, conv_id: int | None = None, since: datetime | None = None) -> float:
        if conv_id is not None:
            return 1.5
        return 10.0 if since is not None else 42.0

    def config_path(self):
        from pathlib import Path

        return Path("C:/datos/proveedores.toml")

    def problem(self) -> str | None:
        return self._problem


def _row_of(dialog: SettingsDialog, identifier: str) -> int:
    for row in range(dialog.table.rowCount()):
        cell = dialog.table.item(row, 0)
        if cell is not None and cell.text() == identifier:
            return row
    raise AssertionError(f"{identifier!r} no esta en la tabla")


@pytest.fixture
def dialog(qtbot: QtBot) -> SettingsDialog:
    widget = SettingsDialog(FakeEngine(), conv_id=7)
    qtbot.addWidget(widget)
    return widget


def test_month_start_is_in_utc() -> None:
    beginning = month_start()
    assert beginning.tzinfo is UTC
    assert (beginning.day, beginning.hour, beginning.minute, beginning.second) == (1, 0, 0, 0)


def test_the_usable_and_skipped_items_table(dialog: SettingsDialog) -> None:
    assert dialog.table.rowCount() == 2
    first_column = [dialog.table.item(f, 0).text() for f in range(2)]
    assert first_column == ["local", "anthropic"]


def test_from_an_omitted_only_known_facts_are_stated(dialog: SettingsDialog) -> None:
    assert dialog.table.item(1, 1).text() == "—"
    assert "falta la clave" in dialog.table.item(1, 4).text()


def test_saving_key_reload_catalog_and_notify(
    qtbot: QtBot, dialog: SettingsDialog, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dialog, "_request_key", lambda _p: "sk-loquesea")
    dialog.table.setCurrentCell(1, 0)
    with qtbot.waitSignal(dialog.changed_catalog, timeout=1000):
        dialog.put_key()
    assert dialog.engine.saved_items == [("anthropic", "sk-loquesea")]
    assert dialog.engine.reloads == 1
    assert dialog.table.rowCount() == 2


def test_cancel_key_dialog_does_not_save_anything(dialog: SettingsDialog, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dialog, "_request_key", lambda _p: None)
    dialog.table.setCurrentCell(1, 0)
    dialog.put_key()
    assert dialog.engine.saved_items == []


def test_spending_distinguishes_the_three_totals(dialog: SettingsDialog) -> None:
    text = dialog.spending.text()
    assert "1.5000" in text
    assert "10.0000" in text
    assert "42.0000" in text


def test_request_key_returns_none_if_user_cancels(dialog: SettingsDialog, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "proyecto_y.app.settings_dialog.QInputDialog.getText",
        lambda *a, **k: ("sk-loquesea", False),
    )
    assert dialog._request_key("anthropic") is None


def test_request_key_hides_typing_content(dialog: SettingsDialog, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []

    def spy(*args: object, **kwargs: object) -> tuple[str, bool]:
        seen.extend(args)
        seen.extend(kwargs.values())
        return ("sk", True)

    monkeypatch.setattr("proyecto_y.app.settings_dialog.QInputDialog.getText", spy)
    dialog._request_key("anthropic")
    assert QLineEdit.EchoMode.Password in seen


def _spy_critical_notices(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    notices: list[str] = []

    def _fake_exec(self: QMessageBox) -> int:
        notices.append(self.text())
        return int(QMessageBox.StandardButton.Ok)

    monkeypatch.setattr(QMessageBox, "exec", _fake_exec)
    return notices


def test_failure_while_saving_notifies_without_key_and_doesnt_blow_up(
    qtbot: QtBot, dialog: SettingsDialog, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _bursts(_provider: str, _key: str) -> None:
        raise TimeoutError("el motor no respondio a tiempo")

    monkeypatch.setattr(dialog.engine, "save_key", _bursts)
    monkeypatch.setattr(dialog, "_request_key", lambda _p: "sk-secreta-de-verdad")
    notices = _spy_critical_notices(monkeypatch)
    dialog.table.setCurrentCell(1, 0)
    with qtbot.assertNotEmitted(dialog.changed_catalog):
        dialog.put_key()
    assert len(notices) == 1
    assert "sk-secreta-de-verdad" not in notices[0]
    assert "anthropic" in notices[0]


def test_failure_while_reload_notifies_without_blowing_up(
    qtbot: QtBot, dialog: SettingsDialog, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _bursts() -> None:
        raise TimeoutError("el motor no respondio a tiempo")

    monkeypatch.setattr(dialog.engine, "reload_catalog", _bursts)
    notices = _spy_critical_notices(monkeypatch)
    with qtbot.assertNotEmitted(dialog.changed_catalog):
        dialog.reload()
    assert len(notices) == 1


def test_failure_on_retiring_notifies_without_blowing_up(
    qtbot: QtBot, dialog: SettingsDialog, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dialog, "_request_key", lambda _p: "sk-loquesea")
    dialog.table.setCurrentCell(1, 0)
    dialog.put_key()
    row = _row_of(dialog, "anthropic")
    dialog.table.setCurrentCell(row, 0)

    def _bursts(_provider: str) -> None:
        raise RuntimeError("simula pywintypes.error del backend real")

    monkeypatch.setattr(dialog.engine, "retire_key", _bursts)
    monkeypatch.setattr(dialog, "_confirm_withdrawal", lambda _p: True)
    notices = _spy_critical_notices(monkeypatch)
    with qtbot.assertNotEmitted(dialog.changed_catalog):
        dialog.retire_key()
    assert len(notices) == 1
    assert "anthropic" in notices[0]


def test_critical_notices_do_not_interpret_html_from_a_provider_id(
    dialog: SettingsDialog, monkeypatch: pytest.MonkeyPatch
) -> None:
    formats: list[Qt.TextFormat] = []

    def _fake_exec(self: QMessageBox) -> int:
        formats.append(self.textFormat())
        return int(QMessageBox.StandardButton.Ok)

    monkeypatch.setattr(QMessageBox, "exec", _fake_exec)
    dialog._critical_notice("a<b>c")
    assert formats == [Qt.TextFormat.PlainText]


def test_set_button_requires_selection_and_necessity(dialog: SettingsDialog) -> None:
    assert not dialog.set_button.isEnabled(), "arranca sin seleccion"
    assert not dialog.retire_button.isEnabled(), "arranca sin seleccion"

    dialog.table.setCurrentCell(0, 0)
    assert not dialog.set_button.isEnabled()
    assert not dialog.retire_button.isEnabled(), "local nunca tuvo clave que retirar"

    dialog.table.setCurrentCell(1, 0)
    assert dialog.set_button.isEnabled()
    assert not dialog.retire_button.isEnabled(), "omitido no tiene clave guardada"


def _without_modal_dialog(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fails(*_args: object, **_kwargs: object) -> QMessageBox.StandardButton:
        pytest.fail("no debia mostrarse ningun aviso: el guardian debia detenerlo antes")

    monkeypatch.setattr(QMessageBox, "critical", _fails)


def test_sets_key_on_a_local_is_no_op(dialog: SettingsDialog, monkeypatch: pytest.MonkeyPatch) -> None:
    _without_modal_dialog(monkeypatch)
    monkeypatch.setattr(dialog, "_request_key", lambda _p: "sk-huerfana")
    dialog.table.setCurrentCell(0, 0)
    dialog.put_key()
    assert dialog.engine.saved_items == []


def test_retiring_without_selection_is_no_op(dialog: SettingsDialog, monkeypatch: pytest.MonkeyPatch) -> None:
    _without_modal_dialog(monkeypatch)
    assert dialog.table.currentRow() == -1
    dialog.retire_key()
    assert dialog.engine.retired_items == []


def test_the_table_is_single_selection(dialog: SettingsDialog) -> None:
    assert dialog.table.selectionMode() == QTableWidget.SelectionMode.SingleSelection


def test_retiring_asks_for_confirmation(qtbot: QtBot, dialog: SettingsDialog, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dialog, "_request_key", lambda _p: "sk-loquesea")
    dialog.table.setCurrentCell(1, 0)
    dialog.put_key()
    row = _row_of(dialog, "anthropic")
    dialog.table.setCurrentCell(row, 0)

    monkeypatch.setattr(dialog, "_confirm_withdrawal", lambda _p: False)
    dialog.retire_key()
    assert dialog.engine.retired_items == []

    monkeypatch.setattr(dialog, "_confirm_withdrawal", lambda _p: True)
    with qtbot.waitSignal(dialog.changed_catalog, timeout=1000):
        dialog.retire_key()
    assert dialog.engine.retired_items == ["anthropic"]


def test_dialog_retirement_does_not_promise_more(dialog: SettingsDialog) -> None:
    from PySide6.QtCore import Qt

    dialog_msg = dialog._withdrawal_dialog("anthropic")
    try:
        assert dialog_msg.text() == WITHDRAWAL_CONFIRMATION_TEXT.format(provider="anthropic")
        assert dialog_msg.textFormat() == Qt.TextFormat.PlainText
        assert dialog_msg.icon() == QMessageBox.Icon.Warning
        assert dialog_msg.defaultButton() == dialog_msg.button(QMessageBox.StandardButton.No)
        assert dialog_msg.button(QMessageBox.StandardButton.Yes).text() == "Retirar"
        assert dialog_msg.button(QMessageBox.StandardButton.No).text() == "Cancelar"
    finally:
        dialog_msg.deleteLater()


def test_refresh_preserves_selection_by_id_not_by_row(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    engine = FakeEngine()
    engine._available_ones = [("local", False), ("openai", True)]
    engine._omitted = ["anthropic", "groq"]
    widget = SettingsDialog(engine, conv_id=None)
    qtbot.addWidget(widget)

    groq_row = _row_of(widget, "groq")
    assert groq_row == 3
    widget.table.setCurrentCell(groq_row, 0)

    monkeypatch.setattr(widget, "_request_key", lambda _p: "sk-groq")
    widget.put_key()

    assert widget._chosen_provider() == "groq"


def test_the_key_is_trimmed_before_saving(dialog: SettingsDialog, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dialog, "_request_key", lambda _p: "  sk-con-espacios \n")
    dialog.table.setCurrentCell(1, 0)
    dialog.put_key()
    assert dialog.engine.saved_items == [("anthropic", "sk-con-espacios")]


def test_a_blank_key_is_not_saved_and_notified(dialog: SettingsDialog, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dialog, "_request_key", lambda _p: "   ")
    notices: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *args, **kwargs: notices.append(args[2]) or QMessageBox.StandardButton.Ok,
    )
    dialog.table.setCurrentCell(1, 0)
    dialog.put_key()
    assert dialog.engine.saved_items == []
    assert notices == [EMPTY_KEY_TEXT]


def test_the_notice_only_appears_if_there_is_a_problem(qtbot: QtBot) -> None:
    engine = FakeEngine()
    widget = SettingsDialog(engine, conv_id=None)
    qtbot.addWidget(widget)
    assert widget.notice.isHidden(), "sin problema, no hay nada que avisar"

    engine._problem = "proveedores.toml no declara ningun proveedor utilizable"
    widget.reload()
    assert not widget.notice.isHidden()
    assert widget.notice.text() == engine._problem


def test_widgets_have_accessible_name(dialog: SettingsDialog) -> None:
    assert dialog.table.accessibleName() == "Proveedores"
    assert dialog.set_button.accessibleName() == "Poner clave"
    assert dialog.retire_button.accessibleName() == "Retirar clave"
    assert dialog.open_button.accessibleName()
    assert dialog.reload_button.accessibleName()


def test_the_saved_cell_of_a_usable_remote(dialog: SettingsDialog, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dialog, "_request_key", lambda _p: "sk-loquesea")
    dialog.table.setCurrentCell(1, 0)
    dialog.put_key()
    row = _row_of(dialog, "anthropic")
    assert dialog.table.item(row, 3).text() == "remoto"
    assert dialog.table.item(row, 4).text() == "guardada"


def test_the_file_path_is_plain_text_and_selectable(dialog: SettingsDialog) -> None:
    assert dialog.path.textFormat() == Qt.TextFormat.PlainText
    assert dialog.path.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByMouse


@pytest.fixture
def app_letter(qapp: QApplication) -> Iterator[Callable[[float], None]]:
    before = QFont(qapp.font())

    def put(points: float) -> None:
        letter = QFont(before)
        letter.setPointSizeF(points)
        qapp.setFont(letter)

    yield put
    qapp.setFont(before)


@pytest.mark.parametrize("rows", [3, 20], ids=["tres", "con-barra-vertical"])
@pytest.mark.parametrize("points", [None, 5.0], ids=["letra-de-la-suite", "letra-pequena"])
def test_opens_with_five_visible_columns(
    qtbot: QtBot,
    manager: ThemeManager,
    app_letter: Callable[[float], None],
    points: float | None,
    rows: int,
) -> None:
    engine = FakeEngine()
    engine._available_ones = [("local", False), ("anthropic", True), ("openai", True)]
    engine._available_ones += [(f"remoto{n}", True) for n in range(rows - 3)]
    engine._omitted = []
    if points is not None:
        app_letter(points)
    dialog = SettingsDialog(engine, conv_id=None, theme=manager)
    qtbot.addWidget(dialog)

    dialog.grab()

    assert not dialog.isVisible()
    assert dialog.testAttribute(Qt.WidgetAttribute.WA_Resized), "show() no lo recalcula"
    table = dialog.table
    assert table.rowCount() == rows
    assert table.verticalScrollBar().isVisibleTo(table) == (rows > 3)
    bar = table.horizontalScrollBar()
    assert bar.maximum() == 0
    assert not bar.isVisibleTo(table)
    key = settings_dialog.COLUMNS.index("Clave")
    assert not table.isColumnHidden(key)
    assert table.columnWidth(key) > 0
    assert table.columnViewportPosition(key) >= 0
    assert table.columnViewportPosition(key) + table.columnWidth(key) <= table.viewport().width()


def _open_with_small_text(qtbot: QtBot, manager: ThemeManager, app_letter: Callable[[float], None]) -> SettingsDialog:
    engine = FakeEngine()
    engine._available_ones = [("local", False), ("anthropic", True), ("openai", True)]
    engine._omitted = []
    app_letter(5.0)
    dialog = SettingsDialog(engine, conv_id=None, theme=manager)
    qtbot.addWidget(dialog)
    return dialog


def test_widen_column_and_reload_does_not_change_neither_the_minimum_nor_the_size(
    qtbot: QtBot, manager: ThemeManager, app_letter: Callable[[float], None]
) -> None:
    dialog = _open_with_small_text(qtbot, manager, app_letter)
    dialog.grab()
    minimum, size, requested = dialog.minimumSizeHint(), dialog.size(), dialog.sizeHint()

    dialog.table.setColumnWidth(1, 400)
    dialog.reload()
    dialog.grab()

    assert dialog.sizeHint() == requested, "de los anchos por defecto, no de los de ahora"
    assert dialog.minimumSizeHint() == minimum
    assert dialog.minimumWidth() <= minimum.width()
    assert dialog.size() == size


def test_can_be_narrowed_below_opening_width(
    qtbot: QtBot, manager: ThemeManager, app_letter: Callable[[float], None]
) -> None:
    dialog = _open_with_small_text(qtbot, manager, app_letter)
    dialog.grab()
    width = dialog.width()

    narrow = dialog.minimumSizeHint().width()
    dialog.resize(narrow, dialog.height())

    assert narrow < width
    assert dialog.width() == narrow


def test_does_not_open_wider_than_the_screen(
    qtbot: QtBot,
    manager: ThemeManager,
    app_letter: Callable[[float], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    no_limit = _open_with_small_text(qtbot, manager, app_letter)
    limit = no_limit.minimumSizeHint().width() + 10
    assert limit < no_limit.width()
    monkeypatch.setattr(SettingsDialog, "_screen_width", lambda _self: limit)

    dialog = _open_with_small_text(qtbot, manager, app_letter)

    assert dialog.width() == limit


def _settings(qtbot: QtBot, manager: ThemeManager | None) -> SettingsDialog:
    widget = SettingsDialog(FakeEngine(), conv_id=None, theme=manager)
    qtbot.addWidget(widget)
    return widget


def _options(combo: QComboBox) -> list[tuple[str, object]]:
    return [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())]


def _choose(combo: QComboBox, datum: str) -> None:
    index = combo.findData(datum)
    assert index >= 0, f"{datum!r} no esta en el selector"
    combo.setCurrentIndex(index)


def test_without_manager_the_appearance_section_is_not_visible(dialog: SettingsDialog) -> None:
    assert not dialog.appearance.isVisibleTo(dialog)


def test_with_manager_the_appearance_section_is_visible(qtbot: QtBot, manager: ThemeManager) -> None:
    dialog = _settings(qtbot, manager)

    assert dialog.appearance.isVisibleTo(dialog)


def test_theme_selector_lists_builtin_series_and_yours_behind(
    qtbot: QtBot, manager: ThemeManager, tmp_path: Path
) -> None:
    write_theme(tmp_path / "usuario", "mio", "QLabel { color: red; }\n", name="Mío")

    dialog = _settings(qtbot, manager)

    assert _options(dialog.theme_selector) == [
        ("Sobrio", "sobrio"),
        ("Alto contraste", "alto-contraste"),
        (f"Mío{YOURS_LABEL}", "mio"),
    ]
    assert YOURS_LABEL == " (tuyo)"
    assert dialog.theme_selector.currentData() == "sobrio"


def test_on_opening_up_it_looks_at_the_catalog_again(qtbot: QtBot, manager: ThemeManager, tmp_path: Path) -> None:
    assert "nuevo" not in [t.id for t in manager.themes()]
    write_theme(tmp_path / "usuario", "nuevo", "QLabel { color: red; }\n")

    dialog = _settings(qtbot, manager)

    index = dialog.theme_selector.findData("nuevo")
    assert index >= 0
    assert dialog.theme_selector.itemText(index) == f"nuevo{YOURS_LABEL}"


def test_chosen_are_the_theme_and_appearance_in_use(qtbot: QtBot, manager: ThemeManager) -> None:
    manager.use("alto-contraste", Mode.DARK)

    dialog = _settings(qtbot, manager)

    assert dialog.theme_selector.currentData() == "alto-contraste"
    assert dialog.appearance_selector.currentData() == "oscuro"


def test_appearance_selector_has_light_and_dark_theme(qtbot: QtBot, manager: ThemeManager) -> None:
    dialog = _settings(qtbot, manager)

    assert _options(dialog.appearance_selector) == [
        ("Sistema", "sistema"),
        ("Claro", "claro"),
        ("Oscuro", "oscuro"),
    ]
    assert dialog.appearance_selector.currentData() == "sistema"


def test_a_preference_whose_theme_is_no_longer_present_chooses_the_default_one(
    qtbot: QtBot, manager: ThemeManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(manager, "preference", lambda: Preference("borrado", Mode.LIGHT))

    dialog = _settings(qtbot, manager)

    assert dialog.theme_selector.currentData() == "sobrio"
    assert dialog.appearance_selector.currentData() == "claro"


def test_appearance_widgets_have_accessible_name(qtbot: QtBot, manager: ThemeManager) -> None:
    dialog = _settings(qtbot, manager)

    assert dialog.theme_selector.accessibleName() == "Tema"
    assert dialog.appearance_selector.accessibleName() == "Apariencia"
    assert dialog.themes_folder_button.accessibleName() == "Abrir carpeta de temas"
    assert dialog.duplicate_theme_button.accessibleName() == "Duplicar este tema"
    assert dialog.theme_notice.accessibleName() == "Aviso del tema"


def test_filling_the_selectors_does_not_count_as_choosing(qtbot: QtBot, manager: ThemeManager, tmp_path: Path) -> None:
    _settings(qtbot, manager)

    assert not (tmp_path / "interfaz.toml").exists()


def test_choose_a_theme_applies_it_immediately_and_saves_it(
    qtbot: QtBot, manager: ThemeManager, tmp_path: Path
) -> None:
    dialog = _settings(qtbot, manager)

    _choose(dialog.theme_selector, "alto-contraste")

    assert getattr(manager.active(), "id", None) == "alto-contraste"
    assert read_toml(tmp_path / "interfaz.toml") == {"tema": "alto-contraste", "modo": "sistema"}


def test_choose_dark_changes_variant_immediately(qtbot: QtBot, manager: ThemeManager, tmp_path: Path) -> None:
    dialog = _settings(qtbot, manager)
    assert manager.variant() is Variant.LIGHT

    _choose(dialog.appearance_selector, "oscuro")

    assert manager.variant() is Variant.DARK
    assert getattr(manager.active(), "id", None) == "sobrio"
    assert read_toml(tmp_path / "interfaz.toml") == {"tema": "sobrio", "modo": "oscuro"}


def test_opening_the_theme_folder_creates_and_opens_it(
    qtbot: QtBot, manager: ThemeManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[QUrl] = []
    monkeypatch.setattr(QDesktopServices, "openUrl", opened.append)
    folder = manager.user_folder()
    assert not folder.exists()
    dialog = _settings(qtbot, manager)

    dialog.themes_folder_button.click()

    assert folder.is_dir()
    assert opened == [QUrl.fromLocalFile(str(folder))]


def test_if_theme_folder_creation_fails_notify_and_open_nothing(
    qtbot: QtBot, manager: ThemeManager, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    opened: list[QUrl] = []
    monkeypatch.setattr(QDesktopServices, "openUrl", opened.append)
    stopper = tmp_path / "tapon"
    stopper.write_text("no soy una carpeta", encoding="utf-8")
    impossible = stopper / "temas"
    monkeypatch.setattr(manager, "user_folder", lambda: impossible)
    dialog = _settings(qtbot, manager)
    notices: list[str] = []
    monkeypatch.setattr(dialog, "_critical_notice", notices.append)

    with pytest.raises(OSError) as expected:
        impossible.mkdir(parents=True, exist_ok=True)
    reason = expected.value.strerror
    assert reason

    dialog.themes_folder_button.click()

    assert opened == []
    assert notices == [f"No se pudo crear la carpeta de temas:\n{impossible}\n{reason}"]
    assert "\\\\" not in notices[0]


def test_a_theme_folder_that_is_a_union_is_not_opened(
    qtbot: QtBot,
    manager: ThemeManager,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    join: Callable[[Path, Path], Path],
) -> None:
    opened: list[QUrl] = []
    monkeypatch.setattr(QDesktopServices, "openUrl", opened.append)
    destination = tmp_path / "destino"
    destination.mkdir()
    folder = join(destination, manager.user_folder())
    dialog = _settings(qtbot, manager)
    notices: list[str] = []
    monkeypatch.setattr(dialog, "_critical_notice", notices.append)
    created_items: list[Path] = []
    original = Path.mkdir

    def mkdir(self: Path, *args: object, **kwargs: object) -> None:
        created_items.append(self)
        original(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "mkdir", mkdir)

    dialog.themes_folder_button.click()

    assert created_items == []
    assert opened == []
    assert notices == [f"La carpeta de temas es un enlace o una unión y no se sigue:\n{folder}"]
    assert list(destination.iterdir()) == []


def test_if_theme_folder_view_fails_notify_and_open_nothing(
    qtbot: QtBot, manager: ThemeManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[QUrl] = []
    monkeypatch.setattr(QDesktopServices, "openUrl", opened.append)
    folder = manager.user_folder()

    def cannot_be_done(path: Path) -> None:
        raise PermissionError(13, "Acceso denegado", str(path))

    monkeypatch.setattr(settings_dialog, "measure_without_following", cannot_be_done)
    dialog = _settings(qtbot, manager)
    notices: list[str] = []
    monkeypatch.setattr(dialog, "_critical_notice", notices.append)

    dialog.themes_folder_button.click()

    assert opened == []
    assert notices == [f"No se pudo mirar la carpeta de temas:\n{folder}\nAcceso denegado"]
    assert not folder.exists()


def test_duplicate_creates_the_copy_selects_it_and_applies_it(
    qtbot: QtBot, manager: ThemeManager, tmp_path: Path
) -> None:
    dialog = _settings(qtbot, manager)

    dialog.duplicate_theme_button.click()

    assert (tmp_path / "usuario" / "sobrio-copia" / "claro.qss").is_file()
    assert dialog.theme_selector.currentData() == "sobrio-copia"
    assert dialog.theme_selector.currentText() == f"Sobrio (copia){YOURS_LABEL}"
    assert getattr(manager.active(), "id", None) == "sobrio-copia"


def test_duplicate_applies_copy_only_once(qtbot: QtBot, manager: ThemeManager) -> None:
    dialog = _settings(qtbot, manager)
    applied: list[str] = []
    manager.applied.connect(lambda ident, _variant: applied.append(ident))

    dialog.duplicate_theme_button.click()

    assert applied == ["sobrio-copia"]


def test_if_duplicate_fails_with_a_manager_error_notify_with_its_sentence_and_the_selector_does_not_change(
    qtbot: QtBot, manager: ThemeManager, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dialog = _settings(qtbot, manager)
    before = (_options(dialog.theme_selector), dialog.theme_selector.currentIndex())
    sentence = f"{tmp_path / 'origen' / 'oscuro.qss'} no está en UTF-8: no se puede duplicar."

    def bursts() -> str:
        raise OSError(sentence)

    monkeypatch.setattr(manager, "duplicate", bursts)
    notices: list[str] = []
    monkeypatch.setattr(dialog, "_critical_notice", notices.append)

    dialog.duplicate_theme_button.click()

    assert notices == [sentence]
    assert (_options(dialog.theme_selector), dialog.theme_selector.currentIndex()) == before


def test_duplicate_notice_gives_reason_without_repeating_path(
    qtbot: QtBot, manager: ThemeManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    dialog = _settings(qtbot, manager)
    folder = manager.user_folder()

    def bursts() -> str:
        raise PermissionError(13, "Acceso denegado", str(folder / "sobrio-copia"))

    monkeypatch.setattr(manager, "duplicate", bursts)
    notices: list[str] = []
    monkeypatch.setattr(dialog, "_critical_notice", notices.append)

    dialog.duplicate_theme_button.click()

    assert notices == [f"No se pudo duplicar el tema en {folder}:\nAcceso denegado"]


def test_duplicate_with_themes_folder_union_does_not_write_and_notifies_once(
    qtbot: QtBot,
    manager: ThemeManager,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    join: Callable[[Path, Path], Path],
) -> None:
    destination = tmp_path / "destino"
    destination.mkdir()
    folder = join(destination, manager.user_folder())
    dialog = _settings(qtbot, manager)
    before = (_options(dialog.theme_selector), dialog.theme_selector.currentIndex())
    notices: list[str] = []
    monkeypatch.setattr(dialog, "_critical_notice", notices.append)

    dialog.duplicate_theme_button.click()

    assert list(destination.iterdir()) == []
    [notice] = notices
    assert notice.count(str(folder)) == 1
    assert "unión" in notice
    assert (_options(dialog.theme_selector), dialog.theme_selector.currentIndex()) == before


def test_no_theme_section_does_not_blow_up(
    qtbot: QtBot,
    tmp_path: Path,
    qapp: QApplication,
    clean_stylesheet: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    empty = sample_manager(tmp_path, builtin_root=tmp_path / "sin-serie")
    try:
        empty.start_up()
        dialog = _settings(qtbot, empty)
        notices: list[str] = []
        monkeypatch.setattr(dialog, "_critical_notice", notices.append)

        assert dialog.theme_selector.count() == 0
        assert "No hay ningún tema que aplicar" in dialog.theme_notice.text()
        assert dialog.theme_notice.isVisibleTo(dialog)
        before = empty.notices()

        dialog.duplicate_theme_button.click()
        _choose(dialog.appearance_selector, "oscuro")

        assert notices == ["No hay ningún tema que duplicar."]
        assert empty.notices() == before
        assert not (tmp_path / "interfaz.toml").exists()
    finally:
        empty.close()
        empty.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_without_notices_the_theme_notice_is_hidden(qtbot: QtBot, manager: ThemeManager) -> None:
    dialog = _settings(qtbot, manager)

    assert manager.notices() == []
    assert not dialog.theme_notice.isVisibleTo(dialog)
    assert dialog.theme_notice.objectName() == "themeNotice"
    assert dialog.theme_notice.textFormat() == Qt.TextFormat.PlainText


def test_a_broken_theme_is_named_with_its_path_and_one_good_removes_it(
    qtbot: QtBot, manager: ThemeManager, tmp_path: Path
) -> None:
    file = write_theme(tmp_path / "usuario", "roto", BROKEN) / "claro.qss"
    dialog = _settings(qtbot, manager)

    _choose(dialog.theme_selector, "roto")

    assert dialog.theme_notice.isVisibleTo(dialog)
    assert str(file) in dialog.theme_notice.text()
    assert dialog.theme_notice.text() == "\n".join(manager.notices())

    _choose(dialog.theme_selector, "sobrio")

    assert not dialog.theme_notice.isVisibleTo(dialog)


def test_rediscovering_removing_a_notice_repaints_settings_without_closing_it(
    qtbot: QtBot, manager: ThemeManager, tmp_path: Path
) -> None:
    is_empty = tmp_path / "usuario" / "vacia"
    is_empty.mkdir(parents=True)
    dialog = _settings(qtbot, manager)
    assert str(is_empty) in dialog.theme_notice.text()
    is_empty.rmdir()

    manager.rediscover()

    assert manager.notices() == []
    assert dialog.theme_notice.text() == ""
    assert not dialog.theme_notice.isVisibleTo(dialog)


def test_screen_reader_reads_theme_notice(qtbot: QtBot, manager: ThemeManager, tmp_path: Path) -> None:
    write_theme(tmp_path / "usuario", "roto", BROKEN)
    dialog = _settings(qtbot, manager)
    assert dialog.theme_notice.accessibleDescription() == ""

    _choose(dialog.theme_selector, "roto")

    assert dialog.theme_notice.accessibleDescription() == dialog.theme_notice.text()
    assert dialog.theme_notice.accessibleDescription()

    _choose(dialog.theme_selector, "sobrio")

    assert dialog.theme_notice.accessibleDescription() == ""


def test_the_theme_notice_is_built_and_rendered_in_one_place(
    qtbot: QtBot, manager: ThemeManager, tmp_path: Path
) -> None:
    notice = create_theme_notice()
    qtbot.addWidget(notice)

    assert notice.objectName() == "themeNotice"
    assert notice.textFormat() == Qt.TextFormat.PlainText
    assert notice.wordWrap()
    assert notice.accessibleName() == "Aviso del tema"
    assert notice.isHidden()

    render_theme_notices(notice, None)

    assert (notice.text(), notice.accessibleDescription(), notice.isHidden()) == ("", "", True)

    file = write_theme(tmp_path / "usuario", "roto", BROKEN) / "claro.qss"
    manager.rediscover()
    manager.use("roto", Mode.LIGHT)
    render_theme_notices(notice, manager)

    text = "\n".join(manager.notices())
    assert str(file) in text
    assert (notice.text(), notice.accessibleDescription(), notice.isHidden()) == (text, text, False)


def test_if_refresh_blows_up_no_connections_remain_in_manager(
    qtbot: QtBot, manager: ThemeManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = QWidget()
    qtbot.addWidget(parent)

    def bursts(_self: SettingsDialog) -> None:
        raise TimeoutError("el motor no respondio a tiempo")

    monkeypatch.setattr(SettingsDialog, "_refresh", bursts)
    signals = (
        SIGNAL("aviso(QString)"),
        SIGNAL("aplicado(QString,QString)"),
        SIGNAL("avisos_cambiados()"),
    )
    before = [manager.receivers(signal) for signal in signals]

    for _ in range(3):
        with pytest.raises(TimeoutError):
            SettingsDialog(FakeEngine(), None, parent, theme=manager)

    assert [manager.receivers(signal) for signal in signals] == before
