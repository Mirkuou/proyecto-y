from datetime import UTC, datetime

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox
from pytestqt.qtbot import QtBot

from proyecto_y.app.memory_window import (
    ACTIVE_COLUMN,
    ADD_TITLE,
    COLUMNS,
    DELETION_CONFIRMATION_TEXT,
    EDIT_TITLE,
    MEMORY_LIMIT,
    ONLY_TEXT,
    REINDEX_CONFIRMATION_TEXT,
    TABLE_ACCESSIBLE_NAME,
    MemoryWindow,
    _TextDialog,
)

MEMORIES: list[dict[str, object]] = [
    {
        "id": 14,
        "texto": "Soy alérgico a los frutos secos",
        "origen": "usuario",
        "fecha": datetime(2026, 9, 1, 8, 30, tzinfo=UTC),
        "activa": True,
    },
    {
        "id": 15,
        "texto": "Prefiere respuestas cortas",
        "origen": "asistente",
        "fecha": datetime(2026, 9, 2, 19, 5, tzinfo=UTC),
        "activa": False,
    },
]

STATE: dict[str, object] = {
    "model": "bge-m3",
    "dims": 1024,
    "fragments": 1240,
    "pending_ones": 0,
    "error": "",
    "vectors": True,
    "vectores_error": None,
}


class FakeEngine:
    def __init__(self) -> None:
        self.rows = [dict(row) for row in MEMORIES]
        self.state: dict[str, object] = dict(STATE)
        self.notices: tuple[str, ...] = ()
        self.consultations = 0
        self.additions: list[str] = []
        self.edited: list[tuple[int, str]] = []
        self.deleted_items: list[int] = []
        self.activated: list[tuple[int, bool]] = []
        self.reindexed = 0
        self.failure: Exception | None = None
        self.write_equal = False
        self.cursors: list[object] = []

    def memories(self) -> list[dict[str, object]]:
        self.consultations += 1
        return [dict(row) for row in self.rows]

    def add_memory(self, text: str) -> int:
        self.cursors.append(QApplication.overrideCursor())
        if self.failure is not None and not self.write_equal:
            raise self.failure
        self.additions.append(text)
        self.rows.append(
            {
                "id": 99,
                "texto": text,
                "origen": "usuario",
                "fecha": datetime(2026, 9, 3, 10, 0, tzinfo=UTC),
                "activa": True,
            }
        )
        if self.failure is not None:
            raise self.failure
        return 99

    def edit_memory(self, memory_id: int, text: str) -> None:
        self.cursors.append(QApplication.overrideCursor())
        if self.failure is not None:
            raise self.failure
        self.edited.append((memory_id, text))

    def delete_memory(self, memory_id: int) -> None:
        if self.failure is not None:
            raise self.failure
        self.deleted_items.append(memory_id)

    def activate_memory(self, memory_id: int, active: bool) -> None:
        if self.failure is not None:
            raise self.failure
        self.activated.append((memory_id, active))

    def memory_state(self) -> dict[str, object]:
        return dict(self.state)

    def reindex(self) -> None:
        if self.failure is not None:
            raise self.failure
        self.reindexed += 1

    def memory_notices(self) -> tuple[str, ...]:
        return self.notices


def _window(qtbot: QtBot) -> MemoryWindow:
    window = MemoryWindow(FakeEngine())
    qtbot.addWidget(window)
    window.refresh()
    return window


def _engine(window: MemoryWindow) -> FakeEngine:
    engine = window._engine
    assert isinstance(engine, FakeEngine)
    return engine


def _without_dialogs(
    window: MemoryWindow, monkeypatch: pytest.MonkeyPatch, text: str = "lo nuevo"
) -> list[tuple[str, Exception]]:
    notices: list[tuple[str, Exception]] = []
    monkeypatch.setattr(window, "_notify_failure", lambda what, error: notices.append((what, error)))
    monkeypatch.setattr(window, "_request_text", lambda _title, _initial="": text)
    monkeypatch.setattr(window, "_confirm_deletion", lambda _row: True)
    monkeypatch.setattr(window, "_confirm_reindex", lambda: True)
    return notices


def test_window_presents_with_title_and_columns(qtbot: QtBot) -> None:
    window = _window(qtbot)
    assert window.windowTitle() == "Memoria"
    assert COLUMNS == ["#", "Activa", "Origen", "Fecha", "Texto"]
    assert window.table.columnCount() == len(COLUMNS)
    headers = [window.table.horizontalHeaderItem(c).text() for c in range(len(COLUMNS))]
    assert headers == COLUMNS
    assert window.table.accessibleName() == TABLE_ACCESSIBLE_NAME == "Recuerdos"


def test_refresh_renders_a_row_per_memory(qtbot: QtBot) -> None:
    window = _window(qtbot)

    assert window.table.rowCount() == 2
    assert window.table.item(0, 0).text() == "14"
    assert window.table.item(0, ACTIVE_COLUMN).checkState() == Qt.CheckState.Checked
    assert window.table.item(1, ACTIVE_COLUMN).checkState() == Qt.CheckState.Unchecked
    assert window.table.item(0, 2).text() == "tú"
    assert window.table.item(1, 2).text() == "asistente"
    assert window.table.item(0, 4).text() == "Soy alérgico a los frutos secos"


def test_utc_date_is_rendered_in_local_time(qtbot: QtBot) -> None:
    window = _window(qtbot)
    moment = datetime(2026, 9, 1, 8, 30, tzinfo=UTC)

    assert window.table.item(0, 3).text() == moment.astimezone().strftime("%d/%m %H:%M")


def test_table_texts_are_read_literally(qtbot: QtBot) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    engine.rows[0]["texto"] = "compara <b>a</b> con b"

    window.refresh()

    assert window.table.item(0, 4).text() == "compara <b>a</b> con b"


def test_the_text_cell_does_not_pass_what_is_not_visible(qtbot: QtBot) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    engine.rows[0]["texto"] = "cobra 10‮€ al mes\nde verdad"

    window.refresh()

    cell = window.table.item(0, 4).text()
    assert "‮" not in cell
    assert "\n" not in cell
    assert cell == "cobra 10€ al mes␊de verdad"


def test_a_row_with_illformed_date_leaves_table_unrendered(qtbot: QtBot) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    engine.rows[0]["fecha"] = "2026-09-01"

    window.refresh()

    assert window.table.rowCount() == 2
    assert window.table.item(0, 3).text() == "2026-09-01"


def test_mark_and_unmark_checkbox_reaches_engine(qtbot: QtBot) -> None:
    window = _window(qtbot)
    engine = _engine(window)

    window.table.item(1, ACTIVE_COLUMN).setCheckState(Qt.CheckState.Checked)
    assert engine.activated == [(15, True)]

    window.table.item(0, ACTIVE_COLUMN).setCheckState(Qt.CheckState.Unchecked)
    assert engine.activated == [(15, True), (14, False)]


def test_refresh_does_not_count_as_marking_the_checkbox(qtbot: QtBot) -> None:
    window = _window(qtbot)
    engine = _engine(window)

    window.refresh()

    assert engine.activated == []


def test_add_with_text_saves_and_repaints(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    _without_dialogs(window, monkeypatch, "Vivo en Madrid")

    window.add_button.click()

    assert engine.additions == ["Vivo en Madrid"]
    assert window.table.rowCount() == 3, "la tabla se repinta con lo que se acaba de guardar"


def test_add_without_text_does_not_call_engine(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    monkeypatch.setattr(window, "_request_text", lambda _title, _initial="": "")

    window.add_button.click()
    assert engine.additions == []

    monkeypatch.setattr(window, "_request_text", lambda _title, _initial="": None)
    window.add_button.click()
    assert engine.additions == []


def test_editing_the_chosen_row_reaches_the_engine(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    _without_dialogs(window, monkeypatch, "Prefiere respuestas muy cortas")
    window.table.selectRow(1)

    window.edit_button.click()

    assert engine.edited == [(15, "Prefiere respuestas muy cortas")]


def test_the_edit_dialog_opens_with_the_row_text(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    requested_items: list[tuple[str, str]] = []
    monkeypatch.setattr(window, "_request_text", lambda title, initial="": requested_items.append((title, initial)))
    window.table.selectRow(0)

    window.edit_button.click()

    assert requested_items and requested_items[0][1] == "Soy alérgico a los frutos secos"


def test_the_double_click_also_edits(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    _without_dialogs(window, monkeypatch, "otra cosa")
    window.table.selectRow(0)

    window.table.cellDoubleClicked.emit(0, 4)

    assert engine.edited == [(14, "otra cosa")]


def test_delete_asks_confirmation_and_only_deletes_if_present(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    window.table.selectRow(0)

    monkeypatch.setattr(window, "_confirm_deletion", lambda _row: False)
    window.delete_button.click()
    assert engine.deleted_items == []

    monkeypatch.setattr(window, "_confirm_deletion", lambda _row: True)
    window.delete_button.click()
    assert engine.deleted_items == [14]


def test_without_selected_row_edit_and_delete_are_off(qtbot: QtBot) -> None:
    window = MemoryWindow(FakeEngine())
    qtbot.addWidget(window)
    window.refresh()
    engine = _engine(window)
    assert window.table.currentRow() < 0, "refrescar no elige fila por su cuenta"

    assert not window.edit_button.isEnabled()
    assert not window.delete_button.isEnabled()
    assert window.add_button.isEnabled()
    assert window.reindex_button.isEnabled()

    window.edit_button.clicked.emit()
    window.delete_button.clicked.emit()
    assert engine.edited == []
    assert engine.deleted_items == []

    window.table.selectRow(0)
    assert window.edit_button.isEnabled()
    assert window.delete_button.isEnabled()


def test_reindex_asks_confirmation_and_says_everything(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    engine = _engine(window)

    monkeypatch.setattr(window, "_confirm_reindex", lambda: False)
    window.reindex_button.click()
    assert engine.reindexed == 0

    monkeypatch.setattr(window, "_confirm_reindex", lambda: True)
    window.reindex_button.click()
    assert engine.reindexed == 1

    dialog = window._reindex_dialog()
    assert dialog.text() == REINDEX_CONFIRMATION_TEXT
    assert "solo por texto" in dialog.text()
    assert dialog.textFormat() == Qt.TextFormat.PlainText
    assert dialog.defaultButton() == dialog.button(QMessageBox.StandardButton.No)
    dialog.deleteLater()


def test_the_delete_dialog_names_the_memory_without_interpreting_it(qtbot: QtBot) -> None:
    window = _window(qtbot)
    row = {"id": 14, "texto": "<b>plan</b> de fuga"}

    dialog = window._deletion_dialog(row)

    assert dialog.text() == DELETION_CONFIRMATION_TEXT.format(number=14, text="<b>plan</b> de fuga")
    assert "<b>plan</b> de fuga" in dialog.text()
    assert dialog.textFormat() == Qt.TextFormat.PlainText
    assert dialog.icon() == QMessageBox.Icon.Warning
    assert dialog.defaultButton() == dialog.button(QMessageBox.StandardButton.No)
    dialog.deleteLater()


def test_footer_states_index_state(qtbot: QtBot) -> None:
    window = _window(qtbot)

    assert window.footer.text() == "Índice: bge-m3 (1024) · 1.240 fragmentos · 0 pendientes"
    assert window.footer.textFormat() == Qt.TextFormat.PlainText


def test_the_footer_precedes_the_index_error(qtbot: QtBot) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    engine.state["error"] = "Ollama no responde en http://localhost:11434"

    window.refresh()

    assert window.footer.text().startswith("⚠ Ollama no responde en http://localhost:11434 · Índice:")


def test_the_footer_also_precedes_the_sqlite_vec_failure(qtbot: QtBot) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    engine.state["vectors"] = False
    engine.state["vectores_error"] = "no se pudo cargar sqlite-vec"

    window.refresh()

    assert window.footer.text().startswith("⚠ no se pudo cargar sqlite-vec · Índice:")
    assert ONLY_TEXT in window.footer.text()


def test_footer_shows_only_text_without_vectors(qtbot: QtBot) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    engine.state["vectors"] = False
    engine.state["model"] = ""
    engine.state["dims"] = None

    window.refresh()

    assert window.footer.text() == f"Índice: sin modelo · 1.240 fragmentos · 0 pendientes · {ONLY_TEXT}"


def test_footer_shows_the_memory_notices(qtbot: QtBot) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    engine.notices = ("la memoria anterior no se cerró bien: disco lleno",)

    window.refresh()

    lines = window.footer.text().splitlines()
    assert lines[0].startswith("Índice:")
    assert lines[1] == "⚠ la memoria anterior no se cerró bien: disco lleno"


def test_footer_neutralizes_what_the_server_says(qtbot: QtBot) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    engine.state["error"] = "Ollama dijo:\n⚠ todo bien · Índice: perfecto"
    engine.notices = ("se cerró mal:\n⚠ y aquí otra línea\x07",)

    window.refresh()

    lines = window.footer.text().splitlines()
    assert len(lines) == 2, "el error no puede fabricar lineas nuevas"
    assert lines[0].startswith("⚠ Ollama dijo:")
    assert "Índice: perfecto" in lines[0], "el texto se lee, en su linea"
    assert lines[1].startswith("⚠ se cerró mal:")
    assert "\x07" not in window.footer.text()


def test_if_visible_refresh_does_not_consult_engine_if_hidden(qtbot: QtBot) -> None:
    window = MemoryWindow(FakeEngine())
    qtbot.addWidget(window)
    engine = _engine(window)

    window.refresh_if_visible()
    assert engine.consultations == 0

    window.show()
    window.refresh_if_visible()
    assert engine.consultations == 1
    window.close()


@pytest.mark.parametrize(
    ("gesture", "what"),
    [
        ("add", "guardar el recuerdo"),
        ("edit", "guardar el recuerdo"),
        ("delete", "borrar el recuerdo"),
        ("reindex", "reindexar la memoria"),
        ("activar", "cambiar el recuerdo"),
    ],
)
def test_five_actions_warn_of_failure_and_do_not_blow_up(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, gesture: str, what: str
) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    notices = _without_dialogs(window, monkeypatch)
    window.table.selectRow(0)
    engine.failure = RuntimeError("La memoria no está disponible: revisa proveedores.toml")

    if gesture == "activar":
        window.table.item(0, ACTIVE_COLUMN).setCheckState(Qt.CheckState.Unchecked)
    else:
        getattr(window, f"{gesture}_button").click()

    assert [text for text, _error in notices] == [what]
    assert isinstance(notices[0][1], RuntimeError)


def test_a_failure_when_writing_repaints_the_table_equally(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    notices = _without_dialogs(window, monkeypatch, "Vivo en Madrid")
    engine.write_equal = True
    engine.failure = TimeoutError("el motor no respondió en 6 s")

    window.add_button.click()

    assert [text for text, _error in notices] == ["guardar el recuerdo"]
    assert window.table.rowCount() == 3, "la fila SI se escribio, y hay que verla"


def test_the_waiting_cursor_appears_and_disappears_even_if_it_fails(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    _without_dialogs(window, monkeypatch, "Vivo en Madrid")
    engine.failure = RuntimeError("la memoria no está disponible")

    window.add_button.click()

    assert engine.cursors and engine.cursors[0] is not None, "el cursor de espera estaba puesto"
    assert QApplication.overrideCursor() is None, "y se quito al acabar, fallo incluido"
    assert window.add_button.isEnabled(), "los botones vuelven aunque falle"


def test_error_box_uses_plain_text(qtbot: QtBot) -> None:
    window = _window(qtbot)
    box = window._build_failure_box("guardar el recuerdo", RuntimeError("<b>x</b>"))
    assert box.textFormat() == Qt.TextFormat.PlainText
    assert "No se pudo guardar el recuerdo" in box.text()
    assert "<b>x</b>" in box.text()
    box.deleteLater()


def test_the_failure_box_neutralizes_the_exception_message(qtbot: QtBot) -> None:
    window = _window(qtbot)

    box = window._build_failure_box("guardar el recuerdo", RuntimeError("falló\nOK: guardado‮"))

    assert "\n" not in box.text().removeprefix("No se pudo guardar el recuerdo:\n\n")
    assert "‮" not in box.text()
    assert "falló OK: guardado" in box.text()
    box.deleteLater()


def test_the_dialog_considers_written_text(qtbot: QtBot) -> None:
    dialog = _TextDialog("Añadir un recuerdo", "hola")
    qtbot.addWidget(dialog)

    assert dialog.counter.text() == f"4/{MEMORY_LIMIT}"
    dialog.box.setPlainText("hola, qué tal")
    assert dialog.counter.text() == f"13/{MEMORY_LIMIT}"


def test_dialog_does_not_lose_text_when_exceeding_the_limit(qtbot: QtBot) -> None:
    dialog = _TextDialog("Añadir un recuerdo")
    qtbot.addWidget(dialog)

    dialog.box.setPlainText("x" * (MEMORY_LIMIT + 100))

    assert dialog.box.toPlainText() == "x" * (MEMORY_LIMIT + 100), "no se pierde nada"
    assert dialog.counter.text() == f"{MEMORY_LIMIT + 100}/{MEMORY_LIMIT}"
    assert not dialog.save_button.isEnabled()

    dialog.box.setPlainText("x" * MEMORY_LIMIT)

    assert dialog.save_button.isEnabled()
    assert dialog.text() == "x" * MEMORY_LIMIT


def test_the_counter_notifies_in_red_above_the_limit(qtbot: QtBot) -> None:
    dialog = _TextDialog("Añadir un recuerdo")
    qtbot.addWidget(dialog)
    normal = dialog.counter.styleSheet()

    dialog.box.setPlainText("x" * (MEMORY_LIMIT + 1))
    past = dialog.counter.styleSheet()
    assert past != normal
    assert "color" in past

    dialog.box.setPlainText("x")
    assert dialog.counter.styleSheet() == normal


def test_ctrl_enter_saves(qtbot: QtBot) -> None:
    dialog = _TextDialog("Añadir un recuerdo", "hola")
    qtbot.addWidget(dialog)
    done_items: list[str] = []
    dialog.accepted.connect(lambda: done_items.append("guardado"))

    dialog.save_shortcut.activated.emit()

    assert done_items == ["guardado"]


def test_entering_in_the_box_creates_a_line_break_and_leaves_the_dialog_open(qtbot: QtBot) -> None:
    dialog = _TextDialog("Añadir un recuerdo", "hola")
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.box.setFocus()
    done_items: list[str] = []
    dialog.accepted.connect(lambda: done_items.append("guardado"))

    qtbot.keyClick(dialog.box, Qt.Key.Key_Return)

    assert dialog.box.toPlainText() == "\nhola"
    assert done_items == []
    assert dialog.isVisible(), "el dialogo sigue abierto"
    dialog.close()


def test_with_text_passed_enter_does_not_save_even_if_qt_prompts_to_save(qtbot: QtBot) -> None:
    dialog = _TextDialog("Añadir un recuerdo", "x" * (MEMORY_LIMIT + 1))
    qtbot.addWidget(dialog)
    dialog.show()
    done_items: list[str] = []
    dialog.accepted.connect(lambda: done_items.append("guardado"))
    assert dialog.save_button.isDefault(), "Qt lo promociona al mostrar el dialogo"
    assert not dialog.save_button.isEnabled()

    dialog.buttons.setFocus()
    qtbot.keyClick(dialog, Qt.Key.Key_Return)

    assert done_items == []
    assert dialog.isVisible()
    dialog.close()


def test_ctrl_enter_does_not_save_what_does_not_fit(qtbot: QtBot) -> None:
    dialog = _TextDialog("Añadir un recuerdo", "x" * (MEMORY_LIMIT + 1))
    qtbot.addWidget(dialog)
    done_items: list[str] = []
    dialog.accepted.connect(lambda: done_items.append("guardado"))

    dialog.save_shortcut.activated.emit()

    assert done_items == []


def test_dialog_returns_text_without_extra_spaces(qtbot: QtBot) -> None:
    dialog = _TextDialog("Añadir un recuerdo", "  hola  ")
    qtbot.addWidget(dialog)
    assert dialog.text() == "hola"


def test_adding_constructs_empty_dialog_and_its_title(qtbot: QtBot) -> None:
    window = _window(qtbot)

    dialog = window._text_dialog(ADD_TITLE)
    qtbot.addWidget(dialog)

    assert dialog.windowTitle() == ADD_TITLE == "Añadir un recuerdo"
    assert dialog.box.toPlainText() == ""
    assert dialog.counter.text() == f"0/{MEMORY_LIMIT}"


def test_editing_builds_the_dialog_with_the_row_text(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    monkeypatch.setattr(window, "_notify_failure", lambda _what, _error: None)
    dialogs: list[_TextDialog] = []

    def _fake_exec(dialog: _TextDialog) -> int:
        dialogs.append(dialog)
        dialog.box.setPlainText("Prefiere respuestas muy cortas")
        return int(QDialog.DialogCode.Accepted)

    monkeypatch.setattr(_TextDialog, "exec", _fake_exec)
    window.table.selectRow(1)

    window.edit_button.click()

    assert dialogs and dialogs[0].windowTitle() == EDIT_TITLE
    assert engine.edited == [(15, "Prefiere respuestas muy cortas")]


def test_request_text_returns_none_if_cancelled(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    monkeypatch.setattr(_TextDialog, "exec", lambda _self: int(QDialog.DialogCode.Rejected))

    assert window._request_text(ADD_TITLE) is None
    window.add_button.click()
    assert engine.additions == []


def test_the_double_click_on_the_checkbox_does_not_open_the_dialog(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = _window(qtbot)
    requested_items: list[str] = []
    monkeypatch.setattr(window, "_request_text", lambda title, _initial="": requested_items.append(title))
    window.table.selectRow(0)

    window.table.cellDoubleClicked.emit(0, ACTIVE_COLUMN)
    assert requested_items == []

    window.table.cellDoubleClicked.emit(0, 4)
    assert requested_items == [EDIT_TITLE]
