from datetime import UTC, datetime
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox
from pytestqt.qtbot import QtBot

from proyecto_y.app.documents_window import (
    ADD_TASK,
    ALLOW_TASK,
    COLUMNS,
    FOLDER_COLUMN,
    NO_GRANT_TEXT,
    NO_PERMISSION_HELP,
    NO_PERMISSION_NOTE,
    NO_SWEEP,
    ONLY_TEXT,
    REINDEX_CONFIRMATION_TEXT,
    REINDEX_TASK,
    REINDEX_TITLE,
    REMOVAL_CONFIRMATION_TEXT,
    REMOVE_TASK,
    REMOVE_TITLE,
    STATE_COLUMN,
    TABLE_ACCESSIBLE_NAME,
    DocumentsWindow,
)
from proyecto_y.app.permission_dialog import INDEX_READING_TEXT, INDEX_TITLE
from proyecto_y.app.services import NO_PERMISSION, NOT_SWEPT
from proyecto_y.permissions.guardian import PermissionDecision, PermissionResponse
from proyecto_y.tools.events import ALWAYS_NEEDED_REASON

SWEEPER = datetime(2026, 9, 15, 9, 20, tzinfo=UTC)

FOLDERS: list[dict[str, object]] = [
    {
        "carpeta": r"D:\papeles",
        "estado": "barrida",
        "indexados": 12,
        "pendientes": 0,
        "problemas": 1,
        "motivo": "",
        "barrido": SWEEPER,
    },
    {
        "carpeta": r"E:\fotos",
        "estado": NO_PERMISSION,
        "indexados": 1,
        "pendientes": 0,
        "problemas": 0,
        "motivo": "",
        "barrido": SWEEPER,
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

CHOSEN = r"C:\Users\quien\papeles nuevos"


class FakeEngine:
    def __init__(self) -> None:
        self.rows = [dict(row) for row in FOLDERS]
        self.state: dict[str, object] = dict(STATE)
        self.notices: tuple[str, ...] = ()
        self.consultations = 0
        self.added: list[str] = []
        self.removed: list[str] = []
        self.reindexed: list[Path] = []
        self.granted_folders: list[str] = []
        self.reason = ""
        self.requested_reasons: list[str] = []
        self.failure: Exception | None = None
        self.write_equal = False
        self.cursors: list[object] = []

    def documents_folders(self) -> list[dict[str, object]]:
        self.consultations += 1
        return [dict(row) for row in self.rows]

    def add_folder(self, folder: str) -> None:
        self.cursors.append(QApplication.overrideCursor())
        if self.failure is not None and not self.write_equal:
            raise self.failure
        self.added.append(folder)
        self.rows.append(
            {
                "carpeta": folder,
                "estado": NO_PERMISSION,
                "indexados": 0,
                "pendientes": 0,
                "problemas": 0,
                "motivo": "",
                "barrido": None,
            }
        )
        if self.failure is not None:
            raise self.failure

    def remove_folder(self, folder: str) -> None:
        self.cursors.append(QApplication.overrideCursor())
        if self.failure is not None:
            raise self.failure
        self.removed.append(folder)

    def reindex_folder(self, folder: Path) -> None:
        self.cursors.append(QApplication.overrideCursor())
        if self.failure is not None:
            raise self.failure
        self.reindexed.append(folder)

    def documents_state(self) -> dict[str, object]:
        return dict(self.state)

    def documents_notices(self) -> tuple[str, ...]:
        return self.notices

    def reason_not_to_grant(self, folder: str) -> str:
        self.requested_reasons.append(folder)
        if self.failure is not None:
            raise self.failure
        return self.reason

    def grant_folder(self, folder: str) -> None:
        self.cursors.append(QApplication.overrideCursor())
        if self.failure is not None:
            raise self.failure
        self.granted_folders.append(folder)
        for row in self.rows:
            if row["carpeta"] == folder:
                row["estado"] = NOT_SWEPT


def _window(qtbot: QtBot) -> DocumentsWindow:
    window = DocumentsWindow(FakeEngine())
    qtbot.addWidget(window)
    window.refresh()
    return window


def _engine(window: DocumentsWindow) -> FakeEngine:
    engine = window._engine
    assert isinstance(engine, FakeEngine)
    return engine


def _without_dialogs(
    window: DocumentsWindow,
    monkeypatch: pytest.MonkeyPatch,
    decision: PermissionDecision = PermissionDecision.ALWAYS,
) -> list[tuple[str, Exception]]:
    notices: list[tuple[str, Exception]] = []
    monkeypatch.setattr(window, "_notify_failure", lambda what, error: notices.append((what, error)))
    monkeypatch.setattr(window, "_choose_folder", lambda: CHOSEN)
    monkeypatch.setattr(window, "_confirm_removal", lambda _row: True)
    monkeypatch.setattr(window, "_confirm_reindex", lambda _row: True)
    monkeypatch.setattr(window, "_request_permission", lambda _folder, _reason: PermissionResponse(decision))
    monkeypatch.setattr(window, "_notify_without_grant", lambda _folder: None)
    return notices


def _row(state: str = NO_PERMISSION, **changes: object) -> dict[str, object]:
    return {
        "carpeta": r"E:\fotos",
        "estado": state,
        "indexados": 0,
        "pendientes": 0,
        "problemas": 0,
        "motivo": "",
        "barrido": None,
        **changes,
    }


def test_window_presents_with_title_and_columns(qtbot: QtBot) -> None:
    window = _window(qtbot)
    assert window.windowTitle() == "Documentos"
    assert COLUMNS == [
        "Carpeta",
        "Estado",
        "Indexados",
        "Pendientes",
        "Problemas",
        "Último barrido",
    ]
    assert window.table.columnCount() == len(COLUMNS)
    headers = [window.table.horizontalHeaderItem(c).text() for c in range(len(COLUMNS))]
    assert headers == COLUMNS
    assert window.table.accessibleName() == TABLE_ACCESSIBLE_NAME == "Carpetas"


def test_refresh_renders_a_row_per_folder_with_its_counts(qtbot: QtBot) -> None:
    window = _window(qtbot)

    assert window.table.rowCount() == 2
    assert window.table.item(0, FOLDER_COLUMN).text() == r"D:\papeles"
    assert window.table.item(0, STATE_COLUMN).text() == "barrida"
    assert window.table.item(0, 2).text() == "12"
    assert window.table.item(0, 3).text() == "0"
    assert window.table.item(0, 4).text() == "1"
    assert window.table.item(1, FOLDER_COLUMN).text() == r"E:\fotos"


def test_the_last_sweep_is_rendered_at_local_time(qtbot: QtBot) -> None:
    window = _window(qtbot)

    assert window.table.item(0, 5).text() == SWEEPER.astimezone().strftime("%d/%m %H:%M")


def test_an_unswept_folder_in_this_session_says_so_with_a_script(qtbot: QtBot) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    engine.rows[0]["barrido"] = None
    engine.rows[0]["estado"] = NOT_SWEPT

    window.refresh()

    assert window.table.item(0, 5).text() == NO_SWEEP == "—"
    assert window.table.item(0, STATE_COLUMN).text() == "sin barrer"


def test_a_row_with_illformed_sweep_leaves_table_unrendered(qtbot: QtBot) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    engine.rows[0]["barrido"] = "2026-09-15"

    window.refresh()

    assert window.table.rowCount() == 2
    assert window.table.item(0, 5).text() == "2026-09-15"


def test_the_folder_cell_is_read_literally(qtbot: QtBot) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    engine.rows[0]["carpeta"] = r"D:\<b>papeles</b>"

    window.refresh()

    assert window.table.item(0, FOLDER_COLUMN).text() == r"D:\<b>papeles</b>"


def test_the_folder_cell_does_not_pass_what_is_not_visible(qtbot: QtBot) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    engine.rows[0]["carpeta"] = "D:\\pap‮eles\nfalso"

    window.refresh()

    cell = window.table.item(0, FOLDER_COLUMN).text()
    assert "‮" not in cell
    assert "\n" not in cell
    assert cell == "D:\\papeles␊falso"


def test_the_state_carries_the_sweep_reason_behind_it(qtbot: QtBot) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    engine.rows[0]["estado"] = "no se pudo leer"
    engine.rows[0]["motivo"] = "[WinError 1231] No se puede tener acceso a la red"

    window.refresh()

    assert window.table.item(0, STATE_COLUMN).text() == (
        "no se pudo leer: [WinError 1231] No se puede tener acceso a la red"
    )


def test_the_reason_the_sweep_is_neutralized(qtbot: QtBot) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    engine.rows[0]["estado"] = "no se pudo leer"
    engine.rows[0]["motivo"] = "el disco dijo:\n‮barrida, 0 problemas\x07 " + "x" * 400

    window.refresh()

    cell = window.table.item(0, STATE_COLUMN).text()
    assert "\n" not in cell
    assert "‮" not in cell
    assert "\x07" not in cell
    assert cell.startswith("no se pudo leer: el disco dijo: barrida, 0 problemas")
    assert len(cell) < 400, "una celda no es un parrafo"


def test_the_row_without_permission_preserves_its_counts_and_explains_it(qtbot: QtBot) -> None:
    window = _window(qtbot)

    assert window.table.item(1, 2).text() == "1", "el conteo se conserva"
    assert window.table.item(1, 5).text() != NO_SWEEP, "y el ultimo barrido tambien"
    cell = window.table.item(1, STATE_COLUMN)
    assert cell.text() == f"{NO_PERMISSION} · {NO_PERMISSION_NOTE}"
    assert cell.toolTip() == NO_PERMISSION_HELP


@pytest.mark.parametrize("key", ["indexados", "pendientes", "problemas"])
def test_the_three_counts_fire_the_no_permission_note(qtbot: QtBot, key: str) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    engine.rows = [_row(**{key: 3})]

    window.refresh()

    cell = window.table.item(0, STATE_COLUMN)
    assert cell.text() == f"{NO_PERMISSION} · {NO_PERMISSION_NOTE}"
    assert [cell.text() for cell in (window.table.item(0, c) for c in (2, 3, 4))].count("0") == 2


def test_no_permission_and_empty_cell_does_not_clarify_anything(qtbot: QtBot) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    engine.rows = [_row()]

    window.refresh()

    cell = window.table.item(0, STATE_COLUMN)
    assert cell.text() == NO_PERMISSION
    assert NO_PERMISSION_NOTE not in cell.text()
    assert cell.toolTip() == NO_PERMISSION_HELP


def test_granted_folder_does_not_have_note_or_help(qtbot: QtBot) -> None:
    window = _window(qtbot)

    cell = window.table.item(0, STATE_COLUMN)
    assert cell.text() == "barrida"
    assert cell.toolTip() == ""


def test_footer_states_index_state(qtbot: QtBot) -> None:
    window = _window(qtbot)

    assert window.footer.text() == "Índice: bge-m3 (1024) · 1.240 trozos · 0 pendientes"
    assert window.footer.textFormat() == Qt.TextFormat.PlainText


def test_the_footer_precedes_the_index_error(qtbot: QtBot) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    engine.state["error"] = "los documentos están apagados"

    window.refresh()

    assert window.footer.text().startswith("⚠ los documentos están apagados · Índice:")


def test_the_footer_also_precedes_the_sqlite_vec_failure_and_says_only_text(qtbot: QtBot) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    engine.state["vectors"] = False
    engine.state["vectores_error"] = "no se pudo cargar sqlite-vec"

    window.refresh()

    assert window.footer.text().startswith("⚠ no se pudo cargar sqlite-vec · Índice:")
    assert ONLY_TEXT in window.footer.text()


def test_footer_without_model_does_not_leave_gap(qtbot: QtBot) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    engine.state["vectors"] = False
    engine.state["model"] = ""
    engine.state["dims"] = None

    window.refresh()

    assert window.footer.text() == f"Índice: sin modelo · 1.240 trozos · 0 pendientes · {ONLY_TEXT}"


def test_footer_shows_the_notices_of_the_documents(qtbot: QtBot) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    engine.notices = ("no se pudo vigilar «E:\\fotos»: acceso denegado",)

    window.refresh()

    lines = window.footer.text().splitlines()
    assert lines[0].startswith("Índice:")
    assert lines[1] == "⚠ no se pudo vigilar «E:\\fotos»: acceso denegado"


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
    window = DocumentsWindow(FakeEngine())
    qtbot.addWidget(window)
    engine = _engine(window)

    window.refresh_if_visible()
    assert engine.consultations == 0

    window.show()
    window.refresh_if_visible()
    assert engine.consultations == 1
    window.close()


def test_add_writes_folder_and_repaints(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    _without_dialogs(window, monkeypatch)

    window.add_button.click()

    assert engine.added == [CHOSEN]
    assert window.table.rowCount() == 3, "la tabla se repinta con lo que se acaba de anadir"


def test_add_with_selector_cancelled_does_not_call_engine(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    _without_dialogs(window, monkeypatch)
    monkeypatch.setattr(window, "_choose_folder", lambda: "")

    window.add_button.click()

    assert engine.added == []
    assert engine.requested_reasons == []


def test_the_selector_path_is_written_in_windows_typography(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    monkeypatch.setattr(
        "proyecto_y.app.documents_window.QFileDialog.getExistingDirectory",
        lambda *_args, **_kw: "C:/Users/quien/papeles nuevos",
    )

    assert window._choose_folder() == CHOSEN


def test_cancelled_selector_returns_empty_string(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    monkeypatch.setattr(
        "proyecto_y.app.documents_window.QFileDialog.getExistingDirectory",
        lambda *_args, **_kw: "",
    )

    assert window._choose_folder() == ""


def test_add_folder_without_grant_requests_and_grants_it(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    _without_dialogs(window, monkeypatch)

    window.add_button.click()

    assert engine.added == [CHOSEN]
    assert engine.requested_reasons == [CHOSEN]
    assert engine.granted_folders == [CHOSEN]
    assert window.table.item(2, STATE_COLUMN).text() == NOT_SWEPT


def test_add_already_granted_folder_does_not_request_anything(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    _without_dialogs(window, monkeypatch)
    monkeypatch.setattr(
        FakeEngine,
        "add_folder",
        lambda self, folder: self.rows.append({**_row(state=NOT_SWEPT), "carpeta": folder}),
    )

    window.add_button.click()

    assert engine.requested_reasons == [], "no se pregunta por una carpeta ya concedida"
    assert engine.granted_folders == []


def test_a_folder_that_was_already_without_permission_returns_to_request_the_grant(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    _without_dialogs(window, monkeypatch)
    monkeypatch.setattr(window, "_choose_folder", lambda: r"E:\fotos")
    monkeypatch.setattr(FakeEngine, "add_folder", lambda _self, _folder: None)

    window.add_button.click()

    assert engine.granted_folders == [r"E:\fotos"]


def test_the_folder_is_compared_as_a_windows_path_and_not_as_a_string(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    engine.rows = [
        {**_row(state="barrida"), "carpeta": r"E:\fotos_secretos"},
        {**_row(state="barrida"), "carpeta": r"E:\fotos"},
    ]
    window.refresh()

    assert window._granted("e:/fotos") is True
    assert window._granted(r"E:\FOTOS") is True

    engine.rows[1]["estado"] = NO_PERMISSION
    window.refresh()
    assert window._granted(r"E:\fotos") is False, "la de al lado no contesta por ella"


def test_no_row_that_case_requests_the_grant(qtbot: QtBot) -> None:
    window = _window(qtbot)

    assert window._granted(r"Z:\ni idea") is False


def test_if_addition_fails_no_permission_is_requested(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    notices = _without_dialogs(window, monkeypatch)
    engine.failure = RuntimeError("Los documentos no están disponibles: revisa proveedores.toml")

    window.add_button.click()

    assert [text for text, _error in notices] == [ADD_TASK]
    assert engine.requested_reasons == []
    assert engine.granted_folders == []


@pytest.mark.parametrize("decision", [PermissionDecision.DENY, PermissionDecision.ONE_TIME])
def test_without_always_using_the_folder_it_is_declared_and_said(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, decision: PermissionDecision
) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    _without_dialogs(window, monkeypatch, decision)
    said_things: list[str] = []
    monkeypatch.setattr(window, "_notify_without_grant", said_things.append)

    window.add_button.click()

    assert engine.added == [CHOSEN], "la carpeta SI queda escrita"
    assert engine.granted_folders == []
    assert said_things == [CHOSEN]
    assert window.table.item(2, STATE_COLUMN).text() == NO_PERMISSION


def test_the_folder_note_without_permission_explains_how_to_fix_it(qtbot: QtBot) -> None:
    window = _window(qtbot)

    box = window._build_box_without_grant("D:\\pap‮eles")

    assert box.text() == NO_GRANT_TEXT.format(folder="D:\\papeles", reason=ALWAYS_NEEDED_REASON)
    assert "Permitir siempre" in box.text()
    assert "Quitar" in box.text(), "tambien se dice como desistir"
    assert box.icon() == QMessageBox.Icon.Information, "no ha fallado nada: lo elegiste tú"
    assert box.textFormat() == Qt.TextFormat.PlainText
    assert "‮" not in box.text()
    box.deleteLater()


def test_ask_can_grant_failure_opens_no_dialog(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    notices = _without_dialogs(window, monkeypatch)
    requested_items: list[str] = []

    def _note(folder: str, _reason: str) -> PermissionResponse:
        requested_items.append(folder)
        return PermissionResponse(PermissionDecision.ALWAYS)

    monkeypatch.setattr(window, "_request_permission", _note)
    monkeypatch.setattr(
        FakeEngine,
        "reason_not_to_grant",
        lambda _self, _folder: (_ for _ in ()).throw(TimeoutError("el motor no respondió en 5 s")),
    )

    window.add_button.click()

    assert [text for text, _error in notices] == [ALLOW_TASK]
    assert requested_items == [], "no se pregunta lo que no se sabe si se puede conceder"
    assert engine.granted_folders == []


def test_grant_a_folder_that_the_guardian_does_not_grant_notifies(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    notices = _without_dialogs(window, monkeypatch)
    monkeypatch.setattr(
        FakeEngine,
        "grant_folder",
        lambda _self, _folder: (_ for _ in ()).throw(
            RuntimeError("No se pudo conceder «C:\\»: es la raíz de una unidad")
        ),
    )

    window.add_button.click()

    assert [text for text, _error in notices] == [ALLOW_TASK]
    assert engine.added == [CHOSEN], "la carpeta sigue declarada"


def test_the_permission_dialog_is_the_indexing_variant_of_3_b(qtbot: QtBot) -> None:
    window = _window(qtbot)

    dialog = window._permission_dialog(r"D:\papeles", "")
    qtbot.addWidget(dialog)

    assert dialog.windowTitle() == INDEX_TITLE == "Indexar esta carpeta"
    assert r"D:\papeles" in dialog.body.text().replace(chr(0x200B), "")
    assert INDEX_READING_TEXT in dialog.body.text()
    assert dialog.once_button.isHidden()
    assert dialog.checkbox.isHidden()
    assert not dialog.always_button.isHidden()
    assert dialog.always_button.isEnabled()
    assert dialog.deny_button.isDefault(), "un Enter sin leer no concede nada"


def test_the_permission_dialog_does_not_offer_what_cannot_be_granted(qtbot: QtBot) -> None:
    window = _window(qtbot)

    dialog = window._permission_dialog("C:\\", "es la raíz de una unidad")
    qtbot.addWidget(dialog)

    assert not dialog.always_button.isEnabled()
    assert dialog.reason.text() == "es la raíz de una unidad"
    assert dialog.response().decision is PermissionDecision.DENY


def test_closing_permission_dialog_without_deciding_grants_nothing(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    monkeypatch.setattr(window, "_choose_folder", lambda: CHOSEN)
    monkeypatch.setattr(window, "_notify_without_grant", lambda _folder: None)
    monkeypatch.setattr("proyecto_y.app.permission_dialog.PermissionDialog.exec", lambda _self: 0)

    window.add_button.click()

    assert engine.granted_folders == []


def test_remove_asks_confirmation_and_only_removes_if_there_is_one(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    _without_dialogs(window, monkeypatch)
    window.table.selectRow(0)

    monkeypatch.setattr(window, "_confirm_removal", lambda _row: False)
    window.remove_button.click()
    assert engine.removed == []

    monkeypatch.setattr(window, "_confirm_removal", lambda _row: True)
    window.remove_button.click()
    assert engine.removed == [r"D:\papeles"]


def test_remove_actually_on_chosen_row_and_dialog_names_that(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    _without_dialogs(window, monkeypatch)
    texts: list[str] = []

    def _confirm(row: dict[str, object]) -> bool:
        dialog = window._removal_dialog(row)
        texts.append(dialog.text())
        dialog.deleteLater()
        return True

    monkeypatch.setattr(window, "_confirm_removal", _confirm)
    window.table.selectRow(1)

    window.remove_button.click()

    assert engine.removed == [r"E:\fotos"], "se quita la elegida, no la primera"
    assert r"E:\fotos" in texts[0], "y el cuadro nombra la que se va a quitar"
    assert r"D:\papeles" not in texts[0]


def test_dialog_removing_names_the_folder_of_the_row_and_what_is_lost(
    qtbot: QtBot,
) -> None:
    window = _window(qtbot)

    dialog = window._removal_dialog(_engine(window).rows[0])

    assert dialog.text() == REMOVAL_CONFIRMATION_TEXT.format(
        folder=r"D:\papeles", indexed_items=12, pending_ones=0, problems=1
    )
    assert r"D:\papeles" in dialog.text()
    assert "12 indexados" in dialog.text()
    assert "1 con problemas" in dialog.text()
    assert "NO se tocan" in dialog.text()
    assert dialog.windowTitle() == REMOVE_TITLE
    assert dialog.textFormat() == Qt.TextFormat.PlainText
    assert dialog.icon() == QMessageBox.Icon.Warning
    assert dialog.defaultButton() == dialog.button(QMessageBox.StandardButton.No)
    dialog.deleteLater()


def test_the_removed_dialog_prevents_the_path_from_stealing_the_subject(qtbot: QtBot) -> None:
    window = _window(qtbot)
    row = {**_engine(window).rows[0], "carpeta": "D:\\pap‮eles\n¿Quitar «E:\\fotos»?"}

    dialog = window._removal_dialog(row)

    assert "‮" not in dialog.text()
    assert dialog.text().count("\n") == REMOVAL_CONFIRMATION_TEXT.count("\n")
    dialog.deleteLater()


def test_reindex_asks_confirmation_and_sends_queue_folder(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    _without_dialogs(window, monkeypatch)
    window.table.selectRow(1)

    monkeypatch.setattr(window, "_confirm_reindex", lambda _row: False)
    window.reindex_button.click()
    assert engine.reindexed == []

    monkeypatch.setattr(window, "_confirm_reindex", lambda _row: True)
    window.reindex_button.click()
    assert engine.reindexed == [Path(r"E:\fotos")]


def test_dialog_reindexing_says_it_all(qtbot: QtBot) -> None:
    window = _window(qtbot)

    dialog = window._reindex_dialog(_engine(window).rows[0])

    assert dialog.text() == REINDEX_CONFIRMATION_TEXT.format(folder=r"D:\papeles")
    assert "de fondo" in dialog.text()
    assert dialog.windowTitle() == REINDEX_TITLE
    assert dialog.textFormat() == Qt.TextFormat.PlainText
    assert dialog.defaultButton() == dialog.button(QMessageBox.StandardButton.No)
    dialog.deleteLater()


def test_no_chosen_row_remove_and_reindex_are_off(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    _without_dialogs(window, monkeypatch)
    assert window.table.currentRow() < 0, "refrescar no elige fila por su cuenta"

    assert not window.remove_button.isEnabled()
    assert not window.reindex_button.isEnabled()
    assert window.add_button.isEnabled()

    window.remove_button.clicked.emit()
    window.reindex_button.clicked.emit()
    assert engine.removed == []
    assert engine.reindexed == []

    window.table.selectRow(0)
    assert window.remove_button.isEnabled()
    assert window.reindex_button.isEnabled()


def test_the_waiting_cursor_appears_and_disappears_even_if_it_fails(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    _without_dialogs(window, monkeypatch)
    engine.failure = RuntimeError("los documentos no están disponibles")

    window.add_button.click()

    assert engine.cursors and engine.cursors[0] is not None, "el cursor de espera estaba puesto"
    assert QApplication.overrideCursor() is None, "y se quito al acabar, fallo incluido"
    assert window.add_button.isEnabled(), "los botones vuelven aunque falle"


def test_own_notice_failure_does_not_leave_sand_clock_set(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    monkeypatch.setattr(window, "_choose_folder", lambda: CHOSEN)
    engine.failure = RuntimeError("los documentos no están disponibles")

    def _bursts(_what: str, _error: Exception) -> None:
        raise RuntimeError("el diálogo de fallo no se pudo abrir")

    monkeypatch.setattr(window, "_notify_failure", _bursts)

    with pytest.raises(RuntimeError, match="el diálogo de fallo"):
        window._add()

    assert QApplication.overrideCursor() is None, "el reloj de arena se quitó igual"
    assert not window._occupied
    assert window.add_button.isEnabled()


def test_reindex_does_not_set_waiting_cursor(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    _without_dialogs(window, monkeypatch)
    window.table.selectRow(0)

    window.reindex_button.click()

    assert engine.reindexed == [Path(r"D:\papeles")]
    assert engine.cursors == [None], "sin cursor de espera"


def test_the_two_add_dialogs_open_without_the_sand_clock(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    _without_dialogs(window, monkeypatch)
    cursors: list[object] = []

    def _choose() -> str:
        cursors.append(QApplication.overrideCursor())
        return CHOSEN

    def _permission(_folder: str, _reason: str) -> PermissionResponse:
        cursors.append(QApplication.overrideCursor())
        return PermissionResponse(PermissionDecision.ALWAYS)

    monkeypatch.setattr(window, "_choose_folder", _choose)
    monkeypatch.setattr(window, "_request_permission", _permission)

    window.add_button.click()

    assert cursors == [None, None], "ningun dialogo se abre con el cursor de espera puesto"
    assert _engine(window).cursors[0] is not None


def test_buttons_turn_off_while_window_works(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    shutdown: list[bool] = []

    def _look() -> None:
        shutdown.append(window.add_button.isEnabled())

    window._act_while_waiting(_look, ADD_TASK)

    assert shutdown == [False]
    assert window.add_button.isEnabled(), "y vuelven al acabar"


@pytest.mark.parametrize(
    ("gesture", "what"),
    [
        ("add", ADD_TASK),
        ("remove", REMOVE_TASK),
        ("reindex", REINDEX_TASK),
    ],
)
def test_the_three_gestures_notify_of_failure_and_do_not_break(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, gesture: str, what: str
) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    notices = _without_dialogs(window, monkeypatch)
    window.table.selectRow(0)
    engine.failure = RuntimeError("Los documentos no están disponibles: revisa proveedores.toml")

    getattr(window, f"{gesture}_button").click()

    assert [text for text, _error in notices] == [what]
    assert isinstance(notices[0][1], RuntimeError)


def test_a_failure_when_adding_repaints_the_table_equally(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    window = _window(qtbot)
    engine = _engine(window)
    notices = _without_dialogs(window, monkeypatch)
    engine.write_equal = True
    engine.failure = TimeoutError("el motor no respondió en 5 s")

    window.add_button.click()

    assert [text for text, _error in notices] == [ADD_TASK]
    assert window.table.rowCount() == 3, "la carpeta SI se escribio, y hay que verla"


def test_error_box_uses_plain_text_and_neutralizes(qtbot: QtBot) -> None:
    window = _window(qtbot)

    box = window._build_failure_box(ADD_TASK, RuntimeError("falló\nOK: añadida‮ <b>"))

    assert box.textFormat() == Qt.TextFormat.PlainText
    assert f"No se pudo {ADD_TASK}" in box.text()
    assert "\n" not in box.text().removeprefix(f"No se pudo {ADD_TASK}:\n\n")
    assert "‮" not in box.text()
    assert "falló OK: añadida <b>" in box.text()
    box.deleteLater()
