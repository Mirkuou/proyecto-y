from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog

from proyecto_y.app.confirm_dialog import REMEMBER_TEXT, ConfirmDialog
from proyecto_y.boundary.patterns import Mark
from proyecto_y.boundary.policy import ConfirmationRequest, UserDecision

DNI_MARKING = Mark(
    kind="dni",
    hidden_datum="12345***Z",
    excerpt="…me pidio el 12345***Z para el alta…",
    reason="patron DNI (letra de control valida)",
    message_index=2,
)

REQUEST = ConfirmationRequest(
    destination="anthropic",
    marks=(DNI_MARKING,),
    n_messages=6,
    estimated_tokens=2100,
    message_time="14:32",
    allows_remembering=True,
)


def _dialog(qtbot, request: ConfirmationRequest = REQUEST) -> ConfirmDialog:
    dialog = ConfirmDialog(request)
    qtbot.addWidget(dialog)
    return dialog


def test_the_body_teaches_where_and_how_much(qtbot) -> None:
    dialog = _dialog(qtbot)
    text = dialog.body.text()
    assert "anthropic" in dialog.windowTitle()
    assert "DNI" in text or "dni" in text
    assert "14:32" in text
    assert "12345***Z" in text
    assert "para el alta" in text
    assert "dni (12345***Z)" in text
    assert "6" in dialog.meta.text() and "2100" in dialog.meta.text()
    assert "patron DNI" in dialog.meta.text()


def test_local_response_is_default_button(qtbot) -> None:
    dialog = _dialog(qtbot)
    assert dialog.local_button.isDefault()
    assert not dialog.send_button.isDefault()
    assert not dialog.send_button.autoDefault()


def test_each_button_produces_its_decision(qtbot) -> None:
    for button, decision in (
        ("send_button", UserDecision.SEND),
        ("local_button", UserDecision.LOCAL),
        ("cancel_button", UserDecision.CANCEL),
    ):
        dialog = _dialog(qtbot)
        getattr(dialog, button).click()
        assert dialog.response().decision is decision


def test_close_with_escape_is_cancel(qtbot) -> None:
    dialog = _dialog(qtbot)
    dialog.reject()
    assert dialog.response().decision is UserDecision.CANCEL


def test_enter_key_answers_locally(qtbot) -> None:
    dialog = _dialog(qtbot)
    dialog.show()
    qtbot.keyClick(dialog, Qt.Key.Key_Return)
    assert dialog.response().decision is UserDecision.LOCAL


def test_escape_key_is_cancel(qtbot) -> None:
    dialog = _dialog(qtbot)
    qtbot.keyClick(dialog, Qt.Key.Key_Escape)
    assert dialog.response().decision is UserDecision.CANCEL


def test_cancel_leaves_dialog_in_rejected(qtbot) -> None:
    dialog = _dialog(qtbot)
    dialog.cancel_button.click()
    assert dialog.result() == QDialog.DialogCode.Rejected


def test_remember_only_travels_in_safe_direction(qtbot) -> None:
    dialog = _dialog(qtbot)
    dialog.checkbox.setChecked(True)
    dialog.local_button.click()
    assert dialog.response().remember is True

    other = _dialog(qtbot)
    other.send_button.click()
    other.checkbox.setChecked(True)
    assert other.response().remember is False


def test_mark_checkbox_deactivate_send(qtbot) -> None:
    dialog = _dialog(qtbot)
    dialog.checkbox.setChecked(True)
    assert not dialog.send_button.isEnabled()
    dialog.checkbox.setChecked(False)
    assert dialog.send_button.isEnabled()


def test_the_checkbox_text_is_the_constant(qtbot) -> None:
    dialog = _dialog(qtbot)
    assert dialog.checkbox.text() == REMEMBER_TEXT
    assert "siempre en local" in dialog.detail_checkbox.text()


def test_the_detail_checkbox_does_not_overflow_with_many_types(qtbot) -> None:
    marks = tuple(
        Mark(kind=kind, hidden_datum="XXXX", excerpt="", reason="patron") for kind in ("dni", "nie", "iban", "tarjeta")
    )
    request = ConfirmationRequest(
        destination="anthropic",
        marks=marks,
        n_messages=1,
        estimated_tokens=10,
        allows_remembering=True,
    )
    dialog = _dialog(qtbot, request)
    dialog.show()
    assert dialog.minimumSizeHint().width() < 700


def test_without_allow_remembering_no_checkbox_exists(qtbot) -> None:
    request = ConfirmationRequest(
        destination="anthropic",
        marks=(Mark(kind="clasificador", hidden_datum="", excerpt="", reason="datos medicos"),),
        n_messages=1,
        estimated_tokens=10,
        allows_remembering=False,
    )
    dialog = _dialog(qtbot, request)
    assert dialog.checkbox.isHidden()
    assert dialog.detail_checkbox.isHidden()
    assert "datos medicos" in dialog.meta.text()
    assert ", en tu mensaje de las ." not in dialog.body.text()


def test_text_is_plain_not_html(qtbot) -> None:
    dialog = _dialog(qtbot)
    assert dialog.body.textFormat() == Qt.TextFormat.PlainText
    assert dialog.meta.textFormat() == Qt.TextFormat.PlainText


def test_widgets_have_accessible_name(qtbot) -> None:
    dialog = _dialog(qtbot)
    assert dialog.send_button.accessibleName() == "Enviar"
    assert dialog.local_button.accessibleName() == "Responder en local"
    assert dialog.cancel_button.accessibleName() == "Cancelar"
    assert dialog.checkbox.accessibleName() == "No volver a preguntar"
