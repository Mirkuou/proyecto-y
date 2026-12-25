from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog

from proyecto_y.app.permission_dialog import (
    INDEX_READING_TEXT,
    INDEX_TITLE,
    MAX_WIDTH,
    REMEMBER_TEXT,
    TITLE,
    WATCH_READING_TEXT,
    WATCHING_TITLE,
    PermissionDialog,
)
from proyecto_y.permissions.guardian import PermissionDecision, PermissionRequest, PermissionResponse


def _without_interruptions(text: str) -> str:
    return text.replace(chr(0x200B), "")


REQUEST = PermissionRequest(
    tool="leer_fichero",
    folder=r"C:\Users\maria\Documents\notas",
    files=("notas.txt",),
    always_grantable=True,
)

FOLDER_REQUEST = PermissionRequest(
    tool="listar_carpeta",
    folder=r"C:\Users\maria\Documents\notas",
    files=(),
    always_grantable=True,
)

UNGRANTABLE_REQUEST = PermissionRequest(
    tool="leer_fichero",
    folder=r"C:\Users",
    files=("notas.txt",),
    always_grantable=False,
    not_grantable_reason="es tu carpeta de usuario entera",
)


def _dialog(qtbot, request: PermissionRequest = REQUEST) -> PermissionDialog:
    dialog = PermissionDialog(request)
    qtbot.addWidget(dialog)
    return dialog


def test_title_and_body_show_folder_tool_and_files(qtbot) -> None:
    dialog = _dialog(qtbot)
    assert dialog.windowTitle() == TITLE
    text = dialog.body.text()
    assert "leer_fichero" in text
    assert r"C:\Users\maria\Documents\notas" in _without_interruptions(text)
    assert "notas.txt" in text


def test_empty_files_do_not_leave_a_gap(qtbot) -> None:
    dialog = _dialog(qtbot, FOLDER_REQUEST)
    text = dialog.body.text()
    assert "listar_carpeta" in text
    assert r"C:\Users\maria\Documents\notas" in _without_interruptions(text)
    assert "Ficheros" not in text, "sin ficheros coalescidos no hay linea que la mencione"


def test_deny_is_the_default_button(qtbot) -> None:
    dialog = _dialog(qtbot)
    assert dialog.deny_button.isDefault()
    assert not dialog.once_button.isDefault()
    assert not dialog.once_button.autoDefault()
    assert not dialog.always_button.isDefault()
    assert not dialog.always_button.autoDefault()


def test_each_button_produces_its_decision(qtbot) -> None:
    for button, decision in (
        ("once_button", PermissionDecision.ONE_TIME),
        ("always_button", PermissionDecision.ALWAYS),
        ("deny_button", PermissionDecision.DENY),
    ):
        dialog = _dialog(qtbot)
        getattr(dialog, button).click()
        assert dialog.response().decision is decision


def test_close_with_escape_is_deny(qtbot) -> None:
    dialog = _dialog(qtbot)
    dialog.show()
    qtbot.keyClick(dialog, Qt.Key.Key_Escape)
    assert dialog.response().decision is PermissionDecision.DENY


def test_close_with_x_denies(qtbot) -> None:
    dialog = _dialog(qtbot)
    dialog.show()
    dialog.close()
    assert dialog.response().decision is PermissionDecision.DENY
    assert dialog.result() == QDialog.DialogCode.Rejected

    other = _dialog(qtbot)
    other.checkbox.setChecked(True)
    other.show()
    other.close()
    assert other.response().remember_denial is True


def test_enter_key_never_allows(qtbot) -> None:
    dialog = _dialog(qtbot)
    dialog.show()
    qtbot.keyClick(dialog, Qt.Key.Key_Return)
    assert dialog.response().decision is PermissionDecision.DENY


def test_allow_always_disabled_at_root_not_grantable(qtbot) -> None:
    dialog = _dialog(qtbot, UNGRANTABLE_REQUEST)
    dialog.show()
    assert not dialog.always_button.isEnabled()
    assert dialog.reason.isVisible()
    assert "carpeta de usuario entera" in dialog.reason.text()


def test_allow_always_enabled_without_visible_reason_when_can_be_granted(
    qtbot,
) -> None:
    dialog = _dialog(qtbot)
    dialog.show()
    assert dialog.always_button.isEnabled()
    assert not dialog.reason.isVisible()


def test_mark_checkbox_deactivate_allow_buttons(qtbot) -> None:
    dialog = _dialog(qtbot)
    dialog.checkbox.setChecked(True)
    assert not dialog.once_button.isEnabled()
    assert not dialog.always_button.isEnabled()
    dialog.checkbox.setChecked(False)
    assert dialog.once_button.isEnabled()
    assert dialog.always_button.isEnabled()


def test_mark_checkbox_no_reactivate_allow_always_not_grantable(qtbot) -> None:
    dialog = _dialog(qtbot, UNGRANTABLE_REQUEST)
    dialog.checkbox.setChecked(True)
    dialog.checkbox.setChecked(False)
    assert not dialog.always_button.isEnabled(), "una raiz no concedible sigue sin poder concederse, casilla aparte"


def test_remember_denial_only_travels_with_deny(qtbot) -> None:
    dialog = _dialog(qtbot)
    dialog.checkbox.setChecked(True)
    dialog.deny_button.click()
    assert dialog.response().remember_denial is True

    other = _dialog(qtbot)
    other.once_button.click()
    other.checkbox.setChecked(True)
    assert other.response().remember_denial is False


def test_deny_without_marking_checkbox_doesnt_remember(qtbot) -> None:
    dialog = _dialog(qtbot)
    dialog.deny_button.click()
    assert dialog.response().remember_denial is False


def test_always_degrades_to_once_if_not_grantable(qtbot) -> None:
    dialog = _dialog(qtbot, UNGRANTABLE_REQUEST)
    dialog.always_button.clicked.emit()
    assert dialog.response().decision is PermissionDecision.ONE_TIME


def test_text_is_plain_not_html(qtbot) -> None:
    dialog = _dialog(qtbot)
    assert dialog.body.textFormat() == Qt.TextFormat.PlainText
    assert dialog.reason.textFormat() == Qt.TextFormat.PlainText


def test_widgets_have_accessible_name(qtbot) -> None:
    dialog = _dialog(qtbot)
    assert dialog.once_button.accessibleName() == "Permitir esta vez"
    assert dialog.always_button.accessibleName() == "Permitir siempre esta carpeta y sus subcarpetas"
    assert dialog.deny_button.accessibleName() == "Denegar"
    assert dialog.checkbox.accessibleName() == REMEMBER_TEXT


def test_the_width_is_constrained_by_a_long_reason(qtbot) -> None:
    request = PermissionRequest(
        tool="leer_fichero",
        folder=r"C:\Users\maria\AppData\Local",
        files=("secreto.txt",),
        always_grantable=False,
        not_grantable_reason=(
            "contiene la carpeta de datos locales de las aplicaciones, una de las "
            "raices que este dialogo se niega a conceder para siempre aunque se "
            "pida explicitamente desde el boton correspondiente del propio dialogo"
        ),
    )
    dialog = _dialog(qtbot, request)
    dialog.show()
    assert dialog.minimumSizeHint().width() <= MAX_WIDTH


def test_body_has_word_wrap(qtbot) -> None:
    dialog = _dialog(qtbot)
    assert dialog.body.wordWrap() is True


def test_bounded_width_with_long_folder_without_spaces(qtbot) -> None:
    folder = (
        r"C:\Usuarios\marco\Documentos\ProyectosPersonales\AlmacenDeArchivosMuyLargos"
        r"\SubcarpetaConNombreExtensoParaLaPruebaDeAnchura"
    )
    assert len(folder) >= 116
    assert " " not in folder
    request = PermissionRequest(
        tool="leer_fichero",
        folder=folder,
        files=("notas.txt",),
        always_grantable=True,
    )
    dialog = _dialog(qtbot, request)
    dialog.show()
    assert dialog.minimumSizeHint().width() <= MAX_WIDTH


def test_bounded_width_with_a_file_named_kilometric_without_separator(qtbot) -> None:
    file = "n" * 204
    assert " " not in file
    assert "\\" not in file
    request = PermissionRequest(
        tool="leer_fichero",
        folder=r"C:\Users\maria\Documents\notas",
        files=(file,),
        always_grantable=True,
    )
    dialog = _dialog(qtbot, request)
    dialog.show()
    assert dialog.minimumSizeHint().width() <= MAX_WIDTH


WATCHED_FOLDER = r"C:\Users\maria\Downloads"

REQUEST_WATCH = PermissionRequest(
    tool="vigilar",
    folder=WATCHED_FOLDER,
    files=(),
    always_grantable=True,
)


def test_the_watch_variant_changes_the_title_and_names_the_folder(qtbot) -> None:
    dialog = _dialog(qtbot, REQUEST_WATCH)
    assert dialog.windowTitle() == WATCHING_TITLE
    assert WATCHING_TITLE != TITLE
    text = _without_interruptions(dialog.body.text())
    assert f"El asistente quiere vigilar: {WATCHED_FOLDER}" in text
    assert "Herramienta:" not in text


def test_the_watch_variant_also_always_allows_reading(qtbot) -> None:
    dialog = _dialog(qtbot, REQUEST_WATCH)
    text = dialog.body.text()
    assert WATCH_READING_TEXT in text
    assert "lectura" in WATCH_READING_TEXT
    assert "subcarpetas" in WATCH_READING_TEXT
    assert WATCH_READING_TEXT not in _dialog(qtbot).body.text()


def test_the_watch_variant_hides_once_and_the_checkbox(qtbot) -> None:
    dialog = _dialog(qtbot, REQUEST_WATCH)
    assert dialog.once_button.isHidden()
    assert dialog.checkbox.isHidden()
    dialog.show()
    assert not dialog.once_button.isVisible()
    assert not dialog.checkbox.isVisible()
    assert dialog.always_button.isVisible()
    assert dialog.always_button.isEnabled()
    assert dialog.deny_button.isVisible()


def test_the_watch_variant_denies_by_default_and_with_enter(qtbot) -> None:
    dialog = _dialog(qtbot, REQUEST_WATCH)
    dialog.show()
    assert dialog.deny_button.isDefault()
    assert not dialog.always_button.isDefault()
    qtbot.keyClick(dialog, Qt.Key.Key_Return)
    assert dialog.response().decision is PermissionDecision.DENY
    assert dialog.response().remember_denial is False


def test_the_watch_variant_always_produces_or_deny(qtbot) -> None:
    dialog = _dialog(qtbot, REQUEST_WATCH)
    dialog.always_button.click()
    assert dialog.response().decision is PermissionDecision.ALWAYS

    other = _dialog(qtbot, REQUEST_WATCH)
    other.deny_button.click()
    assert other.response() == PermissionResponse(PermissionDecision.DENY, remember_denial=False)


def test_the_watch_variant_on_a_non_grantable_root_only_allows_deny(qtbot) -> None:
    request = PermissionRequest(
        tool="vigilar",
        folder=r"C:\Users",
        files=(),
        always_grantable=False,
        not_grantable_reason="es tu carpeta de usuario entera",
    )
    dialog = _dialog(qtbot, request)
    dialog.show()
    assert dialog.once_button.isHidden()
    assert not dialog.always_button.isEnabled()
    assert dialog.reason.isVisible()
    assert dialog.deny_button.isEnabled()


def test_the_watch_variant_never_produces_once(qtbot) -> None:
    dialog = _dialog(qtbot, REQUEST_WATCH)
    dialog.once_button.clicked.emit()
    assert dialog.response().decision is PermissionDecision.DENY

    request = PermissionRequest(tool="vigilar", folder=r"C:\Users", files=(), always_grantable=False)
    other = _dialog(qtbot, request)
    other.always_button.clicked.emit()
    assert other.response().decision is PermissionDecision.DENY
    reading = _dialog(qtbot, UNGRANTABLE_REQUEST)
    reading.always_button.clicked.emit()
    assert reading.response().decision is PermissionDecision.ONE_TIME


def test_the_watch_variant_never_remembers_the_denial(qtbot) -> None:
    dialog = _dialog(qtbot, REQUEST_WATCH)
    dialog.checkbox.setChecked(True)

    dialog.deny_button.click()

    assert dialog.response() == PermissionResponse(PermissionDecision.DENY, remember_denial=False)
    reading = _dialog(qtbot)
    reading.checkbox.setChecked(True)
    reading.deny_button.click()
    assert reading.response().remember_denial is True


def test_the_watch_variant_has_plain_text_and_bounded_width(qtbot) -> None:
    folder = (
        r"C:\Usuarios\marco\Documentos\ProyectosPersonales\AlmacenDeArchivosMuyLargos"
        r"\SubcarpetaConNombreExtensoParaLaPruebaDeAnchura"
    )
    request = PermissionRequest(tool="vigilar", folder=folder, files=(), always_grantable=True)
    dialog = _dialog(qtbot, request)
    dialog.show()
    assert dialog.body.textFormat() == Qt.TextFormat.PlainText
    assert dialog.minimumSizeHint().width() <= MAX_WIDTH


def test_the_standard_variant_does_not_change(qtbot) -> None:
    for request in (REQUEST, FOLDER_REQUEST):
        dialog = _dialog(qtbot, request)
        dialog.show()
        assert dialog.windowTitle() == TITLE
        assert dialog.once_button.isVisible()
        assert dialog.checkbox.isVisible()
        assert f"Herramienta: {request.tool}" in dialog.body.text()
        assert "quiere vigilar" not in dialog.body.text()


INDEX_FOLDER = r"D:\papeles"

INDEXING_REQUEST = PermissionRequest(
    tool="indexar",
    folder=INDEX_FOLDER,
    files=(),
    always_grantable=True,
)


def test_the_indexing_variant_changes_the_title_and_names_the_folder(qtbot) -> None:
    dialog = _dialog(qtbot, INDEXING_REQUEST)
    assert dialog.windowTitle() == INDEX_TITLE
    assert INDEX_TITLE not in (TITLE, WATCHING_TITLE)
    text = _without_interruptions(dialog.body.text())
    assert f"Se va a indexar esta carpeta: {INDEX_FOLDER}" in text
    assert "Herramienta:" not in text
    assert "El asistente quiere" not in text


def test_the_indexing_variant_always_allows_reading_and_never_yields(qtbot) -> None:
    dialog = _dialog(qtbot, INDEXING_REQUEST)
    text = dialog.body.text()
    assert INDEX_READING_TEXT in text
    assert "lectura permanente" in INDEX_READING_TEXT
    assert "subcarpetas" in INDEX_READING_TEXT
    assert "remoto" in INDEX_READING_TEXT
    assert INDEX_READING_TEXT not in _dialog(qtbot).body.text()
    assert INDEX_READING_TEXT not in _dialog(qtbot, REQUEST_WATCH).body.text()


def test_the_indexing_variant_hides_once_and_the_checkbox(qtbot) -> None:
    dialog = _dialog(qtbot, INDEXING_REQUEST)
    assert dialog.once_button.isHidden()
    assert dialog.checkbox.isHidden()
    dialog.show()
    assert not dialog.once_button.isVisible()
    assert not dialog.checkbox.isVisible()
    assert dialog.always_button.isVisible()
    assert dialog.deny_button.isDefault(), "un Enter sin leer no concede nada"


def test_the_indexing_variant_never_produces_once_or_remembers_the_denial(qtbot) -> None:
    dialog = _dialog(qtbot, INDEXING_REQUEST)
    dialog.once_button.clicked.emit()
    assert dialog.response().decision is PermissionDecision.DENY

    other = _dialog(qtbot, INDEXING_REQUEST)
    other.checkbox.setChecked(True)
    other.deny_button.click()
    assert other.response() == PermissionResponse(PermissionDecision.DENY, remember_denial=False)

    third = _dialog(qtbot, INDEXING_REQUEST)
    third.always_button.click()
    assert third.response().decision is PermissionDecision.ALWAYS


def test_the_indexing_variant_on_an_ungrantable_root_only_allows_denying(qtbot) -> None:
    request = PermissionRequest(
        tool="indexar",
        folder="C:\\",
        files=(),
        always_grantable=False,
        not_grantable_reason="es la raíz de una unidad",
    )
    dialog = _dialog(qtbot, request)
    dialog.show()
    assert dialog.once_button.isHidden()
    assert not dialog.always_button.isEnabled()
    assert dialog.reason.isVisible()
    assert dialog.reason.text() == "es la raíz de una unidad"
    dialog.always_button.clicked.emit()
    assert dialog.response().decision is PermissionDecision.DENY
