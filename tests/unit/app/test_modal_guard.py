import os
import re
import subprocess
import sys
from pathlib import Path
from types import FunctionType, MethodType

import pytest
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QDialog, QFileDialog, QInputDialog, QMenu, QMessageBox

from unit.app.modal_guard import STATICS, GuardModals

APP = Path(__file__).resolve().parents[3] / "src" / "proyecto_y" / "app"


def test_unpatched_messagebox_reverts_immediately_and_causes_test_failure(
    qapp: object, modal_guard: GuardModals
) -> None:
    box = QMessageBox()
    box.setText("¿Borrar?")

    assert box.exec() == int(QDialog.DialogCode.Rejected)

    assert modal_guard.seen == ["QMessageBox.exec: ¿Borrar?"]
    with pytest.raises(pytest.fail.Exception, match=r"QMessageBox\.exec: ¿Borrar\?"):
        modal_guard.check()
    modal_guard.seen.clear()


def test_a_menu_without_patch_returns_immediately_and_causes_test_failure(
    qapp: object, modal_guard: GuardModals
) -> None:
    menu = QMenu()
    menu.addAction("Copiar")
    menu.addAction("Seleccionar todo")

    assert QMenu.exec(menu.actions(), QPoint(0, 0)) is None
    assert menu.exec_(QPoint(0, 0)) is None

    assert modal_guard.seen == [
        "QMenu.exec: ['Copiar', 'Seleccionar todo']",
        "QMenu.exec_: ['Copiar', 'Seleccionar todo']",
    ]
    with pytest.raises(pytest.fail.Exception, match=r"QMenu\.exec: \['Copiar'"):
        modal_guard.check()
    modal_guard.seen.clear()


def test_the_exec_of_a_menu_instance_does_not_pass_through_the_guard(qapp: object, modal_guard: GuardModals) -> None:
    menu = QMenu()

    assert isinstance(QMenu.__dict__["exec"], FunctionType), "la clase si esta parcheada"
    assert not isinstance(menu.exec, MethodType)
    assert isinstance(menu.exec_, MethodType)


def test_own_dialog_without_patch_also(qapp: object, modal_guard: GuardModals) -> None:
    class OwnDialog(QDialog):
        pass

    assert OwnDialog().exec() == int(QDialog.DialogCode.Rejected)
    assert modal_guard.seen == ["OwnDialog.exec"]
    modal_guard.seen.clear()


def test_the_old_alias_exec_script_also_returns_on_the_spot(qapp: object, modal_guard: GuardModals) -> None:
    box = QMessageBox()
    box.setText("¿Antiguo?")

    assert box.exec_() == int(QDialog.DialogCode.Rejected)

    assert modal_guard.seen == ["QMessageBox.exec_: ¿Antiguo?"]
    modal_guard.seen.clear()


@pytest.mark.parametrize(("category", "name"), list(STATICS), ids=lambda v: getattr(v, "__name__", v))
def test_each_unpatched_static_answers_no_and_is_pointed(
    qapp: object, modal_guard: GuardModals, category: type, name: str
) -> None:
    response = getattr(category, name)(None, "Título", "texto")

    assert response == STATICS[(category, name)]
    assert modal_guard.seen == [f"{category.__name__}.{name}: Título"]
    modal_guard.seen.clear()


def test_responses_are_the_no_of_each_modal() -> None:
    assert STATICS[(QMessageBox, "question")] == QMessageBox.StandardButton.No
    assert STATICS[(QInputDialog, "getText")] == ("", False)
    assert STATICS[(QFileDialog, "getExistingDirectory")] == ""


def test_patched_modal_by_test_overwrites_save(
    qapp: object, modal_guard: GuardModals, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(QMessageBox, "exec", lambda _self: int(QMessageBox.StandardButton.Yes))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *_a: QMessageBox.StandardButton.Ok))

    assert QMessageBox().exec() == int(QMessageBox.StandardButton.Yes)
    assert QMessageBox.warning(None, "t", "x") == QMessageBox.StandardButton.Ok
    assert modal_guard.seen == []
    modal_guard.check()


def test_the_guard_covers_all_statistics_used_by_the_application() -> None:
    pattern = re.compile(r"\b(QMessageBox|QInputDialog|QFileDialog)\.([a-z]\w*)\(")
    used = {match.groups() for file in APP.glob("*.py") for match in pattern.finditer(file.read_text(encoding="utf-8"))}
    covered = {(category.__name__, name) for category, name in STATICS}
    assert used <= covered


CONFTEST_FOREIGN = """
import sys

sys.path.insert(0, {tests!r})

from unit.app.app_fixtures import modal_guard  # noqa: E402,F401
"""

FOREIGN_TESTS = """
import pytest
from PySide6.QtWidgets import QMessageBox


def test_unpatched(qapp):
    QMessageBox.critical(None, "Sin parchear", "x")


def test_parcheado(qapp, monkeypatch):
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a: None))
    QMessageBox.critical(None, "Parcheado", "x")
"""


def test_end_to_end_unpatched_test_failure_and_the_patched_one_does_not(
    tmp_path: Path,
) -> None:
    tests = Path(__file__).resolve().parents[2]
    (tmp_path / "conftest.py").write_text(CONFTEST_FOREIGN.format(tests=str(tests)), encoding="utf-8")
    (tmp_path / "test_ajeno.py").write_text(FOREIGN_TESTS, encoding="utf-8")
    environment = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING")}
    environment["QT_QPA_PLATFORM"] = "offscreen"

    output = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rA", str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        timeout=60,
        env=environment,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )

    text = output.stdout.decode("utf-8", "replace")
    assert output.returncode == 1, text
    assert "PASSED test_ajeno.py::test_parcheado" in text
    assert "PASSED test_ajeno.py::test_unpatched" in text, "la llamada en si no falla"
    assert "ERROR test_ajeno.py::test_unpatched" in text, "falla en el teardown"
    assert "modal real sin parchear en la prueba: QMessageBox.critical: Sin parchear" in text


ALTERNATING = [
    "tests/unit/app/test_main.py",
    "tests/unit/test_layers.py",
    "tests/unit/app/test_interface_end_to_end.py",
]
FOLLOWED = [ALTERNATING[0], ALTERNATING[2], ALTERNATING[1]]
_SETUP = re.compile(r"^\s*SETUP\s+F (\w+)", re.MULTILINE)
_TEST = re.compile(r"^\s*tests/\S+::test_\w+", re.MULTILINE)


def _plan(tests: list[str]) -> tuple[int, dict[str, int]]:
    root = Path(__file__).resolve().parents[3]
    environment = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING")}
    environment["QT_QPA_PLATFORM"] = "offscreen"
    output = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--setup-plan", *tests],
        cwd=root,
        capture_output=True,
        timeout=120,
        env=environment,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    text = output.stdout.decode("utf-8", "replace")
    assert output.returncode == 0, text
    mounted: dict[str, int] = {}
    for name in _SETUP.findall(text):
        mounted[name] = mounted.get(name, 0) + 1
    return len(_TEST.findall(text)), mounted


def test_with_interleaved_files_guard_and_fixtures_arrive_equal() -> None:
    tests, followed = _plan(FOLLOWED)
    alternating, interleaved_files = _plan(ALTERNATING)

    assert alternating == tests > 0
    assert interleaved_files == followed
    assert followed["modal_guard"] == tests
    assert followed["_no_ask_ollama"] == tests
    assert followed["managers"] > 0


def test_ollama_only_is_patched_in_tests_of_this_folder() -> None:
    from proyecto_y.providers.ollama import OllamaProvider
    from unit.app.app_fixtures import is_from_this_folder

    providers = Path(__file__).resolve().parents[1] / "providers" / "test_ollama.py"
    assert is_from_this_folder(Path(__file__))
    assert not is_from_this_folder(providers)
    assert OllamaProvider.can_reason.__qualname__.startswith("_no_ask_ollama.")
