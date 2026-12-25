import sqlite3
from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot

from proyecto_y.app.bridge import Engine
from proyecto_y.app.main_window import MainWindow
from proyecto_y.domain.messages import Role
from proyecto_y.providers.catalog import ProviderCatalog
from proyecto_y.providers.fake import FakeProvider

ONLY_LOCAL = """
[[proveedor]]
id            = "local"
tipo          = "ollama"
modelo        = "qwen3.5:9b"
context_limit = 32768
"""


def _start(tmp_path: Path, provider: FakeProvider) -> Engine:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    engine = Engine(tmp_path / "t.db", config)
    engine.start_up()
    catalog = ProviderCatalog({provider.name: provider})
    engine._on_engine(lambda: engine.services.use_catalog(catalog))
    return engine


def test_the_conversation_survives_close_and_reopen(qtbot: QtBot, tmp_path: Path, qapp: object) -> None:
    first = _start(tmp_path, FakeProvider(deltas=["ho", "la"], delta_delay=0.01, name="uno"))
    window = MainWindow(first)
    qtbot.addWidget(window)
    window.items.new_button.click()
    window.composer.box.setPlainText("¿cuánto gasté este mes?")
    with qtbot.waitSignal(first.is_finished, timeout=3000):
        window.composer.button.click()
    window.close()

    second = _start(tmp_path, FakeProvider(deltas=["otra"], name="dos"))
    try:
        reopened = MainWindow(second)
        qtbot.addWidget(reopened)
        text = reopened.chat.toPlainText()
        assert "¿cuánto gasté este mes?" in text
        assert "hola" in text
        assert "uno" in text
        assert reopened.items.titles()[0] == "¿cuánto gasté este mes?"
    finally:
        second.shut_down()


def test_switching_providers_between_turns_leaves_two_distinct_marks(
    qtbot: QtBot, tmp_path: Path, qapp: object
) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    engine = Engine(tmp_path / "t.db", config)
    engine.start_up()
    try:
        catalog = ProviderCatalog(
            {
                "uno": FakeProvider(deltas=["primera respuesta"], delta_delay=0.01, name="uno"),
                "dos": FakeProvider(deltas=["segunda respuesta"], delta_delay=0.01, name="dos"),
            }
        )
        engine._on_engine(lambda: engine.services.use_catalog(catalog))
        window = MainWindow(engine)
        qtbot.addWidget(window)
        window.items.new_button.click()

        for identifier, text in (("uno", "primera pregunta"), ("dos", "segunda pregunta")):
            window.composer.selector.setCurrentIndex(window.composer.selector.findData(identifier))
            window.composer.box.setPlainText(text)
            with qtbot.waitSignal(engine.is_finished, timeout=3000):
                window.composer.button.click()

        conv = window.items.active_conversation()
        assert conv is not None
        history = engine.history(conv)
        responses = [m for m in history if m.role is Role.ASSISTANT]
        assert [m.provider for m in responses] == ["uno", "dos"]
    finally:
        engine.shut_down()


def test_startup_failure_exits_as_dialog_not_traceback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, qapp: object
) -> None:
    from proyecto_y.app import main as main_module

    path = tmp_path / "proyecto_y.db"
    conn = sqlite3.connect(path, isolation_level=None)
    conn.execute("PRAGMA user_version = 999999")
    conn.close()
    monkeypatch.setenv("PROYECTO_Y_DATOS", str(tmp_path))
    monkeypatch.setenv(main_module.IMAGES_2X, "1")

    notices: list[str] = []
    monkeypatch.setattr(main_module, "QApplication", lambda _argv: qapp)
    monkeypatch.setattr(main_module.QMessageBox, "critical", lambda *a, **k: notices.append(str(a[2])))

    assert main_module.main() == 1, "un arranque fallido devuelve codigo distinto de cero"
    assert notices, "el fallo tiene que salir como dialogo, no como traceback"
    assert "999999" in notices[0], "y el mensaje tiene que decir que paso"


def test_window_and_py_chat_look_at_same_location() -> None:
    import ast

    def imports_from_paths(script: str) -> set[str]:
        source = Path(script).read_text(encoding="utf-8")
        assert "data/proyecto_y.db" not in source
        assert 'Path("proveedores.toml")' not in source
        tree = ast.parse(source)
        return {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == "proyecto_y.config.paths"
            for alias in node.names
        }

    assert {"db_path", "config_path"} <= imports_from_paths("scripts/chat.py")
    assert "config_path" in imports_from_paths("scripts/keys.py")
