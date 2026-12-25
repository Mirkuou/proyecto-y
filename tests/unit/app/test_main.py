import ast
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent, QObject
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from proyecto_y.app import chat_document
from proyecto_y.app import main as main_module
from proyecto_y.app import main_window as main_window_module
from proyecto_y.app.bridge import Engine
from proyecto_y.app.chat_view import LETTER_WAIT, ChatView
from proyecto_y.app.main import Application, assemble_application
from proyecto_y.app.tray import Tray
from proyecto_y.config import paths
from proyecto_y.domain.messages import Message, Role, TextPart
from proyecto_y.events import native
from proyecto_y.state import Activity, Snapshot
from unit.app.theme_helpers import document_colors, sample_manager

ONLY_LOCAL = """
[[proveedor]]
id            = "local"
tipo          = "ollama"
modelo        = "qwen3.5:9b"
context_limit = 32768
"""


@pytest.fixture(autouse=True)
def _no_register_energy(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    records: list[int] = []
    monkeypatch.setattr(native.NativeFilter, "register", lambda _self, hwnd: records.append(hwnd))
    return records


@contextmanager
def _armed(tmp_path: Path, qapp: QApplication, qtbot: QtBot, **extra: object) -> Iterator[Application]:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    application = assemble_application(
        qapp,
        tmp_path / "t.db",
        config,
        register_name=lambda: False,
        **extra,  # type: ignore[arg-type]
    )
    qtbot.addWidget(application.window)
    qtbot.addWidget(application.hidden_window)
    try:
        yield application
    finally:
        application.close()


@pytest.fixture
def _no_touch_qapplication(monkeypatch: pytest.MonkeyPatch, qapp: QApplication) -> dict[str, list[object]]:
    fingerprints: dict[str, list[object]] = {"instalados": [], "retirados": [], "quit": []}
    monkeypatch.setattr(qapp, "installNativeEventFilter", fingerprints["instalados"].append)
    monkeypatch.setattr(qapp, "removeNativeEventFilter", fingerprints["retirados"].append)
    monkeypatch.setattr(qapp, "setQuitOnLastWindowClosed", fingerprints["quit"].append)
    return fingerprints


def test_the_native_filter_remains_installed_and_registered_on_the_hidden_window(
    tmp_path: Path,
    qapp: QApplication,
    qtbot: QtBot,
    _no_register_energy: list[int],
    _no_touch_qapplication: dict[str, list[object]],
) -> None:
    with _armed(tmp_path, qapp, qtbot) as application:
        assert _no_touch_qapplication["instalados"] == [application.filter_]
        assert _no_register_energy == [application.hidden_window.hwnd]
        assert application.hidden_window.hwnd != 0
        assert not application.hidden_window.isVisible()

    assert _no_touch_qapplication["retirados"] == [application.filter_]


def test_a_native_event_reaches_the_engine_via_the_armed_filter(
    tmp_path: Path,
    qapp: QApplication,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    _no_touch_qapplication: dict[str, list[object]],
) -> None:
    received_items: list[object] = []
    monkeypatch.setattr(Engine, "notify_native", lambda _self, obj: received_items.append(obj))
    with _armed(tmp_path, qapp, qtbot) as application:
        application.filter_.process(native.WM_POWERBROADCAST, native.PBT_APMRESUMEAUTOMATIC, 0)

    assert [type(event) for event in received_items] == [native.Resumed]


def test_the_engine_notifier_is_the_one_that_opens_the_toast_conversation(
    tmp_path: Path,
    qapp: QApplication,
    qtbot: QtBot,
    _no_touch_qapplication: dict[str, list[object]],
) -> None:
    with _armed(tmp_path, qapp, qtbot) as application:
        assert application.engine._notifier is application.notifier
        with qtbot.waitSignal(application.engine.open_conversation, timeout=1000) as captured:
            application.notifier._on_click(7, 3)  # type: ignore[misc]

    assert captured.args == [3]


def test_the_engine_asks_for_the_window_and_the_state_of_the_notices(
    tmp_path: Path,
    qapp: QApplication,
    qtbot: QtBot,
    _no_touch_qapplication: dict[str, list[object]],
) -> None:
    with _armed(tmp_path, qapp, qtbot) as application:
        assert application.engine._notices_state is native.notices_state
        assert application.engine._active_window() is False
        application.window.isActiveWindow = lambda: True  # type: ignore[method-assign]
        assert application.engine._active_window() is True


def test_without_tray_last_window_close_is_not_touched(
    tmp_path: Path,
    qapp: QApplication,
    qtbot: QtBot,
    _no_touch_qapplication: dict[str, list[object]],
) -> None:
    with _armed(tmp_path, qapp, qtbot, with_tray=lambda: False) as application:
        assert application.tray is None
        assert _no_touch_qapplication["quit"] == []
        assert application.window._has_tray() is False


def test_with_tray_menu_is_assembled_without_showing_it_and_process_survives_x(
    tmp_path: Path,
    qapp: QApplication,
    qtbot: QtBot,
    _no_touch_qapplication: dict[str, list[object]],
) -> None:
    with _armed(tmp_path, qapp, qtbot, with_tray=lambda: True) as application:
        tray = application.tray
        assert tray is not None
        assert _no_touch_qapplication["quit"] == [False]
        assert not tray.isVisible()
        conversation_actions = [a.text() for a in tray.contextMenu().actions() if not a.isSeparator()]
        assert conversation_actions == ["Abrir", "Eventos (0 armados)", "Salir"]
        assert application.window._has_tray() is True


def test_the_tray_opens_the_window_and_the_boundary_in_events(
    tmp_path: Path,
    qapp: QApplication,
    qtbot: QtBot,
    _no_touch_qapplication: dict[str, list[object]],
) -> None:
    with _armed(tmp_path, qapp, qtbot, with_tray=lambda: True) as application:
        tray = application.tray
        assert tray is not None
        window = application.window
        window.hide()

        tray.open_.emit()
        assert not window.isHidden()

        tray.open_events.emit()
        assert window.boundary.isVisible()
        assert window.boundary.chips["eventos"].isChecked()
        window.boundary.close()


def test_exit_from_tray_shuts_down_engine(
    tmp_path: Path,
    qapp: QApplication,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    _no_touch_qapplication: dict[str, list[object]],
) -> None:
    egresses: list[str] = []
    monkeypatch.setattr(
        main_window_module,
        "QApplication",
        type("QApplicationFalsa", (), {"quit": staticmethod(lambda: egresses.append("quit"))}),
    )
    with _armed(tmp_path, qapp, qtbot, with_tray=lambda: True) as application:
        tray = application.tray
        assert tray is not None

        tray.exit_app.emit()

        assert egresses == ["quit"]
        assert application.engine._live() is None


class _DoubleTray:
    def __init__(self) -> None:
        self._visible = True
        self.deleted = False

    def isVisible(self) -> bool:
        return self._visible

    def hide(self) -> None:
        self._visible = False

    def deleteLater(self) -> None:
        self.deleted = True


def test_close_retires_the_icon_from_the_tray(
    tmp_path: Path,
    qapp: QApplication,
    qtbot: QtBot,
    _no_touch_qapplication: dict[str, list[object]],
) -> None:
    with _armed(tmp_path, qapp, qtbot, with_tray=lambda: True) as application:
        assert application.tray is not None, "hay bandeja de verdad que sustituir"
        double = _DoubleTray()
        application.tray = double  # type: ignore[assignment]

        application.close()

        assert not double.isVisible()
        assert double.deleted


def test_the_menu_asks_for_armored_account_on_expansion(
    tmp_path: Path,
    qapp: QApplication,
    qtbot: QtBot,
    _no_touch_qapplication: dict[str, list[object]],
) -> None:
    with _armed(tmp_path, qapp, qtbot, with_tray=lambda: True) as application:
        tray = application.tray
        assert tray is not None
        application.engine.armed_events = lambda: 3  # type: ignore[method-assign]

        tray.menu.aboutToShow.emit()

        assert tray.events_action.text() == "Eventos (3 armados)"


def test_if_engine_does_not_respond_menu_opens_with_previous_cipher(
    tmp_path: Path,
    qapp: QApplication,
    qtbot: QtBot,
    _no_touch_qapplication: dict[str, list[object]],
) -> None:
    with _armed(tmp_path, qapp, qtbot, with_tray=lambda: True) as application:
        tray = application.tray
        assert tray is not None

        def _bursts() -> int:
            raise TimeoutError("el motor no respondio a tiempo")

        application.engine.armed_events = _bursts  # type: ignore[method-assign]
        tray.menu.aboutToShow.emit()

        assert tray.events_action.text() == "Eventos (0 armados)"


class _SpyTray(Tray):
    def __init__(self, parent: QObject | None = None) -> None:
        self.received: list[Snapshot] = []
        super().__init__(parent)

    def put_state(self, inst: Snapshot) -> None:
        self.received.append(inst)
        super().put_state(inst)


VOICE_FAILURE = Snapshot(Activity.ERROR, "Falló la voz")


def _voice_failure(application: Application) -> None:
    application.window.items.new_button.click()
    conv = application.window.items.active_conversation()
    assert conv is not None
    application.engine.voice_failed.emit(conv, "el motor de hablar no arrancó")


def test_the_tray_follows_the_state_of_the_window(
    tmp_path: Path,
    qapp: QApplication,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    _no_touch_qapplication: dict[str, list[object]],
) -> None:
    monkeypatch.setattr(main_module, "Tray", _SpyTray)
    with _armed(tmp_path, qapp, qtbot, with_tray=lambda: True) as application:
        tray = application.tray
        assert isinstance(tray, _SpyTray)

        _voice_failure(application)

        assert tray.received == [Snapshot(Activity.IDLE), VOICE_FAILURE]
        assert tray.toolTip() == "Proyecto Y — ⚠ Falló la voz"


def test_the_tray_born_with_the_state_that_the_window_already_has(
    tmp_path: Path,
    qapp: QApplication,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    _no_touch_qapplication: dict[str, list[object]],
) -> None:
    monkeypatch.setattr(main_module, "Tray", _SpyTray)
    with _armed(tmp_path, qapp, qtbot, with_tray=lambda: False) as application:
        _voice_failure(application)

        tray = main_module._assemble_tray(qapp, application.engine, application.window)
        application.tray = tray

        assert isinstance(tray, _SpyTray)
        assert tray.received == [VOICE_FAILURE]
        assert tray.toolTip() == "Proyecto Y — ⚠ Falló la voz"


def test_an_failure_to_register_aumid_does_not_prevent_starting_and_is_counted(
    tmp_path: Path,
    qapp: QApplication,
    qtbot: QtBot,
    _no_touch_qapplication: dict[str, list[object]],
) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")

    def _bursts() -> bool:
        raise PermissionError("acceso denegado")

    application = assemble_application(qapp, tmp_path / "t.db", config, with_tray=lambda: False, register_name=_bursts)
    qtbot.addWidget(application.window)
    qtbot.addWidget(application.hidden_window)
    try:
        notices = application.engine.events_notices()
        assert any(main_module.AUMID_NOTICE in notice for notice in notices)
        assert any("acceso denegado" in notice for notice in notices)
    finally:
        application.close()


def test_aumid_registers_only_once_on_start(
    tmp_path: Path,
    qapp: QApplication,
    qtbot: QtBot,
    _no_touch_qapplication: dict[str, list[object]],
) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    times: list[int] = []
    application = assemble_application(
        qapp,
        tmp_path / "t.db",
        config,
        with_tray=lambda: False,
        register_name=lambda: bool(times.append(1)),
    )
    qtbot.addWidget(application.window)
    qtbot.addWidget(application.hidden_window)
    try:
        assert times == [1]
    finally:
        application.close()


def test_a_startup_that_blows_up_does_not_leave_neither_engine_thread_nor_installed_filter(
    tmp_path: Path,
    qapp: QApplication,
    qtbot: QtBot,
    _no_touch_qapplication: dict[str, list[object]],
) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    engines: list[object] = []

    class WindowThatBlowsUp:
        def __init__(self, engine: object, **_extra: object) -> None:
            engines.append(engine)
            raise TimeoutError("el motor no respondio a tiempo")

    original = main_module.MainWindow
    main_module.MainWindow = WindowThatBlowsUp  # type: ignore[misc,assignment]
    try:
        with pytest.raises(TimeoutError):
            assemble_application(qapp, tmp_path / "t.db", config, register_name=lambda: False)
    finally:
        main_module.MainWindow = original  # type: ignore[misc]

    assert len(engines) == 1
    engine = engines[0]
    assert engine._live() is None, "el hilo motor tiene que quedar apagado"  # type: ignore[attr-defined]
    assert len(_no_touch_qapplication["retirados"]) == 1


DISPLAY = {"show", "showNormal", "showMaximized", "showMessage", "exec"}


def _sample_while_running(node: ast.AST) -> list[int]:
    lines: list[int] = []
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            continue
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and child.func.attr in DISPLAY:
            lines.append(child.lineno)
        lines.extend(_sample_while_running(child))
    return lines


def test_arming_startup_does_not_teach_anything(_no_register_energy: list[int]) -> None:
    source = Path(main_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    armorers = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"assemble_application", "_assemble_tray", "build_appearance"}
    ]
    assert len(armorers) == 3

    for armorer in armorers:
        assert _sample_while_running(armorer) == [], armorer.name
    principal = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"]
    assert _sample_while_running(principal[0])


def test_arm_appearance_fixed_fusion_once_and_does_not_start_manager(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch, clean_stylesheet: None
) -> None:
    styles: list[tuple[object, ...]] = []
    monkeypatch.setattr(QApplication, "setStyle", staticmethod(lambda *a: styles.append(a)))

    manager = main_module.build_appearance(qapp)
    try:
        assert styles == [("Fusion",)]
        assert manager.active() is None
        assert manager.user_folder() == paths.themes_folder()
        assert manager.parent() is qapp
        assert qapp.styleSheet() == ""
    finally:
        manager.close()
        manager.setParent(None)
        shiboken6.delete(manager)
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_theme_manager_starts_after_window(
    tmp_path: Path,
    qapp: QApplication,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    clean_stylesheet: None,
    _no_touch_qapplication: dict[str, list[object]],
) -> None:
    order: list[str] = []

    class SpyWindow(main_window_module.MainWindow):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)  # type: ignore[arg-type]
            order.append("ventana")

    monkeypatch.setattr(main_module, "MainWindow", SpyWindow)
    manager = sample_manager(tmp_path)
    monkeypatch.setattr(manager, "start_up", lambda: order.append("arrancar"))
    try:
        with _armed(tmp_path, qapp, qtbot, theme=manager) as application:
            assert order == ["ventana", "arrancar"]
            assert application.window._theme is manager
    finally:
        manager.close()
        manager.deleteLater()


def test_no_theme_manager_startup_does_not_apply_any_stylesheet(
    tmp_path: Path,
    qapp: QApplication,
    qtbot: QtBot,
    clean_stylesheet: None,
    _no_touch_qapplication: dict[str, list[object]],
) -> None:
    with _armed(tmp_path, qapp, qtbot) as application:
        assert application.window._theme is None
        assert qapp.styleSheet() == ""


ANSWER_WITH_EVERYTHING = (
    "## Resumen\n\nUn parrafo con un [enlace](https://example.org) y `codigo`.\n\n"
    "- uno\n- dos\n\n```python\ndef f(x):\n    return x + 1\n```\n\n"
    "| a | b |\n|---|---|\n| 1 | 2 |\n\n> una cita\n"
)


def _base_with_history(tmp_path: Path, turns: int) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    engine = Engine(tmp_path / "t.db", config)
    engine.start_up()
    try:
        conv = engine.create_conversation("de antes")
        beginning = datetime.now(UTC) - timedelta(hours=1)
        messages = [
            Message(
                role=rol,
                content=(TextPart(text),),
                created_at=beginning + timedelta(seconds=n),
                provider="local" if rol is Role.ASSISTANT else None,
            )
            for n in range(turns)
            for rol, text in ((Role.USER, f"pregunta {n}"), (Role.ASSISTANT, ANSWER_WITH_EVERYTHING))
        ]

        def write() -> None:
            for message in messages:
                engine.services._messages.append(conv, message)

        engine._on_engine(write)
    finally:
        engine.shut_down()


def test_on_start_history_is_built_once_with_the_chosen_theme(
    tmp_path: Path,
    qapp: QApplication,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    clean_stylesheet: None,
    _no_touch_qapplication: dict[str, list[object]],
) -> None:
    _base_with_history(tmp_path, 3)
    (tmp_path / "interfaz.toml").write_text('tema = "alto-contraste"\nmodo = "oscuro"\n', encoding="utf-8")
    constructed: list[int] = []
    original = ChatView._render_history

    def count(view: ChatView) -> None:
        constructed.append(len(view._messages))
        original(view)

    monkeypatch.setattr(ChatView, "_render_history", count)
    manager = sample_manager(tmp_path)
    try:
        with _armed(tmp_path, qapp, qtbot, theme=manager) as application:
            qtbot.wait(LETTER_WAIT + 200)

            assert constructed == [6]
            assert manager.active() is not None
            assert manager.active().id == "alto-contraste"  # type: ignore[union-attr]
            colors = document_colors(application.window.chat.document())
            assert {"#8ab4ff", "#d0d0d0", "#ffffff"} <= colors
            assert not {"#2b64d0", "#5f6873", "#dde1e6"} & colors
            assert application.window.items.active_conversation() is not None
    finally:
        manager.close()
        manager.deleteLater()


def test_without_manager_the_window_opens_the_first_conversation_when_constructed(
    tmp_path: Path,
    qapp: QApplication,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    _no_touch_qapplication: dict[str, list[object]],
) -> None:
    _base_with_history(tmp_path, 1)
    constructed: list[int] = []
    original = ChatView._render_history

    def count(view: ChatView) -> None:
        constructed.append(len(view._messages))
        original(view)

    monkeypatch.setattr(ChatView, "_render_history", count)
    open_it: list[bool] = []

    class SpyWindow(main_window_module.MainWindow):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)  # type: ignore[arg-type]
            open_it.append(self.items.active_conversation() is not None)

    monkeypatch.setattr(main_module, "MainWindow", SpyWindow)
    with _armed(tmp_path, qapp, qtbot) as application:
        assert open_it == [True]
        assert constructed == [2]
        assert "pregunta 0" in application.window.chat.toPlainText()


IMAGES_2X = "QT_HIGHDPI_DISABLE_2X_IMAGE_LOADING"


def test_main_shuts_down_images_2_x_before_creating_qapplication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(IMAGES_2X, "")
    seen_items: list[str | None] = []

    class Stopping(Exception):
        pass

    def application(_argv: list[str]) -> QApplication:
        seen_items.append(os.environ.get(IMAGES_2X))
        raise Stopping

    monkeypatch.setattr(main_module, "QApplication", application)

    with pytest.raises(Stopping):
        main_module.main()

    assert seen_items == ["1"]


def test_main_launches_highlighting_without_waiting_and_closes_it_on_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, object]] = []

    class Stopping(Exception):
        pass

    class Signal:
        def connect(self, slot: object) -> None:
            calls.append(("conecta", slot))
            raise Stopping

    class FakeApplication:
        aboutToQuit = Signal()

        def __init__(self, _argv: list[str]) -> None:
            pass

        def setApplicationName(self, _name: str) -> None:
            pass

    monkeypatch.setattr(main_module, "QApplication", FakeApplication)
    monkeypatch.setattr(chat_document, "prepare_highlighting", lambda: calls.append(("prepara", None)))

    with pytest.raises(Stopping):
        main_module.main()

    assert calls == [("prepara", None), ("conecta", chat_document.close_highlighting)]


def test_the_one_already_put_by_the_user_is_respected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(IMAGES_2X, "2")

    main_module.turn_off_2x_images()

    assert os.environ[IMAGES_2X] == "2"


_SCRIPT_2X = r"""
import json
import sys
from pathlib import Path

if sys.argv[2] == "con":
    from proyecto_y.app import main

    main.turn_off_2x_images()

from PySide6.QtCore import QSize
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QLabel

app = QApplication([])

from proyecto_y.app import icons

root = Path(sys.argv[1])
output = {"dpr": app.devicePixelRatio()}
for property_ in ("image", "background-image", "border-image"):
    rule = 'url("' + (root / "x.png").as_posix() + '")'
    if property_ == "border-image":
        rule += " 0 0 0 0 stretch stretch"
    label = QLabel()
    label.setFixedSize(32, 32)
    label.setStyleSheet("QLabel { " + property_ + ": " + rule + "; }")
    painting = label.grab().toImage()
    colors = [
        painting.pixelColor(x, y) for x in range(painting.width()) for y in range(painting.height())
    ]
    output[property_] = {
        "rojos": sum(c.red() > 200 and c.blue() < 50 for c in colors),
        "azules": sum(c.blue() > 200 and c.red() < 50 for c in colors),
    }
black = QColor("#000000")
icon = icons.create_icon("copy", icons.IconColors(black, black, black, black))
pixmap = icon.pixmap(QSize(16, 16), 1.25)
output["icono"] = [pixmap.width(), pixmap.height(), pixmap.devicePixelRatio()]
print(json.dumps(output))
"""


@pytest.mark.timeout(120)
@pytest.mark.parametrize(("shutdown", "reds"), [("con", False), ("sin", True)])
def test_with_main_qt_variable_does_not_find_image_2_x(tmp_path: Path, shutdown: str, reds: bool) -> None:
    painting = QImage(8, 8, QImage.Format.Format_RGB32)
    painting.fill(QColor("#0000ff"))
    assert painting.save(str(tmp_path / "x.png"), "PNG")
    (tmp_path / "x@2x.png").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16">'
        '<rect width="16" height="16" fill="#ff0000"/></svg>',
        encoding="utf-8",
    )
    environment = {key: value for key, value in os.environ.items() if key != IMAGES_2X}

    result = subprocess.run(
        [sys.executable, "-B", "-c", _SCRIPT_2X, str(tmp_path), shutdown],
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
    for property_ in ("image", "background-image", "border-image"):
        assert (output[property_]["rojos"] > 0) is reds, output
        assert (output[property_]["azules"] > 0) is not reds, output
    assert output["icono"] == [20, 20, 1.25]
