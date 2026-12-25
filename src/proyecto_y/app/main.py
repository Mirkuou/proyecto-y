"""Arranque de la ventana."""

import contextlib
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QLibraryInfo, QLocale, QTranslator
from PySide6.QtWidgets import QApplication, QMessageBox

from proyecto_y.app import chat_document
from proyecto_y.app.bridge import Engine
from proyecto_y.app.main_window import MainWindow
from proyecto_y.app.notifier import WindowsNotifier, register_aumid
from proyecto_y.app.theme import ThemeManager, builtin_themes, pin_fusion
from proyecto_y.app.tray import Tray, has_tray
from proyecto_y.config.paths import (
    config_path,
    db_path,
    interface_path,
    themes_folder,
    under_store_python,
)
from proyecto_y.events import native

EVENTS_CHIP = "eventos"

AUMID_NOTICE = "No se pudo registrar el nombre de la aplicación para los avisos"

IMAGES_2X = "QT_HIGHDPI_DISABLE_2X_IMAGE_LOADING"


def turn_off_2x_images() -> None:
    if not os.environ.get(IMAGES_2X):
        os.environ[IMAGES_2X] = "1"


@dataclass(slots=True)
class Application:
    app: QApplication
    engine: Engine
    window: MainWindow
    hidden_window: native.HiddenWindow
    filter_: native.NativeFilter
    notifier: WindowsNotifier
    tray: Tray | None

    def close(self) -> None:
        _unmount(self.app, self.engine, self.filter_)
        if self.tray is not None:
            self.tray.hide()
            self.tray.deleteLater()


def _unmount(app: QApplication, engine: Engine | None, filter_: native.NativeFilter | None) -> None:
    if filter_ is not None:
        filter_.unregister()
        app.removeNativeEventFilter(filter_)
    if engine is not None:
        with contextlib.suppress(RuntimeError):
            engine.shut_down()


def _notify_through_engine(engine: Engine, message: str) -> None:
    try:
        engine.add_events_notice(message)
    except Exception as error:
        print(f"{message} (y tampoco se pudo anotar: {error})", file=sys.stderr)


def _update_count(tray: Tray, engine: Engine) -> None:
    try:
        tray.update(engine.armed_events())
    except Exception:
        return


def build_appearance(app: QApplication) -> ThemeManager:
    pin_fusion(app)
    return ThemeManager(
        app,
        builtin_root=builtin_themes(),
        user=themes_folder(),
        preference=interface_path(),
        parent=app,
    )


def assemble_application(
    app: QApplication,
    base: Path,
    config: Path,
    *,
    with_tray: Callable[[], bool] = has_tray,
    register_name: Callable[[], bool] = register_aumid,
    theme: ThemeManager | None = None,
) -> Application:
    hidden = native.HiddenWindow()
    filter_: native.NativeFilter | None = None
    engine: Engine | None = None
    try:
        late_engine: Engine | None = None
        late_window: MainWindow | None = None
        late_tray: Tray | None = None

        def on_click_toast(event_ident: int, conv_id: int | None) -> None:
            if late_engine is not None:
                late_engine.open_conversation_from_toast(event_ident, conv_id)

        def active_window() -> bool:
            return late_window is not None and late_window.isActiveWindow()

        def has_wired_tray() -> bool:
            return late_tray is not None

        notifier = WindowsNotifier(on_click=on_click_toast)
        engine = Engine(
            base,
            config,
            notifier=notifier,
            notices_state=native.notices_state,
            active_window=active_window,
        )
        late_engine = engine

        filter_ = native.NativeFilter(on_event=engine.notify_native)
        app.installNativeEventFilter(filter_)
        filter_.register(hidden.hwnd)

        engine.start_up()

        try:
            register_name()
        except Exception as error:
            _notify_through_engine(engine, f"{AUMID_NOTICE}: {error}")

        window = MainWindow(engine, has_tray=has_wired_tray, theme=theme)
        late_window = window
        if theme is not None:
            theme.start_up()
            window.open_conversations()

        tray = _assemble_tray(app, engine, window) if with_tray() else None
        late_tray = tray
        return Application(
            app=app,
            engine=engine,
            window=window,
            hidden_window=hidden,
            filter_=filter_,
            notifier=notifier,
            tray=tray,
        )
    except Exception:
        _unmount(app, engine, filter_)
        raise


def _assemble_tray(app: QApplication, engine: Engine, window: MainWindow) -> Tray:
    # Al esconder la ventana, los recordatorios siguen funcionando.
    app.setQuitOnLastWindowClosed(False)
    tray = Tray(app)
    tray.put_state(window.current_state)
    window.state_changed.connect(tray.put_state)

    def bring_to_front() -> None:
        window.show()
        window.raise_()
        window.activateWindow()

    tray.open_.connect(bring_to_front)
    tray.open_events.connect(lambda: window.open_boundary_at(EVENTS_CHIP))
    tray.exit_app.connect(window.exit_app)
    tray.menu.aboutToShow.connect(lambda: _update_count(tray, engine))
    return tray


def main() -> int:
    turn_off_2x_images()
    app = QApplication(sys.argv)
    app.setApplicationName("Proyecto Y")
    chat_document.prepare_highlighting()
    app.aboutToQuit.connect(chat_document.close_highlighting)

    translator = QTranslator(app)
    qt_path = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    if translator.load(QLocale.system(), "qtbase", "_", qt_path):
        app.installTranslator(translator)

    if under_store_python():
        QMessageBox.warning(
            None,
            "Proyecto Y",
            "Estás usando el Python de la Microsoft Store, que redirige las escrituras "
            "a un sandbox propio sin decirlo.\n\n"
            "Tus conversaciones se guardarán dentro de ese paquete, y desinstalarlo o "
            "reemplazarlo se las llevará por delante sin aviso.\n\n"
            "Instala Python 3.12 desde python.org y vuelve a crear el entorno.",
        )

    base: Path | None = None
    try:
        base = db_path()
        theme = build_appearance(app)
        application = assemble_application(app, base, config_path(), theme=theme)
    except Exception as error:
        where = f"\n\nBase de datos: {base}" if base is not None else ""
        QMessageBox.critical(None, "Proyecto Y", f"No se pudo arrancar:\n\n{error}{where}")
        return 1

    application.window.show()
    if application.tray is not None:
        application.tray.show()
    try:
        return app.exec()
    finally:
        application.close()


if __name__ == "__main__":
    raise SystemExit(main())
