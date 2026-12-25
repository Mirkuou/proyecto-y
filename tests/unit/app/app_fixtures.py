from __future__ import annotations

from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from PySide6.QtWidgets import QApplication

    from proyecto_y.app.bridge import Engine
    from proyecto_y.app.theme import ThemeManager
    from unit.app.modal_guard import GuardModals

FOLDER = Path(__file__).resolve().parent


@cache
def is_from_this_folder(path: Path) -> bool:
    return path.resolve().is_relative_to(FOLDER)


@pytest.fixture(autouse=True)
def modal_guard(monkeypatch: pytest.MonkeyPatch) -> Iterator[GuardModals]:
    from unit.app.modal_guard import GuardModals

    guard = GuardModals()
    guard.install(monkeypatch)
    yield guard
    guard.check()


@pytest.fixture
def clean_stylesheet(qapp: QApplication) -> Iterator[None]:
    yield
    qapp.setStyleSheet("")


@pytest.fixture
def engine(tmp_path: Path, qapp: object) -> Iterator[Engine]:
    from proyecto_y.app.bridge import Engine
    from unit.voice.doubles import ONLY_LOCAL

    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    m = Engine(tmp_path / "t.db", config)
    m.start_up()
    yield m
    m.shut_down()


@pytest.fixture
def managers(qapp: QApplication, clean_stylesheet: None) -> Iterator[list[ThemeManager]]:
    from PySide6.QtCore import QCoreApplication, QEvent

    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    created: list[ThemeManager] = []
    yield created
    for manager in created:
        manager.close()
        manager.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture
def non_started_manager(tmp_path: Path, managers: list[ThemeManager]) -> ThemeManager:
    from unit.app.theme_helpers import sample_manager

    created = sample_manager(tmp_path)
    managers.append(created)
    return created


@pytest.fixture
def manager(non_started_manager: ThemeManager) -> ThemeManager:
    non_started_manager.start_up()
    return non_started_manager


@pytest.fixture
def without_missing_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PROYECTO_Y_MODELOS_VOZ", str(tmp_path / "modelos"))
    monkeypatch.setattr("proyecto_y.voice.models.missing", lambda _config, _base: ())


@pytest.fixture(autouse=True)
def _no_ask_ollama(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if not is_from_this_folder(request.path):
        return
    from proyecto_y.providers.ollama import OllamaProvider

    async def _unknown_value(_self: OllamaProvider) -> bool | None:
        return None

    monkeypatch.setattr(OllamaProvider, "can_reason", _unknown_value)
