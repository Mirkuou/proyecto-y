from collections.abc import Callable

import pytest
from PySide6.QtWidgets import QDialog, QFileDialog, QInputDialog, QMenu, QMessageBox

STATICS: dict[tuple[type, str], object] = {
    (QMessageBox, "critical"): QMessageBox.StandardButton.Ok,
    (QMessageBox, "warning"): QMessageBox.StandardButton.Ok,
    (QMessageBox, "information"): QMessageBox.StandardButton.Ok,
    (QMessageBox, "question"): QMessageBox.StandardButton.No,
    (QInputDialog, "getText"): ("", False),
    (QFileDialog, "getExistingDirectory"): "",
}


class GuardModals:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen = self.seen

        def _exec(name: str) -> Callable[..., int]:
            def _returns(dialog: QDialog, *_args: object, **_kwargs: object) -> int:
                text = f": {dialog.text()}" if isinstance(dialog, QMessageBox) else ""
                seen.append(f"{type(dialog).__name__}.{name}{text}")
                return int(QDialog.DialogCode.Rejected)

            return _returns

        for name in ("exec", "exec_"):
            monkeypatch.setattr(QDialog, name, _exec(name))

        def _menu(name: str) -> Callable[..., None]:
            def _returns(menu: QMenu, *_args: object, **_kwargs: object) -> None:
                conversation_actions = menu.actions() if isinstance(menu, QMenu) else list(menu)
                seen.append(f"QMenu.{name}: {[action.text() for action in conversation_actions]}")
                return None

            return _returns

        for name in ("exec", "exec_"):
            monkeypatch.setattr(QMenu, name, _menu(name))
        for (category, name), response in STATICS.items():
            monkeypatch.setattr(category, name, staticmethod(self._static(category, name, response)))

    def _static(self, category: type, name: str, response: object) -> Callable[..., object]:
        seen = self.seen

        def _responds(*args: object, **_kwargs: object) -> object:
            title = f": {args[1]}" if len(args) > 1 else ""
            seen.append(f"{category.__name__}.{name}{title}")
            return response

        return _responds

    def check(self) -> None:
        if self.seen:
            pytest.fail(
                "modal real sin parchear en la prueba: " + " | ".join(self.seen),
                pytrace=False,
            )
