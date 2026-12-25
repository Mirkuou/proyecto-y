"""Avisos de Windows."""

from __future__ import annotations

import contextlib
import threading
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from proyecto_y.events.notices import MuteNotifier, Notice, Notifier

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

__all__ = [
    "AUMID",
    "AUMID_ROOT",
    "ERROR_NOT_SHOWN",
    "EXPIRY_TIME",
    "GROUP",
    "SEEN_ARGUMENTS",
    "SEEN_BUTTON",
    "VISIBLE_NAME",
    "MuteNotifier",
    "Notice",
    "Notifier",
    "WindowsNotifier",
    "register_aumid",
]


AUMID = "ProyectoY.Asistente"

VISIBLE_NAME = "Proyecto Y"

AUMID_ROOT = r"Software\Classes\AppUserModelId"

GROUP = "proyecto_y"

SEEN_BUTTON = "Visto"

SEEN_ARGUMENTS = "visto"

EXPIRY_TIME = timedelta(hours=1)

_LABEL_PREFIX = "e"

ERROR_NOT_SHOWN = "toast no mostrado"


def _now_utc() -> datetime:
    return datetime.now(UTC)


class WindowsNotifier:
    def __init__(
        self,
        on_click: Callable[[int, int | None], None] | None = None,
        *,
        aumid: str = AUMID,
        now: Callable[[], datetime] = _now_utc,
    ) -> None:
        self._on_click = on_click
        self._aumid = aumid
        self._now = now
        self._toaster: Any = None
        self._toasts: dict[int, tuple[Any, datetime]] = {}
        self._conversations: dict[int, tuple[int | None, datetime]] = {}
        self._lock = threading.Lock()
        self.last_error = ""

    def notify(self, notice: Notice) -> None:
        try:
            with self._lock:
                # El cerrojo cubre también la creación: dos hilos no deben abrir dos avisadores.
                self._display(notice)
        except Exception as error:
            self._note(error)

    def retire(self, event_ident: int) -> None:
        try:
            with self._lock:
                self._retire(event_ident)
        except Exception as error:
            self._note(error)

    def retire_conversation(self, conv_id: int) -> None:
        with self._lock:
            ids = [e for e, (conv, _moment) in self._conversations.items() if conv == conv_id]
        for event_ident in ids:
            self.retire(event_ident)

    def _display(self, notice: Notice) -> None:
        from windows_toasts import (
            InteractableWindowsToaster,
            Toast,
            ToastButton,
            ToastScenario,
        )

        moment = self._now()
        self._prune(moment)
        if self._toaster is None:
            self._toaster = InteractableWindowsToaster(VISIBLE_NAME, self._aumid)
        toast = Toast(
            text_fields=[notice.title, notice.body],
            group=GROUP,
            expiration_time=moment + EXPIRY_TIME,
            scenario=ToastScenario.Reminder if notice.reminder else ToastScenario.Default,
            actions=[ToastButton(SEEN_BUTTON, SEEN_ARGUMENTS)] if notice.reminder else (),
            on_activated=lambda activation: self._clicked(notice, getattr(activation, "arguments", None)),
            on_failed=lambda failure: self._note_text(f"{ERROR_NOT_SHOWN}: {getattr(failure, 'error_code', failure)}"),
        )
        toast.tag = f"{_LABEL_PREFIX}{notice.event_ident}"
        previous = self._toasts.get(notice.event_ident)
        if previous is not None and self._toaster is not None:
            with contextlib.suppress(Exception):
                self._toaster.remove_toast(previous[0])
        self._toaster.show_toast(toast)
        self._toasts[notice.event_ident] = (toast, moment)
        self._conversations[notice.event_ident] = (notice.conv_id, moment)

    def _retire(self, event_ident: int) -> None:
        card = self._toasts.pop(event_ident, None)
        self._conversations.pop(event_ident, None)
        if card is None or self._toaster is None:
            return
        self._toaster.remove_toast(card[0])

    def _prune(self, now: datetime) -> None:
        boundary_limit = now - EXPIRY_TIME
        for event_ident in [e for e, (_toast, m) in self._toasts.items() if m <= boundary_limit]:
            del self._toasts[event_ident]
        for event_ident in [e for e, (_conv, m) in self._conversations.items() if m <= boundary_limit]:
            del self._conversations[event_ident]

    def _clicked(self, notice: Notice, arguments: str | None) -> None:
        self.retire(notice.event_ident)
        if arguments == SEEN_ARGUMENTS or self._on_click is None:
            return
        try:
            self._on_click(notice.event_ident, notice.conv_id)
        except Exception as error:
            self._note(error)

    def _note(self, error: Exception) -> None:
        self._note_text(f"{type(error).__name__}: {error}")

    def _note_text(self, text: str) -> None:
        self.last_error = text


if TYPE_CHECKING:
    _conforme: Notifier = WindowsNotifier()


def _open_key(path: str) -> Any:
    import winreg

    return winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, path, 0, winreg.KEY_READ | winreg.KEY_WRITE)


def _read_value(key: Any, name: str) -> str | None:
    import winreg

    try:
        value, _kind = winreg.QueryValueEx(key, name)
    except OSError:
        return None
    return value if isinstance(value, str) else None


def _write_value(key: Any, name: str, value: str) -> None:
    import winreg

    winreg.SetValueEx(key, name, 0, winreg.REG_SZ, value)


def register_aumid(
    visible_name: str = VISIBLE_NAME,
    *,
    aumid: str = AUMID,
    icon: Path | None = None,
) -> bool:
    path = rf"{AUMID_ROOT}\{aumid}"
    wrote = False
    try:
        with _open_key(path) as key:
            if _read_value(key, "DisplayName") != visible_name:
                _write_value(key, "DisplayName", visible_name)
                wrote = True
            if icon is not None and _read_value(key, "IconUri") != str(icon):
                _write_value(key, "IconUri", str(icon))
                wrote = True
    except OSError:
        return False
    return wrote
