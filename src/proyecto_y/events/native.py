"""Discos conectados y energía, según Windows."""

from __future__ import annotations

import contextlib
import ctypes
import threading
import time
import traceback
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass
from enum import StrEnum
from typing import SupportsInt, cast

from PySide6.QtCore import QAbstractNativeEventFilter, QByteArray
from PySide6.QtWidgets import QWidget

WM_DEVICECHANGE = 0x0219
WM_POWERBROADCAST = 0x0218

DBT_DEVICEARRIVAL = 0x8000
DBT_DEVICEREMOVECOMPLETE = 0x8004
DBT_DEVNODES_CHANGED = 0x0007
DBT_DEVTYP_VOLUME = 0x0002

DBTF_MEDIA = 0x0001

DBTF_NET = 0x0002

PBT_APMSUSPEND = 0x0004
PBT_APMRESUMESUSPEND = 0x0007
PBT_APMPOWERSTATUSCHANGE = 0x000A
PBT_APMRESUMEAUTOMATIC = 0x0012
PBT_POWERSETTINGCHANGE = 0x8013

GUID_ACDC_POWER_SOURCE = "5D3E9A59-E9D5-4B00-A6BD-FF34FF516548"

GUID_BATTERY_PERCENTAGE_REMAINING = "A7AD8041-B45A-4CAE-87A3-EECBB468A9E1"

SEM_FAILCRITICALERRORS = 0x0001
ERROR_NOT_READY = 21

QUNS_NOT_PRESENT = 1
QUNS_BUSY = 2
QUNS_RUNNING_D_3_D_FULL_SCREEN = 3
QUNS_PRESENTATION_MODE = 4
QUNS_ACCEPTS_NOTIFICATIONS = 5
QUNS_QUIET_TIME = 6
QUNS_APP = 7

VOLUME_WAITS: tuple[float, ...] = (0.1, 0.2, 0.4)

VOLUME_MEMORY = 2.0

WINDOWS_MSG_TYPE = b"windows_generic_MSG"


class GUID(ctypes.Structure):
    _fields_ = (
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    )

    def __str__(self) -> str:
        queue = "".join(f"{octet:02X}" for octet in self.Data4)
        return f"{self.Data1:08X}-{self.Data2:04X}-{self.Data3:04X}-{queue[:4]}-{queue[4:]}"

    @classmethod
    def from_text(cls, text: str) -> GUID:
        parts = text.split("-")
        raw_value = bytes.fromhex(parts[3] + parts[4])
        return cls(
            int(parts[0], 16),
            int(parts[1], 16),
            int(parts[2], 16),
            (ctypes.c_ubyte * 8)(*raw_value),
        )


class DEV_BROADCAST_HDR(ctypes.Structure):
    _fields_ = (
        ("dbch_size", wintypes.DWORD),
        ("dbch_devicetype", wintypes.DWORD),
        ("dbch_reserved", wintypes.DWORD),
    )


class DEV_BROADCAST_VOLUME(ctypes.Structure):
    _fields_ = (
        ("dbcv_size", wintypes.DWORD),
        ("dbcv_devicetype", wintypes.DWORD),
        ("dbcv_reserved", wintypes.DWORD),
        ("dbcv_unitmask", wintypes.DWORD),
        ("dbcv_flags", wintypes.WORD),
    )


_DBCV_MINIMUM = DEV_BROADCAST_VOLUME.dbcv_flags.offset + ctypes.sizeof(wintypes.WORD)


class POWERBROADCAST_SETTING(ctypes.Structure):
    _fields_ = (
        ("PowerSetting", GUID),
        ("DataLength", wintypes.DWORD),
        ("Data", ctypes.c_ubyte * 1),
    )


class SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = (
        ("ACLineStatus", wintypes.BYTE),
        ("BatteryFlag", wintypes.BYTE),
        ("BatteryLifePercent", wintypes.BYTE),
        ("SystemStatusFlag", wintypes.BYTE),
        ("BatteryLifeTime", wintypes.DWORD),
        ("BatteryFullLifeTime", wintypes.DWORD),
    )


_kernel_32 = ctypes.WinDLL("kernel32", use_last_error=True)
_user32 = ctypes.WinDLL("user32", use_last_error=True)
_shell_32 = ctypes.WinDLL("shell32", use_last_error=True)

_kernel_32.GetVolumeInformationW.argtypes = (
    wintypes.LPCWSTR,
    wintypes.LPWSTR,
    wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD),
    ctypes.POINTER(wintypes.DWORD),
    ctypes.POINTER(wintypes.DWORD),
    wintypes.LPWSTR,
    wintypes.DWORD,
)
_kernel_32.GetVolumeInformationW.restype = wintypes.BOOL

_kernel_32.GetVolumeNameForVolumeMountPointW.argtypes = (
    wintypes.LPCWSTR,
    wintypes.LPWSTR,
    wintypes.DWORD,
)
_kernel_32.GetVolumeNameForVolumeMountPointW.restype = wintypes.BOOL

_kernel_32.SetThreadErrorMode.argtypes = (wintypes.DWORD, ctypes.POINTER(wintypes.DWORD))
_kernel_32.SetThreadErrorMode.restype = wintypes.BOOL

_kernel_32.GetSystemPowerStatus.argtypes = (ctypes.POINTER(SYSTEM_POWER_STATUS),)
_kernel_32.GetSystemPowerStatus.restype = wintypes.BOOL

_user32.RegisterPowerSettingNotification.argtypes = (
    wintypes.HANDLE,
    ctypes.POINTER(GUID),
    wintypes.DWORD,
)
_user32.RegisterPowerSettingNotification.restype = wintypes.HANDLE

_user32.UnregisterPowerSettingNotification.argtypes = (wintypes.HANDLE,)
_user32.UnregisterPowerSettingNotification.restype = wintypes.BOOL

_shell_32.SHQueryUserNotificationState.argtypes = (ctypes.POINTER(ctypes.c_int),)
_shell_32.SHQueryUserNotificationState.restype = ctypes.HRESULT


def _set_thread_error_mode(mode: int) -> int:
    previous = wintypes.DWORD()
    _kernel_32.SetThreadErrorMode(mode, ctypes.byref(previous))
    return int(previous.value)


def _volume_info(root: str) -> tuple[str, str] | int:
    label = ctypes.create_unicode_buffer(33)
    builtin_root = wintypes.DWORD()
    component = wintypes.DWORD()
    flags = wintypes.DWORD()
    ok = _kernel_32.GetVolumeInformationW(
        root,
        label,
        33,
        ctypes.byref(builtin_root),
        ctypes.byref(component),
        ctypes.byref(flags),
        None,
        0,
    )
    if not ok:
        return int(ctypes.get_last_error())
    return (label.value, _volume_guid(root))


def _volume_guid(root: str) -> str:
    destination = ctypes.create_unicode_buffer(50)
    if not _kernel_32.GetVolumeNameForVolumeMountPointW(root, destination, 50):
        return ""
    return destination.value


def _register_setting(hwnd: int, guid: str) -> int:
    identifier = GUID.from_text(guid)
    handle = _user32.RegisterPowerSettingNotification(wintypes.HANDLE(hwnd), ctypes.byref(identifier), 0)
    return int(handle) if handle else 0


def _unregister_setting(handle: int) -> bool:
    return bool(_user32.UnregisterPowerSettingNotification(wintypes.HANDLE(handle)))


def _notifications_state() -> int:
    state = ctypes.c_int()
    _shell_32.SHQueryUserNotificationState(ctypes.byref(state))
    return int(state.value)


def _raw_energy_state() -> tuple[int, int, int]:
    state = SYSTEM_POWER_STATUS()
    if not _kernel_32.GetSystemPowerStatus(ctypes.byref(state)):
        raise ctypes.WinError(ctypes.get_last_error())
    return (
        int(state.ACLineStatus),
        int(state.BatteryFlag),
        int(state.BatteryLifePercent),
    )


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _now() -> float:
    return time.monotonic()


def _in_background(work: Callable[[], None]) -> None:
    threading.Thread(target=work, name="proyecto-y-volumen", daemon=True).start()


@dataclass(frozen=True, slots=True)
class VolumeChange:
    letter: str
    label: str
    arrival: bool
    guid: str


@dataclass(frozen=True, slots=True)
class EnergyChange:
    ac: bool | None = None
    battery_pct: int | None = None
    low_battery: bool = False


@dataclass(frozen=True, slots=True)
class Resumed:
    pass


NativeEvent = VolumeChange | EnergyChange | Resumed


class NoticesState(StrEnum):
    ACCEPTS = "acepta"
    GROUP_OF = "juego"
    PRESENTATION = "presentacion"
    BUSY = "ocupado"
    ABSENT = "ausente"


_NOTICES_STATES: dict[int, NoticesState] = {
    QUNS_NOT_PRESENT: NoticesState.ABSENT,
    QUNS_BUSY: NoticesState.BUSY,
    QUNS_RUNNING_D_3_D_FULL_SCREEN: NoticesState.GROUP_OF,
    QUNS_PRESENTATION_MODE: NoticesState.PRESENTATION,
    QUNS_ACCEPTS_NOTIFICATIONS: NoticesState.ACCEPTS,
    QUNS_QUIET_TIME: NoticesState.ACCEPTS,
    QUNS_APP: NoticesState.ACCEPTS,
}


def notices_state() -> NoticesState:
    try:
        raw_value = _notifications_state()
    except OSError:
        return NoticesState.ACCEPTS
    return _NOTICES_STATES.get(raw_value, NoticesState.ACCEPTS)


def energy_state() -> tuple[bool | None, int | None, bool]:
    try:
        line, flag, percentage = _raw_energy_state()
    except OSError:
        return (None, None, False)
    ac = None if line == 255 else line == 1
    has_battery = flag != 255 and not flag & 128
    pct = percentage if has_battery and percentage <= 100 else None
    return (ac, pct, has_battery)


def _mask_letters(mask: int) -> tuple[str, ...]:
    return tuple(chr(ord("A") + position) for position in range(26) if mask >> position & 1)


def _read_volume(root: str) -> tuple[str, str]:
    for number in range(len(VOLUME_WAITS) + 1):
        result = _volume_info(root)
        if not isinstance(result, int):
            return result
        if result != ERROR_NOT_READY or number == len(VOLUME_WAITS):
            return ("", "")
        _sleep(VOLUME_WAITS[number])
    return ("", "")


class HiddenWindow(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Proyecto Y (ventana de eventos)")
        self._hwnd = int(self.winId())

    @property
    def hwnd(self) -> int:
        return self._hwnd


class NativeFilter(QAbstractNativeEventFilter):
    def __init__(self, on_event: Callable[[NativeEvent], None], *, battery_threshold: int = 20) -> None:
        super().__init__()
        self._on_event = on_event
        self._threshold = battery_threshold
        self._handles: dict[str, int] = {}
        self._active = True
        self._ac: bool | None = None
        self._pct: int | None = None
        self._low_battery = False
        self._recent: dict[tuple[str, bool], float] = {}

    def register(self, hwnd: int) -> None:
        self._active = True
        for guid in (GUID_ACDC_POWER_SOURCE, GUID_BATTERY_PERCENTAGE_REMAINING):
            if guid in self._handles:
                continue
            handle = _register_setting(hwnd, guid)
            if handle:
                self._handles[guid] = handle

    def unregister(self) -> None:
        self._active = False
        self._handles = {guid: handle for guid, handle in self._handles.items() if not _unregister_setting(handle)}

    @property
    def handles(self) -> tuple[int, ...]:
        return tuple(self._handles.values())

    @property
    def ac(self) -> bool | None:
        return self._ac

    def nativeEventFilter(
        self, eventType: QByteArray | bytes | bytearray | memoryview, message: object
    ) -> tuple[bool, int]:
        if eventType != WINDOWS_MSG_TYPE:
            return (False, 0)
        msg = wintypes.MSG.from_address(int(cast("SupportsInt", message)))
        try:
            self.process(int(msg.message), int(msg.wParam), int(msg.lParam))
        except Exception:
            traceback.print_exc()
        return (False, 0)

    def process(self, msg: int, wparam: int, lparam: int) -> None:
        if not self._active:
            return
        if msg == WM_DEVICECHANGE:
            self._volume(wparam, lparam)
        elif msg == WM_POWERBROADCAST:
            self._energy(wparam, lparam)

    def _notify(self, event: NativeEvent) -> None:
        if not self._active:
            return
        with contextlib.suppress(Exception):
            self._on_event(event)

    def _volume(self, wparam: int, lparam: int) -> None:
        if wparam not in (DBT_DEVICEARRIVAL, DBT_DEVICEREMOVECOMPLETE) or not lparam:
            return
        header = DEV_BROADCAST_HDR.from_address(lparam)
        if header.dbch_devicetype != DBT_DEVTYP_VOLUME:
            return
        if header.dbch_size < _DBCV_MINIMUM:
            return
        notice = DEV_BROADCAST_VOLUME.from_address(lparam)
        if notice.dbcv_flags & DBTF_NET:
            return
        arrival = wparam == DBT_DEVICEARRIVAL
        letters = tuple(letter for letter in _mask_letters(notice.dbcv_unitmask) if self._is_new(letter, arrival))
        if not letters:
            return
        if not arrival:
            for letter in letters:
                self._notify(VolumeChange(letter=letter, label="", arrival=False, guid=""))
            return
        _in_background(lambda: self._read_and_notify(letters))

    def _is_new(self, letter: str, arrival: bool) -> bool:
        now = _now()
        seen_text = self._recent.get((letter, arrival))
        if seen_text is not None and now - seen_text < VOLUME_MEMORY:
            return False
        self._recent = {key: moment for key, moment in self._recent.items() if now - moment < VOLUME_MEMORY}
        self._recent[(letter, arrival)] = now
        return True

    def _read_and_notify(self, letters: tuple[str, ...]) -> None:
        _set_thread_error_mode(SEM_FAILCRITICALERRORS)
        for letter in letters:
            if not self._active:
                return
            label, guid = _read_volume(f"{letter}:\\")
            self._notify(VolumeChange(letter=letter, label=label, arrival=True, guid=guid))

    def _energy(self, wparam: int, lparam: int) -> None:
        if wparam == PBT_APMRESUMEAUTOMATIC:
            self._on_event(Resumed())
            return
        if wparam != PBT_POWERSETTINGCHANGE or not lparam:
            return
        setting = POWERBROADCAST_SETTING.from_address(lparam)
        if setting.DataLength < ctypes.sizeof(wintypes.DWORD):
            return
        value = int(wintypes.DWORD.from_address(lparam + POWERBROADCAST_SETTING.Data.offset).value)
        guid = str(setting.PowerSetting)
        if guid == GUID_ACDC_POWER_SOURCE:
            self._source(value)
        elif guid == GUID_BATTERY_PERCENTAGE_REMAINING:
            self._battery(value)

    def _source(self, value: int) -> None:
        ac = value == 0
        if self._ac is None:
            self._ac = ac
            return
        if ac == self._ac:
            return
        self._ac = ac
        self._on_event(EnergyChange(ac=ac))

    def _battery(self, value: int) -> None:
        dropped = value < self._threshold
        if self._pct is None:
            self._pct = value
            self._low_battery = False
            return
        if value == self._pct:
            return
        self._pct = value
        if not dropped:
            self._low_battery = False
            return
        if self._low_battery:
            return
        self._low_battery = True
        self._on_event(EnergyChange(battery_pct=value, low_battery=True))
