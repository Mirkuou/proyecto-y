"""Vigila una carpeta con la API de Windows."""

from __future__ import annotations

import contextlib
import ctypes
import fnmatch
import os
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from ctypes import wintypes
from dataclasses import dataclass

FILE_LIST_DIRECTORY = 0x0001
GENERIC_READ = 0x80000000
FILE_SHARE_READ = 0x00000001
FILE_SHARE_WRITE = 0x00000002
FILE_SHARE_DELETE = 0x00000004
OPEN_EXISTING = 3
FILE_ATTRIBUTE_NORMAL = 0x00000080
FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
FILE_FLAG_OVERLAPPED = 0x40000000
FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000

FILE_NOTIFY_CHANGE_FILE_NAME = 0x00000001
FILE_NOTIFY_CHANGE_DIR_NAME = 0x00000002
FILE_NOTIFY_CHANGE_SIZE = 0x00000008
FILE_NOTIFY_CHANGE_LAST_WRITE = 0x00000010
FILTER = (
    FILE_NOTIFY_CHANGE_FILE_NAME | FILE_NOTIFY_CHANGE_DIR_NAME | FILE_NOTIFY_CHANGE_SIZE | FILE_NOTIFY_CHANGE_LAST_WRITE
)

FILE_ACTION_REMOVED = 2
FILE_ACTION_RENAMED_OLD_NAME = 4
FILE_ACTION_RENAMED_NEW_NAME = 5

FILE_ATTRIBUTE_OFFLINE = 0x00001000
FILE_ATTRIBUTE_RECALL_ON_OPEN = 0x00040000
FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS = 0x00400000
CLOUD_ATTRIBUTES = FILE_ATTRIBUTE_OFFLINE | FILE_ATTRIBUTE_RECALL_ON_OPEN | FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS
INVALID_FILE_ATTRIBUTES = 0xFFFFFFFF

SUBSTITUTE_NAME = 0x20000000

ERROR_ACCESS_DENIED = 5
ERROR_SHARING_VIOLATION = 32
ERROR_OPERATION_ABORTED = 995
ERROR_NOTIFY_ENUM_DIR = 1022

WAIT_OBJECT_0 = 0x00000000

NO_HANDLE = 0

_INVALID_HANDLE = ctypes.c_void_p(-1).value
_MAX_PATH = 32768


NAMES_IN_NOTICE = 3

ACCUMULATED_LIMIT = 1000

WINDOW_TIMES = 10

STABLE_TIMES = 3
STABLE_MARGIN_S = 1.0

STABILITY_STEP_S = 0.1
EXCLUSIVE_ATTEMPTS = 5
INITIAL_WAIT_S = 0.1
MAX_WAIT_S = 0.4

ONE_HOUR_S = 3600.0
STARTUP_DEADLINE_S = 5.0

RESWEEP_REASON = "rebarrido"
GONE_REASON = "la carpeta ya no está"
NOT_WATCHABLE_REASON = "no se pudo vigilar: {error}"
SILENCED_REASON = "silenciada"

TEMPORARIES = ("~$*", "*.tmp", "*.crdownload", "*.part", "*.partial", ".~lock.*#", "*~")


class OVERLAPPED(ctypes.Structure):
    _fields_ = (
        ("Internal", ctypes.c_void_p),
        ("InternalHigh", ctypes.c_void_p),
        ("Offset", wintypes.DWORD),
        ("OffsetHigh", wintypes.DWORD),
        ("hEvent", wintypes.HANDLE),
    )


_k32 = ctypes.WinDLL("kernel32", use_last_error=True)

_k32.CreateFileW.argtypes = [
    wintypes.LPCWSTR,
    wintypes.DWORD,
    wintypes.DWORD,
    ctypes.c_void_p,
    wintypes.DWORD,
    wintypes.DWORD,
    wintypes.HANDLE,
]
_k32.CreateFileW.restype = wintypes.HANDLE

_k32.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
_k32.CreateEventW.restype = wintypes.HANDLE

_k32.ResetEvent.argtypes = [wintypes.HANDLE]
_k32.ResetEvent.restype = wintypes.BOOL

_k32.CloseHandle.argtypes = [wintypes.HANDLE]
_k32.CloseHandle.restype = wintypes.BOOL

_k32.ReadDirectoryChangesW.argtypes = [
    wintypes.HANDLE,
    ctypes.c_void_p,
    wintypes.DWORD,
    wintypes.BOOL,
    wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD),
    ctypes.POINTER(OVERLAPPED),
    ctypes.c_void_p,
]
_k32.ReadDirectoryChangesW.restype = wintypes.BOOL

_k32.GetOverlappedResult.argtypes = [
    wintypes.HANDLE,
    ctypes.POINTER(OVERLAPPED),
    ctypes.POINTER(wintypes.DWORD),
    wintypes.BOOL,
]
_k32.GetOverlappedResult.restype = wintypes.BOOL

_k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
_k32.WaitForSingleObject.restype = wintypes.DWORD

_k32.CancelIoEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(OVERLAPPED)]
_k32.CancelIoEx.restype = wintypes.BOOL

_k32.GetFileAttributesW.argtypes = [wintypes.LPCWSTR]
_k32.GetFileAttributesW.restype = wintypes.DWORD

_k32.GetFinalPathNameByHandleW.argtypes = [
    wintypes.HANDLE,
    wintypes.LPWSTR,
    wintypes.DWORD,
    wintypes.DWORD,
]
_k32.GetFinalPathNameByHandleW.restype = wintypes.DWORD

_k32.GetLongPathNameW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
_k32.GetLongPathNameW.restype = wintypes.DWORD


def _create_file(path: str, access: int, sharing: int, provision: int, flags: int) -> int:
    handle_grip = _k32.CreateFileW(path, access, sharing, None, provision, flags, None)
    if handle_grip is None or handle_grip == _INVALID_HANDLE:
        return NO_HANDLE
    return int(handle_grip)


def _create_event() -> int:
    handle_grip = _k32.CreateEventW(None, True, False, None)
    return NO_HANDLE if not handle_grip else int(handle_grip)


def _restart_event(event: int) -> None:
    _k32.ResetEvent(event)


def _close(handle_grip: int) -> None:
    _k32.CloseHandle(handle_grip)


def _read_changes(
    handle_grip: int, buffer: ctypes.Array[ctypes.c_char], size: int, ov: OVERLAPPED, *, recursive: bool
) -> bool:
    read_items = wintypes.DWORD(0)
    return bool(
        _k32.ReadDirectoryChangesW(
            handle_grip,
            ctypes.byref(buffer),
            size,
            recursive,
            FILTER,
            ctypes.byref(read_items),
            ctypes.byref(ov),
            None,
        )
    )


def _wait_for(event: int, thousandths: int) -> int:
    return int(_k32.WaitForSingleObject(event, thousandths))


def _result(handle_grip: int, ov: OVERLAPPED, *, wait_for: bool = False) -> tuple[bool, int, int]:
    read_items = wintypes.DWORD(0)
    ok = bool(_k32.GetOverlappedResult(handle_grip, ctypes.byref(ov), ctypes.byref(read_items), wait_for))
    return ok, int(read_items.value), 0 if ok else ctypes.get_last_error()


def _cancel(handle_grip: int) -> None:
    _k32.CancelIoEx(handle_grip, None)


def _attributes(path: str) -> int:
    return int(_k32.GetFileAttributesW(path))


def _handle_path(handle_grip: int) -> str:
    buffer = ctypes.create_unicode_buffer(_MAX_PATH)
    how_many = int(_k32.GetFinalPathNameByHandleW(handle_grip, buffer, _MAX_PATH, 0))
    if how_many == 0 or how_many >= _MAX_PATH:
        return ""
    return str(buffer.value)


def long_path(path: str) -> str:
    buffer = ctypes.create_unicode_buffer(_MAX_PATH)
    how_many = int(_k32.GetLongPathNameW(path, buffer, _MAX_PATH))
    if how_many == 0 or how_many >= _MAX_PATH:
        return ""
    return str(buffer.value)


def _stylesheet(name: str) -> str:
    return name.rpartition("\\")[2].rpartition("/")[2]


def _valid_name(name: str, *, recursive: bool) -> bool:
    if not name or ":" in name:
        return False
    if not recursive:
        return "\\" not in name and "/" not in name
    return all(part and part not in (".", "..") for part in name.replace("/", "\\").split("\\"))


def _is_temporary(name: str) -> bool:
    lowercase_letter = _stylesheet(name).lower()
    return any(fnmatch.fnmatchcase(lowercase_letter, pattern) for pattern in TEMPORARIES)


def _fingerprints(paths: Iterable[str]) -> dict[str, tuple[int, int]]:
    output: dict[str, tuple[int, int]] = {}
    for path in paths:
        try:
            state = os.stat(path)
        except OSError:
            continue
        output[path] = (state.st_size, state.st_mtime_ns)
    return output


def _entries(data: bytes, *, recursive: bool) -> list[tuple[int, str]]:
    output: list[tuple[int, str]] = []
    total = len(data)
    offset = 0
    while offset + 12 <= total:
        following = int.from_bytes(data[offset : offset + 4], "little")
        action = int.from_bytes(data[offset + 4 : offset + 8], "little")
        length = int.from_bytes(data[offset + 8 : offset + 12], "little")
        end = offset + 12 + length
        if length % 2 or end > total:
            break
        name = data[offset + 12 : end].decode("utf-16-le", "replace")
        if _valid_name(name, recursive=recursive):
            output.append((action, name))
        if following == 0:
            break
        offset += following
    return output


@dataclass(frozen=True, slots=True)
class FolderChange:
    folder_path: str
    names: tuple[str, ...]
    n_total: int
    reason: str = ""
    is_finished: bool = True


class FolderWatcher:
    def __init__(
        self,
        path: str,
        on_event: Callable[[FolderChange], None],
        *,
        recursive: bool = False,
        window_s: float = 2.0,
        stable_s: float = 2.0,
        per_hour_limit: int = 30,
        buffer_size: int = 64_000,
        heartbeat_s: float = 2.0,
    ) -> None:
        self.path = path
        self.recursive = recursive
        self.window_s = window_s
        self.stable_s = stable_s
        self.per_hour_limit = per_hour_limit
        self.buffer_size = max(4, buffer_size - buffer_size % 4)
        self.heartbeat_s = heartbeat_s

        self._on_event = on_event
        self._halt = threading.Event()
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._handle = NO_HANDLE
        self._alive = False
        self._silenced = False
        self._delivered_items: list[float] = []
        self._failure: OSError | None = None

    @property
    def alive(self) -> bool:
        with self._lock:
            return self._alive

    @property
    def silenced(self) -> bool:
        with self._lock:
            return self._silenced

    @property
    def ready(self) -> bool:
        return self._ready.is_set()

    def start_up(self) -> None:
        with self._lock:
            if self._halt.is_set():
                raise RuntimeError("vigilante ya detenido")
            if self._thread is not None:
                return
            self._alive = True
            thread = threading.Thread(target=self._run, name=f"vigilante:{self.path}", daemon=True)
            self._thread = thread
        thread.start()
        self._ready.wait(STARTUP_DEADLINE_S)
        with self._lock:
            failure = self._failure
        if failure is not None:
            raise failure

    def stop(self, deadline_s: float = 2.0) -> None:
        with self._lock:
            thread = self._thread
            self._thread = None
            self._halt.set()
            if self._handle != NO_HANDLE:
                _cancel(self._handle)
        if thread is None:
            return
        thread.join(deadline_s)

    def _run(self) -> None:
        handle_grip = NO_HANDLE
        event = NO_HANDLE
        try:
            handle_grip = _create_file(
                self.path,
                FILE_LIST_DIRECTORY,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                OPEN_EXISTING,
                FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OVERLAPPED,
            )
            if handle_grip == NO_HANDLE:
                error = ctypes.get_last_error()
                if os.path.isdir(self.path):
                    self._notify_gone(NOT_WATCHABLE_REASON.format(error=error))
                else:
                    self._notify_gone()
                return
            with self._lock:
                self._handle = handle_grip
            event = _create_event()
            if event == NO_HANDLE:
                with self._lock:
                    self._failure = OSError(f"no se pudo crear el evento de la vigilancia: {ctypes.get_last_error()}")
                return
            identity = _handle_path(handle_grip)
            snapshot = self._sweep()
            if snapshot is None:
                self._notify_gone()
                return
            self._loop(handle_grip, event, identity, snapshot)
        finally:
            with self._lock:
                self._handle = NO_HANDLE
                self._alive = False
                if event != NO_HANDLE:
                    _close(event)
                if handle_grip != NO_HANDLE:
                    _close(handle_grip)
            self._ready.set()

    def _loop(self, handle_grip: int, event: int, identity: str, snapshot: frozenset[str]) -> None:
        pending = [False]
        ov = OVERLAPPED()
        ov.hEvent = event
        buffer = ctypes.create_string_buffer(self.buffer_size)
        try:
            self._spin(handle_grip, event, identity, snapshot, ov, buffer, pending)
        finally:
            if pending[0]:
                _cancel(handle_grip)
                _result(handle_grip, ov, wait_for=True)

    def _spin(
        self,
        handle_grip: int,
        event: int,
        identity: str,
        snapshot: frozenset[str],
        ov: OVERLAPPED,
        buffer: ctypes.Array[ctypes.c_char],
        pending: list[bool],
    ) -> None:
        running_total: dict[str, str] = {}
        reswept = False
        last_raw = 0.0
        open_in = 0.0

        while not self._halt.is_set():
            if not pending[0]:
                _restart_event(event)
                if not _read_changes(handle_grip, buffer, self.buffer_size, ov, recursive=self.recursive):
                    self._notify_gone()
                    return
                pending[0] = True
                self._ready.set()

            thousandths = self._wait_ms(running_total, last_raw, open_in)
            if _wait_for(event, thousandths) == WAIT_OBJECT_0:
                pending[0] = False
                ok, how_many, error = _result(handle_grip, ov)
                if not ok and error == ERROR_OPERATION_ABORTED:
                    return
                if not ok and error != ERROR_NOTIFY_ENUM_DIR:
                    self._notify_gone()
                    return
                if not ok or how_many == 0:
                    new = self._resweep(snapshot, running_total)
                    if new is None:
                        self._notify_gone()
                        return
                    snapshot = new
                    reswept = True
                else:
                    snapshot = self._digest(bytes(buffer.raw[:how_many]), running_total, snapshot)
                last_raw = time.monotonic()
                if open_in == 0.0:
                    open_in = last_raw
            elif self._is_gone(handle_grip, identity):
                self._notify_gone()
                return

            if running_total and self._should_drain(running_total, last_raw, open_in):
                self._empty_out(running_total, reswept)
                running_total, reswept, open_in = {}, False, 0.0
                if self.silenced:
                    return

    def _is_gone(self, handle_grip: int, identity: str) -> bool:
        current = _handle_path(handle_grip)
        return bool(identity and current and current != identity)

    def _wait_ms(self, running_total: Mapping[str, str], last_raw: float, open_in: float) -> int:
        if not running_total:
            return max(1, int(self.heartbeat_s * 1000))
        now = time.monotonic()
        missing_part = min(
            self.window_s - (now - last_raw),
            self.window_s * WINDOW_TIMES - (now - open_in),
        )
        return max(1, int(missing_part * 1000))

    def _should_drain(self, running_total: Mapping[str, str], last_raw: float, open_in: float) -> bool:
        now = time.monotonic()
        return (
            now - last_raw >= self.window_s
            or now - open_in >= self.window_s * WINDOW_TIMES
            or len(running_total) >= ACCUMULATED_LIMIT
        )

    def _empty_out(self, running_total: dict[str, str], reswept: bool) -> None:
        names = list(running_total)
        notified_items = names[:NAMES_IN_NOTICE]
        is_finished = self._wait_until_finished([n for n in notified_items if running_total[n] == ""])
        self._emit(
            FolderChange(
                self.path,
                tuple(notified_items),
                len(names),
                RESWEEP_REASON if reswept else "",
                is_finished,
            )
        )

    def _digest(self, data: bytes, running_total: dict[str, str], snapshot: frozenset[str]) -> frozenset[str]:
        live_items = set(snapshot)
        old = ""
        for action, name in _entries(data, recursive=self.recursive):
            previous, old = old, ""
            if action == FILE_ACTION_RENAMED_OLD_NAME:
                running_total.pop(name, None)
                live_items.discard(name)
                old = name
                continue
            if action == FILE_ACTION_REMOVED:
                live_items.discard(name)
            else:
                live_items.add(name)
            if _is_temporary(name):
                if action == FILE_ACTION_RENAMED_NEW_NAME and previous and not _is_temporary(previous):
                    running_total[previous] = "ido"
                continue
            if action == FILE_ACTION_RENAMED_NEW_NAME:
                running_total[name] = "renombrado"
            elif action == FILE_ACTION_REMOVED:
                running_total[name] = "ido"
            else:
                running_total.setdefault(name, "")
        return frozenset(live_items)

    def _sweep(self) -> frozenset[str] | None:
        if not self.recursive:
            try:
                with os.scandir(self.path) as entries:
                    return frozenset(entry.name for entry in entries)
            except OSError:
                return None
        return self._sweep_tree()

    def _sweep_tree(self) -> frozenset[str] | None:
        names: set[str] = set()
        pending_ones: list[tuple[str, str]] = [(self.path, "")]
        while pending_ones:
            folder, prefix = pending_ones.pop()
            try:
                with os.scandir(folder) as iterator:
                    entries = list(iterator)
            except OSError:
                if folder == self.path:
                    return None
                continue
            for entry in entries:
                name = f"{prefix}{entry.name}"
                names.add(name)
                try:
                    dropped = entry.is_dir(follow_symlinks=False) and not (
                        entry.stat(follow_symlinks=False).st_reparse_tag & SUBSTITUTE_NAME
                    )
                except OSError:
                    continue
                if dropped:
                    pending_ones.append((os.path.join(folder, entry.name), f"{name}\\"))
        return frozenset(names)

    def _resweep(self, previous: frozenset[str], running_total: dict[str, str]) -> frozenset[str] | None:
        current = self._sweep()
        if current is None:
            return None
        for name in sorted((current - previous) | (previous - current)):
            if not _is_temporary(name):
                running_total.setdefault(name, "ido" if name not in current else "")
        return current

    def _wait_until_finished(self, names: list[str]) -> bool:
        paths = [os.path.join(self.path, name) for name in names]
        paths = [path for path in paths if os.path.isfile(path)]
        if not paths:
            return True

        step = min(STABILITY_STEP_S, max(self.stable_s / 4, 0.01))
        fingerprints = _fingerprints(paths)
        stable_since = time.monotonic()
        boundary_limit = stable_since + self.stable_s * STABLE_TIMES + STABLE_MARGIN_S
        while time.monotonic() < boundary_limit:
            if self._halt.wait(step):
                return False
            new_items = _fingerprints(paths)
            if new_items != fingerprints:
                fingerprints, stable_since = new_items, time.monotonic()
            elif time.monotonic() - stable_since >= self.stable_s:
                break

        wait_time = INITIAL_WAIT_S
        for attempt in range(EXCLUSIVE_ATTEMPTS):
            if all(_accessible(path) for path in paths):
                return True
            if attempt == EXCLUSIVE_ATTEMPTS - 1:
                break
            if self._halt.wait(wait_time):
                return False
            wait_time = min(wait_time * 2, MAX_WAIT_S)
        return False

    def _notify_gone(self, reason: str = GONE_REASON) -> None:
        self._emit(FolderChange(self.path, (), 0, reason), always=True)

    def _emit(self, change: FolderChange, *, always: bool = False) -> None:
        if self._halt.is_set():
            return
        notice = change
        if not always:
            now = time.monotonic()
            with self._lock:
                self._delivered_items = [t for t in self._delivered_items if now - t < ONE_HOUR_S]
                past = len(self._delivered_items) >= self.per_hour_limit
                first = past and not self._silenced
                if past:
                    self._silenced = True
                else:
                    self._delivered_items.append(now)
            if past:
                if not first:
                    return
                notice = FolderChange(self.path, (), 0, SILENCED_REASON)
        self._deliver(notice)

    def _deliver(self, change: FolderChange) -> None:
        with contextlib.suppress(Exception):
            self._on_event(change)


def _accessible(path: str) -> bool:
    attributes = _attributes(path)
    if attributes != INVALID_FILE_ATTRIBUTES and attributes & CLOUD_ATTRIBUTES:
        return True
    handle_grip = _create_file(
        path,
        GENERIC_READ,
        0,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT,
    )
    if handle_grip == NO_HANDLE:
        return ctypes.get_last_error() != ERROR_SHARING_VIOLATION
    _close(handle_grip)
    return True
