import ctypes
import time
from ctypes import wintypes

_TH_32_CS_SNAPPROCESS = 0x00000002
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_STILL_ACTIVE = 259
_INVALID_ITEM = ctypes.c_void_p(-1).value


class _PROCESSENTRY_32_W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", ctypes.c_wchar * 260),
    ]


_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
_k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
_k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY_32_W)]
_k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY_32_W)]
_k32.OpenProcess.restype = wintypes.HANDLE
_k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
_k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
_k32.GetProcessTimes.argtypes = [wintypes.HANDLE, *[ctypes.POINTER(wintypes.FILETIME)] * 4]
_k32.CloseHandle.argtypes = [wintypes.HANDLE]

_u32 = ctypes.WinDLL("user32", use_last_error=True)
_ENUM = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
_u32.EnumWindows.argtypes = [_ENUM, wintypes.LPARAM]
_u32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
_u32.IsWindowVisible.argtypes = [wintypes.HWND]
_u32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]


def processes() -> list[tuple[int, int, str]]:
    photo = _k32.CreateToolhelp32Snapshot(_TH_32_CS_SNAPPROCESS, 0)
    if photo == _INVALID_ITEM:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        entry = _PROCESSENTRY_32_W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY_32_W)
        all_items: list[tuple[int, int, str]] = []
        follow = _k32.Process32FirstW(photo, ctypes.byref(entry))
        while follow:
            all_items.append((entry.th32ProcessID, entry.th32ParentProcessID, entry.szExeFile))
            follow = _k32.Process32NextW(photo, ctypes.byref(entry))
        return all_items
    finally:
        _k32.CloseHandle(photo)


def live(pid: int) -> bool:
    handler = _k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handler:
        return False
    try:
        code = wintypes.DWORD()
        if not _k32.GetExitCodeProcess(handler, ctypes.byref(code)):
            return False
        return code.value == _STILL_ACTIVE
    finally:
        _k32.CloseHandle(handler)


def _created(pid: int) -> int | None:
    handler = _k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handler:
        return None
    try:
        times = [wintypes.FILETIME() for _ in range(4)]
        if not _k32.GetProcessTimes(handler, *[ctypes.byref(one) for one in times]):
            return None
        return int(times[0].dwHighDateTime << 32 | times[0].dwLowDateTime)
    finally:
        _k32.CloseHandle(handler)


def _previous(child: int, parent: int) -> bool:
    unchild, unparent = _created(child), _created(parent)
    return unchild is not None and unparent is not None and unchild < unparent


def descendants(pid: int) -> set[int]:
    children: dict[int, list[int]] = {}
    for one, parent, _exe in processes():
        if one != parent:
            children.setdefault(parent, []).append(one)
    seen: set[int] = set()
    pending_ones = [pid]
    while pending_ones:
        parent = pending_ones.pop()
        for child in children.get(parent, []):
            if child not in seen and not _previous(child, parent):
                seen.add(child)
                pending_ones.append(child)
    return {one for one in seen if live(one)}


def orphans(pid: int, before: set[int]) -> set[int]:
    return {one for one, parent, _exe in processes() if parent == pid and one not in before and live(one)}


def wait_dead_people(pids: set[int], deadline: float = 5.0) -> set[int]:
    boundary_limit = time.monotonic() + deadline
    while True:
        remaining = {one for one in pids if live(one)}
        if not remaining or time.monotonic() > boundary_limit:
            return remaining
        time.sleep(0.05)


def windows_of(pids: set[int]) -> list[tuple[int, str, bool]]:
    found_items: list[tuple[int, str, bool]] = []

    def each(hwnd: int, _param: int) -> bool:
        pid = wintypes.DWORD()
        _u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value in pids:
            category = ctypes.create_unicode_buffer(256)
            _u32.GetClassNameW(hwnd, category, 256)
            found_items.append((pid.value, category.value, bool(_u32.IsWindowVisible(hwnd))))
        return True

    _u32.EnumWindows(_ENUM(each), 0)
    return found_items
