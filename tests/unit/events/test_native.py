from __future__ import annotations

import ast
import ctypes
import json
import os
import queue
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from ctypes import wintypes
from pathlib import Path

import pytest

from proyecto_y.events import native
from proyecto_y.events.native import (
    EnergyChange,
    HiddenWindow,
    NativeEvent,
    NativeFilter,
    NoticesState,
    Resumed,
    VolumeChange,
)


class _SettingDword(ctypes.Structure):
    _fields_ = (
        ("PowerSetting", native.GUID),
        ("DataLength", wintypes.DWORD),
        ("Data", wintypes.DWORD),
    )


def _bit(letter: str) -> int:
    return 1 << (ord(letter) - ord("A"))


def _volume(mask: int, flags: int = 0) -> native.DEV_BROADCAST_VOLUME:
    notice = native.DEV_BROADCAST_VOLUME()
    notice.dbcv_size = ctypes.sizeof(native.DEV_BROADCAST_VOLUME)
    notice.dbcv_devicetype = native.DBT_DEVTYP_VOLUME
    notice.dbcv_unitmask = mask
    notice.dbcv_flags = flags
    return notice


def _volume_with_size(size: int, mask: int, flags: int = 0) -> ctypes.Array[ctypes.c_char]:
    raw_value = ctypes.create_string_buffer(32)
    notice = native.DEV_BROADCAST_VOLUME.from_buffer(raw_value)
    notice.dbcv_size = size
    notice.dbcv_devicetype = native.DBT_DEVTYP_VOLUME
    notice.dbcv_unitmask = mask
    notice.dbcv_flags = flags
    return raw_value


def _setting(guid: str, value: int) -> _SettingDword:
    datum = _SettingDword()
    datum.PowerSetting = native.GUID.from_text(guid)
    datum.DataLength = 4
    datum.Data = value
    return datum


def _send_volume(filter_: NativeFilter, wparam: int, notice: native.DEV_BROADCAST_VOLUME) -> None:
    filter_.process(native.WM_DEVICECHANGE, wparam, ctypes.addressof(notice))


def _send_setting(filter_: NativeFilter, datum: _SettingDword) -> None:
    filter_.process(native.WM_POWERBROADCAST, native.PBT_POWERSETTINGCHANGE, ctypes.addressof(datum))


@pytest.fixture
def without_thread_or_wait(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def on_site(work: Callable[[], None]) -> None:
        work()

    monkeypatch.setattr(native, "_in_background", on_site)
    monkeypatch.setattr(native, "_sleep", lambda _seconds: None)
    monkeypatch.setattr(native, "_set_thread_error_mode", lambda _mode: 0)
    yield


@pytest.fixture
def fixed_label(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    roots: list[str] = []

    def info(root: str) -> tuple[str, str] | int:
        roots.append(root)
        return ("PENDRIVE", "\\\\?\\Volume{11111111-2222-3333-4444-555555555555}\\")

    monkeypatch.setattr(native, "_volume_info", info)
    yield roots


def test_two_bit_mask_gives_two_letters(without_thread_or_wait: None, fixed_label: list[str]) -> None:
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    _send_volume(filter_, native.DBT_DEVICEARRIVAL, _volume(_bit("E") | _bit("F")))
    assert events == [
        VolumeChange(
            letter="E",
            label="PENDRIVE",
            arrival=True,
            guid="\\\\?\\Volume{11111111-2222-3333-4444-555555555555}\\",
        ),
        VolumeChange(
            letter="F",
            label="PENDRIVE",
            arrival=True,
            guid="\\\\?\\Volume{11111111-2222-3333-4444-555555555555}\\",
        ),
    ]
    assert fixed_label == ["E:\\", "F:\\"]


def test_mask_letters_cover_the_entire_alphabet() -> None:
    assert native._mask_letters(0) == ()
    assert native._mask_letters(_bit("A")) == ("A",)
    assert native._mask_letters(_bit("Z")) == ("Z",)
    assert native._mask_letters((1 << 26) - 1) == tuple(chr(c) for c in range(65, 91))


def test_masked_bits_without_letter_do_not_invent_units(without_thread_or_wait: None, fixed_label: list[str]) -> None:
    assert native._mask_letters(1 << 26) == ()
    assert native._mask_letters(1 << 30) == ()
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    _send_volume(filter_, native.DBT_DEVICEARRIVAL, _volume((1 << 30) | _bit("E")))
    assert [e.letter for e in events if isinstance(e, VolumeChange)] == ["E"]
    assert fixed_label == ["E:\\"]


def test_retiring_volume_results_in_nothing_being_read(without_thread_or_wait: None, fixed_label: list[str]) -> None:
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    _send_volume(filter_, native.DBT_DEVICEREMOVECOMPLETE, _volume(_bit("E")))
    assert events == [VolumeChange(letter="E", label="", arrival=False, guid="")]
    assert fixed_label == []


def test_the_same_notice_twice_is_a_single_event(without_thread_or_wait: None, fixed_label: list[str]) -> None:
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    notice = _volume(_bit("E"))
    _send_volume(filter_, native.DBT_DEVICEARRIVAL, notice)
    _send_volume(filter_, native.DBT_DEVICEARRIVAL, notice)
    assert len(events) == 1


def test_the_retirement_does_not_cover_the_recent_arrival(without_thread_or_wait: None, fixed_label: list[str]) -> None:
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    _send_volume(filter_, native.DBT_DEVICEARRIVAL, _volume(_bit("E")))
    _send_volume(filter_, native.DBT_DEVICEREMOVECOMPLETE, _volume(_bit("E")))
    assert [(e.letter, e.arrival) for e in events if isinstance(e, VolumeChange)] == [
        ("E", True),
        ("E", False),
    ]


def test_after_memory_expires_same_volume_triggers_notice_again(
    monkeypatch: pytest.MonkeyPatch, without_thread_or_wait: None, fixed_label: list[str]
) -> None:
    clock = [1000.0]
    monkeypatch.setattr(native, "_now", lambda: clock[0])
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    _send_volume(filter_, native.DBT_DEVICEARRIVAL, _volume(_bit("E")))
    clock[0] += native.VOLUME_MEMORY + 0.1
    _send_volume(filter_, native.DBT_DEVICEARRIVAL, _volume(_bit("E")))
    assert len(events) == 2


def test_a_mounted_network_drive_is_ignored(without_thread_or_wait: None, fixed_label: list[str]) -> None:
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    _send_volume(filter_, native.DBT_DEVICEARRIVAL, _volume(_bit("Z"), flags=native.DBTF_NET))
    assert events == []
    assert fixed_label == []


def test_a_half_inserted_into_the_reader_if_it_notifies(without_thread_or_wait: None, fixed_label: list[str]) -> None:
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    _send_volume(filter_, native.DBT_DEVICEARRIVAL, _volume(_bit("G"), flags=native.DBTF_MEDIA))
    assert [e.letter for e in events if isinstance(e, VolumeChange)] == ["G"]


def test_a_notice_that_is_not_of_volume_is_ignored(without_thread_or_wait: None, fixed_label: list[str]) -> None:
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    notice = _volume(_bit("E"))
    notice.dbcv_devicetype = 5
    _send_volume(filter_, native.DBT_DEVICEARRIVAL, notice)
    assert events == []


def test_devnodes_changed_does_not_bring_structure_and_does_not_blow_up(
    without_thread_or_wait: None, fixed_label: list[str]
) -> None:
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    filter_.process(native.WM_DEVICECHANGE, native.DBT_DEVNODES_CHANGED, 0)
    assert events == []


@pytest.mark.parametrize("wparam", [native.DBT_DEVICEARRIVAL, native.DBT_DEVICEREMOVECOMPLETE])
def test_an_unstructured_arrival_does_not_read_address_zero(
    without_thread_or_wait: None, fixed_label: list[str], wparam: int
) -> None:
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    filter_.process(native.WM_DEVICECHANGE, wparam, 0)
    assert events == []


def test_a_shorter_structure_than_volume_is_ignored(without_thread_or_wait: None, fixed_label: list[str]) -> None:
    raw_value = ctypes.create_string_buffer(32)
    header = native.DEV_BROADCAST_HDR.from_buffer(raw_value)
    header.dbch_size = ctypes.sizeof(native.DEV_BROADCAST_HDR)
    header.dbch_devicetype = native.DBT_DEVTYP_VOLUME
    raw_value[12:16] = b"\xff\xff\xff\xff"
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    filter_.process(native.WM_DEVICECHANGE, native.DBT_DEVICEARRIVAL, ctypes.addressof(raw_value))
    assert events == []
    assert fixed_label == []


def test_honest_volume_limit_is_18_not_20() -> None:
    assert ctypes.sizeof(native.DEV_BROADCAST_VOLUME) == 20
    assert native._DBCV_MINIMUM == 18


def test_eighteen_octets_the_honest_limit_is_accepted(without_thread_or_wait: None, fixed_label: list[str]) -> None:
    raw_value = _volume_with_size(18, _bit("E"))
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    filter_.process(native.WM_DEVICECHANGE, native.DBT_DEVICEARRIVAL, ctypes.addressof(raw_value))
    assert [e.letter for e in events if isinstance(e, VolumeChange)] == ["E"]


def test_seventeen_octets_does_not_cover_flags_and_is_rejected(
    without_thread_or_wait: None, fixed_label: list[str]
) -> None:
    raw_value = _volume_with_size(17, _bit("E"))
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    filter_.process(native.WM_DEVICECHANGE, native.DBT_DEVICEARRIVAL, ctypes.addressof(raw_value))
    assert events == []
    assert fixed_label == []


def test_twenty_octets_is_what_windows_actually_accepts_to_send(
    without_thread_or_wait: None, fixed_label: list[str]
) -> None:
    raw_value = _volume_with_size(20, _bit("E"))
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    filter_.process(native.WM_DEVICECHANGE, native.DBT_DEVICEARRIVAL, ctypes.addressof(raw_value))
    assert [e.letter for e in events if isinstance(e, VolumeChange)] == ["E"]


def test_the_label_retries_while_volume_not_ready(
    monkeypatch: pytest.MonkeyPatch, without_thread_or_wait: None
) -> None:
    responses: list[tuple[str, str] | int] = [
        native.ERROR_NOT_READY,
        native.ERROR_NOT_READY,
        ("MI USB", "{guid}"),
    ]
    wait_times: list[float] = []
    monkeypatch.setattr(native, "_volume_info", lambda _root: responses.pop(0))
    monkeypatch.setattr(native, "_sleep", wait_times.append)
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    _send_volume(filter_, native.DBT_DEVICEARRIVAL, _volume(_bit("E")))
    assert events == [VolumeChange(letter="E", label="MI USB", arrival=True, guid="{guid}")]
    assert wait_times == [0.1, 0.2]


def test_if_label_never_arrives_event_exits_with_letter_alone(
    monkeypatch: pytest.MonkeyPatch, without_thread_or_wait: None
) -> None:
    attempts: list[str] = []

    def never(root: str) -> tuple[str, str] | int:
        attempts.append(root)
        return native.ERROR_NOT_READY

    monkeypatch.setattr(native, "_volume_info", never)
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    _send_volume(filter_, native.DBT_DEVICEARRIVAL, _volume(_bit("E")))
    assert events == [VolumeChange(letter="E", label="", arrival=True, guid="")]
    assert len(attempts) == len(native.VOLUME_WAITS) + 1


def test_non_ready_error_is_not_retried(monkeypatch: pytest.MonkeyPatch, without_thread_or_wait: None) -> None:
    attempts: list[str] = []

    def denied(root: str) -> tuple[str, str] | int:
        attempts.append(root)
        return 5

    monkeypatch.setattr(native, "_volume_info", denied)
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    _send_volume(filter_, native.DBT_DEVICEARRIVAL, _volume(_bit("E")))
    assert events == [VolumeChange(letter="E", label="", arrival=True, guid="")]
    assert attempts == ["E:\\"]


def test_the_error_mode_is_set_before_touching_volume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []
    monkeypatch.setattr(native, "_in_background", lambda work: work())
    monkeypatch.setattr(native, "_sleep", lambda _s: None)
    monkeypatch.setattr(native, "_set_thread_error_mode", lambda mode: order.append(f"modo:{mode}") or 0)
    monkeypatch.setattr(
        native,
        "_volume_info",
        lambda root: order.append(f"leer:{root}") or ("X", "g"),
    )
    filter_ = NativeFilter(lambda _event: None)
    _send_volume(filter_, native.DBT_DEVICEARRIVAL, _volume(_bit("E") | _bit("F")))
    assert order[0] == f"modo:{native.SEM_FAILCRITICALERRORS}"
    assert "leer:E:\\" in order and "leer:F:\\" in order
    assert order.index(order[0]) < order.index("leer:E:\\")


def test_the_automatic_resume_notifies() -> None:
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    filter_.process(native.WM_POWERBROADCAST, native.PBT_APMRESUMEAUTOMATIC, 0)
    assert events == [Resumed()]


def test_the_other_resumption_does_not_notify_to_avoid_reconciling_twice() -> None:
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    filter_.process(native.WM_POWERBROADCAST, native.PBT_APMRESUMESUSPEND, 0)
    filter_.process(native.WM_POWERBROADCAST, native.PBT_APMSUSPEND, 0)
    filter_.process(native.WM_POWERBROADCAST, native.PBT_APMPOWERSTATUSCHANGE, 0)
    assert events == []


def test_first_current_value_is_initial_state() -> None:
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    _send_setting(filter_, _setting(native.GUID_ACDC_POWER_SOURCE, 0))
    assert events == []
    assert filter_.ac is True


def test_stream_value_different_if_it_is_a_change() -> None:
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    _send_setting(filter_, _setting(native.GUID_ACDC_POWER_SOURCE, 0))
    _send_setting(filter_, _setting(native.GUID_ACDC_POWER_SOURCE, 1))
    assert events == [EnergyChange(ac=False)]
    assert filter_.ac is False


def test_repeating_same_current_value_does_not_notify() -> None:
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    _send_setting(filter_, _setting(native.GUID_ACDC_POWER_SOURCE, 0))
    _send_setting(filter_, _setting(native.GUID_ACDC_POWER_SOURCE, 0))
    assert events == []


def test_an_unwatched_guid_is_ignored() -> None:
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    _send_setting(filter_, _setting("02731015-4510-4526-99E6-E5A17EBD1AEA", 1))
    assert events == []
    assert filter_.ac is None


def test_the_battery_low_notifies_only_once_until_it_rises() -> None:
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    _send_setting(filter_, _setting(native.GUID_BATTERY_PERCENTAGE_REMAINING, 50))
    assert events == []
    _send_setting(filter_, _setting(native.GUID_BATTERY_PERCENTAGE_REMAINING, 19))
    assert events == [EnergyChange(battery_pct=19, low_battery=True)]
    _send_setting(filter_, _setting(native.GUID_BATTERY_PERCENTAGE_REMAINING, 18))
    assert len(events) == 1
    _send_setting(filter_, _setting(native.GUID_BATTERY_PERCENTAGE_REMAINING, 25))
    assert len(events) == 1
    _send_setting(filter_, _setting(native.GUID_BATTERY_PERCENTAGE_REMAINING, 19))
    assert events[-1] == EnergyChange(battery_pct=19, low_battery=True)
    assert len(events) == 2


def test_starting_already_under_battery_does_not_notify_but_leaves_the_armed_notice() -> None:
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    _send_setting(filter_, _setting(native.GUID_BATTERY_PERCENTAGE_REMAINING, 15))
    assert events == []
    _send_setting(filter_, _setting(native.GUID_BATTERY_PERCENTAGE_REMAINING, 5))
    assert events == [EnergyChange(battery_pct=5, low_battery=True)]


def test_the_battery_threshold_is_configurable() -> None:
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append, battery_threshold=50)
    _send_setting(filter_, _setting(native.GUID_BATTERY_PERCENTAGE_REMAINING, 80))
    _send_setting(filter_, _setting(native.GUID_BATTERY_PERCENTAGE_REMAINING, 40))
    assert events == [EnergyChange(battery_pct=40, low_battery=True)]


def test_a_setting_without_data_does_not_blow_up() -> None:
    datum = _SettingDword()
    datum.PowerSetting = native.GUID.from_text(native.GUID_ACDC_POWER_SOURCE)
    datum.DataLength = 0
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    _send_setting(filter_, datum)
    filter_.process(native.WM_POWERBROADCAST, native.PBT_POWERSETTINGCHANGE, 0)
    assert events == []
    assert filter_.ac is None


def test_flexible_gap_is_where_code_looks_for_it() -> None:
    assert native.POWERBROADCAST_SETTING.Data.offset == _SettingDword.Data.offset


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        (native.QUNS_ACCEPTS_NOTIFICATIONS, NoticesState.ACCEPTS),
        (native.QUNS_RUNNING_D_3_D_FULL_SCREEN, NoticesState.GROUP_OF),
        (native.QUNS_PRESENTATION_MODE, NoticesState.PRESENTATION),
        (native.QUNS_BUSY, NoticesState.BUSY),
        (native.QUNS_NOT_PRESENT, NoticesState.ABSENT),
        (native.QUNS_QUIET_TIME, NoticesState.ACCEPTS),
        (native.QUNS_APP, NoticesState.ACCEPTS),
        (99, NoticesState.ACCEPTS),
    ],
)
def test_notice_states_translates_shell_message(
    monkeypatch: pytest.MonkeyPatch, raw_value: int, expected: NoticesState
) -> None:
    monkeypatch.setattr(native, "_notifications_state", lambda: raw_value)
    assert native.notices_state() is expected


def test_notice_states_if_windows_fails_says_accepts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def bursts() -> int:
        raise OSError(-2147024891, "acceso denegado")

    monkeypatch.setattr(native, "_notifications_state", bursts)
    assert native.notices_state() is NoticesState.ACCEPTS


def test_notice_states_returns_one_of_five_truth_notices() -> None:
    assert native.notices_state() in set(NoticesState)


def test_energy_state_on_a_desktop_without_battery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(native, "_raw_energy_state", lambda: (1, 128, 255))
    assert native.energy_state() == (True, None, False)


def test_energy_state_on_a_laptop_unplugged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(native, "_raw_energy_state", lambda: (0, 2, 17))
    assert native.energy_state() == (False, 17, True)


def test_energy_state_when_windows_does_not_know(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(native, "_raw_energy_state", lambda: (255, 255, 255))
    assert native.energy_state() == (None, None, False)


def test_energy_state_if_the_call_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def bursts() -> tuple[int, int, int]:
        raise OSError(1, "no")

    monkeypatch.setattr(native, "_raw_energy_state", bursts)
    assert native.energy_state() == (None, None, False)


def test_energy_state_is_actually_coherent() -> None:
    ac, pct, has_it = native.energy_state()
    assert ac is None or isinstance(ac, bool)
    assert isinstance(has_it, bool)
    if not has_it:
        assert pct is None
    assert pct is None or 0 <= pct <= 100


def test_register_guards_two_handles_and_unregister_releases_loose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records: list[tuple[int, str]] = []
    released: list[int] = []

    def register(hwnd: int, guid: str) -> int:
        records.append((hwnd, guid))
        return 100 + len(records)

    def unregister(handle: int) -> bool:
        released.append(handle)
        return True

    monkeypatch.setattr(native, "_register_setting", register)
    monkeypatch.setattr(native, "_unregister_setting", unregister)
    filter_ = NativeFilter(lambda _event: None)
    filter_.register(4242)
    assert records == [
        (4242, native.GUID_ACDC_POWER_SOURCE),
        (4242, native.GUID_BATTERY_PERCENTAGE_REMAINING),
    ]
    assert filter_.handles == (101, 102)
    filter_.unregister()
    assert released == [101, 102]
    assert filter_.handles == ()
    filter_.unregister()
    assert released == [101, 102]


def test_a_register_that_fails_does_not_leave_a_null_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(native, "_register_setting", lambda _hwnd, _guid: 0)
    released: list[int] = []

    def unregister(handle: int) -> bool:
        released.append(handle)
        return True

    monkeypatch.setattr(native, "_unregister_setting", unregister)
    filter_ = NativeFilter(lambda _event: None)
    filter_.register(4242)
    assert filter_.handles == ()
    filter_.unregister()
    assert released == []


def test_register_twice_does_not_duplicate_subscriptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records: list[str] = []

    def register(hwnd: int, guid: str) -> int:
        records.append(guid)
        return 100 + len(records)

    monkeypatch.setattr(native, "_register_setting", register)
    filter_ = NativeFilter(lambda _event: None)
    filter_.register(4242)
    filter_.register(4242)
    assert records == [
        native.GUID_ACDC_POWER_SOURCE,
        native.GUID_BATTERY_PERCENTAGE_REMAINING,
    ]
    assert filter_.handles == (101, 102)


def test_after_unregistering_filter_no_longer_delivers_anything(
    monkeypatch: pytest.MonkeyPatch, without_thread_or_wait: None, fixed_label: list[str]
) -> None:
    handles = iter((101, 102))
    monkeypatch.setattr(native, "_register_setting", lambda _hwnd, _guid: next(handles))
    monkeypatch.setattr(native, "_unregister_setting", lambda _handle: True)
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    filter_.register(4242)
    filter_.unregister()
    _send_volume(filter_, native.DBT_DEVICEARRIVAL, _volume(_bit("E")))
    _send_volume(filter_, native.DBT_DEVICEREMOVECOMPLETE, _volume(_bit("E")))
    filter_.process(native.WM_POWERBROADCAST, native.PBT_APMRESUMEAUTOMATIC, 0)
    assert events == []
    assert fixed_label == []


def test_an_unregistration_that_windows_rejects_leaks_to_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handles = iter((101, 102))
    monkeypatch.setattr(native, "_register_setting", lambda _hwnd, _guid: next(handles))
    monkeypatch.setattr(native, "_unregister_setting", lambda handle: handle != 102)
    filter_ = NativeFilter(lambda _event: None)
    filter_.register(4242)
    filter_.unregister()
    assert filter_.handles == (102,)


def test_an_rejected_record_does_not_prevent_re_registering_the_other_guid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records: list[str] = []

    def register(hwnd: int, guid: str) -> int:
        records.append(guid)
        return 100 + len(records)

    monkeypatch.setattr(native, "_register_setting", register)
    monkeypatch.setattr(native, "_unregister_setting", lambda handle: handle != 102)
    filter_ = NativeFilter(lambda _event: None)
    filter_.register(4242)
    assert filter_.handles == (101, 102)
    filter_.unregister()
    assert filter_.handles == (102,)
    filter_.register(4242)
    assert records == [
        native.GUID_ACDC_POWER_SOURCE,
        native.GUID_BATTERY_PERCENTAGE_REMAINING,
        native.GUID_ACDC_POWER_SOURCE,
    ]
    assert set(filter_.handles) == {102, 103}
    assert 102 in filter_.handles


def test_the_filter_ignores_what_is_not_a_windows_message() -> None:
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    assert filter_.nativeEventFilter(b"xcb_generic_event_t", 0) == (False, 0)
    assert events == []


def test_the_filter_dispatches_the_message_and_does_not_swallow_it() -> None:
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    msg = wintypes.MSG()
    msg.message = native.WM_POWERBROADCAST
    msg.wParam = native.PBT_APMRESUMEAUTOMATIC
    msg.lParam = 0
    assert filter_.nativeEventFilter(b"windows_generic_MSG", ctypes.addressof(msg)) == (
        False,
        0,
    )
    assert events == [Resumed()]


def test_the_filter_with_one_qbytearray_of_qt_also_dispatches() -> None:
    from PySide6.QtCore import QByteArray

    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    msg = wintypes.MSG()
    msg.message = native.WM_POWERBROADCAST
    msg.wParam = native.PBT_APMRESUMEAUTOMATIC
    filter_.nativeEventFilter(QByteArray(b"windows_generic_MSG"), ctypes.addressof(msg))
    assert events == [Resumed()]


def test_any_message_does_not_produce_anything() -> None:
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    msg = wintypes.MSG()
    msg.message = 0x0113
    filter_.nativeEventFilter(b"windows_generic_MSG", ctypes.addressof(msg))
    assert events == []


def test_an_event_that_blows_up_is_not_carried_over_other_letters(
    without_thread_or_wait: None, fixed_label: list[str]
) -> None:
    seen: list[str] = []

    def on_event(event: NativeEvent) -> None:
        if isinstance(event, VolumeChange) and event.letter == "E":
            raise RuntimeError("el consumidor se cayo")
        assert isinstance(event, VolumeChange)
        seen.append(event.letter)

    filter_ = NativeFilter(on_event)
    _send_volume(filter_, native.DBT_DEVICEARRIVAL, _volume(_bit("E") | _bit("F") | _bit("G")))
    assert seen == ["F", "G"]


def test_a_retired_with_a_broken_event_does_not_lose_the_others(
    without_thread_or_wait: None, fixed_label: list[str]
) -> None:
    seen: list[str] = []

    def on_event(event: NativeEvent) -> None:
        assert isinstance(event, VolumeChange)
        if event.letter == "E":
            raise RuntimeError("el consumidor se cayo")
        seen.append(event.letter)

    filter_ = NativeFilter(on_event)
    _send_volume(filter_, native.DBT_DEVICEREMOVECOMPLETE, _volume(_bit("E") | _bit("F") | _bit("G")))
    assert seen == ["F", "G"]


def test_the_qt_filter_does_not_allow_uploading_what_blows_up_in_the_event() -> None:
    def bursts(_event: NativeEvent) -> None:
        raise RuntimeError("el consumidor se cayo")

    filter_ = NativeFilter(bursts)
    msg = wintypes.MSG()
    msg.message = native.WM_POWERBROADCAST
    msg.wParam = native.PBT_APMRESUMEAUTOMATIC
    msg.lParam = 0
    assert filter_.nativeEventFilter(b"windows_generic_MSG", ctypes.addressof(msg)) == (False, 0)


def test_the_slow_read_occurs_outside_the_calling_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    threads: list[str] = []

    def info(root: str) -> tuple[str, str] | int:
        threads.append(threading.current_thread().name)
        return ("PENDRIVE", "{g}")

    monkeypatch.setattr(native, "_volume_info", info)
    monkeypatch.setattr(native, "_set_thread_error_mode", lambda _mode: 0)
    native_queue: queue.Queue[NativeEvent] = queue.Queue()
    filter_ = NativeFilter(native_queue.put)
    _send_volume(filter_, native.DBT_DEVICEARRIVAL, _volume(_bit("E")))
    event = native_queue.get(timeout=10)
    assert event == VolumeChange(letter="E", label="PENDRIVE", arrival=True, guid="{g}")
    assert threads and threads[0] != threading.current_thread().name


def test_a_half_unregistration_on_read_does_not_deliver_the_pending_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inside = threading.Event()
    follow = threading.Event()
    threads: list[threading.Thread] = []

    def blocking_info(root: str) -> tuple[str, str] | int:
        inside.set()
        assert follow.wait(timeout=5), "desregistrar() no desbloqueo el hilo de trabajo"
        return ("PENDRIVE", "guid")

    def in_the_background_for_real(work: Callable[[], None]) -> None:
        thread = threading.Thread(target=work, daemon=True)
        threads.append(thread)
        thread.start()

    monkeypatch.setattr(native, "_volume_info", blocking_info)
    monkeypatch.setattr(native, "_in_background", in_the_background_for_real)
    monkeypatch.setattr(native, "_set_thread_error_mode", lambda _mode: 0)
    events: list[NativeEvent] = []
    filter_ = NativeFilter(events.append)
    _send_volume(filter_, native.DBT_DEVICEARRIVAL, _volume(_bit("E")))
    assert inside.wait(timeout=5), "el hilo de trabajo no llego a leer la etiqueta"
    filter_.unregister()
    follow.set()
    threads[0].join(timeout=5)
    assert not threads[0].is_alive()
    assert events == []


def test_the_hidden_window_never_visible(qapp: object) -> None:
    window = HiddenWindow()
    try:
        assert not window.isVisible()
        assert isinstance(window.hwnd, int)
    finally:
        window.deleteLater()


def test_module_does_not_show_anything_or_steal_focus() -> None:
    source = Path(native.__file__).read_text(encoding="utf-8")
    for forbidden in (
        ".show(",
        ".showNormal(",
        ".showMinimized(",
        ".showMaximized(",
        ".showFullScreen(",
        ".setVisible(True)",
        ".raise_(",
        ".activateWindow(",
        "SetForegroundWindow",
        "QSystemTrayIcon",
    ):
        assert forbidden not in source, forbidden


def test_the_module_does_not_care_about_anything_from_the_project() -> None:
    tree = ast.parse(Path(native.__file__).read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    assert not [module for module in modules if module.startswith("proyecto_y")], modules


_PLATFORM_SCRIPT = '''\
"""Ventana hidden conn la plataforma `windows` de verdad.

Crea la window, instala el filter_, registra las notificaciones de energia y
se manda a SI MISMA los messages conn SendMessage (PostMessage de
DBT_DEVICEARRIVAL fails conn 1159: only el envio synced arrives). La arrival de
volumen lleva un DEV_BROADCAST_VOLUME armed AQUI, en este mismo process: por
eso el puntero what viaja en el lParam es valid when el filter_ lo lee.

La label se sustituye por one fija: E: puede no existir en esta maquina y la
test has_it what ser determinista. No enchufa ni desenchufa nothing, no toca
ninguna unit de verdad, no sample la window y leaves en menos de two
seconds.
"""

import ctypes
import json
from ctypes import wintypes

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from proyecto_y.events import native

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
_user32.SendMessageW.restype = wintypes.LPARAM

native._volume_info = lambda root: ("ETIQUETA DE PRUEBA", "{volumen-de-prueba}")

seen: list[str] = []
volumenes: list[list[object]] = []


def note(event: object) -> None:
    seen.append(type(event).__name__)
    if isinstance(event, native.VolumeChange):
        volumenes.append([event.letter, event.arrival, event.label])


app = QApplication([])
window = native.HiddenWindow()
filter_ = native.NativeFilter(note)
app.installNativeEventFilter(filter_)
filter_.register(window.hwnd)

arrival = native.DEV_BROADCAST_VOLUME()
arrival.dbcv_size = ctypes.sizeof(native.DEV_BROADCAST_VOLUME)
arrival.dbcv_devicetype = native.DBT_DEVTYP_VOLUME
arrival.dbcv_unitmask = 1 << (ord("E") - ord("A"))
arrival.dbcv_flags = 0


def sacudir() -> None:
    _user32.SendMessageW(window.hwnd, native.WM_DEVICECHANGE, native.DBT_DEVNODES_CHANGED, 0)
    _user32.SendMessageW(
        window.hwnd,
        native.WM_DEVICECHANGE,
        native.DBT_DEVICEARRIVAL,
        ctypes.addressof(arrival),
    )
    _user32.SendMessageW(window.hwnd, native.WM_POWERBROADCAST, native.PBT_APMRESUMEAUTOMATIC, 0)


QTimer.singleShot(300, sacudir)
QTimer.singleShot(900, app.quit)
app.exec()
cosecha = {
    "vistos": seen,
    "volumenes": volumenes,
    "visible": window.isVisible(),
    "hwnd_real": window.hwnd != 0,
    "handles": len(filter_.handles),
    "ac": filter_.ac,
    "avisos": str(native.notices_state()),
}
filter_.unregister()
cosecha["tras_desregistrar"] = len(filter_.handles)
print(json.dumps(cosecha))
'''


@pytest.mark.skipif(sys.platform != "win32", reason="mensajes de Windows")
def test_the_hidden_true_window_receives_messages(tmp_path: Path) -> None:
    script = tmp_path / "ventana_de_verdad.py"
    script.write_text(_PLATFORM_SCRIPT, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(script)],
        env=os.environ | {"QT_QPA_PLATFORM": "windows"},
        capture_output=True,
        text=True,
        timeout=20,
        stdin=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout.strip().splitlines()[-1])
    assert data["hwnd_real"] is True
    assert data["visible"] is False
    assert data["handles"] == 2
    assert data["tras_desregistrar"] == 0
    assert "Resumed" in data["vistos"], data
    assert data["volumenes"] == [["E", True, "ETIQUETA DE PRUEBA"]], data
    assert data["ac"] is not None, data
    assert "EnergyChange" not in data["vistos"], data
    assert data["avisos"] in set(NoticesState)
