import sys
import threading
import time
import types
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from proyecto_y.app import notifier as notifier_module
from proyecto_y.app.notifier import (
    AUMID,
    AUMID_ROOT,
    EXPIRY_TIME,
    GROUP,
    SEEN_ARGUMENTS,
    SEEN_BUTTON,
    VISIBLE_NAME,
    MuteNotifier,
    Notice,
    WindowsNotifier,
    register_aumid,
)

assert "windows_toasts" not in sys.modules, (
    "el paquete de verdad ya estaba cargado al recolectar este fichero: la"
    " sustitucion por el modulo falso llegaria tarde y una prueba podria"
    " ensenar un toast de verdad"
)

DEADLINE_SUBPROCESS = 60.0


class FakeScenario:
    Default = "escenario-por-defecto"
    Reminder = "escenario-recordatorio"


@dataclass
class FakeButton:
    content: str = ""
    arguments: str = ""


@dataclass
class FalseActivation:
    arguments: str | None = None
    inputs: dict[str, str] | None = None


@dataclass
class FakeFailure:
    error_code: int = -2143420143


class FakeToast:
    def __init__(
        self,
        text_fields: list[str] | None = None,
        *,
        group: str | None = None,
        expiration_time: datetime | None = None,
        scenario: str = FakeScenario.Default,
        actions: tuple[FakeButton, ...] = (),
        on_activated: Any = None,
        on_failed: Any = None,
    ) -> None:
        self.text_fields = list(text_fields or [])
        self.group = group
        self.expiration_time = expiration_time
        self.scenario = scenario
        self.actions = list(actions)
        self.on_activated = on_activated
        self.on_failed = on_failed
        self.tag = "uuid-que-el-avisador-tiene-que-pisar"


@dataclass
class FakeToaster:
    applicationText: str = ""
    notifierAUMID: str | None = None
    displayed: list[FakeToast] = field(default_factory=list)
    retired_items: list[FakeToast] = field(default_factory=list)
    steps: list[tuple[str, str]] = field(default_factory=list)
    guardian_blows_up_on_show: bool = False
    guardian_blows_up_on_retire: bool = False
    show_delay: float = 0.0

    def __post_init__(self) -> None:
        CONSTRUCTED.append(self)

    def show_toast(self, toast: FakeToast) -> None:
        if self.guardian_blows_up_on_show:
            raise RuntimeError("WinRT dice que no")
        if self.show_delay:
            time.sleep(self.show_delay)
        self.displayed.append(toast)
        self.steps.append(("mostrar", toast.tag))

    def remove_toast(self, toast: FakeToast) -> None:
        if self.guardian_blows_up_on_retire:
            raise RuntimeError("el historial no se deja tocar")
        self.retired_items.append(toast)
        self.steps.append(("retirar", toast.tag))


CONSTRUCTED: list[FakeToaster] = []


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    CONSTRUCTED.clear()
    module = types.ModuleType("windows_toasts")
    module.InteractableWindowsToaster = FakeToaster  # type: ignore[attr-defined]
    module.Toast = FakeToast  # type: ignore[attr-defined]
    module.ToastButton = FakeButton  # type: ignore[attr-defined]
    module.ToastScenario = FakeScenario  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "windows_toasts", module)
    return module


BASE = datetime(2026, 9, 4, 14, 0, tzinfo=UTC)


class Clock:
    def __init__(self, moment: datetime) -> None:
        self.moment = moment

    def __call__(self) -> datetime:
        return self.moment

    def advance(self, delta: timedelta) -> None:
        self.moment += delta


def notice(
    event_ident: int = 7,
    *,
    reminder: bool = True,
    conv_id: int | None = 3,
    title: str = "Recordatorio",
    body: str = "sacar la basura",
) -> Notice:
    return Notice(
        event_ident=event_ident,
        title=title,
        body=body,
        reminder=reminder,
        conv_id=conv_id,
    )


def test_the_mute_guards_what_it_is_asked() -> None:
    mute = MuteNotifier()
    mute.notify(notice(1))
    mute.notify(notice(2))
    mute.retire(1)

    assert [a.event_ident for a in mute.notified_items] == [1, 2]
    assert mute.retired_items == [1]


def test_the_mute_retires_the_whole_conversation() -> None:
    mute = MuteNotifier()
    mute.notify(notice(1, conv_id=3))
    mute.notify(notice(2, conv_id=9))
    mute.notify(notice(4, conv_id=3))

    mute.retire_conversation(3)

    assert mute.retired_items == [1, 4]


_SCRIPT = (
    "import sys\n"
    "import proyecto_y.app.notifier\n"
    "cargados = sorted(m for m in sys.modules if m == 'windows_toasts' or m.startswith('winrt'))\n"
    "print(cargados)\n"
)


def test_importing_the_notifier_does_not_load_winrt() -> None:
    import subprocess

    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        capture_output=True,
        text=True,
        check=False,
        timeout=DEADLINE_SUBPROCESS,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "[]"


_ONLY_LOCAL = """
[[proveedor]]
id            = "local"
tipo          = "ollama"
modelo        = "qwen3.5:9b"
context_limit = 32768
"""

_APP_SCRIPT = (
    "import sys\n"
    "from pathlib import Path\n"
    "import proyecto_y.app.bridge\n"
    "from proyecto_y.app.services import Services\n"
    "services = Services.open_(Path(sys.argv[1]), Path(sys.argv[2]))\n"
    "assert services.problem is None, services.problem\n"
    "services.close()\n"
    "cargados = sorted(m for m in sys.modules if m == 'windows_toasts' or m.startswith('winrt'))\n"
    "print(cargados)\n"
)


def test_starting_the_whole_application_also_does_not_load_winrt(tmp_path: Path) -> None:
    import subprocess

    config = tmp_path / "proveedores.toml"
    config.write_text(_ONLY_LOCAL, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-c", _APP_SCRIPT, str(tmp_path / "t.db"), str(config)],
        capture_output=True,
        text=True,
        check=False,
        timeout=DEADLINE_SUBPROCESS,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "[]"


def test_a_reminder_carrying_scenario_button_expiry_tag_and_group(
    fake: types.ModuleType,
) -> None:
    before = datetime.now(UTC)
    notifier = WindowsNotifier()

    notifier.notify(notice(7))

    assert notifier.last_error == ""
    toaster = CONSTRUCTED[0]
    assert toaster.applicationText == VISIBLE_NAME
    assert toaster.notifierAUMID == AUMID
    (toast,) = toaster.displayed
    assert toast.text_fields == ["Recordatorio", "sacar la basura"]
    assert toast.scenario == FakeScenario.Reminder
    assert [b.content for b in toast.actions] == [SEEN_BUTTON]
    assert toast.tag == "e7"
    assert toast.group == GROUP
    assert toast.expiration_time is not None
    margin = toast.expiration_time - (before + EXPIRY_TIME)
    assert timedelta() <= margin < timedelta(seconds=30)


def test_a_watch_is_not_a_reminder(fake: types.ModuleType) -> None:
    notifier = WindowsNotifier()

    notifier.notify(notice(7, reminder=False, title="Vigilancia: USB"))

    (toast,) = CONSTRUCTED[0].displayed
    assert toast.scenario == FakeScenario.Default
    assert toast.actions == []
    assert toast.tag == "e7"


def test_retiring_passes_the_same_toast_to_the_toaster(fake: types.ModuleType) -> None:
    notifier = WindowsNotifier()
    notifier.notify(notice(7))
    toaster = CONSTRUCTED[0]

    notifier.retire(7)

    assert toaster.retired_items == toaster.displayed
    notifier.retire(7)
    assert len(toaster.retired_items) == 1


def test_retiring_a_conversation_removes_only_its_own(fake: types.ModuleType) -> None:
    notifier = WindowsNotifier()
    notifier.notify(notice(1, conv_id=3))
    notifier.notify(notice(2, conv_id=9))
    notifier.notify(notice(4, conv_id=3))
    toaster = CONSTRUCTED[0]

    notifier.retire_conversation(3)

    assert [t.tag for t in toaster.retired_items] == ["e1", "e4"]


def test_click_toast_body_opens_conversation(fake: types.ModuleType) -> None:
    clicks: list[tuple[int, int | None]] = []
    notifier = WindowsNotifier(lambda event_ident, conv: clicks.append((event_ident, conv)))
    notifier.notify(notice(7, conv_id=3))
    toaster = CONSTRUCTED[0]
    (toast,) = toaster.displayed

    toast.on_activated(FalseActivation(arguments=toast.tag))

    assert clicks == [(7, 3)]
    assert toaster.retired_items == [toast]


def test_seen_recognizes_notice_without_opening_window(fake: types.ModuleType) -> None:
    clicks: list[tuple[int, int | None]] = []
    notifier = WindowsNotifier(lambda event_ident, conv: clicks.append((event_ident, conv)))
    notifier.notify(notice(7, conv_id=3))
    toaster = CONSTRUCTED[0]
    (toast,) = toaster.displayed

    toast.on_activated(FalseActivation(arguments=SEEN_ARGUMENTS))

    assert clicks == []
    assert toaster.retired_items == [toast]


def test_a_click_that_blows_up_does_not_go_to_winrt(fake: types.ModuleType) -> None:
    def bursts(event_ident: int, conv: int | None) -> None:
        raise RuntimeError("el puente Qt esta cerrado")

    notifier = WindowsNotifier(bursts)
    notifier.notify(notice(7))
    (toast,) = CONSTRUCTED[0].displayed

    toast.on_activated(FalseActivation(arguments=toast.tag))

    assert "RuntimeError" in notifier.last_error


def test_a_windows_toast_that_is_not_shown_remains_on_last_error(fake: types.ModuleType) -> None:
    notifier = WindowsNotifier()
    notifier.notify(notice(7))
    (toast,) = CONSTRUCTED[0].displayed

    toast.on_failed(FakeFailure(error_code=-2143420143))

    assert "toast no mostrado" in notifier.last_error
    assert "-2143420143" in notifier.last_error


def test_a_second_notice_of_the_same_event_retires_the_first_one_beforehand(
    fake: types.ModuleType,
) -> None:
    notifier = WindowsNotifier()

    notifier.notify(notice(7, body="la primera vez"))
    notifier.notify(notice(7, body="la segunda vez"))

    toaster = CONSTRUCTED[0]
    assert toaster.steps == [("mostrar", "e7"), ("retirar", "e7"), ("mostrar", "e7")]
    assert [t.text_fields[1] for t in toaster.retired_items] == ["la primera vez"]


def test_a_broken_remove_toast_does_not_prevent_the_new_notice(fake: types.ModuleType) -> None:
    notifier = WindowsNotifier()
    notifier.notify(notice(7, body="la primera vez"))
    toaster = CONSTRUCTED[0]
    toaster.guardian_blows_up_on_retire = True

    notifier.notify(notice(7, body="la segunda vez"))

    assert [t.text_fields[1] for t in toaster.displayed] == ["la primera vez", "la segunda vez"]


def test_a_toast_that_never_displayed_does_not_trigger_the_tile(fake: types.ModuleType) -> None:
    notifier = WindowsNotifier()
    notifier.notify(notice(7, body="la primera vez"))
    toaster = CONSTRUCTED[0]
    toaster.guardian_blows_up_on_show = True

    notifier.notify(notice(7, body="la segunda vez"))

    assert "RuntimeError" in notifier.last_error
    toaster.guardian_blows_up_on_show = False
    notifier.retire(7)
    assert [t.text_fields[1] for t in toaster.retired_items] == ["la primera vez", "la primera vez"]


def test_expired_toasts_do_not_accumulate(fake: types.ModuleType) -> None:
    clock = Clock(BASE)
    notifier = WindowsNotifier(now=clock)
    for identifier in range(2000):
        notifier.notify(notice(identifier, conv_id=3))

    clock.advance(EXPIRY_TIME + timedelta(minutes=1))
    notifier.notify(notice(999_999, conv_id=3))
    notifier.retire_conversation(3)

    assert [t.tag for t in CONSTRUCTED[0].retired_items] == ["e999999"]


@pytest.fixture
def frequent_relays() -> Iterator[None]:
    previous_one = sys.getswitchinterval()
    sys.setswitchinterval(0.00001)
    try:
        yield
    finally:
        sys.setswitchinterval(previous_one)


def test_notify_and_retire_at_once_does_not_lose_any_retirement(
    fake: types.ModuleType,
    frequent_relays: None,
) -> None:
    notifier = WindowsNotifier()
    for identifier in range(2000):
        notifier.notify(notice(identifier, conv_id=9))
    toaster = CONSTRUCTED[0]
    toaster.show_delay = 0.0005
    failures: list[BaseException] = []

    def hammer() -> None:
        try:
            for identifier in range(10_000, 10_400):
                notifier.notify(notice(identifier, conv_id=3))
        except BaseException as error:
            failures.append(error)

    def retired_items() -> None:
        try:
            for _ in range(200):
                notifier.retire_conversation(3)
        except BaseException as error:
            failures.append(error)

    threads = [threading.Thread(target=hammer), threading.Thread(target=retired_items)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert failures == []
    assert notifier.last_error == ""
    notifier.retire_conversation(3)
    assert {t.tag for t in toaster.retired_items} == {f"e{i}" for i in range(10_000, 10_400)}


def test_no_windows_toasts_no_launch_and_note(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "windows_toasts", None)
    notifier = WindowsNotifier()

    notifier.notify(notice(7))

    assert "ModuleNotFoundError" in notifier.last_error


def test_crashing_show_toast_is_swallowed(fake: types.ModuleType) -> None:
    notifier = WindowsNotifier()
    notifier.notify(notice(7))
    CONSTRUCTED[0].guardian_blows_up_on_show = True

    notifier.notify(notice(8))

    assert "RuntimeError" in notifier.last_error
    assert [t.tag for t in CONSTRUCTED[0].displayed] == ["e7"]


def test_toaster_built_once_only(fake: types.ModuleType) -> None:
    notifier = WindowsNotifier()
    notifier.notify(notice(1))
    notifier.notify(notice(2))

    assert len(CONSTRUCTED) == 1


@dataclass
class FakeKey:
    registry: "FakeRegistration"
    path: str

    def __enter__(self) -> "FakeKey":
        return self

    def __exit__(self, *_: object) -> None:
        self.registry.closed_items.append(self.path)


@dataclass
class FakeRegistration:
    values: dict[str, dict[str, str]] = field(default_factory=dict)
    writings: list[tuple[str, str, str]] = field(default_factory=list)
    closed_items: list[str] = field(default_factory=list)
    bursts: bool = False

    def open_(self, path: str) -> FakeKey:
        if self.bursts:
            raise OSError("acceso denegado por politica de grupo")
        self.values.setdefault(path, {})
        return FakeKey(self, path)

    def read(self, key: FakeKey, name: str) -> str | None:
        return self.values[key.path].get(name)

    def write(self, key: FakeKey, name: str, value: str) -> None:
        self.values[key.path][name] = value
        self.writings.append((key.path, name, value))


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> FakeRegistration:
    fake = FakeRegistration()
    monkeypatch.setattr(notifier_module, "_open_key", fake.open_)
    monkeypatch.setattr(notifier_module, "_read_value", fake.read)
    monkeypatch.setattr(notifier_module, "_write_value", fake.write)
    return fake


PATH = rf"{AUMID_ROOT}\{AUMID}"


def test_register_aumid_writes_visible_name(registry: FakeRegistration) -> None:
    assert register_aumid() is True
    assert registry.values[PATH] == {"DisplayName": VISIBLE_NAME}
    assert registry.closed_items == [PATH]


def test_register_aumid_writes_icon_when_given(registry: FakeRegistration) -> None:
    icon = Path("C:/asistente/icono.ico")

    assert register_aumid("Otro nombre", icon=icon) is True

    assert registry.values[PATH] == {"DisplayName": "Otro nombre", "IconUri": str(icon)}


def test_register_the_aumid_is_idempotent(registry: FakeRegistration) -> None:
    icon = Path("C:/asistente/icono.ico")
    register_aumid(icon=icon)
    written_items = list(registry.writings)

    assert register_aumid(icon=icon) is False
    assert registry.writings == written_items


def test_register_aumid_does_not_launch_if_register_says_no(registry: FakeRegistration) -> None:
    registry.bursts = True

    assert register_aumid() is False
