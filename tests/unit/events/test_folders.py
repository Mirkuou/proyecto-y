import ast
import ctypes
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from ctypes import wintypes
from pathlib import Path
from types import SimpleNamespace

import pytest

from proyecto_y.events import folders
from proyecto_y.events.folders import FolderChange, FolderWatcher

DEADLINE = 8.0


class Mailbox:
    def __init__(self) -> None:
        self.queue: queue.Queue[FolderChange] = queue.Queue()
        self.closed = False
        self.after_close: list[FolderChange] = []

    def __call__(self, change: FolderChange) -> None:
        if self.closed:
            self.after_close.append(change)
        self.queue.put(change)

    def following(self, deadline: float = DEADLINE) -> FolderChange:
        return self.queue.get(timeout=deadline)

    def nothing_in(self, deadline: float) -> None:
        with pytest.raises(queue.Empty):
            self.queue.get(timeout=deadline)


Starter = Callable[..., FolderWatcher]


@pytest.fixture
def watch() -> Iterator[Starter]:
    created: list[FolderWatcher] = []

    def do(path: Path, mailbox: Mailbox, **kw: object) -> FolderWatcher:
        watcher = FolderWatcher(str(path), mailbox, **kw)  # type: ignore[arg-type]
        created.append(watcher)
        watcher.start_up()
        return watcher

    yield do
    for watcher in reversed(created):
        watcher.stop()


def wait_death(watcher: FolderWatcher, deadline: float = 5.0) -> None:
    boundary_limit = time.monotonic() + deadline
    while time.monotonic() < boundary_limit and watcher.alive:
        time.sleep(0.02)


def write(path: Path, text: str = "x") -> None:
    path.write_text(text, encoding="utf-8")


def test_creating_a_file_gives_a_change_with_its_name(tmp_path: Path, watch: Starter) -> None:
    mailbox = Mailbox()
    watch(tmp_path, mailbox, window_s=0.25, stable_s=0.05)

    write(tmp_path / "factura.pdf")

    change = mailbox.following()
    assert change == FolderChange(str(tmp_path), ("factura.pdf",), 1, "")


def test_burst_of_200_files_groups_into_single_event(tmp_path: Path, watch: Starter) -> None:
    mailbox = Mailbox()
    watch(tmp_path, mailbox, window_s=0.6, stable_s=0.05)

    for i in range(200):
        write(tmp_path / f"f{i:03d}.txt")

    change = mailbox.following()
    assert change.n_total == 200
    assert len(change.names) == 3
    assert change.reason == ""
    assert change.names == ("f000.txt", "f001.txt", "f002.txt")
    mailbox.nothing_in(1.0)


def test_crdownload_renamed_only_notifies_of_final_name(tmp_path: Path, watch: Starter) -> None:
    mailbox = Mailbox()
    watch(tmp_path, mailbox, window_s=0.35, stable_s=0.05)

    partial = tmp_path / "peli.mp4.crdownload"
    partial.write_bytes(b"y" * 300_000)
    os.replace(partial, tmp_path / "peli.mp4")

    change = mailbox.following()
    assert change.names == ("peli.mp4",)
    assert change.n_total == 1
    assert change.reason == ""


def test_renamed_normal_merges_into_new_name(tmp_path: Path, watch: Starter) -> None:
    mailbox = Mailbox()
    watch(tmp_path, mailbox, window_s=0.35, stable_s=0.05)

    draft = tmp_path / "borrador.txt"
    write(draft)
    os.replace(draft, tmp_path / "final.txt")

    change = mailbox.following()
    assert change.names == ("final.txt",)
    assert change.n_total == 1


def test_denylist_temporals_do_not_count(tmp_path: Path, watch: Starter) -> None:
    mailbox = Mailbox()
    watch(tmp_path, mailbox, window_s=0.35, stable_s=0.05)

    for name in (
        "~$memoria.docx",
        "algo.TMP",
        "descarga.part",
        "descarga.partial",
        "otra.CrDownload",
        ".~lock.hoja.odt#",
        "copia~",
    ):
        write(tmp_path / name)
    write(tmp_path / "real.txt")

    change = mailbox.following()
    assert change.names == ("real.txt",)
    assert change.n_total == 1


def test_retained_file_is_not_notified_until_it_closes(tmp_path: Path, watch: Starter) -> None:
    mailbox = Mailbox()
    watch(tmp_path, mailbox, window_s=0.3, stable_s=0.3)

    destination = tmp_path / "grande.bin"
    handle_grip = open(destination, "wb")  # noqa: SIM115
    try:
        for _ in range(6):
            handle_grip.write(b"x" * 200_000)
            handle_grip.flush()
            time.sleep(0.1)
        mailbox.nothing_in(1.0)
        closed_in = time.perf_counter()
    finally:
        handle_grip.close()

    change = mailbox.following()
    arrived_at = time.perf_counter()
    assert change.names == ("grande.bin",)
    assert change.n_total == 1
    assert arrived_at >= closed_in
    assert change.is_finished, "se espero a que se cerrara: esta terminado"


def test_permanently_retained_file_eventually_notifies(tmp_path: Path, watch: Starter) -> None:
    mailbox = Mailbox()
    watch(tmp_path, mailbox, window_s=0.3, stable_s=0.3)

    destination = tmp_path / "registro.log"
    handle_grip = open(destination, "wb")  # noqa: SIM115
    try:
        handle_grip.write(b"z" * 1000)
        handle_grip.flush()
        change = mailbox.following()
        assert change.names == ("registro.log",)
        assert not change.is_finished, "se aviso por politica, no porque acabara"
    finally:
        handle_grip.close()


def test_is_not_recursive_but_notifies_on_subfolder(tmp_path: Path, watch: Starter) -> None:
    mailbox = Mailbox()
    watch(tmp_path, mailbox, window_s=0.25, stable_s=0.05)

    (tmp_path / "sub").mkdir()
    change = mailbox.following()
    assert change.names == ("sub",)
    assert change.n_total == 1

    write(tmp_path / "sub" / "dentro.txt")
    mailbox.nothing_in(1.5)


def test_non_ascii_names_travel_integers(tmp_path: Path, watch: Starter) -> None:
    mailbox = Mailbox()
    watch(tmp_path, mailbox, window_s=0.25, stable_s=0.05)

    write(tmp_path / "ñandú_日本.txt")

    change = mailbox.following()
    assert change.names == ("ñandú_日本.txt",)


def test_buffer_overflow_triggers_a_reflow(tmp_path: Path, watch: Starter) -> None:
    mailbox = Mailbox()
    watch(tmp_path, mailbox, window_s=0.3, stable_s=0.05, buffer_size=16)

    for i in range(50):
        write(tmp_path / f"f{i:03d}.txt")

    total = 0
    reasons: set[str] = set()
    boundary_limit = time.monotonic() + 15.0
    while total < 50 and time.monotonic() < boundary_limit:
        change = mailbox.following()
        reasons.add(change.reason)
        total += change.n_total
    assert total == 50, "el diff del rebarrido tiene que contar los 50"
    assert reasons == {"rebarrido"}


def test_deleted_folder_notifies_and_thread_ends(tmp_path: Path, watch: Starter) -> None:
    folder = tmp_path / "vigilada"
    folder.mkdir()
    mailbox = Mailbox()
    watcher = watch(folder, mailbox, window_s=0.2, stable_s=0.05, heartbeat_s=0.2)

    os.rmdir(folder)

    change = mailbox.following()
    assert change == FolderChange(str(folder), (), 0, "la carpeta ya no está")
    wait_death(watcher)
    assert not watcher.alive


def test_renamed_folder_notifies_and_thread_ends(tmp_path: Path, watch: Starter) -> None:
    folder = tmp_path / "vigilada"
    folder.mkdir()
    mailbox = Mailbox()
    watcher = watch(folder, mailbox, window_s=0.2, stable_s=0.05, heartbeat_s=0.2)

    os.rename(folder, tmp_path / "other_name")

    change = mailbox.following()
    assert change.reason == "la carpeta ya no está"
    assert change.folder_path == str(folder)
    wait_death(watcher)
    assert not watcher.alive


def test_a_cloud_file_cannot_be_opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, watch: Starter) -> None:
    target = os.path.normcase(str(tmp_path / "nube.bin"))
    openings: list[str] = []
    create_real = folders._create_file
    real_attributes = folders._attributes

    def spy_create(path: str, *rest: int) -> int:
        openings.append(os.path.normcase(path))
        return create_real(path, *rest)

    def fake_attributes(path: str) -> int:
        if os.path.normcase(path) == target:
            return folders.FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS | 0x20
        return real_attributes(path)

    monkeypatch.setattr(folders, "_create_file", spy_create)
    monkeypatch.setattr(folders, "_attributes", fake_attributes)

    mailbox = Mailbox()
    watch(tmp_path, mailbox, window_s=0.25, stable_s=0.05)
    (tmp_path / "nube.bin").write_bytes(b"n" * 64)

    change = mailbox.following()
    assert change.names == ("nube.bin",)
    assert target not in openings, "se abrio un fichero de la nube: eso lo descarga"
    assert os.path.normcase(str(tmp_path)) in openings, "el espia no llego a usarse"


def test_default_hour_top_is_thirty(tmp_path: Path) -> None:
    assert FolderWatcher(str(tmp_path), lambda _change: None).per_hour_limit == 30


def test_hour_top_silences_watch(tmp_path: Path, watch: Starter) -> None:
    mailbox = Mailbox()
    watcher = watch(tmp_path, mailbox, window_s=0.15, stable_s=0.02, per_hour_limit=3)

    for i in range(3):
        write(tmp_path / f"f{i}.txt")
        assert mailbox.following().names == (f"f{i}.txt",)
    assert not watcher.silenced

    write(tmp_path / "f3.txt")
    last = mailbox.following()
    assert last == FolderChange(str(tmp_path), (), 0, "silenciada")
    assert watcher.silenced
    write(tmp_path / "f4.txt")
    mailbox.nothing_in(2.0)


def _process_handles() -> int:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.argtypes = []
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.GetProcessHandleCount.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.GetProcessHandleCount.restype = wintypes.BOOL
    how_many = wintypes.DWORD(0)
    k32.GetProcessHandleCount(k32.GetCurrentProcess(), ctypes.byref(how_many))
    return int(how_many.value)


def test_stop_with_pending_read_returns_immediately(tmp_path: Path) -> None:
    mailbox = Mailbox()
    watcher = FolderWatcher(str(tmp_path), mailbox)
    before = _process_handles()
    watcher.start_up()
    assert watcher.alive

    beginning = time.monotonic()
    watcher.stop()
    lateness = time.monotonic() - beginning

    assert lateness < 1.0, f"detener() tardo {lateness:.2f} s"
    assert not watcher.alive
    assert not [h for h in threading.enumerate() if h.name == f"vigilante:{tmp_path}"]
    assert abs(_process_handles() - before) <= 1


def test_start_and_stop_twice_do_nothing(tmp_path: Path) -> None:
    mailbox = Mailbox()
    watcher = FolderWatcher(str(tmp_path), mailbox, window_s=0.2, stable_s=0.05)
    try:
        watcher.start_up()
        watcher.start_up()
        live_items = [h for h in threading.enumerate() if h.name == f"vigilante:{tmp_path}"]
        assert len(live_items) == 1
    finally:
        watcher.stop()
        watcher.stop()
    assert not watcher.alive


def test_no_notifications_after_stopping(tmp_path: Path) -> None:
    mailbox = Mailbox()
    watcher = FolderWatcher(str(tmp_path), mailbox, window_s=0.2, stable_s=0.02)
    watcher.start_up()
    write(tmp_path / "antes.txt")
    watcher.stop()

    mailbox.closed = True
    for i in range(20):
        write(tmp_path / f"despues{i}.txt")
    time.sleep(0.6)

    assert mailbox.after_close == []


OTHER_PROCESS_SCRIPT = (
    "import os, sys\n"
    "destination = sys.argv[1]\n"
    "for i in range(3):\n"
    "    with open(os.path.join(destination, 'otro%d.txt' % i), 'w') as f:\n"
    "        f.write('x')\n"
)


def test_view_the_files_written_by_another_process(tmp_path: Path, watch: Starter) -> None:
    mailbox = Mailbox()
    watch(tmp_path, mailbox, window_s=0.4, stable_s=0.05)

    subprocess.run(
        [sys.executable, "-c", OTHER_PROCESS_SCRIPT, str(tmp_path)],
        check=True,
        timeout=60,
        capture_output=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )

    change = mailbox.following()
    assert change.n_total == 3
    assert set(change.names) == {"otro0.txt", "otro1.txt", "otro2.txt"}


def test_a_consumer_that_blows_up_does_not_kill_the_watch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    account = {"puestas": 0, "completadas": 0}
    folder_handles: list[int] = []
    pending_on_close: list[int] = []
    create_real = folders._create_file
    read_real = folders._read_changes
    real_result = folders._result
    close_real = folders._close

    def spy_create(path: str, *rest: int) -> int:
        handle_grip = create_real(path, *rest)
        if os.path.normcase(path) == os.path.normcase(str(tmp_path)):
            folder_handles.append(handle_grip)
        return handle_grip

    def spy_read(handle_grip: int, buffer: object, size: int, ov: object, *, recursive: bool) -> bool:
        setting = read_real(handle_grip, buffer, size, ov, recursive=recursive)  # type: ignore[arg-type]
        if setting:
            account["puestas"] += 1
        return setting

    def spy_result(handle_grip: int, ov: object, *, wait_for: bool = False) -> tuple[bool, int, int]:
        account["completadas"] += 1
        return real_result(handle_grip, ov, wait_for=wait_for)  # type: ignore[arg-type]

    def spy_close(handle_grip: int) -> None:
        if handle_grip in folder_handles:
            pending_on_close.append(account["puestas"] - account["completadas"])
        close_real(handle_grip)

    monkeypatch.setattr(folders, "_create_file", spy_create)
    monkeypatch.setattr(folders, "_read_changes", spy_read)
    monkeypatch.setattr(folders, "_result", spy_result)
    monkeypatch.setattr(folders, "_close", spy_close)

    seen: list[FolderChange] = []
    reached = threading.Event()

    def broken_consumer(change: FolderChange) -> None:
        seen.append(change)
        reached.set()
        raise RuntimeError("el consumidor se rompio")

    watcher = FolderWatcher(str(tmp_path), broken_consumer, window_s=0.2, stable_s=0.02)
    try:
        watcher.start_up()
        write(tmp_path / "primero.txt")
        assert reached.wait(DEADLINE), "no llego el primer aviso"
        assert watcher.alive, "la excepcion del consumidor mato la vigilancia"

        reached.clear()
        write(tmp_path / "segundo.txt")
        assert reached.wait(DEADLINE), "tras la excepcion la vigilancia dejo de avisar"
        assert watcher.alive
    finally:
        watcher.stop()

    assert seen[0].names == ("primero.txt",)
    assert any("segundo.txt" in change.names for change in seen)
    assert not watcher.alive
    assert pending_on_close == [0], "se cerro el handle con una lectura todavia en vuelo"


def test_on_mute_cancels_remaining_live_reading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wait_times: list[int] = []
    cancellations: list[int] = []
    real_result = folders._result
    cancel_real = folders._cancel

    def spy_result(handle_grip: int, ov: object, *, wait_for: bool = False) -> tuple[bool, int, int]:
        if wait_for:
            wait_times.append(handle_grip)
        return real_result(handle_grip, ov, wait_for=wait_for)  # type: ignore[arg-type]

    def spy_cancel(handle_grip: int) -> None:
        cancellations.append(handle_grip)
        cancel_real(handle_grip)

    monkeypatch.setattr(folders, "_result", spy_result)
    monkeypatch.setattr(folders, "_cancel", spy_cancel)

    mailbox = Mailbox()
    watcher = FolderWatcher(str(tmp_path), mailbox, window_s=0.15, stable_s=0.02, per_hour_limit=1)
    watcher.start_up()
    try:
        write(tmp_path / "uno.txt")
        assert mailbox.following().names == ("uno.txt",)
        write(tmp_path / "dos.txt")
        assert mailbox.following().reason == "silenciada"
        wait_death(watcher)
    finally:
        watcher.stop()

    assert not watcher.alive
    assert len(wait_times) == 1, f"esperas tras cancelar: {len(wait_times)} (tiene que ser 1)"
    assert cancellations == wait_times, "se solto el bufer sin cancelar antes"


BROKEN_CONSUMER_SCRIPT = """
import os, sys, threading
from proyecto_y.events.folders import FolderWatcher

root = sys.argv[1]
reached = threading.Event()


def breaks(change):
    reached.set()
    raise RuntimeError('el consumidor se rompio')


for i in range(15):
    folder = os.path.join(root, 'ciclo%02d' % i)
    os.mkdir(folder)
    watcher = FolderWatcher(folder, breaks, window_s=0.15, stable_s=0.02, heartbeat_s=0.2)
    watcher.start_up()
    for round_ in (0, 1):
        reached.clear()
        with open(os.path.join(folder, 'f%d.txt' % round_), 'w') as f:
            f.write('x')
        if not reached.wait(10.0):
            sys.exit(2)
    watcher.stop()
sys.exit(0)
"""


def test_fifteen_cycles_with_a_broken_consumer_do_not_crash_process(tmp_path: Path) -> None:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(folders.__file__).parents[2])
    finished = subprocess.run(
        [sys.executable, "-c", BROKEN_CONSUMER_SCRIPT, str(tmp_path)],
        timeout=300,
        capture_output=True,
        env=environment,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    assert finished.returncode == 0, (
        f"el proceso murio con {finished.returncode} "
        f"(3221225477 = 0xC0000005, violacion de acceso): {finished.stderr.decode(errors='replace')}"
    )


ADDED = 1


def _entry(action: int, name: str, *, following: int = 0, length: int | None = None) -> bytes:
    raw_value = name.encode("utf-16-le")
    return b"".join(
        (
            following.to_bytes(4, "little"),
            action.to_bytes(4, "little"),
            (len(raw_value) if length is None else length).to_bytes(4, "little"),
            raw_value,
        )
    )


def test_decoder_reads_two_chained_inputs() -> None:
    batch = _entry(ADDED, "uno.txt", following=12 + 14) + _entry(folders.FILE_ACTION_REMOVED, "dos.txt")
    assert folders._entries(batch, recursive=False) == [
        (ADDED, "uno.txt"),
        (folders.FILE_ACTION_REMOVED, "dos.txt"),
    ]


def test_decoder_does_not_exit_buffer() -> None:
    batch = _entry(ADDED, "bueno.txt", following=12 + 18) + _entry(ADDED, "malo.txt", length=4000)
    assert folders._entries(batch, recursive=False) == [(ADDED, "bueno.txt")]


def test_decoder_rejects_odd_length() -> None:
    assert folders._entries(_entry(ADDED, "impar.txt", length=17), recursive=False) == []


def test_decoder_discards_names_with_separator() -> None:
    parts = (
        _entry(ADDED, "..\\fuera.txt", following=12 + 24),
        _entry(ADDED, "sub\\evil.tmp", following=12 + 24),
        _entry(ADDED, "sub/otro.txt", following=12 + 24),
        _entry(ADDED, "limpio.txt"),
    )
    assert folders._entries(b"".join(parts), recursive=False) == [(ADDED, "limpio.txt")]


def test_rename_to_temporary_notifies_as_a_trip(tmp_path: Path, watch: Starter) -> None:
    write(tmp_path / "informe.pdf")
    write(tmp_path / "borrado.pdf")
    mailbox = Mailbox()
    watch(tmp_path, mailbox, window_s=0.3, stable_s=0.05)

    os.replace(tmp_path / "informe.pdf", tmp_path / "informe.pdf.tmp")
    os.remove(tmp_path / "borrado.pdf")

    change = mailbox.following()
    assert set(change.names) == {"informe.pdf", "borrado.pdf"}
    assert change.n_total == 2


def test_a_drip_without_a_pause_does_not_keep_the_window_open_forever(tmp_path: Path, watch: Starter) -> None:
    mailbox = Mailbox()
    watch(tmp_path, mailbox, window_s=0.25, stable_s=0.02)

    halt = threading.Event()

    def drip() -> None:
        for i in range(80):
            write(tmp_path / f"g{i:02d}.txt")
            if halt.wait(0.1):
                return

    writer = threading.Thread(target=drip, name="goteo", daemon=True)
    writer.start()
    try:
        first = mailbox.following()
        assert writer.is_alive(), "la ventana solo se cerro cuando paro el goteo"
        second = mailbox.following()
    finally:
        halt.set()
        writer.join(5.0)

    assert first.n_total >= 1 and second.n_total >= 1


def test_start_waits_until_first_read_is_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings: list[bool] = []
    read_real = folders._read_changes

    def read_slowly(handle_grip: int, buffer: object, size: int, ov: object, *, recursive: bool) -> bool:
        if not settings:
            time.sleep(0.5)
        setting = read_real(handle_grip, buffer, size, ov, recursive=recursive)  # type: ignore[arg-type]
        settings.append(setting)
        return setting

    monkeypatch.setattr(folders, "_read_changes", read_slowly)

    mailbox = Mailbox()
    watcher = FolderWatcher(str(tmp_path), mailbox, window_s=0.2, stable_s=0.02)
    try:
        beginning = time.monotonic()
        watcher.start_up()
        lateness = time.monotonic() - beginning

        assert settings, "arrancar() volvio sin ninguna lectura puesta"
        assert lateness >= 0.4, f"arrancar() volvio en {lateness:.2f} s, antes de la lectura"
        write(tmp_path / "justo_despues.txt")
        assert mailbox.following().names == ("justo_despues.txt",)
    finally:
        watcher.stop()


def test_a_ready_notice_is_not_delivered_just_on_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inside = threading.Event()
    real_fingerprints = folders._fingerprints
    mailbox = Mailbox()
    watcher = FolderWatcher(str(tmp_path), mailbox, window_s=0.2, stable_s=0.02)

    def waiting_fingerprints(paths: object) -> dict[str, tuple[int, int]]:
        inside.set()
        watcher._halt.wait(5.0)
        return real_fingerprints(paths)  # type: ignore[arg-type]

    monkeypatch.setattr(folders, "_fingerprints", waiting_fingerprints)
    watcher.start_up()
    try:
        write(tmp_path / "justo.txt")
        assert inside.wait(DEADLINE), "el aviso no llego a cocinarse"
        mailbox.closed = True
    finally:
        watcher.stop()

    assert mailbox.after_close == [], "se entrego un aviso despues de detener()"
    mailbox.nothing_in(0.5)


def test_starting_after_stopping_is_an_error(tmp_path: Path) -> None:
    watcher = FolderWatcher(str(tmp_path), Mailbox())
    watcher.stop()

    with pytest.raises(RuntimeError, match="ya detenido"):
        watcher.start_up()
    assert not watcher.alive


def test_if_windows_does_not_emit_start_event_it_says(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(folders, "_create_event", lambda: folders.NO_HANDLE)

    watcher = FolderWatcher(str(tmp_path), Mailbox())
    try:
        with pytest.raises(OSError, match="no se pudo crear el evento"):
            watcher.start_up()
    finally:
        watcher.stop()
    assert not watcher.alive


def test_the_rerun_after_a_batch_only_counts_the_new(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, watch: Starter
) -> None:
    overflow = threading.Event()
    real_result = folders._result

    def result_that_overflows(handle_grip: int, ov: object, *, wait_for: bool = False) -> tuple[bool, int, int]:
        ok, how_many, error = real_result(handle_grip, ov, wait_for=wait_for)  # type: ignore[arg-type]
        if ok and not wait_for and overflow.is_set():
            return True, 0, 0
        return ok, how_many, error

    monkeypatch.setattr(folders, "_result", result_that_overflows)

    mailbox = Mailbox()
    watch(tmp_path, mailbox, window_s=0.3, stable_s=0.02)
    for i in range(3):
        write(tmp_path / f"viejo{i}.txt")
    first = mailbox.following()
    assert first.n_total == 3 and first.reason == ""

    overflow.set()
    for i in range(10):
        write(tmp_path / f"nuevo{i}.txt")

    total = 0
    reasons: set[str] = set()
    boundary_limit = time.monotonic() + 15.0
    while total < 10 and time.monotonic() < boundary_limit:
        change = mailbox.following()
        reasons.add(change.reason)
        total += change.n_total
    assert total == 10, "el rebarrido volvio a contar lo que el lote ya habia contado"
    assert reasons == {"rebarrido"}


def test_top_cannot_silence_that_the_folder_gone(tmp_path: Path) -> None:
    received_items: list[FolderChange] = []
    watcher = FolderWatcher(str(tmp_path), received_items.append, per_hour_limit=1)

    watcher._emit(FolderChange(str(tmp_path), ("a.txt",), 1))
    watcher._emit(FolderChange(str(tmp_path), ("b.txt",), 1))
    watcher._emit(FolderChange(str(tmp_path), ("c.txt",), 1))
    watcher._notify_gone()

    assert [change.reason for change in received_items] == ["", "silenciada", "la carpeta ya no está"]
    assert watcher.silenced


def test_the_finished_does_not_follow_a_planted_link(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    flags: list[int] = []
    create_real = folders._create_file

    def spy_create(path: str, access: int, sharing: int, provision: int, flag: int) -> int:
        flags.append(flag)
        return create_real(path, access, sharing, provision, flag)

    monkeypatch.setattr(folders, "_create_file", spy_create)
    file = tmp_path / "acabado.txt"
    write(file)

    assert folders._accessible(str(file))
    assert flags, "no se llego a abrir nada"
    assert all(flag & folders.FILE_FLAG_OPEN_REPARSE_POINT for flag in flags)


def test_after_last_open_attempt_no_one_is_waited_for(tmp_path: Path) -> None:
    wait_times: list[float | None] = []

    class CountingUp(threading.Event):
        def wait(self, timeout: float | None = None) -> bool:
            wait_times.append(timeout)
            return False

    destination = tmp_path / "retenido.log"
    write(destination)
    watcher = FolderWatcher(str(tmp_path), Mailbox(), stable_s=0.04)
    watcher._halt = CountingUp()

    handle_grip = open(destination, "wb")  # noqa: SIM115
    try:
        is_finished = watcher._wait_until_finished(["retenido.log"])
    finally:
        handle_grip.close()

    assert not is_finished, "no se pudo abrir en exclusiva: el aviso sale sin terminar"
    long = [wait_time for wait_time in wait_times if wait_time and wait_time >= folders.INITIAL_WAIT_S]
    assert long == [0.1, 0.2, 0.4, 0.4], f"esperas entre intentos: {long}"


def test_a_path_with_empty_handle_is_not_a_rename(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_path = folders._handle_path
    times = {"n": 0}

    def silent_path(handle_grip: int) -> str:
        times["n"] += 1
        return real_path(handle_grip) if times["n"] == 1 else ""

    monkeypatch.setattr(folders, "_handle_path", silent_path)

    mailbox = Mailbox()
    watcher = FolderWatcher(str(tmp_path), mailbox, window_s=0.2, stable_s=0.02, heartbeat_s=0.1)
    watcher.start_up()
    try:
        time.sleep(0.5)
        assert watcher.alive, "un fallo al preguntar la ruta dio la carpeta por ida"
        write(tmp_path / "sigo_aqui.txt")
        assert mailbox.following().names == ("sigo_aqui.txt",)
        assert times["n"] > 2, "la costura no llego a usarse"
    finally:
        watcher.stop()


def test_a_folder_that_is_not_allowed_to_open_is_not_given_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def create_denied(path: str, *rest: int) -> int:
        ctypes.set_last_error(folders.ERROR_ACCESS_DENIED)
        return folders.NO_HANDLE

    monkeypatch.setattr(folders, "_create_file", create_denied)

    mailbox = Mailbox()
    watcher = FolderWatcher(str(tmp_path), mailbox, heartbeat_s=0.1)
    watcher.start_up()
    try:
        change = mailbox.following()
    finally:
        watcher.stop()
    assert change.reason == "no se pudo vigilar: 5"
    assert tmp_path.is_dir()


def collect_until(mailbox: Mailbox, name: str, deadline: float = 12.0) -> set[str]:
    seen: set[str] = set()
    boundary_limit = time.monotonic() + deadline
    while name not in seen and time.monotonic() < boundary_limit:
        seen |= set(mailbox.following(deadline).names)
    return seen


def test_recursive_delivers_subfolder_file(tmp_path: Path, watch: Starter) -> None:
    (tmp_path / "sub").mkdir()
    mailbox = Mailbox()
    watch(tmp_path, mailbox, recursive=True, window_s=0.25, stable_s=0.05)

    write(tmp_path / "sub" / "dentro.txt")

    change = mailbox.following()
    assert change.folder_path == str(tmp_path)
    assert change.reason == ""
    assert "sub\\dentro.txt" in change.names
    assert set(change.names) <= {"sub", "sub\\dentro.txt"}


def test_the_default_remains_non_recursive(tmp_path: Path) -> None:
    assert FolderWatcher(str(tmp_path), Mailbox()).recursive is False


def test_a_new_subfolder_is_watched_without_another_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, watch: Starter
) -> None:
    directories: list[str] = []
    create_real = folders._create_file

    def spy_create(path: str, access: int, sharing: int, provision: int, flags: int) -> int:
        if flags & folders.FILE_FLAG_BACKUP_SEMANTICS:
            directories.append(os.path.normcase(path))
        return create_real(path, access, sharing, provision, flags)

    monkeypatch.setattr(folders, "_create_file", spy_create)

    mailbox = Mailbox()
    watch(tmp_path, mailbox, recursive=True, window_s=0.25, stable_s=0.05)

    (tmp_path / "nueva").mkdir()
    write(tmp_path / "nueva" / "dentro.txt")

    seen = collect_until(mailbox, "nueva\\dentro.txt")
    assert "nueva\\dentro.txt" in seen
    assert directories == [os.path.normcase(str(tmp_path))], "un handle por carpeta, no mas"


def test_a_crdownload_of_a_subfolder_does_not_count(tmp_path: Path, watch: Starter) -> None:
    (tmp_path / "sub").mkdir()
    mailbox = Mailbox()
    watch(tmp_path, mailbox, recursive=True, window_s=0.35, stable_s=0.05)

    partial = tmp_path / "sub" / "peli.mp4.crdownload"
    partial.write_bytes(b"y" * 300_000)
    write(tmp_path / "sub" / "~$informe.docx")
    os.replace(partial, tmp_path / "sub" / "peli.mp4")

    names = collect_until(mailbox, "sub\\peli.mp4")
    assert "sub\\peli.mp4" in names
    assert not [n for n in names if ".crdownload" in n or "~$" in n], names


def test_a_cloud_file_in_a_subfolder_cannot_be_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, watch: Starter
) -> None:
    (tmp_path / "sub").mkdir()
    target = os.path.normcase(str(tmp_path / "sub" / "nube.bin"))
    openings: list[str] = []
    create_real = folders._create_file
    real_attributes = folders._attributes

    def spy_create(path: str, *rest: int) -> int:
        openings.append(os.path.normcase(path))
        return create_real(path, *rest)

    def fake_attributes(path: str) -> int:
        if os.path.normcase(path) == target:
            return folders.FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS | 0x20
        return real_attributes(path)

    monkeypatch.setattr(folders, "_create_file", spy_create)
    monkeypatch.setattr(folders, "_attributes", fake_attributes)

    mailbox = Mailbox()
    watch(tmp_path, mailbox, recursive=True, window_s=0.25, stable_s=0.05)
    (tmp_path / "sub" / "nube.bin").write_bytes(b"n" * 64)

    change = mailbox.following()
    assert change.names == ("sub\\nube.bin",)
    assert target not in openings, "se abrio un fichero de la nube: eso lo descarga"
    assert os.path.normcase(str(tmp_path)) in openings, "el espia no llego a usarse"


def test_recursive_overflow_counts_the_subfolders(tmp_path: Path, watch: Starter) -> None:
    (tmp_path / "sub").mkdir()
    mailbox = Mailbox()
    watch(tmp_path, mailbox, recursive=True, window_s=0.3, stable_s=0.05, buffer_size=16)

    for i in range(30):
        write(tmp_path / "sub" / f"f{i:03d}.txt")

    total = 0
    seen: set[str] = set()
    reasons: set[str] = set()
    boundary_limit = time.monotonic() + 15.0
    while total < 30 and time.monotonic() < boundary_limit:
        change = mailbox.following()
        reasons.add(change.reason)
        seen |= set(change.names)
        total += change.n_total
    assert total == 30, "el diff del rebarrido tiene que contar los 30"
    assert reasons == {folders.RESWEEP_REASON}
    assert all(n.startswith("sub\\") for n in seen), seen


def test_the_recursive_snapshot_does_not_drop_via_a_link(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    write(tmp_path / "real" / "dentro.txt")
    link = tmp_path / "link"
    done = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(tmp_path / "real")],
        capture_output=True,
        timeout=60,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    if done.returncode != 0 or not link.exists():  # pragma: no cover
        pytest.skip("este Windows no deja crear junctions")

    watcher = FolderWatcher(str(tmp_path), Mailbox(), recursive=True)

    assert watcher._sweep() == frozenset({"real", "real\\dentro.txt", "link"})


def test_decoder_passes_subfolder_only_if_recursive() -> None:
    batch = _entry(ADDED, "sub\\dentro.txt", following=12 + 28) + _entry(ADDED, "limpio.txt")
    assert folders._entries(batch, recursive=False) == [(ADDED, "limpio.txt")]
    assert folders._entries(batch, recursive=True) == [
        (ADDED, "sub\\dentro.txt"),
        (ADDED, "limpio.txt"),
    ]


@pytest.mark.parametrize("name", ["sub\\dentro.txt", "a\\b\\c\\hondo.md", "suelto.txt", "sub/con_barra.txt"])
def test_an_internal_path_is_valid_in_recursive_mode(name: str) -> None:
    assert folders._valid_name(name, recursive=True)


@pytest.mark.parametrize(
    "name",
    [
        "",
        "..\\fuera.txt",
        "sub\\..\\..\\fuera.txt",
        "\\desde_la_raiz.txt",
        "sub\\\\doble.txt",
        "C:\\otra_unidad.txt",
        "fichero.txt:flujo",
        ".\\aqui.txt",
    ],
)
def test_what_is_not_internal_path_is_also_thrown_in_recursive(name: str) -> None:
    assert not folders._valid_name(name, recursive=True)
    assert not folders._valid_name(name, recursive=False)


@pytest.mark.parametrize("name", ["sub\\~$informe.docx", "a\\b\\peli.crdownload", "sub/.~lock.notas.odt#"])
def test_denylist_checks_stylesheet_of_path(name: str) -> None:
    assert folders._is_temporary(name)


def test_the_sheet_of_name_without_folder_is_the_name() -> None:
    assert folders._stylesheet("informe.pdf") == "informe.pdf"
    assert folders._stylesheet("sub\\hondo/informe.pdf") == "informe.pdf"


def test_a_subfolder_that_cannot_be_listed_does_not_crash_the_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "sub").mkdir()
    write(tmp_path / "sub" / "dentro.txt")
    write(tmp_path / "suelto.txt")
    real = os.scandir

    def hostile(path: str) -> object:
        if os.path.basename(str(path)) == "sub":
            raise PermissionError(13, "acceso denegado")
        return real(path)

    monkeypatch.setattr(os, "scandir", hostile)
    watcher = FolderWatcher(str(tmp_path), Mailbox(), recursive=True)

    assert watcher._sweep() == frozenset({"sub", "suelto.txt"})


def test_the_root_that_is_not_listed_if_it_takes_down_the_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def hostile(path: str) -> object:
        raise PermissionError(13, "acceso denegado")

    monkeypatch.setattr(os, "scandir", hostile)
    watcher = FolderWatcher(str(tmp_path), Mailbox(), recursive=True)

    assert watcher._sweep() is None


DEPTH = 2000


class _FalseEntry:
    def __init__(self, name: str, *, folder: bool) -> None:
        self.name = name
        self._folder = folder

    def is_dir(self, *, follow_symlinks: bool = True) -> bool:
        return self._folder

    def stat(self, *, follow_symlinks: bool = True) -> object:
        return SimpleNamespace(st_reparse_tag=0)


class _FakeListings:
    def __init__(self, entries: list[_FalseEntry]) -> None:
        self._entries = entries

    def __enter__(self) -> Iterator[_FalseEntry]:
        return iter(self._entries)

    def __exit__(self, *_: object) -> bool:
        return False


def test_the_recursive_snapshot_does_not_run_out_of_stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = str(tmp_path)

    def deep(path: str) -> _FakeListings:
        rest = str(path)[len(root) :].strip("\\")
        level = len(rest.split("\\")) if rest else 0
        if level >= DEPTH:
            return _FakeListings([_FalseEntry("fondo.txt", folder=False)])
        return _FakeListings([_FalseEntry("n", folder=True)])

    monkeypatch.setattr(os, "scandir", deep)
    watcher = FolderWatcher(root, Mailbox(), recursive=True)

    snapshot = watcher._sweep()

    assert snapshot is not None
    assert len(snapshot) == DEPTH + 1
    assert max(name.count("\\") for name in snapshot) == DEPTH


def _short(path: str) -> str:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetShortPathNameW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
    k32.GetShortPathNameW.restype = wintypes.DWORD
    buffer = ctypes.create_unicode_buffer(32768)
    return str(buffer.value) if k32.GetShortPathNameW(path, buffer, 32768) else ""


def test_the_long_path_undoes_the_short_graphic_of_ms_two(tmp_path: Path) -> None:
    long = tmp_path / "Carpeta De Nombre Muy Largo"
    long.mkdir()
    short = _short(str(long))
    if not short or short == str(long):  # pragma: no cover
        pytest.skip("este volumen no genera nombres 8.3")

    assert folders.long_path(short).endswith("\\Carpeta De Nombre Muy Largo")
    assert os.path.normcase(folders.long_path(short)) == os.path.normcase(str(long))


def test_the_long_path_of_what_is_no_longer_there_is_empty(tmp_path: Path) -> None:
    assert folders.long_path(str(tmp_path / "no_existe.txt")) == ""


@pytest.mark.parametrize(
    "name",
    ["~$a.docx", "x.tmp", "x.TMP", "peli.crdownload", "a.part", "a.partial", ".~lock.a.odt#", "a~"],
)
def test_denylist_recognizes_temporaries(name: str) -> None:
    assert folders._is_temporary(name)


@pytest.mark.parametrize("name", ["a.txt", "peli.mp4", "informe.tmpx", "~notas", "lock.odt"])
def test_the_denylist_lets_through_the_rest(name: str) -> None:
    assert not folders._is_temporary(name)


def _tapped(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _tapped(node.value)
        return f"{base}.{node.attr}" if base else ""
    return ""


def _kernel_32_alias(tree: ast.AST) -> set[str]:
    alias: set[str] = set()
    while True:
        new_items = set(alias)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            destination = _tapped(node.targets[0])
            origin = node.value
            points_to = (
                (_tapped(origin) in alias if _tapped(origin) else False)
                or _tapped(origin).endswith("windll.kernel32")
                or (isinstance(origin, ast.Call) and _tapped(origin.func).endswith("WinDLL"))
            )
            if destination and "." not in destination and points_to:
                new_items.add(destination)
        if new_items == alias:
            return alias
        alias = new_items


def _win32_functions_used() -> set[str]:
    tree = ast.parse(Path(folders.__file__).read_text(encoding="utf-8"))
    alias = _kernel_32_alias(tree)
    return {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute) and _tapped(node.value) in alias}


def test_discovery_sees_calls_via_alias() -> None:
    tree = ast.parse(
        "import ctypes\n"
        "_k32 = ctypes.WinDLL('kernel32', use_last_error=True)\n"
        "other = ctypes.windll.kernel32\n"
        "def f(x):\n"
        "    k = _k32\n"
        "    x.GetTickCount()\n"
        "    return k.Beep(1, 2), other.Sleep(1), _k32.GetLastError()\n"
    )
    alias = _kernel_32_alias(tree)
    assert alias == {"_k32", "other", "k"}
    used = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute) and _tapped(node.value) in alias}
    assert used == {"Beep", "Sleep", "GetLastError"}, "`x` no es kernel32"


def test_watch_never_reads_content_of_file() -> None:
    tree = ast.parse(Path(folders.__file__).read_text(encoding="utf-8"))
    verbs = {
        _tapped(node.func).rsplit(".", 1)[-1]
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _tapped(node.func)
    }
    forbidden = {"ReadFile", "ReadFileEx", "read", "read_text", "read_bytes", "open"}
    assert not verbs & forbidden, f"la vigilancia lee ficheros: {sorted(verbs & forbidden)}"


def test_every_win32_function_declares_its_argtypes() -> None:
    used = _win32_functions_used()
    assert len(used) >= 10, f"el descubrimiento por ast se quedo corto: {used}"
    without_declaring = sorted(name for name in used if getattr(folders._k32, name).argtypes is None)
    assert not without_declaring, f"funciones de Win32 sin argtypes: {without_declaring}"


def test_buffer_aligned_to_dword(tmp_path: Path) -> None:
    watcher = FolderWatcher(str(tmp_path), Mailbox(), buffer_size=4002)
    assert watcher.buffer_size % 4 == 0
    assert watcher.buffer_size <= 4002


def test_ready_says_yes_if_startup_returned_within_deadline_with_hung_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_real = folders._create_file

    def create_slow(path: str, *rest: int) -> int:
        time.sleep(0.8)
        return create_real(path, *rest)

    monkeypatch.setattr(folders, "STARTUP_DEADLINE_S", 0.2)
    monkeypatch.setattr(folders, "_create_file", create_slow)
    watcher = FolderWatcher(str(tmp_path), Mailbox())
    try:
        beginning = time.perf_counter()
        watcher.start_up()
        assert time.perf_counter() - beginning < 0.8, "arrancar() no volvio por el plazo"
        assert not watcher.ready
        assert watcher.alive
    finally:
        watcher.stop()

    wait_death(watcher)
    assert watcher.ready
    assert not watcher.alive
