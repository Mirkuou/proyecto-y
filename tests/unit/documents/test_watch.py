import ast
import asyncio
import contextlib
import ctypes
import inspect
import ntpath
import textwrap
import threading
from collections.abc import Callable
from ctypes import wintypes
from pathlib import Path

import pytest

from proyecto_y.config.documents import DocumentsConfig
from proyecto_y.documents import watch as watch_module
from proyecto_y.documents.watch import (
    GROUPING_DELAY_S,
    RETRIES,
    WHOLE_FOLDER,
    Watch,
)
from proyecto_y.events.folders import (
    GONE_REASON,
    RESWEEP_REASON,
    SILENCED_REASON,
    FolderChange,
    FolderWatcher,
)


class FakeWatcher:
    def __init__(self, path: str, on_event: object) -> None:
        self.path = path
        self.on_event = on_event
        self.started = 0
        self.stopped = 0
        self.ready = True
        self.failure: Exception | None = None
        self.threads: list[threading.Thread] = []
        self.lock: threading.Event | None = None
        self.on_stop: Callable[[], None] | None = None

    def start_up(self) -> None:
        self.started += 1
        if self.lock is not None:
            self.lock.wait(10.0)
        if self.failure is not None:
            raise self.failure

    def stop(self, deadline_s: float = 2.0) -> None:
        self.stopped += 1
        if self.on_stop is not None:
            self.on_stop()
        for thread in self.threads:
            thread.join(5.0)

    def notify(self, change: FolderChange) -> None:
        self.on_event(change)  # type: ignore[operator]

    def notify_from_another_thread(self, change: FolderChange) -> threading.Thread:
        thread = threading.Thread(target=self.on_event, args=(change,), name="vigilante:falso")
        self.threads.append(thread)
        thread.start()
        return thread


class Factory:
    def __init__(self) -> None:
        self.created: dict[str, FakeWatcher] = {}
        self.failure: Exception | None = None
        self.ready = True
        self.lock: threading.Event | None = None

    def __call__(self, path: str, on_event: object) -> FakeWatcher:
        watcher = FakeWatcher(path, on_event)
        watcher.failure = self.failure
        watcher.ready = self.ready
        watcher.lock = self.lock
        self.created[path] = watcher
        return watcher


class FakeGuardian:
    REASON = "no lo permite el doble"

    def __init__(self, *granted_folders: Path) -> None:
        self.granted_folders = {str(folder) for folder in granted_folders}
        self.questions: list[str] = []

    def reason_not_to_sweep(self, raw_text: str) -> str:
        self.questions.append(raw_text)
        return "" if raw_text in self.granted_folders else self.REASON

    def reason_not_to_read(self, raw_text: str) -> str:
        return self.reason_not_to_sweep(raw_text)


class FakeClock:
    def __init__(self) -> None:
        self.wait_times: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.wait_times.append(seconds)
        await asyncio.sleep(0)


class Indexer:
    def __init__(self, *, requeue: int = 0, bursts: bool = False) -> None:
        self.calls: list[tuple[Path, str]] = []
        self.threads: list[str] = []
        self.requeue = requeue
        self.bursts = bursts
        self.gate: asyncio.Event | None = None
        self.cancelled = False
        self.cancel_delay = 0
        self.inside = 0
        self.at_once = 0

    async def __call__(self, folder: Path, path: str) -> bool:
        self.calls.append((folder, path))
        self.threads.append(threading.current_thread().name)
        self.inside += 1
        self.at_once = max(self.at_once, self.inside)
        try:
            if self.gate is not None:
                await self.gate.wait()
            else:
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            self.cancelled = True
            for _ in range(self.cancel_delay):
                await asyncio.sleep(0)
            raise
        finally:
            self.inside -= 1
        if self.bursts:
            raise RuntimeError("la base no responde")
        if self.requeue > 0:
            self.requeue -= 1
            return True
        return False


@pytest.fixture
def factory(monkeypatch: pytest.MonkeyPatch) -> Factory:
    done_item = Factory()
    monkeypatch.setattr(watch_module, "_open_watcher", done_item)
    return done_item


async def let_run(times: int = 50) -> None:
    for _ in range(times):
        await asyncio.sleep(0)


def change(folder: Path, *names: str, reason: str = "", n_total: int | None = None):
    return FolderChange(str(folder), names, len(names) if n_total is None else n_total, reason)


def mount(
    factory: Factory,
    folders: tuple[Path, ...],
    granted_folders: tuple[Path, ...],
    indexer: Indexer,
    clock: FakeClock,
) -> Watch:
    return Watch(
        DocumentsConfig(folders=folders),
        FakeGuardian(*granted_folders),
        indexer,
        clock=clock,
    )


async def test_a_watcher_for_granted_folder_and_none_for_the_others(tmp_path: Path, factory: Factory) -> None:
    good, bad = tmp_path / "si", tmp_path / "no"
    watch = mount(factory, (good, bad), (good,), Indexer(), FakeClock())

    await watch.start_up()
    try:
        assert watch.watched_items == (good,)
        assert set(factory.created) == {str(good)}
        assert factory.created[str(good)].started == 1
    finally:
        await watch.close()


async def test_starting_twice_does_not_open_two_watchers(tmp_path: Path, factory: Factory) -> None:
    watch = mount(factory, (tmp_path,), (tmp_path,), Indexer(), FakeClock())

    await watch.start_up()
    await watch.start_up()
    try:
        assert factory.created[str(tmp_path)].started == 1
    finally:
        await watch.close()


async def test_a_folder_that_windows_does_not_allow_watching_is_logged_and_remains_unwatched(
    tmp_path: Path, factory: Factory
) -> None:
    factory.failure = OSError("no se pudo crear el evento de la vigilancia: 8")
    watch = mount(factory, (tmp_path,), (tmp_path,), Indexer(), FakeClock())

    await watch.start_up()
    try:
        assert watch.watched_items == ()
        assert len(watch.failures) == 1
        assert "no se pudo vigilar" in watch.failures[0]
    finally:
        await watch.close()


async def test_a_watcher_that_does_not_start_on_time_becomes_loose(tmp_path: Path, factory: Factory) -> None:
    factory.ready = False
    watch = mount(factory, (tmp_path,), (tmp_path,), Indexer(), FakeClock())

    await watch.start_up()
    try:
        assert watch.watched_items == ()
        assert factory.created[str(tmp_path)].stopped == 1
        assert "no arrancó a tiempo" in watch.failures[0]
    finally:
        await watch.close()


def test_truth_watcher_opens_in_recursive_mode(tmp_path: Path) -> None:
    watcher = watch_module._open_watcher(str(tmp_path), lambda _change: None)
    try:
        assert isinstance(watcher, FolderWatcher)
        assert watcher.recursive is True
    finally:
        watcher.stop()


async def test_two_consecutive_changes_to_the_same_file_index_once(tmp_path: Path, factory: Factory) -> None:
    indexer, clock = Indexer(), FakeClock()
    watch = mount(factory, (tmp_path,), (tmp_path,), indexer, clock)
    await watch.start_up()
    watcher = factory.created[str(tmp_path)]

    watcher.notify(change(tmp_path, "informe.pdf"))
    watcher.notify(change(tmp_path, "informe.pdf"))
    await let_run()

    assert indexer.calls == [(tmp_path, "informe.pdf")]
    assert clock.wait_times == [GROUPING_DELAY_S]
    await watch.close()


async def test_aggregation_delay_is_two_seconds(tmp_path: Path, factory: Factory) -> None:
    assert GROUPING_DELAY_S == 2.0
    indexer, clock = Indexer(), FakeClock()
    watch = mount(factory, (tmp_path,), (tmp_path,), indexer, clock)
    await watch.start_up()

    factory.created[str(tmp_path)].notify(change(tmp_path, "a.md"))
    assert indexer.calls == [], "no se indexa antes de que pase el retraso"
    await let_run()

    assert clock.wait_times == [2.0]
    assert indexer.calls == [(tmp_path, "a.md")]
    await watch.close()


async def test_what_arrives_during_the_delay_enters_the_same_batch(tmp_path: Path, factory: Factory) -> None:
    indexer, clock = Indexer(), FakeClock()
    watch = mount(factory, (tmp_path,), (tmp_path,), indexer, clock)
    await watch.start_up()
    watcher = factory.created[str(tmp_path)]

    watcher.notify(change(tmp_path, "uno.md"))
    watcher.notify(change(tmp_path, "dos.md", "tres.md"))
    await let_run()

    assert [path for _folder, path in indexer.calls] == ["uno.md", "dos.md", "tres.md"]
    assert clock.wait_times == [GROUPING_DELAY_S], "una sola ventana, no tres"
    await watch.close()


async def test_the_windows_inverted_bar_is_normalized(tmp_path: Path, factory: Factory) -> None:
    indexer = Indexer()
    watch = mount(factory, (tmp_path,), (tmp_path,), indexer, FakeClock())
    await watch.start_up()
    watcher = factory.created[str(tmp_path)]

    watcher.notify(change(tmp_path, "sub\\informe.pdf"))
    watcher.notify(change(tmp_path, "sub/informe.pdf"))
    await let_run()

    assert indexer.calls == [(tmp_path, "sub/informe.pdf")]
    await watch.close()


@pytest.mark.parametrize("reason", [RESWEEP_REASON, SILENCED_REASON, GONE_REASON])
async def test_a_notice_with_reason_requests_the_entire_folder(tmp_path: Path, factory: Factory, reason: str) -> None:
    indexer = Indexer()
    watch = mount(factory, (tmp_path,), (tmp_path,), indexer, FakeClock())
    await watch.start_up()

    factory.created[str(tmp_path)].notify(change(tmp_path, reason=reason))
    await let_run()

    assert indexer.calls == [(tmp_path, WHOLE_FOLDER)]
    await watch.close()


async def test_a_burst_with_more_files_than_names_requests_the_whole_folder(tmp_path: Path, factory: Factory) -> None:
    indexer = Indexer()
    watch = mount(factory, (tmp_path,), (tmp_path,), indexer, FakeClock())
    await watch.start_up()

    factory.created[str(tmp_path)].notify(change(tmp_path, "a.md", "b.md", "c.md", n_total=200))
    await let_run()

    assert indexer.calls == [(tmp_path, WHOLE_FOLDER)]
    await watch.close()


async def test_a_pending_scan_eats_loose_files(tmp_path: Path, factory: Factory) -> None:
    indexer = Indexer()
    watch = mount(factory, (tmp_path,), (tmp_path,), indexer, FakeClock())
    await watch.start_up()
    watcher = factory.created[str(tmp_path)]

    watcher.notify(change(tmp_path, "antes.md"))
    watcher.notify(change(tmp_path, reason=RESWEEP_REASON))
    watcher.notify(change(tmp_path, "despues.md"))
    await let_run()

    assert indexer.calls == [(tmp_path, WHOLE_FOLDER)]
    await watch.close()


async def test_the_rerun_of_one_folder_does_not_touch_the_other(tmp_path: Path, factory: Factory) -> None:
    one, another = tmp_path / "una", tmp_path / "otra"
    indexer = Indexer()
    watch = mount(factory, (one, another), (one, another), indexer, FakeClock())
    await watch.start_up()

    factory.created[str(another)].notify(change(another, "suyo.md"))
    factory.created[str(one)].notify(change(one, reason=RESWEEP_REASON))
    await let_run()

    assert set(indexer.calls) == {(another, "suyo.md"), (one, WHOLE_FOLDER)}
    await watch.close()


async def test_the_notice_comes_from_another_thread_and_indexing_runs_in_the_loop(
    tmp_path: Path, factory: Factory
) -> None:
    indexer = Indexer()
    watch = mount(factory, (tmp_path,), (tmp_path,), indexer, FakeClock())
    await watch.start_up()
    here = threading.current_thread().name

    thread = factory.created[str(tmp_path)].notify_from_another_thread(change(tmp_path, "informe.pdf"))
    thread.join(5.0)
    assert not thread.is_alive()
    await let_run()

    assert indexer.calls == [(tmp_path, "informe.pdf")]
    assert indexer.threads == [here], "el indexado no puede correr en el hilo del vigilante"
    await watch.close()


def test_from_watcher_thread_does_nothing_but_cross_to_loop() -> None:
    tree = ast.parse(textwrap.dedent(inspect.getsource(Watch._from_thread)))
    calls = {
        node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    }
    assert calls <= {"call_soon_threadsafe", "suppress"}, calls

    writings = [
        destination
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign | ast.AugAssign | ast.Delete)
        for destination in (node.targets if isinstance(node, ast.Assign | ast.Delete) else [node.target])
        if isinstance(destination, ast.Attribute | ast.Subscript)
    ]
    assert not writings, [ast.dump(destination) for destination in writings]


async def test_a_moved_file_is_requeued_with_the_same_delay(tmp_path: Path, factory: Factory) -> None:
    indexer, clock = Indexer(requeue=1), FakeClock()
    watch = mount(factory, (tmp_path,), (tmp_path,), indexer, clock)
    await watch.start_up()

    factory.created[str(tmp_path)].notify(change(tmp_path, "creciendo.txt"))
    await let_run()

    assert indexer.calls == [(tmp_path, "creciendo.txt")] * 2
    assert clock.wait_times == [GROUPING_DELAY_S, GROUPING_DELAY_S]
    await watch.close()


async def test_a_file_that_keeps_moving_does_not_spin_forever(tmp_path: Path, factory: Factory) -> None:
    indexer = Indexer(requeue=100)
    watch = mount(factory, (tmp_path,), (tmp_path,), indexer, FakeClock())
    await watch.start_up()
    watcher = factory.created[str(tmp_path)]

    watcher.notify(change(tmp_path, "registro.log"))
    await let_run()
    assert len(indexer.calls) == RETRIES

    watcher.notify(change(tmp_path, "registro.log"))
    await let_run()
    assert len(indexer.calls) == RETRIES * 2, "un aviso nuevo empieza de cero"
    await watch.close()


async def test_an_indexed_item_that_blows_up_does_not_kill_the_watch(tmp_path: Path, factory: Factory) -> None:
    indexer = Indexer(bursts=True)
    watch = mount(factory, (tmp_path,), (tmp_path,), indexer, FakeClock())
    await watch.start_up()
    watcher = factory.created[str(tmp_path)]

    watcher.notify(change(tmp_path, "uno.md"))
    await let_run()
    indexer.bursts = False
    watcher.notify(change(tmp_path, "dos.md"))
    await let_run()

    assert [path for _folder, path in indexer.calls] == ["uno.md", "dos.md"]
    assert watch.failures and "la base no responde" in watch.failures[0]
    await watch.close()


async def test_close_stops_all_watchdogs(tmp_path: Path, factory: Factory) -> None:
    one, another = tmp_path / "una", tmp_path / "otra"
    watch = mount(factory, (one, another), (one, another), Indexer(), FakeClock())
    await watch.start_up()

    await watch.close()

    assert [v.stopped for v in factory.created.values()] == [1, 1]
    assert watch.watched_items == ()


async def test_close_does_not_leave_a_single_watcher_thread_alive(tmp_path: Path) -> None:
    one, another = tmp_path / "una", tmp_path / "otra"
    one.mkdir()
    another.mkdir()
    watch = Watch(
        DocumentsConfig(folders=(one, another)),
        FakeGuardian(one, another),
        Indexer(),
        clock=FakeClock(),
    )

    await watch.start_up()
    assert watch.watched_items == (one, another)
    assert [h for h in threading.enumerate() if h.name.startswith("vigilante:")]

    await watch.close()

    assert [h.name for h in threading.enumerate() if h.name.startswith("vigilante:")] == []


async def test_closing_twice_does_nothing(tmp_path: Path, factory: Factory) -> None:
    watch = mount(factory, (tmp_path,), (tmp_path,), Indexer(), FakeClock())
    await watch.start_up()

    await watch.close()
    await watch.close()

    assert factory.created[str(tmp_path)].stopped == 1


async def test_an_emergency_notice_does_not_index_after_close(tmp_path: Path, factory: Factory) -> None:
    indexer = Indexer()
    watch = mount(factory, (tmp_path,), (tmp_path,), indexer, FakeClock())
    await watch.start_up()
    watcher = factory.created[str(tmp_path)]

    await watch.close()
    watcher.notify(change(tmp_path, "tarde.md"))
    await let_run()

    assert indexer.calls == []


async def test_indexed_items_of_a_round_do_not_overlap(tmp_path: Path, factory: Factory) -> None:
    indexer = Indexer()
    watch = mount(factory, (tmp_path,), (tmp_path,), indexer, FakeClock())
    await watch.start_up()

    factory.created[str(tmp_path)].notify(change(tmp_path, "a.md", "b.md", "c.md"))
    await let_run()

    assert [path for _folder, path in indexer.calls] == ["a.md", "b.md", "c.md"]
    assert indexer.at_once == 1, "los trabajos de una tanda van de uno en uno"
    await watch.close()


async def test_closing_midway_of_round_cancels_indexing_and_waits_for_it(tmp_path: Path, factory: Factory) -> None:
    indexer = Indexer()
    indexer.gate = asyncio.Event()
    indexer.cancel_delay = 5
    watch = mount(factory, (tmp_path,), (tmp_path,), indexer, FakeClock())
    await watch.start_up()
    watcher = factory.created[str(tmp_path)]

    watcher.notify(change(tmp_path, "grande.pdf"))
    await let_run()
    assert indexer.calls == [(tmp_path, "grande.pdf")], "el indexado tiene que estar dentro"
    batch = watch._task
    assert batch is not None and not batch.done()
    on_stop_thread: list[bool] = []
    watcher.on_stop = lambda: on_stop_thread.append(batch.done())

    closing = asyncio.create_task(watch.close())
    try:
        await asyncio.wait_for(asyncio.shield(closing), 5.0)
    finally:
        indexer.gate.set()
        with contextlib.suppress(Exception):
            await closing

    assert batch.cancelled(), "la tanda queda cancelada, no suelta"
    assert indexer.cancelled, "la cancelacion tiene que llegar hasta al_indexar"
    assert on_stop_thread == [True], "la tanda tiene que estar muerta ANTES de parar los hilos"
    assert batch not in asyncio.all_tasks()
    assert watch._pending_ones == {}


async def test_close_until_the_shift_has_died(tmp_path: Path, factory: Factory) -> None:
    indexer = Indexer()
    indexer.gate = asyncio.Event()
    indexer.cancel_delay = 5
    watch = mount(factory, (tmp_path,), (), indexer, FakeClock())
    await watch.start_up()
    assert watch.watched_items == (), "sin concesion no hay vigilante que parar"

    watch._receive(tmp_path, change(tmp_path, "grande.pdf"))
    await let_run()
    batch = watch._task
    assert batch is not None and not batch.done()
    assert indexer.calls == [(tmp_path, "grande.pdf")]

    closing = asyncio.create_task(watch.close())
    try:
        await asyncio.wait_for(asyncio.shield(closing), 5.0)
    finally:
        indexer.gate.set()
        with contextlib.suppress(Exception):
            await closing

    assert batch.done(), "cerrar() volvio con la tanda todavia viva"
    assert batch.cancelled()
    assert indexer.cancelled


def cut_of(path: str) -> str:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetShortPathNameW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
    k32.GetShortPathNameW.restype = wintypes.DWORD
    buffer = ctypes.create_unicode_buffer(32768)
    return str(buffer.value) if k32.GetShortPathNameW(path, buffer, 32768) else ""


async def test_the_short_graph_of_ms_two_goes_to_the_long(tmp_path: Path, factory: Factory) -> None:
    long = tmp_path / "Carpeta De Nombre Muy Largo"
    long.mkdir()
    (long / "dentro.txt").write_text("x", encoding="utf-8")
    short = ntpath.basename(cut_of(str(long)))
    if not short or short == long.name:  # pragma: no cover
        pytest.skip("este volumen no genera nombres 8.3")

    indexer = Indexer()
    watch = mount(factory, (tmp_path,), (tmp_path,), indexer, FakeClock())
    await watch.start_up()

    factory.created[str(tmp_path)].notify(change(tmp_path, f"{short}\\dentro.txt"))
    await let_run()

    assert indexer.calls == [(tmp_path, "Carpeta De Nombre Muy Largo/dentro.txt")]
    await watch.close()


async def test_a_name_that_is_already_stopped_remains_as_delivered_by_the_core(
    tmp_path: Path, factory: Factory
) -> None:
    indexer = Indexer()
    watch = mount(factory, (tmp_path,), (tmp_path,), indexer, FakeClock())
    await watch.start_up()

    factory.created[str(tmp_path)].notify(change(tmp_path, "sub\\se_fue.md"))
    await let_run()

    assert indexer.calls == [(tmp_path, "sub/se_fue.md")]
    await watch.close()


async def test_failures_do_not_grow_without_limit(tmp_path: Path, factory: Factory) -> None:
    limit = watch_module._FAILURES
    indexer = Indexer(bursts=True)
    watch = mount(factory, (tmp_path,), (tmp_path,), indexer, FakeClock())
    await watch.start_up()

    names = tuple(f"roto{i:03d}.md" for i in range(limit * 2))
    factory.created[str(tmp_path)].notify(change(tmp_path, *names))
    await let_run(400)

    assert len(indexer.calls) == limit * 2, "todos se intentaron"
    assert len(watch.failures) == limit
    assert names[-1] in watch.failures[-1], "se guardan los ULTIMOS"
    await watch.close()


async def test_a_closed_watch_does_not_restart(tmp_path: Path, factory: Factory) -> None:
    watch = mount(factory, (tmp_path,), (tmp_path,), Indexer(), FakeClock())
    await watch.start_up()
    await watch.close()

    await watch.start_up()

    assert watch.watched_items == ()
    assert factory.created[str(tmp_path)].started == 1


async def test_closing_before_starting_leaves_watch_closed(tmp_path: Path, factory: Factory) -> None:
    watch = mount(factory, (tmp_path,), (tmp_path,), Indexer(), FakeClock())

    await watch.close()
    await watch.start_up()

    assert watch.watched_items == ()
    assert factory.created == {}, "no se abre ni uno"


async def test_a_cancelled_watcher_can_stop_when_starting_halfway(tmp_path: Path, factory: Factory) -> None:
    factory.lock = threading.Event()
    watch = mount(factory, (tmp_path,), (tmp_path,), Indexer(), FakeClock())

    task = asyncio.create_task(watch.start_up())
    await let_run()
    assert factory.created[str(tmp_path)].started == 1, "tiene que estar dentro de arrancar()"
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    factory.lock.set()

    await watch.close()

    assert factory.created[str(tmp_path)].stopped == 1
