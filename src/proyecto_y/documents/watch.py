"""Actualiza el índice cuando cambia un archivo."""

import asyncio
import contextlib
import ntpath
from collections.abc import Awaitable, Callable
from functools import partial
from pathlib import Path
from typing import Protocol

from proyecto_y.config.documents import DocumentsConfig
from proyecto_y.events.folders import FolderChange, FolderWatcher, long_path

GROUPING_DELAY_S = 2.0

WHOLE_FOLDER = ""

RETRIES = 3

_FAILURES = 20

Clock = Callable[[float], Awaitable[None]]

OnIndex = Callable[[Path, str], Awaitable[bool]]


class ReadPermission(Protocol):
    def reason_not_to_read(self, raw_text: str) -> str: ...

    def reason_not_to_sweep(self, raw_text: str) -> str: ...


def _relative(folder: Path, name: str) -> str:
    head = str(folder)
    length = long_path(ntpath.join(head, name))
    if (
        len(length) > len(head) + 1
        and length[len(head)] == "\\"
        and ntpath.normcase(length[: len(head)]) == ntpath.normcase(head)
    ):
        name = length[len(head) + 1 :]
    return name.replace("\\", "/")


def _open_watcher(path: str, on_event: Callable[[FolderChange], None]) -> FolderWatcher:
    return FolderWatcher(path, on_event, recursive=True)


class Watch:
    def __init__(
        self,
        config: DocumentsConfig,
        guardian: ReadPermission,
        on_index: OnIndex,
        *,
        clock: Clock,
    ) -> None:
        self._config = config
        self._guardian = guardian
        self._on_index = on_index
        self._clock = clock
        self._watchers: dict[Path, FolderWatcher] = {}
        self._pending_ones: dict[tuple[Path, str], int] = {}
        self._task: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._has_started = False
        self._closed = False
        self._failures: list[str] = []

    @property
    def watched_items(self) -> tuple[Path, ...]:
        return tuple(self._watchers)

    @property
    def failures(self) -> tuple[str, ...]:
        return tuple(self._failures)

    async def start_up(self) -> None:
        if self._has_started or self._closed:
            return
        self._has_started = True
        self._loop = asyncio.get_running_loop()
        for folder in self._config.folders:
            if self._guardian.reason_not_to_sweep(str(folder)):
                continue
            await self._open(folder)

    async def close(self) -> None:
        self._closed = True
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._pending_ones.clear()
        watchers = list(self._watchers.values())
        self._watchers.clear()
        for watcher in watchers:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(watcher.stop)

    async def _open(self, folder: Path) -> None:
        watcher = _open_watcher(str(folder), partial(self._from_thread, folder))
        self._watchers[folder] = watcher
        try:
            await asyncio.to_thread(watcher.start_up)
        except (OSError, RuntimeError) as error:
            self._watchers.pop(folder, None)
            self._note(f"no se pudo vigilar «{folder}»: {error}")
            return
        if not watcher.ready:
            self._watchers.pop(folder, None)
            with contextlib.suppress(Exception):
                await asyncio.to_thread(watcher.stop)
            self._note(f"la vigilancia de «{folder}» no arrancó a tiempo")

    def _from_thread(self, folder: Path, change: FolderChange) -> None:
        loop = self._loop
        if loop is None:  # pragma: no cover
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(self._receive, folder, change)

    def _receive(self, folder: Path, change: FolderChange) -> None:
        if self._closed:
            return
        if change.reason or change.n_total > len(change.names):
            self._enqueue(folder, WHOLE_FOLDER)
            return
        for name in change.names:
            self._enqueue(folder, _relative(folder, name))

    def _enqueue(self, folder: Path, path: str, attempt: int = 0) -> None:
        if self._closed:
            return
        if path == WHOLE_FOLDER:
            for another in [c for c in self._pending_ones if c[0] == folder]:
                del self._pending_ones[another]
        elif (folder, WHOLE_FOLDER) in self._pending_ones:
            return
        self._pending_ones.setdefault((folder, path), attempt)
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._batch())

    async def _batch(self) -> None:
        while self._pending_ones:
            await self._clock(GROUPING_DELAY_S)
            batch = dict(self._pending_ones)
            self._pending_ones.clear()
            for (folder, path), attempt in batch.items():
                await self._do(folder, path, attempt)

    async def _do(self, folder: Path, path: str, attempt: int) -> None:
        try:
            requeue = await self._on_index(folder, path)
        except Exception as error:
            self._note(f"«{folder}» {path or WHOLE_FOLDER}: {error}")
            return
        if requeue and attempt + 1 < RETRIES:
            self._enqueue(folder, path, attempt + 1)

    def _note(self, text: str) -> None:
        self._failures.append(text)
        del self._failures[:-_FAILURES]
