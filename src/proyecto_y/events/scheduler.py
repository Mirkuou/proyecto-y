"""El reloj de los recordatorios."""

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

from proyecto_y.domain.events import (
    DeliveredAs,
    Event,
    EventState,
    ReminderTrigger,
)
from proyecto_y.events import event_time
from proyecto_y.events.event_time import UnreadableTrigger
from proyecto_y.storage.repositories import EventsRepository

Deliver = Callable[[Event, bool, int], Awaitable[None]]

OCCURRENCES_LIMIT = 1000

NO_NEXT_INSTANT = "sin próximo instante"


@dataclass(frozen=True, slots=True)
class _Armed:
    event: Event
    id: int
    trigger: ReminderTrigger
    next_in: datetime


class Scheduler:
    TASK_NAME = "planificador-eventos"

    def __init__(
        self,
        repo: EventsRepository,
        *,
        now: Callable[[], datetime],
        deliver: Deliver,
        lost_cut: timedelta = timedelta(hours=24),
        heartbeat: float = 60.0,
        on_deliver_deferred: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self._repo = repo
        self._now = now
        self._deliver = deliver
        self._lost_cut = lost_cut
        self._heartbeat = heartbeat
        self._on_deliver_deferred = on_deliver_deferred
        self._wake_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._delivery_in_progress: asyncio.Task[None] | None = None
        self._turn = asyncio.Lock()
        self._last_error = ""
        self._in_process: int | None = None

    def start_up(self) -> None:
        if self.alive:
            return
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.create_task(self._rounds(), name=self.TASK_NAME)

    async def stop(self) -> None:
        task, self._task = self._task, None
        self._loop = None
        if task is not None:
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
        in_progress, self._delivery_in_progress = self._delivery_in_progress, None
        if in_progress is not None:
            with contextlib.suppress(BaseException):
                await in_progress

    def cancel(self) -> None:
        task, self._task = self._task, None
        self._loop = None
        if task is not None:
            task.cancel()

    def wake(self) -> None:
        loop = self._loop
        if loop is None:
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(self._wake_event.set)

    @property
    def alive(self) -> bool:
        return self._task is not None and not self._task.done()

    @property
    def lost_cut(self) -> timedelta:
        return self._lost_cut

    @property
    def last_error(self) -> str:
        return self._last_error

    async def _rounds(self) -> None:
        await self._reconcile_on_startup()
        while True:
            try:
                await self._sleep()
                await self._round()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self._note_failure(error)
                await asyncio.sleep(self._heartbeat)

    async def _reconcile_on_startup(self) -> None:
        try:
            await self.reconcile()
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self._note_failure(error)

    def _note_failure(self, error: Exception) -> None:
        self._last_error = f"{type(error).__name__}: {error}"
        id_, self._in_process = self._in_process, None
        if id_ is None:
            return
        with contextlib.suppress(Exception):
            self._repo.record_firing(
                id_,
                delivered_as=DeliveredAs.LOST,
                detail=f"error del planificador: {error}",
                moment=self._now(),
            )

    async def _sleep(self) -> None:
        wait_time = self._how_long_to_sleep()
        try:
            await asyncio.wait_for(self._wake_event.wait(), wait_time)
        except TimeoutError:
            return
        self._wake_event.clear()

    def _how_long_to_sleep(self) -> float:
        armed_items = self._armed_reminders()
        if not armed_items:
            return self._heartbeat
        missing_part = (armed_items[0].next_in - self._now()).total_seconds()
        return max(0.0, min(missing_part, self._heartbeat))

    async def _round(self) -> None:
        async with self._turn:
            now = self._now()
            for armed in self._armed_reminders():
                if armed.next_in <= now:
                    await self._fire(armed, lost=False, occurrences=1, now=now)
        if self._on_deliver_deferred is not None:
            await self._on_deliver_deferred()

    async def reconcile(self) -> None:
        async with self._turn:
            now = self._now()
            for armed in self._armed_reminders():
                if armed.next_in > now:
                    continue
                await self._fire(
                    armed,
                    lost=True,
                    occurrences=self._missed_occurrences(armed, now),
                    now=now,
                )

    def _missed_occurrences(self, armed: _Armed, now: datetime) -> int:
        how_many = 1
        instant = armed.next_in
        while how_many < OCCURRENCES_LIMIT:
            try:
                following = event_time.next_item(armed.trigger, instant, last_firing=instant)
            except UnreadableTrigger:
                break
            if following is None or following > now:
                break
            how_many += 1
            instant = following
        return how_many

    async def _fire(self, armed: _Armed, *, lost: bool, occurrences: int, now: datetime) -> None:
        if not self._still_armed(armed.id):
            return
        self._in_process = armed.id
        task = asyncio.ensure_future(self._deliver(armed.event, lost, occurrences))
        self._delivery_in_progress = task
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                self._rearm_if_still_armed(armed, now)
            raise
        except Exception as error:
            self._repo.record_firing(
                armed.id,
                delivered_as=DeliveredAs.LOST,
                detail=f"entrega fallida: {error}",
                moment=now,
            )
        self._delivery_in_progress = None
        self._rearm_if_still_armed(armed, now)
        self._in_process = None

    def _still_armed(self, id_: int) -> bool:
        event = self._repo.get(id_)
        return event is not None and event.state is EventState.ARMED

    def _rearm_if_still_armed(self, armed: _Armed, now: datetime) -> None:
        if not self._still_armed(armed.id):
            return
        self._rearm(armed, now)

    def _rearm(self, armed: _Armed, now: datetime) -> None:
        try:
            following = event_time.next_item(armed.trigger, now, last_firing=now)
        except UnreadableTrigger as error:
            self._repo.change_state(armed.id, EventState.LOST)
            self._repo.record_firing(
                armed.id,
                delivered_as=DeliveredAs.LOST,
                detail=str(error),
                moment=now,
            )
            return
        self._repo.schedule(armed.id, next_in=following, last_firing=now)
        if following is None:
            self._repo.change_state(armed.id, EventState.FIRED)

    def _armed_reminders(self) -> list[_Armed]:
        armed_items: list[_Armed] = []
        for event in self._repo.armed_items():
            if event.id is None or not isinstance(event.trigger, ReminderTrigger):
                continue
            if event.next_in is None:
                self._no_next_instant(event.id)
                continue
            armed_items.append(_Armed(event, event.id, event.trigger, event.next_in))
        return armed_items

    def _no_next_instant(self, id_: int) -> None:
        self._repo.change_state(id_, EventState.LOST)
        self._repo.record_firing(
            id_,
            delivered_as=DeliveredAs.LOST,
            detail=NO_NEXT_INSTANT,
            moment=self._now(),
        )
