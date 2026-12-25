import asyncio
import sqlite3
import threading
import time
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from proyecto_y.domain.events import (
    DeliveredAs,
    Event,
    EventState,
    EventType,
    FolderTrigger,
    ReminderTrigger,
    Repetition,
    Trigger,
)
from proyecto_y.events import event_time
from proyecto_y.events.event_time import UnknownZone
from proyecto_y.events.scheduler import Scheduler
from proyecto_y.storage.db import open_db
from proyecto_y.storage.repositories import EventsRepository

LIMA = "America/Lima"

DAY = timedelta(days=1)

DEADLINE = 5.0


def instant(local: str) -> datetime:
    return datetime.fromisoformat(local).replace(tzinfo=ZoneInfo(LIMA)).astimezone(UTC)


BASE = instant("2026-09-04T09:00")


class Clock:
    def __init__(self, moment: datetime) -> None:
        self.moment = moment

    def __call__(self) -> datetime:
        return self.moment

    def advance(self, delta: timedelta) -> None:
        self.moment += delta


class Deliveries:
    def __init__(self) -> None:
        self.calls: list[tuple[int | None, bool, int]] = []
        self.events: list[Event] = []
        self.started = asyncio.Event()
        self.delay = 0.0
        self.bursts = False
        self.on_deliver: Callable[[Event], None] | None = None

    async def __call__(self, event: Event, lost: bool, occurrences: int) -> None:
        self.started.set()
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.on_deliver is not None:
            self.on_deliver(event)
        self.calls.append((event.id, lost, occurrences))
        self.events.append(event)
        if self.bursts:
            raise RuntimeError("el avisador esta roto")


class _Aborts(BaseException):
    pass


class Tics:
    def __init__(self) -> None:
        self.how_many = 0

    async def __call__(self) -> None:
        self.how_many += 1


class Bank:
    def __init__(self, path: Path) -> None:
        self.conn = open_db(path)
        self.repo = EventsRepository(self.conn)
        self.clock = Clock(BASE)
        self.deliveries = Deliveries()
        self.tics = Tics()
        self.created: list[Scheduler] = []

    def scheduler(self, **kw: object) -> Scheduler:
        arguments: dict[str, object] = {
            "now": self.clock,
            "deliver": self.deliveries,
            "heartbeat": 0.05,
            "on_deliver_deferred": self.tics,
        }
        arguments.update(kw)
        plan = Scheduler(self.repo, **arguments)  # type: ignore[arg-type]
        self.created.append(plan)
        return plan

    def arm_reminder(self, local: str, *, repetition: Repetition = Repetition.DAILY, zone: str = LIMA) -> int:
        return self.arm(
            trigger=ReminderTrigger(local_datetime=local, zone=zone, repetition=repetition),
            next_in=instant(local),
        )

    def arm(
        self,
        *,
        trigger: Trigger,
        next_in: datetime | None,
        kind: EventType = EventType.REMINDER,
        state: EventState = EventState.ARMED,
    ) -> int:
        return self.repo.create(
            Event(
                id=None,
                conv_id=None,
                kind=kind,
                trigger=trigger,
                text="tomar el jarabe",
                state=state,
                created_at=BASE - 7 * DAY,
                next_in=next_in,
                last_firing=None,
            )
        )

    def state(self, id_: int) -> EventState | None:
        event = self.repo.get(id_)
        return None if event is None else event.state

    def next_item(self, id_: int) -> datetime | None:
        event = self.repo.get(id_)
        return None if event is None else event.next_in


async def wait_for(condition: Callable[[], bool], deadline: float = DEADLINE) -> None:
    boundary_limit = time.monotonic() + deadline
    while not condition():
        if time.monotonic() > boundary_limit:
            raise AssertionError(f"la condicion no se cumplio en {deadline} s")
        await asyncio.sleep(0.005)


@pytest.fixture
async def bank(tmp_path: Path) -> AsyncIterator[Bank]:
    created = Bank(tmp_path / "eventos.db")
    yield created
    for plan in created.created:
        await plan.stop()
    created.conn.close()


async def test_due_reminder_is_delivered_once_and_rearmed(bank: Bank) -> None:
    id_ = bank.arm_reminder("2026-09-04T09:10")
    plan = bank.scheduler()
    plan.start_up()
    await wait_for(lambda: bank.tics.how_many >= 1)
    assert bank.deliveries.calls == []

    bank.clock.advance(timedelta(minutes=11))

    await wait_for(lambda: len(bank.deliveries.calls) == 1)
    assert bank.deliveries.calls == [(id_, False, 1)]
    await wait_for(lambda: bank.next_item(id_) == instant("2026-09-05T09:10"))
    round_ = bank.repo.get(id_)
    assert round_ is not None
    assert round_.state is EventState.ARMED
    assert round_.last_firing == bank.clock.moment
    assert bank.repo.firings(id_) == []


async def test_a_reminder_once_fired_and_without_next(bank: Bank) -> None:
    id_ = bank.arm_reminder("2026-09-04T09:10", repetition=Repetition.ONE_TIME)
    plan = bank.scheduler()
    plan.start_up()
    await wait_for(lambda: bank.tics.how_many >= 1)

    bank.clock.advance(timedelta(minutes=11))

    await wait_for(lambda: len(bank.deliveries.calls) == 1)
    await wait_for(lambda: bank.state(id_) is EventState.FIRED)
    round_ = bank.repo.get(id_)
    assert round_ is not None
    assert round_.next_in is None
    assert round_.last_firing == bank.clock.moment


async def test_two_expired_at_once_exit_by_next_then_by_id(bank: Bank) -> None:
    late_a = bank.arm_reminder("2026-09-04T09:10")
    early = bank.arm_reminder("2026-09-04T09:05")
    late_b = bank.arm_reminder("2026-09-04T09:10")
    plan = bank.scheduler()
    plan.start_up()
    await wait_for(lambda: bank.tics.how_many >= 1)

    bank.clock.advance(timedelta(minutes=11))

    await wait_for(lambda: len(bank.deliveries.calls) == 3)
    assert [id_ for id_, _, _ in bank.deliveries.calls] == [early, late_a, late_b]


async def test_a_watch_does_not_look_at_the_clock(bank: Bank) -> None:
    watch = bank.arm(
        trigger=FolderTrigger(path="C:/Descargas"),
        next_in=BASE - DAY,
        kind=EventType.FOLDER,
    )
    without_time = bank.arm(
        trigger=FolderTrigger(path="C:/Documentos"),
        next_in=None,
        kind=EventType.FOLDER,
    )
    plan = bank.scheduler()
    plan.start_up()

    await wait_for(lambda: bank.tics.how_many >= 3)

    assert bank.deliveries.calls == []
    assert bank.state(watch) is EventState.ARMED
    assert bank.state(without_time) is EventState.ARMED
    assert bank.repo.firings(without_time) == []
    assert plan.alive


async def test_reconcile_groups_lost_occurrences_into_a_single_delivery(
    bank: Bank,
) -> None:
    id_ = bank.arm_reminder("2026-09-04T09:00")
    bank.clock.moment = instant("2026-09-07T08:00")
    plan = bank.scheduler()

    await plan.reconcile()

    assert bank.deliveries.calls == [(id_, True, 3)]
    assert bank.deliveries.events[0].next_in == BASE
    round_ = bank.repo.get(id_)
    assert round_ is not None
    assert round_.next_in == instant("2026-09-07T09:00")
    assert round_.next_in > bank.clock.moment
    assert round_.last_firing == bank.clock.moment
    assert round_.state is EventState.ARMED


async def test_reconcile_does_not_touch_what_has_not_yet_expired(bank: Bank) -> None:
    id_ = bank.arm_reminder("2026-09-05T09:00")
    plan = bank.scheduler()

    await plan.reconcile()

    assert bank.deliveries.calls == []
    round_ = bank.repo.get(id_)
    assert round_ is not None
    assert round_.next_in == BASE + DAY
    assert round_.last_firing is None


async def test_reconcile_on_an_empty_base_does_nothing(bank: Bank) -> None:
    plan = bank.scheduler()

    await plan.reconcile()

    assert bank.deliveries.calls == []
    assert bank.repo.list_() == []


async def test_a_lost_task_once_delivered_and_fired(bank: Bank) -> None:
    id_ = bank.arm_reminder("2026-09-04T09:00", repetition=Repetition.ONE_TIME)
    bank.clock.moment = BASE + 3 * DAY
    plan = bank.scheduler()

    await plan.reconcile()

    assert bank.deliveries.calls == [(id_, True, 1)]
    assert bank.state(id_) is EventState.FIRED


async def test_startup_reconciles_before_the_first_sleep(bank: Bank) -> None:
    id_ = bank.arm_reminder("2026-09-03T09:00")
    plan = bank.scheduler()

    plan.start_up()

    await wait_for(lambda: len(bank.deliveries.calls) == 1)
    assert bank.deliveries.calls == [(id_, True, 2)]


async def test_lost_cut_can_be_read_from_outside(bank: Bank) -> None:
    assert bank.scheduler().lost_cut == timedelta(hours=24)
    assert bank.scheduler(lost_cut=timedelta(hours=2)).lost_cut == timedelta(hours=2)


async def test_a_zone_that_no_longer_exists_marks_lost_without_killing_the_loop(bank: Bank) -> None:
    id_ = bank.arm(
        trigger=ReminderTrigger(
            local_datetime="2026-09-04T09:10",
            zone="Marte/Olympus_Mons",
            repetition=Repetition.DAILY,
        ),
        next_in=BASE + timedelta(minutes=10),
    )
    plan = bank.scheduler()
    plan.start_up()
    await wait_for(lambda: bank.tics.how_many >= 1)

    bank.clock.advance(timedelta(minutes=11))

    await wait_for(lambda: len(bank.deliveries.calls) == 1)
    assert bank.deliveries.calls == [(id_, False, 1)]
    await wait_for(lambda: bank.state(id_) is EventState.LOST)
    (firing,) = bank.repo.firings(id_)
    assert firing.delivered_as is DeliveredAs.LOST
    assert "Marte/Olympus_Mons" in firing.detail
    assert firing.moment == bank.clock.moment

    witness = bank.tics.how_many
    await wait_for(lambda: bank.tics.how_many > witness)
    assert plan.alive


async def test_an_armed_reminder_without_next_instant_becomes_lost(bank: Bank) -> None:
    id_ = bank.arm(
        trigger=ReminderTrigger(local_datetime="2026-09-04T09:10", zone=LIMA, repetition=Repetition.DAILY),
        next_in=None,
    )
    plan = bank.scheduler()

    plan.start_up()

    await wait_for(lambda: bank.state(id_) is EventState.LOST)
    (firing,) = bank.repo.firings(id_)
    assert firing.delivered_as is DeliveredAs.LOST
    assert "próximo" in firing.detail
    assert bank.deliveries.calls == []

    witness = bank.tics.how_many
    await wait_for(lambda: bank.tics.how_many > witness)
    assert plan.alive


async def test_a_zone_that_breaks_midway_returns_what_has_already_been_counted(
    bank: Bank, monkeypatch: pytest.MonkeyPatch
) -> None:
    id_ = bank.arm_reminder("2026-09-01T09:00")
    bank.clock.moment = instant("2026-09-07T08:00")
    for_real = event_time.next_item
    remaining = [2]

    def next_breaking(*args: object, **kw: object) -> datetime | None:
        if not remaining[0]:
            raise UnknownZone("la zona horaria «America/Lima» no existe")
        remaining[0] -= 1
        return for_real(*args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(event_time, "next_item", next_breaking)
    plan = bank.scheduler()

    await plan.reconcile()

    assert bank.deliveries.calls == [(id_, True, 3)]
    assert bank.state(id_) is EventState.LOST
    (firing,) = bank.repo.firings(id_)
    assert "America/Lima" in firing.detail


async def test_a_failure_when_writing_does_not_crash_the_loop_and_remains_noted(
    bank: Bank, monkeypatch: pytest.MonkeyPatch
) -> None:
    id_ = bank.arm_reminder("2026-09-04T09:10")
    schedule = bank.repo.schedule
    failures = [sqlite3.OperationalError("database is locked")]

    def schedule_in_intervals(*args: object, **kw: object) -> None:
        if failures:
            raise failures.pop()
        schedule(*args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(bank.repo, "schedule", schedule_in_intervals)
    plan = bank.scheduler()
    plan.start_up()
    await wait_for(lambda: bank.tics.how_many >= 1)

    bank.clock.advance(timedelta(minutes=11))

    await wait_for(lambda: len(bank.deliveries.calls) >= 2)
    await wait_for(lambda: bank.next_item(id_) == instant("2026-09-05T09:10"))
    assert plan.alive
    assert "database is locked" in plan.last_error
    (firing,) = bank.repo.firings(id_)
    assert firing.delivered_as is DeliveredAs.LOST
    assert "error del planificador" in firing.detail


async def test_last_error_starts_empty(bank: Bank) -> None:
    assert bank.scheduler().last_error == ""


async def test_a_delivery_that_blows_up_leaves_a_trace_rearms_and_does_not_kill_the_loop(
    bank: Bank,
) -> None:
    id_ = bank.arm_reminder("2026-09-04T09:10")
    bank.deliveries.bursts = True
    plan = bank.scheduler()
    plan.start_up()
    await wait_for(lambda: bank.tics.how_many >= 1)

    bank.clock.advance(timedelta(minutes=11))

    await wait_for(lambda: len(bank.repo.firings(id_)) == 1)
    (firing,) = bank.repo.firings(id_)
    assert "entrega fallida" in firing.detail
    assert "el avisador esta roto" in firing.detail
    await wait_for(lambda: bank.next_item(id_) == instant("2026-09-05T09:10"))
    assert bank.state(id_) is EventState.ARMED

    witness = bank.tics.how_many
    await wait_for(lambda: bank.tics.how_many > witness)
    assert plan.alive


@pytest.mark.parametrize("repetition", [Repetition.DAILY, Repetition.ONE_TIME])
async def test_a_mid_delivery_cancellation_does_not_trig_rearm(bank: Bank, repetition: Repetition) -> None:
    id_ = bank.arm_reminder("2026-09-03T09:00", repetition=repetition)
    bank.deliveries.delay = 0.2

    def cancel(event: Event) -> None:
        bank.repo.change_state(id_, EventState.CANCELLED)

    bank.deliveries.on_deliver = cancel
    plan = bank.scheduler()
    plan.start_up()

    await wait_for(lambda: len(bank.deliveries.calls) == 1)
    witness = bank.tics.how_many
    await wait_for(lambda: bank.tics.how_many > witness + 1)

    round_ = bank.repo.get(id_)
    assert round_ is not None
    assert round_.state is EventState.CANCELLED
    assert round_.next_in == instant("2026-09-03T09:00")
    assert round_.last_firing is None


async def test_a_cancelled_pre_turn_event_is_now_not_delivered(bank: Bank) -> None:
    first = bank.arm_reminder("2026-09-04T09:05")
    second = bank.arm_reminder("2026-09-04T09:10")

    def cancel_other(event: Event) -> None:
        if event.id == first:
            bank.repo.change_state(second, EventState.CANCELLED)

    bank.deliveries.on_deliver = cancel_other
    plan = bank.scheduler()
    plan.start_up()
    await wait_for(lambda: bank.tics.how_many >= 1)

    bank.clock.advance(timedelta(minutes=11))

    await wait_for(lambda: len(bank.deliveries.calls) == 1)
    witness = bank.tics.how_many
    await wait_for(lambda: bank.tics.how_many > witness + 1)
    assert [id_ for id_, _, _ in bank.deliveries.calls] == [first]
    assert bank.state(second) is EventState.CANCELLED
    assert bank.next_item(second) == instant("2026-09-04T09:10")


async def test_reconcile_waits_for_the_current_round_and_does_not_deliver_twice(
    bank: Bank,
) -> None:
    id_ = bank.arm_reminder("2026-09-04T09:10")
    bank.deliveries.delay = 0.3
    plan = bank.scheduler()
    plan.start_up()
    await wait_for(lambda: bank.tics.how_many >= 1)

    bank.clock.advance(timedelta(minutes=11))
    await asyncio.wait_for(bank.deliveries.started.wait(), DEADLINE)

    await plan.reconcile()

    assert bank.deliveries.calls == [(id_, False, 1)]
    assert bank.next_item(id_) == instant("2026-09-05T09:10")


async def test_starting_twice_leaves_a_single_task(bank: Bank) -> None:
    plan = bank.scheduler()

    plan.start_up()
    plan.start_up()

    assert len(_scheduler_tasks()) == 1
    assert plan.alive

    await plan.stop()

    assert not plan.alive
    assert _scheduler_tasks() == []


async def test_stop_allows_in_progress_delivery_to_complete(bank: Bank) -> None:
    id_ = bank.arm_reminder("2026-09-03T09:00", repetition=Repetition.ONE_TIME)
    bank.deliveries.delay = 0.3
    bank.deliveries.on_deliver = lambda event: bank.repo.record_firing(
        id_, delivered_as=DeliveredAs.TOAST, detail="entregado", moment=bank.clock.moment
    )
    plan = bank.scheduler()
    plan.start_up()

    await asyncio.wait_for(bank.deliveries.started.wait(), DEADLINE)
    await plan.stop()

    assert bank.deliveries.calls == [(id_, True, 1)]
    (firing,) = bank.repo.firings(id_)
    assert firing.detail == "entregado"
    assert not plan.alive


async def test_stop_mid_delivery_rearms_and_on_retry_does_not_repeat(bank: Bank) -> None:
    id_ = bank.arm_reminder("2026-09-03T09:00")
    bank.deliveries.delay = 0.3
    plan = bank.scheduler()
    plan.start_up()
    await asyncio.wait_for(bank.deliveries.started.wait(), DEADLINE)

    await plan.stop()

    assert bank.deliveries.calls == [(id_, True, 2)]
    round_ = bank.repo.get(id_)
    assert round_ is not None
    assert round_.next_in == instant("2026-09-05T09:00")
    assert round_.state is EventState.ARMED

    other = bank.scheduler()
    await other.reconcile()

    assert len(bank.deliveries.calls) == 1


async def test_wake_from_another_thread_cuts_long_sleep(bank: Bank) -> None:
    plan = bank.scheduler(now=lambda: datetime.now(UTC), heartbeat=30.0)
    plan.start_up()

    await asyncio.sleep(0.05)
    assert bank.tics.how_many == 0, "el bucle deberia estar dormido, no dando vueltas"

    beginning = time.monotonic()
    thread = threading.Thread(target=plan.wake, name="qt-de-mentira")
    thread.start()
    thread.join()
    await wait_for(lambda: bank.tics.how_many >= 1)

    assert time.monotonic() - beginning < 0.2


async def test_wake_without_starting_does_not_blow_up(bank: Bank) -> None:
    bank.scheduler().wake()


async def test_stop_without_having_started_does_not_blow_up(bank: Bank) -> None:
    plan = bank.scheduler()

    await plan.stop()

    assert not plan.alive


async def test_a_clock_that_does_not_respond_also_kills_the_loop(bank: Bank) -> None:
    def broken_clock() -> datetime:
        raise RuntimeError("el reloj del sistema no responde")

    plan = bank.scheduler(now=broken_clock)

    plan.start_up()

    await wait_for(lambda: "el reloj del sistema no responde" in plan.last_error)
    assert plan.alive


async def test_stop_does_not_launch_even_if_loop_has_died_alone(bank: Bank) -> None:
    def aborting_clock() -> datetime:
        raise _Aborts("algo que no es un Exception")

    plan = bank.scheduler(now=aborting_clock)
    plan.start_up()
    await wait_for(lambda: not plan.alive)

    await plan.stop()

    assert not plan.alive


async def test_heartbeat_requests_delivery_of_deferred_items_each_round(bank: Bank) -> None:
    plan = bank.scheduler()

    plan.start_up()

    await wait_for(lambda: bank.tics.how_many >= 3)
    assert plan.alive


def _one_time(local: str = "2026-01-01T09:00") -> ReminderTrigger:
    return ReminderTrigger(local_datetime=local, zone=LIMA, repetition=Repetition.ONE_TIME)


async def test_the_sleep_shortens_until_the_next_occurrence_and_not_until_the_heartbeat(
    bank: Bank,
) -> None:
    now = datetime.now(UTC)
    id_ = bank.arm(trigger=_one_time(), next_in=now + timedelta(seconds=0.2))
    plan = bank.scheduler(now=lambda: datetime.now(UTC), heartbeat=30.0)

    plan.start_up()

    await wait_for(lambda: len(bank.deliveries.calls) == 1, deadline=0.8)
    assert bank.deliveries.calls == [(id_, False, 1)]


async def test_sleeps_until_first_arm_even_if_it_is_last_created(
    bank: Bank,
) -> None:
    now = datetime.now(UTC)
    late = bank.arm(trigger=_one_time(), next_in=now + timedelta(seconds=5))
    soon = bank.arm(trigger=_one_time(), next_in=now + timedelta(seconds=0.2))
    plan = bank.scheduler(now=lambda: datetime.now(UTC), heartbeat=30.0)

    plan.start_up()

    await wait_for(lambda: len(bank.deliveries.calls) == 1, deadline=0.8)
    assert [id_ for id_, _, _ in bank.deliveries.calls] == [soon]
    assert bank.state(late) is EventState.ARMED


async def test_a_clock_that_goes_backwards_does_not_fire_anything(bank: Bank) -> None:
    id_ = bank.arm_reminder("2026-09-04T09:10")
    plan = bank.scheduler()
    plan.start_up()
    await wait_for(lambda: bank.tics.how_many >= 2)

    bank.clock.advance(-timedelta(hours=1))
    witness = bank.tics.how_many
    await wait_for(lambda: bank.tics.how_many >= witness + 3)

    assert bank.deliveries.calls == []
    round_ = bank.repo.get(id_)
    assert round_ is not None
    assert round_.next_in == BASE + timedelta(minutes=10)
    assert round_.last_firing is None
    assert plan.alive


async def test_a_clock_that_jumps_forward_delivers_as_expired_not_as_lost(
    bank: Bank,
) -> None:
    id_ = bank.arm_reminder("2026-09-04T09:10")
    plan = bank.scheduler()
    plan.start_up()
    await wait_for(lambda: bank.tics.how_many >= 1)

    bank.clock.advance(3 * DAY)

    await wait_for(lambda: len(bank.deliveries.calls) == 1)
    assert bank.deliveries.calls == [(id_, False, 1)]


def _scheduler_tasks() -> list[asyncio.Task[None]]:
    return [t for t in asyncio.all_tasks() if t.get_name() == Scheduler.TASK_NAME]
