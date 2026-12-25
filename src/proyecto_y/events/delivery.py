"""Entrega un aviso sin llamar a ningún modelo."""

from __future__ import annotations

import contextlib
from datetime import UTC, datetime, timedelta, tzinfo
from typing import TYPE_CHECKING

from proyecto_y.domain.events import (
    DeliveredAs,
    EventType,
    FolderTrigger,
    ReminderTrigger,
)
from proyecto_y.domain.messages import EventPart, Message, MessageStatus, Role
from proyecto_y.domain.streaming import FiredEvent
from proyecto_y.events import event_time
from proyecto_y.events.event_time import UnreadableTrigger
from proyecto_y.events.notices import Notice, Notifier
from proyecto_y.events.text import neutralize
from proyecto_y.mcp.marking import mark_result

if TYPE_CHECKING:
    from collections.abc import Callable

    from proyecto_y.domain.events import Event
    from proyecto_y.storage.repositories import (
        ConversationRepository,
        EventsRepository,
        MessageRepository,
    )

TEXT_LIMIT = 200

SEPARATOR = " · "

SERVER = "sistema"

REMINDER_TITLE = "Recordatorio"
LOST_TITLE = "Recordatorio perdido"
WATCH_TITLE = "Vigilancia: {label}"

UNREADABLE = "(ilegible)"

SMOOTHED = "repetición amortiguada"

GROUPED_DEFERRED = "diferido, entregado agrupado"

UNWRITTEN_ROW = "fila no escrita"

DIFFER: frozenset[str] = frozenset({"juego", "presentacion", "ocupado"})

_DEFERRED_SENTENCES: dict[str, str] = {
    "juego": "mientras jugabas",
    "presentacion": "mientras presentabas",
    "ocupado": "mientras no querías que te molestaran",
}
_DEFAULT_PHRASE = "que no se pudieron mostrar"

GROUPED_LIMIT = 3

_TYPE_LABEL: dict[EventType, str] = {
    EventType.REMINDER: "recordatorio",
    EventType.FOLDER: "carpeta",
    EventType.USB: "USB",
    EventType.ENERGY: "energía",
}


class Deliverer:
    def __init__(
        self,
        events_repo: EventsRepository,
        messages: MessageRepository,
        conversations: ConversationRepository,
        notifier: Notifier,
        *,
        notices_state: Callable[[], str],
        active_window: Callable[[], bool],
        on_fire: Callable[[FiredEvent], None],
        now: Callable[[], datetime],
        lost_cut: timedelta = timedelta(hours=24),
        repetition_window: timedelta = timedelta(minutes=5),
    ) -> None:
        self._events = events_repo
        self._messages = messages
        self._conversations = conversations
        self._notifier = notifier
        self._notices_state = notices_state
        self._active_window = active_window
        self._on_fire = on_fire
        self._now = now
        self._lost_cut = lost_cut
        self._repetition_window = repetition_window
        self._queue: list[Notice] = []
        self._queue_reason = ""
        self._recent: dict[tuple[int, datetime | None, str, str], datetime] = {}
        self._last_error = ""

    @property
    def deferred_items(self) -> int:
        return len(self._queue)

    @property
    def last_error(self) -> str:
        return self._last_error

    async def deliver(self, event: Event, lost: bool, n: int, *, extra_detail: str = "") -> None:
        if event.id is None:
            return
        try:
            self._deliver(event, event.id, lost, n, extra_detail)
        except Exception as error:
            self._note(error)

    def _deliver(self, event: Event, event_ident: int, lost: bool, n: int, extra_detail: str) -> None:
        now = self._now()
        text = neutralize(event.text, TEXT_LIMIT)
        detail = self._detail(event, lost, n, extra_detail)
        key = (event_ident, event.next_in, text, detail)
        if event.next_in is not None and self._already_recent(key, now):
            self._row(event_ident, DeliveredAs.LOST, SMOOTHED, now)
            return

        conv_id = self._conversation(event)
        channel, reason = self._channel(event, lost, now)

        try:
            self._row(event_ident, channel, detail, now)
        except Exception as error:
            self._note(error, UNWRITTEN_ROW)
            return
        self._recent[key] = now

        notice = self._notice(event, event_ident, conv_id, lost, text, detail)
        firing = FiredEvent(
            event_id=event_ident,
            conv_id=conv_id,
            kind=event.kind.value,
            text=text,
            detail=detail,
            moment=now,
            lost=lost,
        )
        self._a_salvo(lambda: self._block(event, conv_id, text, detail, lost, now))
        self._a_salvo(lambda: self._take_out(channel, reason, notice))
        self._a_salvo(lambda: self._on_fire(firing))

    async def deliver_deferred(self) -> None:
        try:
            self._deliver_deferred()
        except Exception as error:
            self._note(error)

    def _deliver_deferred(self) -> None:
        if not self._queue or self._state() in DIFFER:
            return
        now = self._now()
        queue, self._queue = self._queue, []
        reason, self._queue_reason = self._queue_reason, ""
        for notice in queue:
            self._a_salvo(
                lambda a=notice: self._row(  # type: ignore[misc]
                    a.event_ident, DeliveredAs.TOAST, GROUPED_DEFERRED, now
                )
            )
        self._notifier.notify(
            Notice(
                event_ident=queue[0].event_ident,
                title=self._grouped_title(len(queue), reason),
                body=neutralize(SEPARATOR.join(a.body for a in queue[:GROUPED_LIMIT]), TEXT_LIMIT),
                reminder=any(a.reminder for a in queue),
                conv_id=queue[0].conv_id,
            )
        )

    def on_opening_conversation(self, conv_id: int) -> None:
        try:
            self._notifier.retire_conversation(conv_id)
        except Exception as error:
            self._note(error)

    def _detail(self, event: Event, lost: bool, n: int, extra_detail: str) -> str:
        parts = [self._description(event)]
        if lost and event.next_in is not None:
            parts.append(f"perdido: eran las {self._local_time(event)}")
        if n > 1:
            parts.append(f"×{n}")
        if extra_detail:
            parts.append(neutralize(extra_detail, TEXT_LIMIT))
        return neutralize(SEPARATOR.join(p for p in parts if p), TEXT_LIMIT)

    def _description(self, event: Event) -> str:
        if isinstance(event.trigger, ReminderTrigger):
            try:
                return event_time.describe(event.trigger)
            except UnreadableTrigger:
                return UNREADABLE
        if isinstance(event.trigger, FolderTrigger):
            return neutralize(event.trigger.path, TEXT_LIMIT)
        return _TYPE_LABEL.get(event.kind, event.kind.value)

    def _local_time(self, event: Event) -> str:
        moment = event.next_in
        if moment is None:  # pragma: no cover
            return ""
        tz: tzinfo = UTC
        if isinstance(event.trigger, ReminderTrigger):
            with contextlib.suppress(UnreadableTrigger):
                tz = event_time.zone(event.trigger.zone)
        return moment.astimezone(tz).strftime("%H:%M")

    def _notice(
        self,
        event: Event,
        event_ident: int,
        conv_id: int | None,
        lost: bool,
        text: str,
        detail: str,
    ) -> Notice:
        if event.kind is EventType.REMINDER:
            title = LOST_TITLE if lost else REMINDER_TITLE
        else:
            title = WATCH_TITLE.format(label=_TYPE_LABEL.get(event.kind, event.kind.value))
        return Notice(
            event_ident=event_ident,
            title=title,
            body=neutralize(text or detail, TEXT_LIMIT),
            reminder=event.kind is EventType.REMINDER,
            conv_id=conv_id,
        )

    def _grouped_title(self, how_many: int, reason: str) -> str:
        notices = "aviso" if how_many == 1 else "avisos"
        return f"{how_many} {notices} {_DEFERRED_SENTENCES.get(reason, _DEFAULT_PHRASE)}"

    def _channel(self, event: Event, lost: bool, now: datetime) -> tuple[DeliveredAs, str]:
        if self._active():
            return DeliveredAs.CHAT, ""
        state = self._state()
        if state in DIFFER:
            return DeliveredAs.DEFERRED, state
        if lost and event.next_in is not None and now - event.next_in > self._lost_cut:
            return DeliveredAs.LOST, ""
        return DeliveredAs.TOAST, ""

    def _active(self) -> bool:
        try:
            return self._active_window()
        except Exception as error:
            self._note(error)
            return False

    def _state(self) -> str:
        try:
            return str(self._notices_state())
        except Exception as error:
            self._note(error)
            return ""

    def _already_recent(self, key: tuple[int, datetime | None, str, str], now: datetime) -> bool:
        boundary_limit = now - self._repetition_window
        self._recent = {k: v for k, v in self._recent.items() if v > boundary_limit}
        return key in self._recent

    def _row(self, event_ident: int, channel: DeliveredAs, detail: str, now: datetime) -> None:
        self._events.record_firing(event_ident, delivered_as=channel, detail=detail, moment=now)

    def _conversation(self, event: Event) -> int | None:
        try:
            ids = [conv_id for conv_id, _title in self._conversations.list_all()]
        except Exception as error:
            self._note(error)
            return event.conv_id
        if event.conv_id is not None and event.conv_id in ids:
            return event.conv_id
        return ids[0] if ids else None

    def _block(
        self,
        event: Event,
        conv_id: int | None,
        text: str,
        detail: str,
        lost: bool,
        now: datetime,
    ) -> None:
        if conv_id is None:
            return
        for_model = mark_result(SERVER, event.kind.value, f"{text}\n{detail}")
        self._messages.append(
            conv_id,
            Message(
                role=Role.USER,
                content=(
                    EventPart(
                        kind=event.kind.value,
                        text=text,
                        detail=detail,
                        moment=now,
                        for_model=for_model,
                        lost=lost,
                    ),
                ),
                created_at=now,
                status=MessageStatus.COMPLETE,
            ),
        )

    def _take_out(self, channel: DeliveredAs, reason: str, notice: Notice) -> None:
        if channel is DeliveredAs.TOAST:
            self._notifier.notify(notice)
        elif channel is DeliveredAs.DEFERRED:
            self._queue.append(notice)
            self._queue_reason = self._queue_reason or reason

    def _a_salvo(self, work: Callable[[], None]) -> None:
        try:
            work()
        except Exception as error:
            self._note(error)

    def _note(self, error: Exception, prefix: str = "") -> None:
        body = f"{type(error).__name__}: {error}"
        self._last_error = f"{prefix}: {body}" if prefix else body
