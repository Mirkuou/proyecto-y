from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class Notice:
    event_ident: int
    title: str
    body: str
    reminder: bool
    conv_id: int | None


class Notifier(Protocol):
    def notify(self, notice: Notice) -> None: ...

    def retire(self, event_ident: int) -> None: ...

    def retire_conversation(self, conv_id: int) -> None: ...


class MuteNotifier:
    def __init__(self) -> None:
        self.notified_items: list[Notice] = []
        self.retired_items: list[int] = []

    def notify(self, notice: Notice) -> None:
        self.notified_items.append(notice)

    def retire(self, event_ident: int) -> None:
        self.retired_items.append(event_ident)

    def retire_conversation(self, conv_id: int) -> None:
        for notice in self.notified_items:
            if notice.conv_id == conv_id and notice.event_ident not in self.retired_items:
                self.retired_items.append(notice.event_ident)
