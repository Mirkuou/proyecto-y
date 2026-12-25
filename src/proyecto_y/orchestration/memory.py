from collections.abc import Awaitable
from datetime import datetime
from typing import Protocol, runtime_checkable

from proyecto_y.domain.memory import MemoryTurn, Retrieved
from proyecto_y.domain.messages import MemoryPart, Message, MessageStatus
from proyecto_y.providers.base import ModelProvider


@runtime_checkable
class MemorySource(Protocol):
    def prepare_turn(self, conv_id: int) -> MemoryTurn | None: ...

    def fragments_reserve(self, provider: ModelProvider) -> int: ...

    def retrieve(self, turn: MemoryTurn, text: str, *, exclude_from: int | None) -> Awaitable[Retrieved]: ...

    def inject(self, context: list[Message], retrieved: Retrieved) -> tuple[list[Message], MemoryPart]: ...

    def index_round(
        self,
        conv_id: int,
        message_id: int,
        user: str,
        assistant: str,
        moment: datetime,
        state: MessageStatus,
    ) -> None: ...
