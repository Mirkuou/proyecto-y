"""Decide qué entra en el prompt y qué se recorta."""

from dataclasses import replace
from datetime import UTC, datetime
from typing import NamedTuple

from proyecto_y.domain.messages import (
    ContentPart,
    EventPart,
    ImagePart,
    MemoryPart,
    Message,
    MessageStatus,
    ReasoningPart,
    Role,
    TextPart,
    ToolResultPart,
    ToolUsePart,
)
from proyecto_y.orchestration.identity import Identity
from proyecto_y.providers.base import ModelProvider
from proyecto_y.storage.repositories import MessageRepository

INTERRUPTION_MARK = " [interrumpido]"
FAILURE_MARK = "[no se pudo generar la respuesta]"
OMITTED_CONSULTATION_MARK = "[consulta anterior omitida]"
EMPTY_RESPONSE_MARK = "[respuesta vacía]"


class Context(NamedTuple):
    messages: list[Message]
    first_id: int | None


class ContextBuilder:
    def __init__(self, messages: MessageRepository, *, identity: Identity | None = None) -> None:
        self._messages = messages
        self._identity = identity

    def build(self, conv_id: int, provider: ModelProvider) -> list[Message]:
        return self.construct(conv_id, provider).messages

    def construct(
        self,
        conv_id: int,
        provider: ModelProvider,
        *,
        system_block: str = "",
        reservation: int = 0,
    ) -> Context:
        pairs = self._messages.history_with_ids(conv_id)
        ids = [identifier for identifier, _ in pairs]
        history = self._events_as_text([message for _, message in pairs])
        history = [self._prepare(m) for m in history]
        history = self._no_tool_parts(history)
        history = self._no_empty_texts(history)
        history = self._adapt(history, provider)
        reservation = max(0, reservation)

        system: Message | None
        if self._identity is None:
            system = (
                None
                if not system_block or provider.is_remote
                else Message(
                    role=Role.SYSTEM,
                    content=(TextPart(system_block),),
                    created_at=datetime.now(UTC),
                )
            )
        else:
            system = self._identity.for_(provider, block=system_block)

        budget = provider.context_limit - reservation
        if system is not None:
            budget -= provider.count_tokens([system])
        trimmed, first = self._trim(history, provider, max(1, budget))
        return Context(
            [*([] if system is None else [system]), *trimmed],
            ids[first] if ids else None,
        )

    @staticmethod
    def _adapt(context: list[Message], provider: ModelProvider) -> list[Message]:
        if provider.supports_images:
            return context

        adapted: list[Message] = []
        for message in context:
            if not any(isinstance(p, ImagePart) for p in message.content):
                adapted.append(message)
                continue
            parts: list[ContentPart] = []
            for part in message.content:
                if isinstance(part, ImagePart):
                    parts.append(TextPart(f"[imagen omitida: {provider.name} no admite vision]"))
                else:
                    parts.append(part)
            adapted.append(replace(message, content=tuple(parts)))
        return adapted

    @staticmethod
    def _prepare(message: Message) -> Message:
        if message.status is MessageStatus.TRUNCADO:
            return replace(message, content=(*message.content, TextPart(INTERRUPTION_MARK)))
        if message.status is MessageStatus.FAILED_ITEM:
            return replace(message, content=(TextPart(message.plain_text().strip() or FAILURE_MARK),))
        return message

    @staticmethod
    def _events_as_text(history: list[Message]) -> list[Message]:
        result: list[Message] = []
        for message in history:
            if not any(isinstance(p, EventPart) for p in message.content):
                result.append(message)
                continue
            parts = tuple(TextPart(p.for_model) if isinstance(p, EventPart) else p for p in message.content)
            result.append(replace(message, content=parts))
        return result

    @staticmethod
    def _no_tool_parts(history: list[Message]) -> list[Message]:
        result: list[Message] = []
        for message in history:
            parts = tuple(
                p
                for p in message.content
                if not isinstance(p, ToolUsePart | ToolResultPart | MemoryPart | ReasoningPart)
            )
            if not parts:
                parts = (TextPart(OMITTED_CONSULTATION_MARK),)
            result.append(message if parts == message.content else replace(message, content=parts))
        return result

    @staticmethod
    def _no_empty_texts(history: list[Message]) -> list[Message]:
        result: list[Message] = []
        for message in history:
            if message.role is not Role.ASSISTANT:
                result.append(message)
                continue
            remaining = tuple(p for p in message.content if not (isinstance(p, TextPart) and not p.text.strip()))
            if len(remaining) == len(message.content):
                result.append(message)
                continue
            if not remaining:
                remaining = (TextPart(EMPTY_RESPONSE_MARK),)
            result.append(replace(message, content=remaining))
        return result

    @staticmethod
    def _trim(history: list[Message], provider: ModelProvider, boundary_limit: int) -> tuple[list[Message], int]:
        if not history:
            return [], 0
        if provider.count_tokens(history) <= boundary_limit:
            return history, 0

        low, height = 0, len(history) - 1
        while low < height:
            middle = (low + height) // 2
            if provider.count_tokens(history[middle:]) <= boundary_limit:
                height = middle
            else:
                low = middle + 1
        return history[low:], low
