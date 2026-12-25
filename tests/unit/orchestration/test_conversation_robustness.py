from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest

from proyecto_y.domain.errors import ContextTooLong
from proyecto_y.domain.messages import Message, Role, TextPart
from proyecto_y.domain.streaming import (
    CancelToken,
    Done,
    Failed,
    StreamEvent,
    TextDelta,
    ToolSpec,
    Usage,
)
from proyecto_y.orchestration.context_builder import ContextBuilder
from proyecto_y.orchestration.conversation import Conversation
from proyecto_y.orchestration.policy_gate import PolicyGate
from proyecto_y.orchestration.router import Router
from proyecto_y.providers.catalog import ProviderCatalog
from proyecto_y.providers.estimation import estimate_tokens
from proyecto_y.storage.db import open_db
from proyecto_y.storage.repositories import (
    AuditRepository,
    ConversationRepository,
    MessageRepository,
)


class ProviderComplaining:
    def __init__(self, real_limit: int) -> None:
        self.name = "quejica"
        self.model = "m"
        self.supports_tools = True
        self.supports_images = True
        self.context_limit = 100_000
        self.is_remote = False
        self._real_limit = real_limit
        self.attempts = 0
        self.sizes: list[int] = []

    def count_tokens(self, messages: Sequence[Message]) -> int:
        return estimate_tokens(messages)

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        cancel: CancelToken,
    ) -> AsyncIterator[StreamEvent]:
        self.attempts += 1
        self.sizes.append(len(messages))
        if len(messages) > self._real_limit:
            yield Failed(ContextTooLong("quejica", limit=self._real_limit, current=len(messages)))
            return
        yield TextDelta("ok")
        yield Done(usage=Usage(1, 1, None), stop_reason="stop")


@pytest.fixture
def mount(tmp_path: Path):  # type: ignore[no-untyped-def]
    def _mount(provider: object) -> tuple[Conversation, MessageRepository, int]:
        conn = open_db(tmp_path / "a.db")
        messages = MessageRepository(conn)
        conv = ConversationRepository(conn).create("c")
        catalog = ProviderCatalog({"p": provider})  # type: ignore[dict-item]
        chat = Conversation(
            router=Router(catalog, default="p"),
            context=ContextBuilder(messages),
            gate=PolicyGate(AuditRepository(conn)),
            messages=messages,
        )
        return chat, messages, conv

    return _mount


async def test_retry_once_truncating_when_context_exceeded(mount) -> None:  # type: ignore[no-untyped-def]
    provider = ProviderComplaining(real_limit=3)
    chat, _, conv = mount(provider)

    for i in range(8):
        async for _ in chat.send(conv, f"turno {i}", cancel=CancelToken()):
            pass

    assert provider.attempts > 8
    assert min(provider.sizes) < max(provider.sizes)


async def test_retry_exactly_once_and_then_give_up(mount) -> None:  # type: ignore[no-untyped-def]
    provider = ProviderComplaining(real_limit=0)
    chat, messages, conv = mount(provider)

    for text in ("uno", "dos", "tres"):
        messages.append(
            conv,
            Message(role=Role.USER, content=(TextPart(text),), created_at=datetime.now(UTC)),
        )

    events = [e async for e in chat.send(conv, "hola", cancel=CancelToken())]

    assert provider.attempts == 2
    assert isinstance(events[-1], Failed)
    assert isinstance(events[-1].error, ContextTooLong)


async def test_nothing_to_trim_yields_on_first_attempt(mount) -> None:  # type: ignore[no-untyped-def]
    provider = ProviderComplaining(real_limit=0)
    chat, _, conv = mount(provider)

    events = [e async for e in chat.send(conv, "hola", cancel=CancelToken())]

    assert provider.attempts == 1
    assert isinstance(events[-1], Failed)
