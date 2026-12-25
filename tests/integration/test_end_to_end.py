import asyncio
from pathlib import Path

import pytest

from proyecto_y.domain.messages import MessageStatus, Role
from proyecto_y.domain.streaming import CancelToken, TextDelta
from proyecto_y.orchestration.context_builder import ContextBuilder
from proyecto_y.orchestration.conversation import Conversation
from proyecto_y.orchestration.policy_gate import PolicyGate
from proyecto_y.orchestration.router import Router
from proyecto_y.providers.catalog import ProviderCatalog
from proyecto_y.providers.ollama import OllamaProvider
from proyecto_y.storage.db import open_db
from proyecto_y.storage.repositories import (
    AuditRepository,
    ConversationRepository,
    MessageRepository,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def chat(tmp_path: Path) -> tuple[Conversation, MessageRepository, int]:
    conn = open_db(tmp_path / "a.db")
    messages = MessageRepository(conn)
    conv = ConversationRepository(conn).create("integracion")
    catalog = ProviderCatalog({"local": OllamaProvider(model="qwen3.5:9b")})
    return (
        Conversation(
            router=Router(catalog, default="local"),
            context=ContextBuilder(messages),
            gate=PolicyGate(AuditRepository(conn)),
            messages=messages,
        ),
        messages,
        conv,
    )


async def test_responds_and_persists(chat) -> None:  # type: ignore[no-untyped-def]
    conversation, messages, conv = chat
    events = [e async for e in conversation.send(conv, "Responde solo con la palabra: listo", cancel=CancelToken())]
    text = "".join(e.text for e in events if isinstance(e, TextDelta))
    assert text.strip()

    history = messages.history(conv)
    assert [m.role for m in history] == [Role.USER, Role.ASSISTANT]
    assert history[1].status is MessageStatus.COMPLETE


async def test_remembers_the_previous_turn(chat) -> None:  # type: ignore[no-untyped-def]
    conversation, _, conv = chat
    async for _ in conversation.send(conv, "Me llamo Marco. Responde solo: vale", cancel=CancelToken()):
        pass

    events = [
        e async for e in conversation.send(conv, "Como me llamo? Responde solo con el nombre.", cancel=CancelToken())
    ]
    text = "".join(e.text for e in events if isinstance(e, TextDelta))
    assert "marco" in text.lower()


async def test_cancel_really_preserves_read_content(chat) -> None:  # type: ignore[no-untyped-def]
    conversation, messages, conv = chat
    cancel = CancelToken()

    async def consume() -> None:
        async for _ in conversation.send(
            conv, "Escribe un ensayo largo sobre la historia de la navegacion.", cancel=cancel
        ):
            pass

    task = asyncio.create_task(consume())
    await asyncio.sleep(2.0)
    cancel.cancel()
    await asyncio.wait_for(task, timeout=15.0)

    assert messages.history(conv)[1].status is MessageStatus.TRUNCADO
