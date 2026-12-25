"""Punto de entrada de la memoria."""

from collections.abc import Callable
from datetime import UTC, datetime

from proyecto_y.config.memory import MemoryConfig
from proyecto_y.domain.memory import (
    ASSISTANT_ORIGIN,
    MEMORY_LIMIT,
    USER_ORIGIN,
    Fragment,
    IndexState,
    MemoryItem,
    MemoryTurn,
    Retrieved,
)
from proyecto_y.domain.messages import MemoryPart, Message, MessageStatus, Role
from proyecto_y.domain.streaming import MemoryActionDone
from proyecto_y.memory import blocks
from proyecto_y.memory.index import Index
from proyecto_y.memory.search import normalize
from proyecto_y.memory.tools import FORGET_NAME, REMEMBER_NAME
from proyecto_y.providers.base import ModelProvider
from proyecto_y.storage.repositories import (
    ConversationRepository,
    FragmentsRepository,
    MemoriesRepository,
    MemoryMeta,
    MessageRepository,
)

BACKFILL_LIMIT = 100_000

PRIVATE_REASON = "esta conversación es privada: no se escribe en la memoria"


class Memory:
    def __init__(
        self,
        config: MemoryConfig,
        conversations: ConversationRepository,
        messages: MessageRepository,
        memories: MemoriesRepository,
        fragments: FragmentsRepository,
        index: Index[Fragment],
        meta: MemoryMeta,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._config = config
        self._conversations = conversations
        self._messages = messages
        self._memories = memories
        self._fragments = fragments
        self._index = index
        self._meta = meta
        self._clock = clock

    @property
    def active(self) -> bool:
        return self._config.active

    def prepare_turn(self, conv_id: int) -> MemoryTurn | None:
        if not self.active or self._conversations.is_private(conv_id):
            return None
        actives = tuple(self._memories.list_(only_active=True))
        block, outside = blocks.memories_block(actives, self._config.memories_limit)
        return MemoryTurn(conv_id, block, actives[outside:], outside)

    def fragments_reserve(self, provider: ModelProvider) -> int:
        how_many = self._config.fragments
        if how_many == 0:
            return 0
        moment = self._clock()
        filler = blocks.fragments_message(
            [
                Fragment(
                    id=0,
                    conv_id=0,
                    title="x" * blocks.MAX_TITLE,
                    message_id=0,
                    text="x" * blocks.FRAGMENT_EXCERPT,
                    moment=moment,
                )
                for _ in range(how_many)
            ]
        )
        assert filler is not None
        return provider.count_tokens([filler])

    async def retrieve(self, turn: MemoryTurn, text: str, *, exclude_from: int | None) -> Retrieved:
        fragments, no_vectors = await self._index.search(
            text,
            exclude_conv=turn.conv_id,
            exclude_from=exclude_from,
            k=self._config.fragments,
        )
        return Retrieved(turn.memories, tuple(fragments), no_vectors, turn.trimmed_items)

    def inject(self, context: list[Message], retrieved: Retrieved) -> tuple[list[Message], MemoryPart]:
        part = blocks.memory_part_of(
            retrieved.memories,
            retrieved.fragments,
            no_vectors=retrieved.no_vectors,
            trimmed_items=retrieved.trimmed_items,
        )
        message = blocks.fragments_message(retrieved.fragments)
        if message is None:
            return list(context), part
        position = max(0, len(context) - 1)
        return [*context[:position], message, *context[position:]], part

    def index_round(
        self,
        conv_id: int,
        message_id: int,
        user: str,
        assistant: str,
        moment: datetime,
        state: MessageStatus,
    ) -> None:
        if (
            not self.active
            or state is MessageStatus.FAILED_ITEM
            or not assistant.strip()
            or self._conversations.is_private(conv_id)
        ):
            return
        text = blocks.round_text(user, assistant)
        if self._fragments.add(conv_id, message_id, text, moment) is not None:
            self._index.wake()

    def _private(self, conv_id: int | None) -> bool:
        return conv_id is not None and self._conversations.is_private(conv_id)

    async def remember(self, text: str, conv_id: int | None) -> MemoryActionDone:
        if self._private(conv_id):
            return MemoryActionDone(REMEMBER_NAME, 0, "", PRIVATE_REASON)
        text = " ".join(text.split())
        if not text:
            return MemoryActionDone(REMEMBER_NAME, 0, "", "un recuerdo no puede estar vacío")
        if len(text) > MEMORY_LIMIT:
            return MemoryActionDone(
                REMEMBER_NAME,
                0,
                text[:MEMORY_LIMIT],
                f"un recuerdo no puede pasar de {MEMORY_LIMIT} caracteres",
            )
        key = normalize(text)
        actives = self._memories.list_(only_active=True)
        equal = next((r for r in actives if normalize(r.text) == key), None)
        if equal is None:
            similar = await self._index.similar_memories(text)
            equal = next((r for r in actives if r.id in similar), None)
        if equal is not None:
            return MemoryActionDone(REMEMBER_NAME, equal.id, equal.text, f"ya lo tenía apuntado (#{equal.id})")
        memory_id = self._memories.create(text, ASSISTANT_ORIGIN, conv_id, None)
        await self._index.index_memory(memory_id, text)
        return MemoryActionDone(REMEMBER_NAME, memory_id, text, "")

    async def forget(self, number: int, conv_id: int | None) -> MemoryActionDone:
        if self._private(conv_id):
            return MemoryActionDone(FORGET_NAME, number, "", PRIVATE_REASON)
        memory_item = self._memories.by_id(number)
        if memory_item is None:
            return MemoryActionDone(FORGET_NAME, number, "", f"el recuerdo #{number} no existe")
        if not memory_item.active:
            return MemoryActionDone(FORGET_NAME, number, memory_item.text, f"el recuerdo #{number} ya estaba olvidado")
        self._memories.activate(number, False)
        return MemoryActionDone(FORGET_NAME, number, memory_item.text, "")

    def undo_remember(self, memory_id: int) -> None:
        self.delete(memory_id)

    def undo_forget(self, memory_id: int) -> None:
        self._memories.activate(memory_id, True)

    def list_(self) -> list[MemoryItem]:
        return self._memories.list_()

    async def add(self, text: str) -> int:
        text = self._clean(text)
        memory_id = self._memories.create(text, USER_ORIGIN, None, None)
        await self._index.index_memory(memory_id, text)
        return memory_id

    async def edit(self, memory_id: int, text: str) -> None:
        text = self._clean(text)
        if self._memories.by_id(memory_id) is None:
            return
        self._memories.edit(memory_id, text)
        await self._index.index_memory(memory_id, text)

    @staticmethod
    def _clean(text: str) -> str:
        clean_text = " ".join(text.split())[:MEMORY_LIMIT]
        if not clean_text:
            raise ValueError("un recuerdo no puede estar vacío")
        return clean_text

    def delete(self, memory_id: int) -> None:
        self._memories.delete(memory_id)
        self._index.delete_memory(memory_id)

    def activate(self, memory_id: int, active: bool) -> None:
        self._memories.activate(memory_id, active)

    def is_private(self, conv_id: int) -> bool:
        return self._conversations.is_private(conv_id)

    def mark_private(self, conv_id: int, private: bool) -> None:
        with self._fragments.transaction():
            self._conversations.mark_private(conv_id, private)
            if private:
                self._index.delete_fragments(self._fragments.delete_conversation(conv_id))
            else:
                self._enqueue_rounds(conv_id)
        if not private:
            self._index.wake()

    def forget_conversation(self, conv_id: int) -> None:
        with self._fragments.transaction():
            self._index.delete_fragments(self._fragments.delete_conversation(conv_id))

    def state(self) -> IndexState:
        return self._index.state()

    def reindex(self) -> None:
        self._index.reindex()

    def start_up(self) -> None:
        if not self.active:
            return
        self._index.prepare()
        if self._meta.get("backfill") is None:
            private_items = self._conversations.private_items()
            with self._fragments.transaction():
                for conv_id, _title in self._conversations.list_all():
                    if conv_id not in private_items:
                        self._enqueue_rounds(conv_id)
                self._meta.set("backfill", "1")
        self._index.start_up()

    async def close(self) -> None:
        await self._index.close()

    def _enqueue_rounds(self, conv_id: int) -> None:
        already = self._fragments.indexed_messages(conv_id)
        previous: Message | None = None
        for message_id, message in self._messages.history_with_ids(conv_id, BACKFILL_LIMIT):
            if message.role is Role.USER:
                previous = message
                continue
            if message.role is Role.ASSISTANT and previous is not None:
                if (
                    message.status is not MessageStatus.FAILED_ITEM
                    and message.plain_text().strip()
                    and message_id not in already
                ):
                    self._fragments.add(
                        conv_id,
                        message_id,
                        blocks.round_text(previous.plain_text(), message.plain_text()),
                        message.created_at,
                    )
                previous = None
