import asyncio
import sqlite3
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pytest

from proyecto_y.config.memory import MemoryConfig
from proyecto_y.domain.memory import (
    ASSISTANT_ORIGIN,
    MEMORY_LIMIT,
    USER_ORIGIN,
    Fragment,
    IndexState,
    Retrieved,
)
from proyecto_y.domain.messages import Message, MessageStatus, Role, TextPart
from proyecto_y.domain.streaming import CancelToken
from proyecto_y.memory.blocks import fragments_message
from proyecto_y.memory.index import Index
from proyecto_y.memory.memory import BACKFILL_LIMIT, PRIVATE_REASON, Memory
from proyecto_y.memory.tools import FORGET_NAME, REMEMBER_NAME, Remember
from proyecto_y.providers.fake import FakeEmbedder, FakeProvider
from proyecto_y.storage.db import load_vectors, open_db
from proyecto_y.storage.repositories import (
    ConversationRepository,
    FragmentsRepository,
    MemoriesRepository,
    MemoryMeta,
    MessageRepository,
    VectorsRepository,
)

NOW = datetime(2026, 9, 8, 12, tzinfo=UTC)


@dataclass
class Table:
    conn: sqlite3.Connection
    conversations: ConversationRepository
    messages: MessageRepository
    memories: MemoriesRepository
    fragments: FragmentsRepository
    vectors: VectorsRepository
    meta: MemoryMeta
    embedder: FakeEmbedder
    index: Index

    def memory(self, config: MemoryConfig | None = None, *, index: Index | None = None) -> Memory:
        return Memory(
            MemoryConfig() if config is None else config,
            self.conversations,
            self.messages,
            self.memories,
            self.fragments,
            self.index if index is None else index,
            self.meta,
            clock=lambda: NOW,
        )

    def index_without_vectors(self) -> Index[Fragment]:
        return Index(self.fragments, self.vectors.for_("fragmentos"), self.meta, None, clock=lambda: NOW)

    def conversation(self, title: str = "Charla") -> int:
        return self.conversations.create(title)

    def round_(
        self,
        conv_id: int,
        user: str = "¿Dónde está el médico?",
        assistant: str = "En Málaga, por la tarde",
        *,
        state: MessageStatus = MessageStatus.COMPLETE,
    ) -> int:
        self.messages.append(conv_id, Message(role=Role.USER, content=(TextPart(user),), created_at=NOW))
        return self.messages.append(
            conv_id,
            Message(
                role=Role.ASSISTANT,
                content=(TextPart(assistant),),
                created_at=NOW,
                status=state,
            ),
        )

    def rows(self, table: str) -> int:
        return int(self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


@pytest.fixture
def table(tmp_path: Path) -> Iterator[Table]:
    conn = open_db(tmp_path / "memoria.db")
    assert load_vectors(conn) is None
    meta = MemoryMeta(conn)
    embedder = FakeEmbedder(dims=16)
    fragments = FragmentsRepository(conn)
    vectors = VectorsRepository(conn, meta)
    try:
        yield Table(
            conn,
            ConversationRepository(conn),
            MessageRepository(conn),
            MemoriesRepository(conn),
            fragments,
            vectors,
            meta,
            embedder,
            Index(fragments, vectors.for_("fragmentos"), meta, embedder, clock=lambda: NOW),
        )
    finally:
        conn.close()


async def _until(condition: Callable[[], bool], deadline: float = 3.0) -> None:
    boundary_limit = time.perf_counter() + deadline
    while not condition():
        assert time.perf_counter() < boundary_limit, "se agoto el plazo esperando al bucle"
        await asyncio.sleep(0.005)


def test_the_turn_carries_the_marked_block_of_the_active_ones(table: Table) -> None:
    active = table.memories.create("Soy alérgico a las nueces", USER_ORIGIN, None, None)
    inactive = table.memories.create("Vivía en Cuenca", ASSISTANT_ORIGIN, None, None)
    table.memories.activate(inactive, False)
    conv = table.conversation()

    turn = table.memory().prepare_turn(conv)

    assert turn is not None
    assert turn.conv_id == conv
    assert turn.block.startswith("[resultado de memoria:recuerdos")
    assert "Soy alérgico a las nueces" in turn.block
    assert "Cuenca" not in turn.block
    assert [r.id for r in turn.memories] == [active]
    assert turn.trimmed_items == 0


def test_the_turn_counts_the_memories_that_did_not_fit_and_keeps_the_rest(
    table: Table,
) -> None:
    table.memories.create("a" * 300, USER_ORIGIN, None, None)
    last = table.memories.create("b" * 300, USER_ORIGIN, None, None)
    conv = table.conversation()

    turn = table.memory(MemoryConfig(memories_limit=400)).prepare_turn(conv)

    assert turn is not None
    assert turn.trimmed_items == 1
    assert [r.id for r in turn.memories] == [last]
    assert "a" * 300 not in turn.block
    assert "b" * 300 in turn.block


def test_without_memories_the_turn_bringsthe_empty_block(table: Table) -> None:
    conv = table.conversation()

    turn = table.memory().prepare_turn(conv)

    assert turn is not None
    assert turn.block == ""
    assert turn.memories == ()


def test_with_memory_shutdown_no_turn(table: Table) -> None:
    table.memories.create("Soy alérgico a las nueces", USER_ORIGIN, None, None)
    conv = table.conversation()
    memory = table.memory(MemoryConfig(active=False))

    assert memory.active is False
    assert memory.prepare_turn(conv) is None


def test_in_a_private_no_turn_exists(table: Table) -> None:
    table.memories.create("Soy alérgico a las nueces", USER_ORIGIN, None, None)
    conv = table.conversation()
    table.conversations.mark_private(conv, True)

    assert table.memory().prepare_turn(conv) is None


def test_reservation_covers_largest_history_message_that_can_exit(
    table: Table,
) -> None:
    provider = FakeProvider()
    real_ones = [
        Fragment(
            id=i,
            conv_id=1,
            title="t" * 300,
            message_id=i,
            text="x" * 4000,
            moment=NOW,
        )
        for i in range(1, 5)
    ]
    message = fragments_message(real_ones)
    assert message is not None

    reservation = table.memory(MemoryConfig(fragments=4)).fragments_reserve(provider)

    assert reservation >= provider.count_tokens([message])
    assert reservation > 0


def test_no_fragments_nothing_is_reserved(table: Table) -> None:
    assert table.memory(MemoryConfig(fragments=0)).fragments_reserve(FakeProvider()) == 0


async def test_recover_brings_turn_memories_and_index_fragments(
    table: Table,
) -> None:
    rid = table.memories.create("Soy alérgico a las nueces", USER_ORIGIN, None, None)
    another = table.conversation("Otra")
    memory = table.memory()
    memory.index_round(another, 1, "¿Dónde está el médico?", "En Málaga", NOW, MessageStatus.COMPLETE)
    await table.index.vectorize_pending_once()
    turn = memory.prepare_turn(table.conversation())
    assert turn is not None

    retrieved = await memory.retrieve(turn, "médico", exclude_from=None)

    assert [r.id for r in retrieved.memories] == [rid]
    assert [f.conv_id for f in retrieved.fragments] == [another]
    assert retrieved.no_vectors is False
    assert retrieved.trimmed_items == turn.trimmed_items


async def test_recover_does_not_include_active_conversation_rounds(table: Table) -> None:
    conv = table.conversation()
    memory = table.memory()
    memory.index_round(conv, 1, "¿Dónde está el médico?", "En Málaga", NOW, MessageStatus.COMPLETE)
    await table.index.vectorize_pending_once()
    turn = memory.prepare_turn(conv)
    assert turn is not None

    retrieved = await memory.retrieve(turn, "médico", exclude_from=None)

    assert retrieved.fragments == ()


def _context(*texts: str) -> list[Message]:
    return [Message(role=Role.USER, content=(TextPart(t),), created_at=NOW) for t in texts]


async def _recovered_with_fragment(table: Table) -> Retrieved:
    memory = table.memory()
    another = table.conversation("Otra")
    memory.index_round(another, 1, "¿Dónde está el médico?", "En Málaga", NOW, MessageStatus.COMPLETE)
    await table.index.vectorize_pending_once()
    turn = memory.prepare_turn(table.conversation())
    assert turn is not None
    return await memory.retrieve(turn, "médico", exclude_from=None)


async def test_inject_history_right_before_your_message(table: Table) -> None:
    retrieved = await _recovered_with_fragment(table)
    context = _context("sistema", "lo de antes", "la respuesta de antes", "lo que preguntas hoy")

    new, part = table.memory().inject(context, retrieved)

    assert len(new) == len(context) + 1
    assert new[-1] is context[-1]
    assert new[:3] == context[:3]
    assert "Rondas de conversaciones anteriores" in new[3].plain_text()
    assert [f.title for f in part.fragments] == ["Otra"]


async def test_with_a_single_message_the_history_enters_in_front(table: Table) -> None:
    retrieved = await _recovered_with_fragment(table)
    context = _context("lo que preguntas hoy")

    new, _ = table.memory().inject(context, retrieved)

    assert len(new) == 2
    assert new[1] is context[0]
    assert "Rondas de conversaciones anteriores" in new[0].plain_text()


def test_no_fragments_nothing_is_injected_but_the_part_holds_the_memories(table: Table) -> None:
    table.memories.create("Soy alérgico a las nueces", USER_ORIGIN, None, None)
    memory = table.memory()
    turn = memory.prepare_turn(table.conversation())
    assert turn is not None
    context = _context("lo que preguntas hoy")

    new, part = memory.inject(context, Retrieved(turn.memories, ()))

    assert new == context
    assert new is not context
    assert [r.text for r in part.memories] == ["Soy alérgico a las nueces"]
    assert part.fragments == ()


def test_index_round_saves_the_full_round(table: Table) -> None:
    conv = table.conversation()

    table.memory().index_round(conv, 7, "hola", "mundo", NOW, MessageStatus.COMPLETE)

    (fragment,) = table.fragments.by_ids(table.fragments.conversation_ids(conv))
    assert fragment.message_id == 7
    assert fragment.text == "Usuario: hola\nAsistente: mundo"


async def test_indexing_round_wakes_up_the_vectorizer(table: Table) -> None:
    conv = table.conversation()
    memory = table.memory()
    table.index.start_up()
    try:
        await asyncio.sleep(0.02)

        memory.index_round(conv, 7, "hola", "mundo", NOW, MessageStatus.COMPLETE)

        await _until(lambda: table.fragments.count() == (1, 0))
    finally:
        await table.index.close()


def test_failed_round_does_not_get_indexed(table: Table) -> None:
    conv = table.conversation()

    table.memory().index_round(conv, 7, "hola", "a medias", NOW, MessageStatus.FAILED_ITEM)

    assert table.fragments.conversation_ids(conv) == []


def test_round_without_response_does_not_get_indexed(table: Table) -> None:
    conv = table.conversation()

    table.memory().index_round(conv, 7, "hola", "   \n ", NOW, MessageStatus.TRUNCADO)

    assert table.fragments.conversation_ids(conv) == []


def test_truncated_round_with_text_still_gets_indexed(table: Table) -> None:
    conv = table.conversation()

    table.memory().index_round(conv, 7, "hola", "a med", NOW, MessageStatus.TRUNCADO)

    assert len(table.fragments.conversation_ids(conv)) == 1


def test_in_a_private_no_indexing(table: Table) -> None:
    conv = table.conversation()
    table.conversations.mark_private(conv, True)

    table.memory().index_round(conv, 7, "hola", "mundo", NOW, MessageStatus.COMPLETE)

    assert table.fragments.conversation_ids(conv) == []


def test_with_memory_shutdown_no_indexing(table: Table) -> None:
    conv = table.conversation()

    memory = table.memory(MemoryConfig(active=False))
    memory.index_round(conv, 7, "hola", "mundo", NOW, MessageStatus.COMPLETE)

    assert table.fragments.conversation_ids(conv) == []


def test_indexing_twice_the_same_message_does_not_duplicate(table: Table) -> None:
    conv = table.conversation()
    memory = table.memory()

    memory.index_round(conv, 7, "hola", "mundo", NOW, MessageStatus.COMPLETE)
    memory.index_round(conv, 7, "hola", "mundo", NOW, MessageStatus.COMPLETE)

    assert len(table.fragments.conversation_ids(conv)) == 1


async def test_remember_guards_what_the_user_said_in_his_conversation(table: Table) -> None:
    conv = table.conversation()

    done_item = await table.memory().remember("Soy alérgico a las nueces", conv)

    (memory_item,) = table.memories.list_()
    assert done_item.operation == REMEMBER_NAME
    assert done_item.number == memory_item.id
    assert done_item.text == "Soy alérgico a las nueces"
    assert done_item.reason == ""
    assert memory_item.text == "Soy alérgico a las nueces"
    assert memory_item.origin == ASSISTANT_ORIGIN
    assert memory_item.conv_id == conv
    assert await table.index.similar_memories("Soy alérgico a las nueces") == [memory_item.id]


async def test_in_a_private_no_recuerdo_is_written(table: Table) -> None:
    conv = table.conversation()
    table.conversations.mark_private(conv, True)
    memory = table.memory()

    done_item = await memory.remember("Soy alérgico a las nueces", conv)

    assert done_item.reason == PRIVATE_REASON
    assert done_item.number == 0
    assert table.memories.list_() == []


async def test_in_a_private_nothing_is_forgetten_either(table: Table) -> None:
    conv = table.conversation()
    memory = table.memory()
    first = await memory.remember("Vivo en Málaga", None)
    table.conversations.mark_private(conv, True)

    done_item = await memory.forget(first.number, conv)

    assert done_item.reason == PRIVATE_REASON
    assert [r.active for r in table.memories.list_()] == [True]


async def test_no_conversation_is_written_equally(table: Table) -> None:
    done_item = await table.memory().remember("Vivo en Málaga", None)

    assert done_item.reason == ""
    assert len(table.memories.list_()) == 1


async def test_remember_same_with_other_tildes_creates_nothing(table: Table) -> None:
    memory = table.memory(index=table.index_without_vectors())
    first = await memory.remember("Soy alérgico a las nueces", None)

    second = await memory.remember("soy  ALERGICO a las nueces", None)

    assert second.reason == f"ya lo tenía apuntado (#{first.number})"
    assert second.number == first.number
    assert second.text == "Soy alérgico a las nueces"
    assert len(table.memories.list_()) == 1


async def test_remember_similar_via_vector_also_creates_nothing(table: Table) -> None:
    memory = table.memory()
    first = await memory.remember("Vivo en Málaga desde 2019", None)

    second = await memory.remember("Desde 2019 vivo en Málaga", None)

    assert second.reason == f"ya lo tenía apuntado (#{first.number})"
    assert len(table.memories.list_()) == 1


async def test_memory_of_over_three_hundred_characters_does_not_fit(table: Table) -> None:
    done_item = await table.memory().remember("a" * 5000, None)

    assert str(MEMORY_LIMIT) in done_item.reason
    assert done_item.number == 0
    assert len(done_item.text) == MEMORY_LIMIT
    assert table.memories.list_() == []


async def test_memory_of_exactly_three_hundred_fits(table: Table) -> None:
    done_item = await table.memory().remember("a" * MEMORY_LIMIT, None)

    assert done_item.reason == ""
    assert len(table.memories.list_()) == 1


@pytest.mark.parametrize("text", ["", "   ", "\n\t "])
async def test_an_empty_memory_does_not_enter(table: Table, text: str) -> None:
    done_item = await table.memory().remember(text, None)

    assert done_item.reason == "un recuerdo no puede estar vacío"
    assert done_item.number == 0
    assert table.memories.list_() == []


async def test_remember_folds_spaces_instead_of_only_trimming_them(table: Table) -> None:
    done_item = await table.memory().remember("a\n\n  b\tc", None)

    (memory_item,) = table.memories.list_()
    assert memory_item.text == "a b c"
    assert done_item.text == "a b c"


async def test_disabled_memory_does_not_block_a_new_equal_one(table: Table) -> None:
    memory = table.memory()
    first = await memory.remember("Vivo en Málaga desde 2019", None)
    await memory.forget(first.number, None)

    second = await memory.remember("Vivo en Málaga desde 2019", None)

    assert second.reason == ""
    assert second.number != first.number
    assert len(table.memories.list_()) == 2


async def test_forget_deactivates_the_memory_and_returns_its_text(table: Table) -> None:
    rid = table.memories.create("Soy alérgico a las nueces", USER_ORIGIN, None, None)

    done_item = await table.memory().forget(rid, None)

    assert done_item.operation == FORGET_NAME
    assert done_item.number == rid
    assert done_item.text == "Soy alérgico a las nueces"
    assert done_item.reason == ""
    assert table.memories.list_(only_active=True) == []


async def test_forget_a_number_that_does_not_exist_tells_it(table: Table) -> None:
    done_item = await table.memory().forget(99, None)

    assert done_item.reason == "el recuerdo #99 no existe"
    assert done_item.text == ""


@pytest.mark.parametrize("number", [0, -3])
async def test_forget_zero_or_a_refusal_answers_with_a_sentence(table: Table, number: int) -> None:
    done_item = await table.memory().forget(number, None)

    assert done_item.reason == f"el recuerdo #{number} no existe"


async def test_forget_something_already_forget_tells_it(table: Table) -> None:
    rid = table.memories.create("Soy alérgico a las nueces", USER_ORIGIN, None, None)
    table.memories.activate(rid, False)

    done_item = await table.memory().forget(rid, None)

    assert done_item.reason == f"el recuerdo #{rid} ya estaba olvidado"
    assert done_item.text == "Soy alérgico a las nueces"


async def test_undo_record_deletes_the_memory_and_its_vector(table: Table) -> None:
    memory = table.memory()
    done_item = await memory.remember("Soy alérgico a las nueces", None)

    memory.undo_remember(done_item.number)

    assert table.memories.by_id(done_item.number) is None
    assert await table.index.similar_memories("Soy alérgico a las nueces") == []


async def test_undo_forget_returns_it_to_active(table: Table) -> None:
    rid = table.memories.create("Soy alérgico a las nueces", USER_ORIGIN, None, None)
    memory = table.memory()
    await memory.forget(rid, None)

    memory.undo_forget(rid)

    assert [r.id for r in table.memories.list_(only_active=True)] == [rid]


async def test_the_record_tool_works_with_real_facade(table: Table) -> None:
    conv = table.conversation()
    tool = Remember(table.memory()).for_(conv)

    output = await tool.run({"texto": "Soy alérgico a las nueces"}, CancelToken())

    (memory_item,) = table.memories.list_()
    assert output == f"Recordado (#{memory_item.id}): «Soy alérgico a las nueces»"


async def test_add_saves_user_memory_and_indexes_it(table: Table) -> None:
    rid = await table.memory().add("Prefiero el té verde")

    (memory_item,) = table.memories.list_()
    assert memory_item.id == rid
    assert memory_item.text == "Prefiero el té verde"
    assert memory_item.origin == USER_ORIGIN
    assert memory_item.conv_id is None
    assert await table.index.similar_memories("Prefiero el té verde") == [rid]


@pytest.mark.parametrize("text", ["", "   "])
async def test_adding_empty_item_is_program_error(table: Table, text: str) -> None:
    with pytest.raises(ValueError):
        await table.memory().add(text)

    assert table.memories.list_() == []


async def test_add_trims_to_limit(table: Table) -> None:
    rid = await table.memory().add("b" * 400)

    memory_item = table.memories.by_id(rid)
    assert memory_item is not None
    assert memory_item.text == "b" * MEMORY_LIMIT


async def test_add_folds_spaces_as_remember(table: Table) -> None:
    rid = await table.memory().add("a\n\n  b\tc")

    memory_item = table.memories.by_id(rid)
    assert memory_item is not None
    assert memory_item.text == "a b c"


async def test_editing_changes_text_and_reindexes(table: Table) -> None:
    memory = table.memory()
    rid = await memory.add("Prefiero el té verde")

    await memory.edit(rid, "Corro los martes por Málaga")

    memory_item = table.memories.by_id(rid)
    assert memory_item is not None
    assert memory_item.text == "Corro los martes por Málaga"
    assert await table.index.similar_memories("Corro los martes por Málaga") == [rid]
    assert await table.index.similar_memories("Prefiero el té verde") == []


async def test_edit_trims_to_limit(table: Table) -> None:
    memory = table.memory()
    rid = await memory.add("Prefiero el té verde")

    await memory.edit(rid, "b" * 400)

    memory_item = table.memories.by_id(rid)
    assert memory_item is not None
    assert memory_item.text == "b" * MEMORY_LIMIT


async def test_edit_folds_spaces_like_memory(table: Table) -> None:
    memory = table.memory()
    rid = await memory.add("Prefiero el té verde")

    await memory.edit(rid, "a\n\n  b\tc")

    memory_item = table.memories.by_id(rid)
    assert memory_item is not None
    assert memory_item.text == "a b c"


async def test_editing_to_empty_is_a_program_error(table: Table) -> None:
    memory = table.memory()
    rid = await memory.add("Prefiero el té verde")

    with pytest.raises(ValueError):
        await memory.edit(rid, "   ")

    memory_item = table.memories.by_id(rid)
    assert memory_item is not None
    assert memory_item.text == "Prefiero el té verde"


async def test_edit_nonexistent_memory_does_not_leave_orphan_vector(table: Table) -> None:
    memory = table.memory()
    rid = await memory.add("Prefiero el té verde")

    await memory.edit(rid + 99, "Corro los martes por Málaga")

    assert [r.id for r in table.memories.list_()] == [rid]
    assert await table.index.similar_memories("Corro los martes por Málaga") == []


async def test_delete_takes_the_memory_and_its_vector(table: Table) -> None:
    memory = table.memory()
    rid = await memory.add("Prefiero el té verde")

    memory.delete(rid)

    assert table.memories.by_id(rid) is None
    assert await table.index.similar_memories("Prefiero el té verde") == []


async def test_activate_removes_and_returns_memory_of_active_items(table: Table) -> None:
    memory = table.memory()
    rid = await memory.add("Prefiero el té verde")

    memory.activate(rid, False)
    assert table.memories.list_(only_active=True) == []

    memory.activate(rid, True)
    assert [r.id for r in table.memories.list_(only_active=True)] == [rid]


async def test_list_fetches_all_active_memories_or_not(table: Table) -> None:
    memory = table.memory()
    first = await memory.add("Prefiero el té verde")
    second = await memory.add("Corro los martes")
    memory.activate(second, False)

    assert [r.id for r in memory.list_()] == [first, second]


async def test_mark_private_deletes_its_fragments_and_vectors(table: Table) -> None:
    conv = table.conversation()
    memory = table.memory()
    memory.index_round(conv, 7, "hola", "mundo", NOW, MessageStatus.COMPLETE)
    await table.index.vectorize_pending_once()
    assert table.rows("vec_fragmentos") == 1

    memory.mark_private(conv, True)

    assert memory.is_private(conv) is True
    assert table.fragments.conversation_ids(conv) == []
    assert table.rows("vec_fragmentos") == 0


def test_stop_being_private_requeues_missing_rounds(table: Table) -> None:
    conv = table.conversation()
    first = table.round_(conv, "hola", "mundo")
    second = table.round_(conv, "¿y el médico?", "en Málaga")
    memory = table.memory()
    memory.index_round(conv, first, "hola", "mundo", NOW, MessageStatus.COMPLETE)

    memory.mark_private(conv, False)

    assert memory.is_private(conv) is False
    assert table.fragments.indexed_messages(conv) == frozenset({first, second})


def test_return_from_private_recovers_deleted_rounds(table: Table) -> None:
    conv = table.conversation()
    assistant = table.round_(conv, "hola", "mundo")
    memory = table.memory()
    memory.index_round(conv, assistant, "hola", "mundo", NOW, MessageStatus.COMPLETE)
    memory.mark_private(conv, True)
    assert table.fragments.conversation_ids(conv) == []

    memory.mark_private(conv, False)

    assert table.fragments.indexed_messages(conv) == frozenset({assistant})


def test_orphaned_response_does_not_create_a_second_round(table: Table) -> None:
    conv = table.conversation()
    table.round_(conv, "hola", "mundo")
    orphan = table.messages.append(
        conv,
        Message(role=Role.ASSISTANT, content=(TextPart("sin pregunta"),), created_at=NOW),
    )

    table.memory().mark_private(conv, False)

    assert orphan not in table.fragments.indexed_messages(conv)
    assert len(table.fragments.conversation_ids(conv)) == 1


async def test_if_delete_vectors_fails_the_conversation_does_not_remain_partial(
    table: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    conv = table.conversation()
    memory = table.memory()
    memory.index_round(conv, 7, "hola", "mundo", NOW, MessageStatus.COMPLETE)
    await table.index.vectorize_pending_once()

    def bursts(_ids: list[int]) -> None:
        raise RuntimeError("database is locked")

    monkeypatch.setattr(table.index, "delete_fragments", bursts)

    with pytest.raises(RuntimeError):
        memory.mark_private(conv, True)

    assert memory.is_private(conv) is False
    assert len(table.fragments.conversation_ids(conv)) == 1
    assert table.rows("vec_fragmentos") == 1


async def test_return_from_private_wakes_vectorizer(table: Table) -> None:
    conv = table.conversation()
    table.round_(conv, "hola", "mundo")
    memory = table.memory()
    memory.mark_private(conv, True)
    table.index.start_up()
    try:
        await asyncio.sleep(0.02)

        memory.mark_private(conv, False)

        await _until(lambda: table.fragments.count() == (1, 0))
    finally:
        await table.index.close()


async def test_forgetting_a_conversation_deletes_its_fragments_and_vectors(table: Table) -> None:
    conv = table.conversation()
    memory = table.memory()
    memory.index_round(conv, 7, "hola", "mundo", NOW, MessageStatus.COMPLETE)
    await table.index.vectorize_pending_once()

    memory.forget_conversation(conv)
    table.conversations.delete(conv)

    assert table.fragments.count() == (0, 0)
    assert table.rows("vec_fragmentos") == 0


async def test_if_delete_vectors_of_a_conversation_fails_not_even_a_fragment_is_removed(
    table: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    conv = table.conversation()
    memory = table.memory()
    memory.index_round(conv, 7, "hola", "mundo", NOW, MessageStatus.COMPLETE)
    await table.index.vectorize_pending_once()

    def bursts(_ids: list[int]) -> None:
        raise RuntimeError("database is locked")

    monkeypatch.setattr(table.index, "delete_fragments", bursts)

    with pytest.raises(RuntimeError):
        memory.forget_conversation(conv)

    assert len(table.fragments.conversation_ids(conv)) == 1
    assert table.rows("vec_fragmentos") == 1


def test_the_backfill_looks_beyond_a_turn_limit() -> None:
    assert BACKFILL_LIMIT > MessageRepository.DEFAULT_LIMIT


async def test_starting_indexes_at_once_the_rounds_that_were_already_there(table: Table) -> None:
    normal = table.conversation("Normal")
    assistant = table.round_(normal, "hola", "mundo")
    private = table.conversation("Privada")
    table.round_(private, "un secreto", "otro secreto")
    table.conversations.mark_private(private, True)
    failed_row = table.conversation("Fallida")
    table.round_(failed_row, "hola", "a medias", state=MessageStatus.FAILED_ITEM)
    memory = table.memory()

    memory.start_up()
    try:
        assert table.fragments.indexed_messages(normal) == frozenset({assistant})
        assert table.fragments.conversation_ids(private) == []
        assert table.fragments.conversation_ids(failed_row) == []
        (fragment,) = table.fragments.by_ids(table.fragments.conversation_ids(normal))
        assert fragment.text == "Usuario: hola\nAsistente: mundo"
        assert table.meta.get("backfill") == "1"
    finally:
        await memory.close()


async def test_the_backfill_does_not_index_a_silent_round(table: Table) -> None:
    conv = table.conversation()
    with_text = table.round_(conv, "hola", "mundo")
    table.round_(conv, "y esto", "   \n ", state=MessageStatus.TRUNCADO)
    memory = table.memory()

    memory.start_up()
    try:
        assert table.fragments.indexed_messages(conv) == frozenset({with_text})
    finally:
        await memory.close()


async def test_the_backfill_runs_once_only(table: Table) -> None:
    conv = table.conversation()
    table.round_(conv, "hola", "mundo")
    memory = table.memory()
    memory.start_up()
    try:
        table.fragments.delete_conversation(conv)

        memory.start_up()

        assert table.fragments.conversation_ids(conv) == []
    finally:
        await memory.close()


async def test_with_memory_shut_down_start_does_nothing(table: Table) -> None:
    conv = table.conversation()
    table.round_(conv, "hola", "mundo")

    table.memory(MemoryConfig(active=False)).start_up()

    assert table.fragments.count() == (0, 0)
    assert table.meta.get("backfill") is None


async def test_close_closes_the_index(table: Table) -> None:
    await table.memory().close()

    assert table.embedder.closed is True


async def test_the_state_is_the_index(table: Table) -> None:
    conv = table.conversation()
    memory = table.memory()
    memory.index_round(conv, 7, "hola", "mundo", NOW, MessageStatus.COMPLETE)

    state = memory.state()

    assert isinstance(state, IndexState)
    assert state.model == "falso"
    assert state.fragments == 1
    assert state.pending_ones == 1


async def test_reindex_returns_all_fragments_to_queue(table: Table) -> None:
    conv = table.conversation()
    memory = table.memory()
    memory.index_round(conv, 7, "hola", "mundo", NOW, MessageStatus.COMPLETE)
    await table.index.vectorize_pending_once()
    assert memory.state().pending_ones == 0

    memory.reindex()

    assert memory.state().pending_ones == 1
