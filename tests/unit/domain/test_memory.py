import dataclasses
from datetime import UTC, datetime

import pytest

from proyecto_y.domain.memory import (
    Fragment,
    IndexState,
    MemoryItem,
    MemoryTurn,
    Retrieved,
)


def _memory_item(**overrides: object) -> MemoryItem:
    base = dict(
        id=1,
        text="alergia al polen",
        origin="usuario",
        conv_id=1,
        message_id=2,
        created=datetime.now(UTC),
        updated=datetime.now(UTC),
        active=True,
    )
    base.update(overrides)
    return MemoryItem(**base)  # type: ignore[arg-type]


def _fragment(**overrides: object) -> Fragment:
    base = dict(
        id=1,
        conv_id=1,
        title="Casa",
        message_id=2,
        text="Usuario: hola\nAsistente: hola",
        moment=datetime.now(UTC),
    )
    base.update(overrides)
    return Fragment(**base)  # type: ignore[arg-type]


def test_memory_is_frozen_and_slots() -> None:
    memory_item = _memory_item()
    assert memory_item.__slots__
    with pytest.raises(dataclasses.FrozenInstanceError):
        memory_item.text = "otra cosa"  # type: ignore[misc]


def test_fragment_is_frozen_with_slots() -> None:
    fragment = _fragment()
    assert fragment.__slots__
    with pytest.raises(dataclasses.FrozenInstanceError):
        fragment.title = "otro"  # type: ignore[misc]


def test_recovered_is_frozen_and_slots() -> None:
    retrieved = Retrieved((_memory_item(),), (_fragment(),))
    assert retrieved.__slots__
    with pytest.raises(dataclasses.FrozenInstanceError):
        retrieved.no_vectors = True  # type: ignore[misc]


def test_turn_memory_is_frozen_and_slots() -> None:
    turn = MemoryTurn(conv_id=1, block="recuerdos...", memories=(_memory_item(),), trimmed_items=0)
    assert turn.__slots__
    with pytest.raises(dataclasses.FrozenInstanceError):
        turn.block = "otro"  # type: ignore[misc]


def test_state_index_is_frozen_and_slots() -> None:
    state = IndexState(model="bge-m3", dims=1024, fragments=10, pending_ones=0, error="", vectors=True)
    assert state.__slots__
    with pytest.raises(dataclasses.FrozenInstanceError):
        state.error = "algo"  # type: ignore[misc]


def test_recovered_accepts_memories_and_fragments_with_trimming() -> None:
    retrieved = Retrieved((_memory_item(),), (_fragment(),), no_vectors=True, trimmed_items=3)
    assert len(retrieved.memories) == 1
    assert len(retrieved.fragments) == 1
    assert retrieved.no_vectors is True
    assert retrieved.trimmed_items == 3
