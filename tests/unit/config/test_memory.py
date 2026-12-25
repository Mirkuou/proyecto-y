import pytest

from proyecto_y.config.memory import (
    MAX_FRAGMENTS,
    MAX_MEMORIES_LIMIT,
    MIN_MEMORIES_LIMIT,
    InvalidMemoryConfig,
    MemoryConfig,
    memory_config,
)


def test_section_da_returns_defaults() -> None:
    config = memory_config({})
    assert config == MemoryConfig(active=True, embeddings="bge-m3", fragments=4, memories_limit=2000)


def test_full_section_is_read() -> None:
    data = {
        "memoria": {
            "activa": False,
            "embeddings": "nomic-embed-text",
            "fragmentos": 7,
            "tope_recuerdos": 5000,
        }
    }
    config = memory_config(data)
    assert config == MemoryConfig(active=False, embeddings="nomic-embed-text", fragments=7, memories_limit=5000)


def test_partial_section_keeps_all_other_defaults() -> None:
    config = memory_config({"memoria": {"activa": False}})
    assert config == MemoryConfig(active=False, embeddings="bge-m3", fragments=4, memories_limit=2000)


def test_section_as_list_notifies_of_brackets() -> None:
    with pytest.raises(InvalidMemoryConfig, match="tabla"):
        memory_config({"memoria": [{"activa": True}]})


def test_unknown_key_failure_not_mentioning_it() -> None:
    with pytest.raises(InvalidMemoryConfig, match="rara") as excinfo:
        memory_config({"memoria": {"rara": 1}})
    assert "tope_recuerdos" in str(excinfo.value)


def test_activate_non_boolean_fails() -> None:
    with pytest.raises(InvalidMemoryConfig, match="activa"):
        memory_config({"memoria": {"activa": "si"}})


@pytest.mark.parametrize("embeddings", ["", "   ", 5])
def test_empty_or_non_textual_embeddings_fail(embeddings: object) -> None:
    with pytest.raises(InvalidMemoryConfig, match="embeddings"):
        memory_config({"memoria": {"embeddings": embeddings}})


def test_embeddings_are_trimmed() -> None:
    assert memory_config({"memoria": {"embeddings": "  bge-m3  "}}).embeddings == "bge-m3"


@pytest.mark.parametrize("fragments", [-1, MAX_FRAGMENTS + 1, True, 3.5])
def test_fragments_out_of_range_or_mistyped_fail(fragments: object) -> None:
    with pytest.raises(InvalidMemoryConfig, match="fragmentos"):
        memory_config({"memoria": {"fragmentos": fragments}})


def test_fragment_limits_inclusive_are_accepted() -> None:
    assert memory_config({"memoria": {"fragmentos": 0}}).fragments == 0
    assert memory_config({"memoria": {"fragmentos": MAX_FRAGMENTS}}).fragments == (MAX_FRAGMENTS)


@pytest.mark.parametrize("memories_limit", [MIN_MEMORIES_LIMIT - 1, MAX_MEMORIES_LIMIT + 1, True, 12.5])
def test_memory_limit_exceeded_or_mistyped_fails(memories_limit: object) -> None:
    with pytest.raises(InvalidMemoryConfig, match="tope_recuerdos"):
        memory_config({"memoria": {"tope_recuerdos": memories_limit}})


def test_memory_limits_inclusive_are_accepted() -> None:
    assert memory_config({"memoria": {"tope_recuerdos": MIN_MEMORIES_LIMIT}}).memories_limit == MIN_MEMORIES_LIMIT
    assert memory_config({"memoria": {"tope_recuerdos": MAX_MEMORIES_LIMIT}}).memories_limit == MAX_MEMORIES_LIMIT


def test_limits_are_spec_limits() -> None:
    assert (MAX_FRAGMENTS, MIN_MEMORIES_LIMIT, MAX_MEMORIES_LIMIT) == (10, 400, 8000)
