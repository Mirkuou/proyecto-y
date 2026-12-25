import dataclasses
from datetime import UTC, datetime

import pytest

from proyecto_y.domain.messages import (
    EventPart,
    ImagePart,
    MemoryPart,
    Message,
    MessageStatus,
    ReasoningPart,
    Role,
    SeenChunk,
    SeenFragment,
    SeenMemory,
    TextPart,
    ToolResultPart,
    ToolUsePart,
)


def test_message_carries_typed_parts_not_a_string() -> None:
    msg = Message(
        role=Role.USER,
        content=(TextPart("hola"), ImagePart(b"\x89PNG", "image/png")),
        created_at=datetime.now(UTC),
    )
    assert len(msg.content) == 2
    assert msg.content[0].text == "hola"
    assert msg.content[1].media_type == "image/png"


def test_message_is_immutable() -> None:
    msg = Message(role=Role.USER, content=(TextPart("hola"),), created_at=datetime.now(UTC))
    with pytest.raises(dataclasses.FrozenInstanceError):
        msg.role = Role.ASSISTANT  # type: ignore[misc]


def test_state_default_is_full() -> None:
    msg = Message(role=Role.ASSISTANT, content=(TextPart("x"),), created_at=datetime.now(UTC))
    assert msg.status is MessageStatus.COMPLETE


def test_tool_parts_keep_their_identifier() -> None:
    use = ToolUsePart(id="t1", name="buscar", input={"q": "gatos"})
    result = ToolResultPart(tool_use_id="t1", content="3 resultados")
    assert use.id == result.tool_use_id
    assert result.is_error is False


def test_flat_text_concatenates_only_text_parts() -> None:
    msg = Message(
        role=Role.ASSISTANT,
        content=(TextPart("hola "), ImagePart(b"x", "image/png"), TextPart("mundo")),
        created_at=datetime.now(UTC),
    )
    assert msg.plain_text() == "hola mundo"


def test_frozen_types_are_not_hashable_due_to_dicts() -> None:
    with pytest.raises(TypeError, match="unhashable"):
        hash(ToolUsePart(id="t1", name="buscar", input={"q": "gatos"}))


def test_memory_part_is_frozen_and_slots() -> None:
    part = MemoryPart(
        memories=(SeenMemory(7, "usuario", "12/07/2026", "alergia"),),
        fragments=(SeenFragment("Casa", "05/07/2026", "Usuario: ..."),),
        no_vectors=True,
        trimmed_items=3,
    )
    assert part.__slots__
    with pytest.raises(dataclasses.FrozenInstanceError):
        part.trimmed_items = 0  # type: ignore[misc]


def test_default_memory_part_has_no_trimming_or_missing_vectors() -> None:
    part = MemoryPart(memories=(), fragments=())
    assert part.no_vectors is False
    assert part.trimmed_items == 0


def test_memory_part_shape_is_content_part() -> None:
    from typing import get_args

    from proyecto_y.domain.messages import ContentPart

    assert MemoryPart in get_args(ContentPart)


def test_flat_text_ignores_memory_part() -> None:
    msg = Message(
        role=Role.ASSISTANT,
        content=(
            MemoryPart(
                memories=(SeenMemory(1, "usuario", "12/07/2026", "alergia"),),
                fragments=(),
            ),
            TextPart("hola"),
        ),
        created_at=datetime.now(UTC),
    )
    assert msg.plain_text() == "hola"


def test_part_is_omitted_from_plain_text_like_images() -> None:
    msg = Message(
        role=Role.USER,
        content=(
            TextPart("antes"),
            EventPart(
                kind="carpeta",
                text="llego archivo.pdf",
                detail="Descargas: 1 archivo",
                moment=datetime.now(UTC),
                for_model="[resultado de sistema:carpeta ...]",
            ),
            TextPart("despues"),
        ),
        created_at=datetime.now(UTC),
    )
    assert msg.plain_text() == "antesdespues"


def test_default_lost_part_is_false() -> None:
    part = EventPart(kind="usb", text="", detail="E: llegó", moment=datetime.now(UTC), for_model="x")
    assert part.lost is False


def test_part_event_is_immutable() -> None:
    part = EventPart(kind="usb", text="", detail="E: llegó", moment=datetime.now(UTC), for_model="x")
    with pytest.raises(dataclasses.FrozenInstanceError):
        part.lost = True  # type: ignore[misc]


def test_seen_chunk_is_frozen_and_slots() -> None:
    seen_text = SeenChunk(document_id=7, file="contrato.pdf", where="p. 3", excerpt="La fianza son...")
    assert seen_text.__slots__
    with pytest.raises(dataclasses.FrozenInstanceError):
        seen_text.file = "otro.pdf"  # type: ignore[misc]


def test_seen_chunk_carries_the_document_id_not_a_path() -> None:
    seen_text = SeenChunk(document_id=7, file="contrato.pdf", where="p. 3", excerpt="x")
    assert seen_text.document_id == 7
    assert "C:" not in seen_text.file


def test_default_memory_part_has_no_documents() -> None:
    part = MemoryPart(memories=(), fragments=())
    assert part.documents == ()


def test_memory_part_holds_turn_document_chunks() -> None:
    part = MemoryPart(
        memories=(),
        fragments=(),
        documents=(
            SeenChunk(document_id=7, file="contrato.pdf", where="p. 3", excerpt="fianza"),
            SeenChunk(document_id=9, file="notas.md", where="l. 12-40", excerpt="ruta"),
        ),
    )
    assert len(part.documents) == 2
    assert part.documents[0].where == "p. 3"
    assert part.documents[1].file == "notas.md"
    with pytest.raises(dataclasses.FrozenInstanceError):
        part.documents = ()  # type: ignore[misc]


def test_plain_text_continues_ignoring_memory_part_with_documents() -> None:
    msg = Message(
        role=Role.ASSISTANT,
        content=(
            MemoryPart(
                memories=(),
                fragments=(),
                documents=(
                    SeenChunk(
                        document_id=7,
                        file="contrato.pdf",
                        where="p. 3",
                        excerpt="la fianza son dos mensualidades",
                    ),
                ),
            ),
            TextPart("hola"),
        ),
        created_at=datetime.now(UTC),
    )
    assert msg.plain_text() == "hola"


def test_seen_chunk_separates_the_section_from_where() -> None:
    seen_text = SeenChunk(
        document_id=7,
        file="contrato.pdf",
        where="p. 3",
        excerpt="La fianza son...",
        section="Fianza",
    )
    assert seen_text.where == "p. 3"
    assert seen_text.section == "Fianza"


def test_a_chunk_without_a_header_has_no_section() -> None:
    seen_text = SeenChunk(document_id=7, file="notas.txt", where="l. 1-40", excerpt="x")
    assert seen_text.section == ""


def test_seen_chunk_carrys_its_five_fields_in_order() -> None:
    field_names = tuple(field_name.name for field_name in dataclasses.fields(SeenChunk))
    assert field_names == ("document_id", "file", "where", "excerpt", "section")
    assert SeenChunk.__slots__ == field_names


def test_reasoning_part_is_frozen_and_slots() -> None:
    part = ReasoningPart("x", 1.5)
    assert part.__slots__
    with pytest.raises(dataclasses.FrozenInstanceError):
        part.text = "otro"  # type: ignore[misc]


def test_default_reasoning_part_is_finished() -> None:
    part = ReasoningPart("x", 1.5)
    assert part.is_finished is True
    assert part.seconds == 1.5


def test_reasoning_part_keeps_its_three_fields_in_order() -> None:
    field_names = tuple(field_name.name for field_name in dataclasses.fields(ReasoningPart))
    assert field_names == ("text", "seconds", "is_finished")
    assert ReasoningPart.__slots__ == field_names


def test_reasoning_part_forms_part_of_content_part() -> None:
    from typing import get_args

    from proyecto_y.domain.messages import ContentPart

    assert ReasoningPart in get_args(ContentPart)


def test_flat_text_ignores_reasoning() -> None:
    msg = Message(
        role=Role.ASSISTANT,
        content=(ReasoningPart("secreto", 2.0), TextPart("hola")),
        created_at=datetime.now(UTC),
    )
    assert msg.plain_text() == "hola"
