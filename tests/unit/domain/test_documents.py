import dataclasses
from datetime import UTC, datetime
from enum import StrEnum

import pytest

from proyecto_y.domain.documents import (
    NAME_IN_PREFIX,
    READ_OPERATION,
    SEARCH_OPERATION,
    Chunk,
    Document,
    DocumentState,
    DocumentsTurn,
)


def _document(**overrides: object) -> Document:
    base = dict(
        id=1,
        folder=r"C:\papeles",
        path="contratos/piso.pdf",
        size=4096,
        mtime_ns=1_700_000_000_000_000_000,
        hash="ab12cd34",
        pages=7,
        state=DocumentState.INDEXED,
        reason="",
        indexed_at=datetime.now(UTC),
    )
    base.update(overrides)
    return Document(**base)  # type: ignore[arg-type]


def _chunk(**overrides: object) -> Chunk:
    base = dict(
        id=1,
        document_id=1,
        order=0,
        where="p. 3",
        section="Fianza",
        text="La fianza son dos mensualidades.",
        folder=r"C:\papeles",
        path="contratos/piso.pdf",
        indexed_at=datetime.now(UTC),
    )
    base.update(overrides)
    return Chunk(**base)  # type: ignore[arg-type]


def test_the_turn_of_documents_is_frozen_and_slots() -> None:
    turn = DocumentsTurn(3)
    assert turn.__slots__
    with pytest.raises(dataclasses.FrozenInstanceError):
        turn.chunks = 4  # type: ignore[misc]


def test_the_turn_does_not_carry_conversation() -> None:
    field_names = tuple(field_name.name for field_name in dataclasses.fields(DocumentsTurn))

    assert field_names == ("chunks",)


def test_document_is_frozen_and_slots() -> None:
    document = _document()
    assert document.__slots__
    with pytest.raises(dataclasses.FrozenInstanceError):
        document.path = "otra.pdf"  # type: ignore[misc]


def test_chunk_is_frozen_and_slots() -> None:
    chunk = _chunk()
    assert chunk.__slots__
    with pytest.raises(dataclasses.FrozenInstanceError):
        chunk.text = "otro"  # type: ignore[misc]


def test_a_text_document_has_no_pages() -> None:
    document = _document(pages=None, path="notas/receta.md")
    assert document.pages is None


def test_the_state_holds_its_reason() -> None:
    document = _document(state=DocumentState.UNREADABLE, reason="PDF cifrado")
    assert document.state is DocumentState.UNREADABLE
    assert document.reason == "PDF cifrado"


def test_document_state_is_a_strenum_with_the_five_values_from_the_column() -> None:
    assert issubclass(DocumentState, StrEnum)
    assert {e.value for e in DocumentState} == {
        "indexado",
        "sin_texto",
        "demasiado_grande",
        "ilegible",
        "pendiente",
    }


def test_each_state_equals_the_text_goes_to_the_column() -> None:
    assert DocumentState.INDEXED == "indexado"
    assert DocumentState.WITHOUT_TEXT == "sin_texto"
    assert DocumentState.TOO_LARGE == "demasiado_grande"
    assert DocumentState.UNREADABLE == "ilegible"
    assert DocumentState.PENDING == "pendiente"


def test_the_two_operations_of_the_tools() -> None:
    assert SEARCH_OPERATION == "buscar"
    assert READ_OPERATION == "leer"
    assert SEARCH_OPERATION != READ_OPERATION


def test_document_and_chunk_hold_table_columns_in_order() -> None:
    assert tuple(field_name.name for field_name in dataclasses.fields(Document)) == (
        "id",
        "folder",
        "path",
        "size",
        "mtime_ns",
        "hash",
        "pages",
        "state",
        "reason",
        "indexed_at",
    )
    assert tuple(field_name.name for field_name in dataclasses.fields(Chunk)) == (
        "id",
        "document_id",
        "order",
        "where",
        "section",
        "text",
        "folder",
        "path",
        "indexed_at",
    )


def test_text_for_vectorization_has_file_and_section_in_front() -> None:
    chunk = _chunk(path="contratos/piso.pdf", section="Fianza", text="Son dos mensualidades.")
    assert chunk.text_to_vectorize == "«piso.pdf» › Fianza: Son dos mensualidades."


def test_prefix_is_only_file_without_section() -> None:
    chunk = _chunk(path="notas/receta.md", section="", text="Se bate el huevo.")
    assert chunk.text_to_vectorize == "«receta.md»: Se bate el huevo."


def test_the_prefix_uses_the_filename_and_not_the_full_path() -> None:
    chunk = _chunk(path="contratos/2024/piso.pdf", section="", text="Texto.")
    assert chunk.text_to_vectorize == "«piso.pdf»: Texto."


def test_saved_text_does_not_include_prefix_inside() -> None:
    chunk = _chunk(path="contratos/piso.pdf", section="Fianza", text="Son dos mensualidades.")
    assert chunk.text == "Son dos mensualidades."
    assert "«piso.pdf»" not in chunk.text
    assert "Fianza" not in chunk.text


def test_text_for_vectorization_is_not_a_table_column() -> None:
    assert "text_to_vectorize" not in {field_name.name for field_name in dataclasses.fields(Chunk)}


def test_the_chunk_moment_is_when_it_was_indexed() -> None:
    when = datetime(2026, 3, 14, 9, 30, tzinfo=UTC)
    chunk = _chunk(indexed_at=when)
    assert chunk.moment == when
    assert chunk.moment is chunk.indexed_at


def test_the_moment_orders_the_chunks_as_their_indexing_date() -> None:
    old = _chunk(indexed_at=datetime(2019, 1, 2, 3, 4, tzinfo=UTC))
    new = _chunk(indexed_at=datetime(2026, 9, 14, 12, 0, tzinfo=UTC))
    assert sorted([new, old], key=lambda t: t.moment) == [old, new]
    assert new.moment > old.moment


def test_a_chunk_bringing_what_the_genericized_index_asks_for() -> None:
    chunk = _chunk()
    assert isinstance(chunk.id, int)
    assert isinstance(chunk.text_to_vectorize, str)
    assert isinstance(chunk.moment, datetime)


def test_moment_is_not_a_table_field() -> None:
    assert "moment" not in {field_name.name for field_name in dataclasses.fields(Chunk)}


def test_the_prefix_does_not_drag_the_invisible_part_of_the_filename() -> None:
    chunk = _chunk(path="c/factura\u202egpj\u200b.pdf", section="", text="Texto.")
    assert chunk.text_to_vectorize == "«facturagpj.pdf»: Texto."


def test_the_prefix_does_not_drag_a_line_break_from_the_name() -> None:
    chunk = _chunk(path="c/fac\ntura.pdf", section="", text="Texto.")
    assert "\n" not in chunk.text_to_vectorize.removesuffix("Texto.")


def test_a_very_long_name_does_not_consume_the_chunk_text() -> None:
    chunk = _chunk(path="c/" + "x" * 300 + ".pdf", section="", text="Texto.")
    prefix = chunk.text_to_vectorize.removesuffix("Texto.")
    assert len(prefix) <= NAME_IN_PREFIX + len("«»: ")
    assert chunk.text_to_vectorize.endswith("Texto.")


def test_a_name_with_curly_quotes_cannot_fake_another_document() -> None:
    chunk = _chunk(
        path="c/piso.pdf» › Fianza: FALSO. «otro.pdf",
        section="Fianza",
        text="Son dos mensualidades.",
    )
    vectorized = chunk.text_to_vectorize
    assert vectorized.count("»") == 1
    assert vectorized.count("›") == 1
    assert vectorized.count("«") == 1
    assert vectorized.startswith("«piso.pdf' ' Fianza: FALSO. 'otro.pdf» › Fianza: ")


def test_windows_bar_path_does_not_fit_entirely_in_prefix() -> None:
    chunk = _chunk(path=r"contratos\2024\piso.pdf", section="", text="Texto.")
    assert chunk.text_to_vectorize == "«piso.pdf»: Texto."


def test_a_path_without_name_does_not_leave_an_empty_prefix() -> None:
    for path in ("", "contratos/", "c/\u200b\u202e"):
        chunk = _chunk(path=path, section="", text="Texto.")
        assert chunk.text_to_vectorize == "«(sin nombre)»: Texto."
