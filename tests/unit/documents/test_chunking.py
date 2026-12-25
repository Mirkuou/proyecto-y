import itertools
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from proyecto_y.documents import chunking as module
from proyecto_y.documents.chunking import (
    CHUNKS_PER_DOCUMENT,
    MAX_CHUNK,
    MAX_SECTION,
    NewChunk,
    chunk_text_of,
)
from proyecto_y.documents.extraction import MAX_REASON, Extracted, Failure
from proyecto_y.domain.documents import DocumentState
from proyecto_y.storage.db import open_db
from proyecto_y.storage.repositories import ChunksRepository, DocumentsRepository


def _text(content: str) -> Extracted:
    return Extracted((content,), None)


def _pdf(*pages: str) -> Extracted:
    return Extracted(pages, len(pages))


def _chunks(extracted: Extracted, name: str = "doc.md") -> list[NewChunk]:
    output = chunk_text_of(extracted, name)
    assert not isinstance(output, Failure), output
    return output


def test_an_empty_document_does_not_produce_any_chunk() -> None:
    assert _chunks(_text("")) == []


def test_a_document_with_only_spaces_does_not_hang_the_chunking() -> None:
    assert chunk_text_of(_text("   \n"), "x.md") == []
    assert chunk_text_of(_text(" \t \n \n\t\n"), "x.md") == []


def test_if_predicate_stops_being_constant_loop_blows_up_instead_of_spinning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = iter([None])
    monkeypatch.setattr(module, "_heading", lambda line: next(responses, "Titulo"))
    with pytest.raises(AssertionError, match="no avanzo en la linea 1"):
        chunk_text_of(_text("Texto normal.\n"), "x.md")


def test_an_impossible_chunk_limit_blows_up_instead_of_rotating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "MAX_CHUNK", 0)
    with pytest.raises(AssertionError, match="no deja avanzar el corte"):
        chunk_text_of(_text("una frase cualquiera"), "x.md")


def test_the_two_limits_fit_one_inside_the_other() -> None:
    assert 0 < MAX_SECTION <= MAX_CHUNK


def test_a_document_with_only_spaces_does_not_produce_any_chunk() -> None:
    assert _chunks(_text("   \n\n \t \n   \n")) == []


def test_a_pdf_with_blank_pages_does_not_return_any_chunk() -> None:
    assert _chunks(_pdf("", "  \n ")) == []


def test_an_extracted_item_without_blocks_does_not_blow_up() -> None:
    assert _chunks(Extracted((), None)) == []


def test_section_is_the_last_header_seen() -> None:
    chunks = _chunks(_text("# Contrato\n\nPreambulo.\n\n## Fianza\n\nSon dos mensualidades.\n"))
    assert [chunk.section for chunk in chunks] == ["Contrato", "Fianza"]


def test_a_header_opens_a_new_chunk_even_if_there_is_extra_space() -> None:
    chunks = _chunks(_text("# Uno\n\nA.\n\n# Dos\n\nB.\n"))
    assert len(chunks) == 2
    assert chunks[0].text == "# Uno\n\nA."
    assert chunks[1].text == "# Dos\n\nB."


def test_two_sections_named_likewise_also_cut() -> None:
    chunks = _chunks(_text("## Notas\n\nA.\n\n## Notas\n\nB.\n"))
    assert len(chunks) == 2
    assert [chunk.section for chunk in chunks] == ["Notas", "Notas"]


def test_before_first_header_has_no_section() -> None:
    chunks = _chunks(_text("Parrafo suelto.\n\n# Titulo\n\nDebajo.\n"))
    assert chunks[0].section == ""
    assert chunks[1].section == "Titulo"


def test_header_stays_within_chunk_text() -> None:
    chunks = _chunks(_text("## Fianza\n\nSon dos mensualidades.\n"))
    assert chunks[0].text == "## Fianza\n\nSon dos mensualidades."
    assert chunks[0].section == "Fianza"


def test_section_has_no_tabs_or_extra_spaces() -> None:
    chunks = _chunks(_text("## Fianza\tdel   piso\n\nTexto.\n"))
    assert chunks[0].section == "Fianza del piso"


def test_header_closes_do_not_enter_the_section() -> None:
    chunks = _chunks(_text("### Fianza ###\n\nTexto.\n"))
    assert chunks[0].section == "Fianza"


def test_a_pill_without_title_is_not_a_header() -> None:
    chunks = _chunks(_text("#\n\nTexto.\n"))
    assert chunks[0].section == ""
    assert chunks[0].text.startswith("#")


def test_seven_dots_are_not_a_header() -> None:
    chunks = _chunks(_text("####### Nada\n\nTexto.\n"))
    assert chunks[0].section == ""


def test_a_header_line_exactly_at_the_limit_still_counts_as_a_section() -> None:
    title = "q" * (MAX_SECTION - 3)
    chunks = _chunks(_text(f"## {title}\n\nTexto.\n"))
    assert chunks[0].section == title


def test_one_more_character_and_the_line_stops_being_a_header() -> None:
    title = "q" * (MAX_SECTION - 2)
    chunks = _chunks(_text(f"## {title}\n\nTexto.\n"))
    assert all(chunk.section == "" for chunk in chunks)


def test_a_very_long_line_starting_with_a_hash_is_not_a_section() -> None:
    long = "# " + "palabra " * 40
    chunks = _chunks(_text(f"{long}\n\nTexto normal.\n"))
    assert len(long) > MAX_SECTION
    assert all(chunk.section == "" for chunk in chunks)


def test_two_paragraphs_that_sum_exactly_to_limit_go_in_one_chunk() -> None:
    one, two = "a" * 500, "b" * 498
    chunks = _chunks(_text(f"{one}\n\n{two}\n"))
    assert len(chunks) == 1
    assert len(chunks[0].text) == MAX_CHUNK


def test_one_more_character_and_there_are_two_chunks() -> None:
    one, two = "a" * 500, "b" * 499
    chunks = _chunks(_text(f"{one}\n\n{two}\n"))
    assert len(chunks) == 2
    assert chunks[0].text == one
    assert chunks[1].text == two


def test_short_paragraphs_join_up_to_the_limit() -> None:
    paragraphs = [f"Parrafo numero {i} con un poco de relleno." for i in range(60)]
    chunks = _chunks(_text("\n\n".join(paragraphs)))
    assert 1 < len(chunks) < len(paragraphs)
    assert all(len(chunk.text) <= MAX_CHUNK for chunk in chunks)


@pytest.mark.parametrize(
    ("document", "where_is_the_excess"),
    [
        ("# a" + "#" * 3000, "los cierres de la derecha"),
        ("#" + " " * 5000 + "a", "la separacion entre la almohadilla y el titulo"),
        ("# " + "q" * 1500, "el titulo"),
    ],
    ids=["cierres", "separacion", "titulo"],
)
def test_an_excessive_header_line_does_not_make_an_excessive_chunk(document: str, where_is_the_excess: str) -> None:
    chunks = _chunks(_text(document))
    greater = max(len(chunk.text) for chunk in chunks)
    assert greater <= MAX_CHUNK, f"se cuela por {where_is_the_excess}: {greater} caracteres"


def test_an_overlong_header_line_does_not_lose_anything() -> None:
    document = "# " + " ".join(f"palabra{i}" for i in range(300))
    chunks = _chunks(_text(document))
    assert len(chunks) > 1
    assert " ".join(chunk.text for chunk in chunks) == document


def test_no_chunk_exceeds_limit() -> None:
    document = (
        "# Titulo\n\n"
        + "Frase corta. " * 10
        + "\n\n"
        + "Una frase de relleno para el parrafo largo. " * 60
        + "\n\n"
        + "x" * 2500
        + "\n\n## Otra\n\n"
        + "y " * 900
    )
    chunks = _chunks(_text(document))
    assert all(len(chunk.text) <= MAX_CHUNK for chunk in chunks)


def test_a_paragraph_longer_than_the_limit_split_by_phrases() -> None:
    sentences = [f"Esta es la frase numero {i} del parrafo largo de la prueba." for i in range(30)]
    chunks = _chunks(_text(" ".join(sentences)))
    assert len(chunks) > 1
    assert all(len(chunk.text) <= MAX_CHUNK for chunk in chunks)
    assert all(chunk.text.endswith(".") for chunk in chunks)


def test_split_by_phrases_does_not_miss_a_single_word() -> None:
    sentences = [f"Esta es la frase numero {i} del parrafo largo de la prueba." for i in range(30)]
    whole = " ".join(sentences)
    chunks = _chunks(_text(whole))
    assert "".join("".join(t.text.split()) for t in chunks) == "".join(whole.split())


def test_split_by_phrases_does_not_lose_anything_with_rare_separators() -> None:
    sentences = [f"Frase numero {i} de la prueba de separadores." for i in range(40)]
    for separator in (" ", "\n", "\n  ", "  "):
        whole = separator.join(sentences)
        chunks = _chunks(_text(whole))
        assert "".join("".join(t.text.split()) for t in chunks) == "".join(whole.split()), (
            f"con el separador {separator!r}"
        )


def test_two_chunks_of_the_same_paragraph_are_not_rejoined() -> None:
    document = "a" * 499 + "." + "\n  " + "b" * 497 + "."
    chunks = _chunks(_text(document))
    assert len(chunks) == 2
    assert all(chunk.text in document for chunk in chunks)


def test_a_chunk_does_not_invent_or_lose_anything_that_can_be_read() -> None:
    document = (
        "# Titulo\nPegado al titulo.\n\n" + "a" * 499 + "." + "\n  " + "b" * 497 + ".\n\n\n"
        "Tras dos lineas en blanco.\n   \nTras una linea de espacios.\n\n" + "c" * 1500
    )
    chunks = _chunks(_text(document))
    assert len(chunks) > 3
    legible = "".join(document.split())
    assert "".join("".join(chunk.text.split()) for chunk in chunks) == legible


@pytest.mark.parametrize(
    ("document", "expected"),
    [
        ("Parrafo uno.\n\n\nParrafo dos.", "Parrafo uno.\n\nParrafo dos."),
        ("Parrafo uno.\n   \nParrafo dos.", "Parrafo uno.\n\nParrafo dos."),
        ("Parrafo uno.\n\t\nParrafo dos.", "Parrafo uno.\n\nParrafo dos."),
        ("# Titulo\nTexto.", "# Titulo\n\nTexto."),
    ],
    ids=["dos lineas en blanco", "linea de espacios", "linea de tabulador", "titulo pegado"],
)
def test_block_separations_normalize_to_a_line(document: str, expected: str) -> None:
    assert [chunk.text for chunk in _chunks(_text(document))] == [expected]


def test_a_line_with_only_spaces_separates_two_paragraphs() -> None:
    one, two = "a" * 600, "b" * 600
    assert [chunk.text for chunk in _chunks(_text(f"{one}\n   \n{two}"))] == [one, two]


def test_a_sentence_exactly_at_limit_is_not_split() -> None:
    sentence = ("palabra " * 200)[: MAX_CHUNK - 1].rstrip() + "."
    assert len(sentence) == MAX_CHUNK
    assert " " in sentence
    chunks = _chunks(_text(sentence))
    assert [len(chunk.text) for chunk in chunks] == [MAX_CHUNK]


def test_the_location_does_not_count_the_line_break_starting_the_next_line() -> None:
    chunks = _chunks(_text("a" * 900 + "\n " + "b" * 900))
    assert chunks[0].where == "l. 1"


def test_a_single_sentence_longer_than_limit_is_truncated_by_space() -> None:
    whole = " ".join(f"elemento{i}" for i in range(300))
    chunks = _chunks(_text(whole))
    assert all(len(chunk.text) <= MAX_CHUNK for chunk in chunks)
    assert " ".join(chunk.text for chunk in chunks) == whole


def test_a_line_without_even_a_single_space_is_truncated_at_the_edge() -> None:
    whole = "x" * 2500
    chunks = _chunks(_text(whole))
    assert [len(chunk.text) for chunk in chunks] == [1000, 1000, 500]
    assert "".join(chunk.text for chunk in chunks) == whole


def test_the_location_of_a_text_file_are_its_lines() -> None:
    chunks = _chunks(_text("# Uno\n\nA.\n\n# Dos\n\nB.\n"))
    assert [chunk.where for chunk in chunks] == ["l. 1-3", "l. 5-7"]


def test_a_chunk_of_a_single_line_is_written_without_range() -> None:
    chunks = _chunks(_text("\n\n\n\n\n\nSolo esta linea.\n"))
    assert [chunk.where for chunk in chunks] == ["l. 7"]


def test_blank_lines_at_start_also_count() -> None:
    chunks = _chunks(_text("\n\n\nPrimer parrafo.\nSegunda linea del parrafo.\n"))
    assert chunks[0].where == "l. 4-5"


def test_paragraph_lines_split_by_phrases_do_not_overlap() -> None:
    paragraph = "\n".join(f"Esta es la linea numero {i} del parrafo." for i in range(60))
    chunks = _chunks(_text(paragraph))
    ranges = [chunk.where for chunk in chunks]
    assert len(ranges) > 1
    numbers = [_lines(chunk.where) for chunk in chunks]
    for (_, end), (beginning, _) in itertools.pairwise(numbers):
        assert beginning in (end, end + 1)


def _lines(where: str) -> tuple[int, int]:
    parts = where.removeprefix("l. ").split("-")
    return int(parts[0]), int(parts[-1])


def test_the_location_of_a_pdf_is_its_page() -> None:
    chunks = _chunks(_pdf("Texto de la primera.", "Texto de la segunda."), "manual.pdf")
    assert [chunk.where for chunk in chunks] == ["p. 1", "p. 2"]


def test_a_chunk_does_not_cross_from_one_page_to_the_next() -> None:
    chunks = _chunks(_pdf("Corto.", "Tambien corto."), "manual.pdf")
    assert len(chunks) == 2
    assert chunks[0].text == "Corto."
    assert chunks[1].text == "Tambien corto."


def test_a_long_page_yields_multiple_chunks_with_the_same_page() -> None:
    page = " ".join(f"Frase numero {i} de la pagina." for i in range(80))
    chunks = _chunks(_pdf("Portada del manual.", page), "manual.pdf")
    assert {chunk.where for chunk in chunks} == {"p. 1", "p. 2"}
    assert len([chunk for chunk in chunks if chunk.where == "p. 2"]) > 1


def test_in_a_pdf_headers_are_not_searched() -> None:
    chunks = _chunks(_pdf("# Esto no es un encabezado\n\nY esto tampoco."), "manual.pdf")
    assert len(chunks) == 1
    assert chunks[0].section == ""
    assert chunks[0].text.startswith("# Esto no es un encabezado")


def test_a_document_with_more_than_two_thousand_chunks_is_not_indexed() -> None:
    document = "\n\n".join(f"# Seccion {i}" for i in range(CHUNKS_PER_DOCUMENT + 1))
    failure = chunk_text_of(_text(document), "enorme.md")
    assert isinstance(failure, Failure)
    assert failure.state is DocumentState.TOO_LARGE
    assert "enorme.md" in failure.reason
    assert str(CHUNKS_PER_DOCUMENT) in failure.reason


def test_the_reason_the_limit_does_not_drag_the_raw_filename() -> None:
    document = "\n\n".join(f"# Seccion {i}" for i in range(CHUNKS_PER_DOCUMENT + 1))
    failure = chunk_text_of(_text(document), "factura\u202egpj.dp" + "x" * 250)
    assert isinstance(failure, Failure)
    assert "\u202e" not in failure.reason
    assert len(failure.reason) <= MAX_REASON
    assert "demasiado largo" in failure.reason


def test_the_reason_the_limit_fits_in_one_line() -> None:
    document = "\n\n".join(f"# Seccion {i}" for i in range(CHUNKS_PER_DOCUMENT + 1))
    failure = chunk_text_of(_text(document), "factura\nfalsa.pdf")
    assert isinstance(failure, Failure)
    assert "\n" not in failure.reason


def test_the_limit_reason_still_says_what_file_it_speaks() -> None:
    document = "\n\n".join(f"# Seccion {i}" for i in range(CHUNKS_PER_DOCUMENT + 1))
    failure = chunk_text_of(_text(document), "manual-de-instalacion.md")
    assert isinstance(failure, Failure)
    assert "manual-de-instalacion.md" in failure.reason
    assert str(CHUNKS_PER_DOCUMENT) in failure.reason


def test_exactly_two_thousand_chunks_if_indexed() -> None:
    document = "\n\n".join(f"# Seccion {i}" for i in range(CHUNKS_PER_DOCUMENT))
    chunks = _chunks(_text(document), "grande.md")
    assert len(chunks) == CHUNKS_PER_DOCUMENT


def test_order_is_correlative_from_zero() -> None:
    document = "\n\n".join(f"# Seccion {i}\n\nCuerpo {i}." for i in range(5))
    chunks = _chunks(_text(document))
    assert [chunk.order for chunk in chunks] == list(range(5))


def test_the_file_name_does_not_leak_into_a_chunk_text() -> None:
    chunks = _chunks(_text("# Fianza\n\nSon dos mensualidades.\n"), "contrato.md")
    assert all("contrato.md" not in chunk.text for chunk in chunks)


def test_a_new_chunk_is_the_tuple_that_the_repository_eats() -> None:
    assert NewChunk._fields == ("order", "where", "section", "text")
    chunks = _chunks(_text("## Fianza\n\nSon dos mensualidades.\n"))
    assert tuple(chunks[0]) == (0, "l. 1-3", "Fianza", "## Fianza\n\nSon dos mensualidades.")


@pytest.fixture
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    connection = open_db(tmp_path / "a.db")
    try:
        yield connection
    finally:
        connection.close()


def test_what_exits_chunking_enters_as_is_into_base(conn: sqlite3.Connection) -> None:
    documents = DocumentsRepository(conn)
    chunks_repo = ChunksRepository(conn)
    document_id = documents.high(
        "C:/papeles",
        "contratos/piso.md",
        size=10,
        mtime_ns=1,
        hash_="aa",
        pages=None,
        state=DocumentState.INDEXED,
        reason="",
    )
    output = _chunks(_text("## Fianza\n\nSon dos mensualidades.\n"), "piso.md")
    ids = chunks_repo.add_batch(document_id, output)
    saved_items = chunks_repo.by_ids(ids)
    assert [chunk.section for chunk in saved_items] == ["Fianza"]
    assert [chunk.where for chunk in saved_items] == ["l. 1-3"]
    assert saved_items[0].text == "## Fianza\n\nSon dos mensualidades."
    assert saved_items[0].text_to_vectorize == ("«piso.md» › Fianza: ## Fianza\n\nSon dos mensualidades.")
