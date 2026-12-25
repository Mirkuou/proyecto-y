from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from proyecto_y.documents.extraction import (
    MAX_MB_TEXT,
    MAX_REASON,
    MIN_CHARS_PER_PAGE,
    Extracted,
    Failure,
    extract,
)
from proyecto_y.domain.documents import DocumentState

MB_LIMIT = 10

_HOSTILE_CMAP = """/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CMapName /Hostil def
/CMapType 2 def
1 begincodespacerange
<00> <FF>
endcodespacerange
3 beginbfchar
<41> <202E>
<42> <200B>
<43> <0048>
endbfchar
endcmap
CMapName currentdict /CMap defineresource pop
end
end"""


def _pdf_with(path: Path, pages: list[list[str]], *, cmap: str | None = None, key: str | None = None) -> Path:
    writer = PdfWriter()
    for lines in pages:
        page = writer.add_blank_page(width=612, height=792)
        orders = ["BT", "/F1 12 Tf", "14 TL", "72 720 Td"]
        for line in lines:
            orders.append(f"({line}) Tj")
            orders.append("T*")
        orders.append("ET")
        content = DecodedStreamObject()
        content.set_data("\n".join(orders).encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(content)
        source = DictionaryObject()
        source[NameObject("/Type")] = NameObject("/Font")
        source[NameObject("/Subtype")] = NameObject("/Type1")
        source[NameObject("/BaseFont")] = NameObject("/Helvetica")
        if cmap is not None:
            ordinary = DecodedStreamObject()
            ordinary.set_data(cmap.encode("latin-1"))
            source[NameObject("/ToUnicode")] = writer._add_object(ordinary)
        sources = DictionaryObject()
        sources[NameObject("/F1")] = writer._add_object(source)
        resources = DictionaryObject()
        resources[NameObject("/Font")] = sources
        page[NameObject("/Resources")] = resources
    if key is not None:
        writer.encrypt(key)
    with path.open("wb") as destination:
        writer.write(destination)
    return path


def _line(length: int, filler: str = "x") -> str:
    return filler * length


@pytest.mark.parametrize("extension", [".md", ".txt", ".py", ".csv"])
def test_a_utf_8_text_file_is_read_with_tildes(tmp_path: Path, extension: str) -> None:
    path = tmp_path / f"notas{extension}"
    path.write_text("Año nuevo: ¿qué tal?\n", encoding="utf-8")
    extracted = extract(path, MB_LIMIT)
    assert isinstance(extracted, Extracted)
    assert extracted.text_per_block == ("Año nuevo: ¿qué tal?\n",)


def test_a_spanish_text_file_is_a_single_block_and_has_no_pages(tmp_path: Path) -> None:
    path = tmp_path / "notas.md"
    path.write_text("Uno\n\nDos\n", encoding="utf-8")
    extracted = extract(path, MB_LIMIT)
    assert isinstance(extracted, Extracted)
    assert extracted.pages is None
    assert len(extracted.text_per_block) == 1


@pytest.mark.parametrize("extension", [".md", ".txt"])
def test_an_encoded_file_in_cp1252_is_read_with_accents(tmp_path: Path, extension: str) -> None:
    path = tmp_path / f"viejo{extension}"
    path.write_bytes("Año nuevo: ¿qué tal?\n".encode("cp1252"))
    extracted = extract(path, MB_LIMIT)
    assert isinstance(extracted, Extracted)
    assert extracted.text_per_block == ("Año nuevo: ¿qué tal?\n",)


def test_in_cp_1252_euro_and_typographic_quotes_survive(tmp_path: Path) -> None:
    path = tmp_path / "word.txt"
    path.write_bytes(bytes([0x80, 0x91, 0x92, 0x93, 0x94, 0x85, 0x96]))
    extracted = extract(path, MB_LIMIT)
    assert isinstance(extracted, Extracted)
    assert extracted.text_per_block == ("\u20ac\u2018\u2019\u201c\u201d\u2026\u2013",)


def test_an_unassigned_byte_in_cp_1252_keeps_its_diamond(tmp_path: Path) -> None:
    path = tmp_path / "raro.txt"
    path.write_bytes("hola".encode("cp1252") + bytes([0x81]) + "adios".encode("cp1252"))
    extracted = extract(path, MB_LIMIT)
    assert isinstance(extracted, Extracted)
    assert extracted.text_per_block == ("hola\ufffdadios",)


def test_byte_order_mark_does_not_enter_text(tmp_path: Path) -> None:
    path = tmp_path / "con_bom.txt"
    path.write_bytes(b"\xef\xbb\xbf" + "Título\n".encode())
    extracted = extract(path, MB_LIMIT)
    assert isinstance(extracted, Extracted)
    assert extracted.text_per_block == ("Título\n",)
    assert "\ufeff" not in extracted.text_per_block[0]


def test_a_mid_file_order_marking_also_disappears(tmp_path: Path) -> None:
    path = tmp_path / "medio.txt"
    path.write_text("con\ufefftrato\n", encoding="utf-8")
    extracted = extract(path, MB_LIMIT)
    assert isinstance(extracted, Extracted)
    assert extracted.text_per_block == ("contrato\n",)


def test_windows_line_breaks_are_normalized(tmp_path: Path) -> None:
    path = tmp_path / "windows.txt"
    path.write_bytes(b"Uno\r\nDos\r\n\r\nTres\r\n")
    extracted = extract(path, MB_LIMIT)
    assert isinstance(extracted, Extracted)
    assert extracted.text_per_block == ("Uno\nDos\n\nTres\n",)
    assert "\r" not in extracted.text_per_block[0]


def test_a_carriage_return_from_a_loose_line_is_also_a_line_break(tmp_path: Path) -> None:
    path = tmp_path / "mac.txt"
    path.write_bytes(b"Uno\rDos\r")
    extracted = extract(path, MB_LIMIT)
    assert isinstance(extracted, Extracted)
    assert extracted.text_per_block == ("Uno\nDos\n",)
    assert "␍" not in extracted.text_per_block[0]


def test_line_break_and_tab_survive(tmp_path: Path) -> None:
    path = tmp_path / "codigo.py"
    path.write_text("def f():\n\treturn 1\n", encoding="utf-8")
    extracted = extract(path, MB_LIMIT)
    assert isinstance(extracted, Extracted)
    assert extracted.text_per_block == ("def f():\n\treturn 1\n",)


def test_the_file_text_passes_through_hardening(tmp_path: Path) -> None:
    path = tmp_path / "hostil.md"
    path.write_text("hola\u202emundo\u200by\x07ya\n", encoding="utf-8")
    extracted = extract(path, MB_LIMIT)
    assert isinstance(extracted, Extracted)
    block = extracted.text_per_block[0]
    assert "\u202e" not in block
    assert "\u200b" not in block
    assert block == "holamundoy\u2407ya\n"


def test_a_file_above_the_limit_is_never_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "enorme.txt"
    path.write_bytes(b"a" * (2 * 1024 * 1024))

    def _cannot_be_read(self: Path) -> bytes:
        raise AssertionError(f"{self} se abrio pese a pasarse del tope")

    monkeypatch.setattr(Path, "read_bytes", _cannot_be_read)
    failure = extract(path, 1)
    assert isinstance(failure, Failure)
    assert failure.state is DocumentState.TOO_LARGE
    assert "2.0 MB" in failure.reason
    assert "1 MB" in failure.reason


def test_exactly_at_the_limit_the_file_if_read(tmp_path: Path) -> None:
    path = tmp_path / "justo.txt"
    path.write_bytes(b"a" * (1024 * 1024))
    extracted = extract(path, 1)
    assert isinstance(extracted, Extracted)


def test_more_than_five_megabytes_of_extracted_text_is_too_much(tmp_path: Path) -> None:
    path = tmp_path / "gordo.txt"
    path.write_bytes(b"a" * (MAX_MB_TEXT * 1024 * 1024 + 1))
    failure = extract(path, MB_LIMIT)
    assert isinstance(failure, Failure)
    assert failure.state is DocumentState.TOO_LARGE
    assert "su texto ocupa" in failure.reason


def test_exactly_five_megabytes_of_text_if_indexed(tmp_path: Path) -> None:
    path = tmp_path / "justo.txt"
    path.write_bytes(b"a" * (MAX_MB_TEXT * 1024 * 1024))
    extracted = extract(path, MB_LIMIT)
    assert isinstance(extracted, Extracted)


def test_text_is_measured_in_utf_8_bytes_not_characters(tmp_path: Path) -> None:
    path = tmp_path / "tildes.txt"
    path.write_text("ñ" * (MAX_MB_TEXT * 1024 * 1024 // 2 + 1), encoding="utf-8")
    failure = extract(path, MB_LIMIT)
    assert isinstance(failure, Failure)
    assert failure.state is DocumentState.TOO_LARGE


def test_an_two_page_pdf_returns_text_page_by_page(tmp_path: Path) -> None:
    path = _pdf_with(
        tmp_path / "manual.pdf",
        [
            ["Esta es la pagina uno del manual, con texto de sobra para el umbral."],
            ["Y esta es la pagina dos, tambien con texto de sobra para el umbral."],
        ],
    )
    extracted = extract(path, MB_LIMIT)
    assert isinstance(extracted, Extracted)
    assert extracted.pages == 2
    assert len(extracted.text_per_block) == 2
    assert "pagina uno" in extracted.text_per_block[0]
    assert "pagina dos" in extracted.text_per_block[1]
    assert "pagina dos" not in extracted.text_per_block[0]


def test_the_extension_is_checked_case_insensitive(tmp_path: Path) -> None:
    path = _pdf_with(tmp_path / "INFORME.PDF", [[_line(80, "a")]])
    extracted = extract(path, MB_LIMIT)
    assert isinstance(extracted, Extracted)
    assert extracted.pages == 1


def test_a_scanned_pdf_without_text_layer_is_not_indexed(tmp_path: Path) -> None:
    path = _pdf_with(tmp_path / "escaneado.pdf", [[], [], []])
    failure = extract(path, MB_LIMIT)
    assert isinstance(failure, Failure)
    assert failure.state is DocumentState.WITHOUT_TEXT
    assert "escaneado" in failure.reason


def test_an_empty_cover_does_not_condemn_a_good_pdf(tmp_path: Path) -> None:
    path = _pdf_with(
        tmp_path / "con_portada.pdf",
        [["Contrato"], [], [_line(240, "a")], [_line(240, "b")]],
    )
    extracted = extract(path, MB_LIMIT)
    assert isinstance(extracted, Extracted)
    assert extracted.pages == 4
    assert len(extracted.text_per_block[1]) < MIN_CHARS_PER_PAGE


def test_halfway_at_threshold_counts_as_text_document(tmp_path: Path) -> None:
    path = _pdf_with(tmp_path / "justo.pdf", [[_line(49, "a")], [_line(49, "b")]])
    extracted = extract(path, MB_LIMIT)
    assert isinstance(extracted, Extracted)
    assert sum(len(b) for b in extracted.text_per_block) / 2 == MIN_CHARS_PER_PAGE


def test_one_less_character_and_the_pdf_is_a_scan(tmp_path: Path) -> None:
    path = _pdf_with(tmp_path / "pobre.pdf", [[_line(48, "a")], [_line(49, "b")]])
    failure = extract(path, MB_LIMIT)
    assert isinstance(failure, Failure)
    assert failure.state is DocumentState.WITHOUT_TEXT


def test_an_empty_pdf_has_no_text(tmp_path: Path) -> None:
    path = _pdf_with(tmp_path / "vacio.pdf", [])
    failure = extract(path, MB_LIMIT)
    assert isinstance(failure, Failure)
    assert failure.state is DocumentState.WITHOUT_TEXT
    assert "página" in failure.reason


def test_an_encrypted_pdf_without_a_password_that_remains_ilegible_due_to_its_reason(tmp_path: Path) -> None:
    path = _pdf_with(tmp_path / "cifrado.pdf", [["Secreto"]], key="clave-del-usuario")
    failure = extract(path, MB_LIMIT)
    assert isinstance(failure, Failure)
    assert failure.state is DocumentState.UNREADABLE
    assert "contraseña" in failure.reason


def test_an_encrypted_pdf_with_an_empty_password_that_is_readable(tmp_path: Path) -> None:
    path = _pdf_with(tmp_path / "factura.pdf", [[_line(80, "a")]], key="")
    extracted = extract(path, MB_LIMIT)
    assert isinstance(extracted, Extracted)
    assert extracted.pages == 1
    assert "aaa" in extracted.text_per_block[0]


def test_a_broken_pdf_does_not_raise_the_exception(tmp_path: Path) -> None:
    path = tmp_path / "roto.pdf"
    path.write_bytes(b"esto no es un PDF, ni de lejos")
    failure = extract(path, MB_LIMIT)
    assert isinstance(failure, Failure)
    assert failure.state is DocumentState.UNREADABLE
    assert failure.reason


def test_any_pypdf_exception_ends_in_unreadable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _pdf_with(tmp_path / "normal.pdf", [[_line(80, "a")]])

    def _bursts(*_args: object, **_kwargs: object) -> object:
        raise ValueError("algo raro dentro del PDF")

    monkeypatch.setattr("proyecto_y.documents.extraction.PdfReader", _bursts)
    failure = extract(path, MB_LIMIT)
    assert isinstance(failure, Failure)
    assert failure.state is DocumentState.UNREADABLE
    assert "algo raro dentro del PDF" in failure.reason


def test_the_reason_a_pdf_does_not_drag_breaks_or_invisible_elements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _pdf_with(tmp_path / "normal.pdf", [[_line(80, "a")]])

    def _bursts(*_args: object, **_kwargs: object) -> object:
        raise ValueError("roto\u202eaqui\nsegunda linea")

    monkeypatch.setattr("proyecto_y.documents.extraction.PdfReader", _bursts)
    failure = extract(path, MB_LIMIT)
    assert isinstance(failure, Failure)
    assert "\n" not in failure.reason
    assert "\u202e" not in failure.reason


def test_the_bidi_that_puts_a_pdf_through_its_tounicode_does_not_arrive_raw(tmp_path: Path) -> None:
    path = _pdf_with(
        tmp_path / "hostil.pdf",
        [["ABCola, este es un texto con relleno de sobra para pasar el umbral"]],
        cmap=_HOSTILE_CMAP,
    )
    extracted = extract(path, MB_LIMIT)
    assert isinstance(extracted, Extracted)
    block = extracted.text_per_block[0]
    assert "\u202e" not in block
    assert "\u200b" not in block
    assert block.startswith("Hola, este es un texto")


def test_the_same_hostile_pdf_without_hardening_would_bring_the_invisible(tmp_path: Path) -> None:
    path = _pdf_with(
        tmp_path / "hostil.pdf",
        [["ABCola, este es un texto con relleno de sobra para pasar el umbral"]],
        cmap=_HOSTILE_CMAP,
    )
    raw_value = PdfReader(str(path), strict=False).pages[0].extract_text()
    assert "\u202e" in raw_value
    assert "\u200b" in raw_value


def test_an_file_that_is_now_missing_becomes_unreadable(tmp_path: Path) -> None:
    failure = extract(tmp_path / "fantasma.txt", MB_LIMIT)
    assert isinstance(failure, Failure)
    assert failure.state is DocumentState.UNREADABLE


def test_a_file_that_stops_being_readable_becomes_ilegalible(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "bloqueado.txt"
    path.write_text("hola\n", encoding="utf-8")

    def _cannot_be_done(self: Path) -> bytes:
        raise PermissionError("lo tiene abierto otro programa")

    monkeypatch.setattr(Path, "read_bytes", _cannot_be_done)
    failure = extract(path, MB_LIMIT)
    assert isinstance(failure, Failure)
    assert failure.state is DocumentState.UNREADABLE


def test_file_reason_that_does_not_fit_in_column(tmp_path: Path) -> None:
    failure = extract(tmp_path / ("y" * 200 + ".txt"), MB_LIMIT)
    assert isinstance(failure, Failure)
    assert len(failure.reason) <= MAX_REASON
    assert failure.reason.startswith("no se pudo abrir: ")


def test_file_reason_that_cannot_be_read_fits_in_column(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "bloqueado.txt"
    path.write_text("hola\n", encoding="utf-8")

    def _cannot_be_done(self: Path) -> bytes:
        raise PermissionError("x" * 400)

    monkeypatch.setattr(Path, "read_bytes", _cannot_be_done)
    failure = extract(path, MB_LIMIT)
    assert isinstance(failure, Failure)
    assert len(failure.reason) <= MAX_REASON
    assert failure.reason.startswith("no se pudo leer: ")


def test_the_reason_a_broken_pdf_fits_in_one_column(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _pdf_with(tmp_path / "normal.pdf", [[_line(80, "a")]])

    def _bursts(*_args: object, **_kwargs: object) -> object:
        raise ValueError("x" * 400)

    monkeypatch.setattr("proyecto_y.documents.extraction.PdfReader", _bursts)
    failure = extract(path, MB_LIMIT)
    assert isinstance(failure, Failure)
    assert len(failure.reason) <= MAX_REASON
    assert failure.reason.startswith("no se pudo leer el PDF: ")


def test_file_reason_that_does_not_drag_path(tmp_path: Path) -> None:
    failure = extract(tmp_path / "fantasma.txt", MB_LIMIT)
    assert isinstance(failure, Failure)
    assert "\\\\" not in failure.reason
    assert "fantasma.txt" not in failure.reason


def test_an_extractable_textless_pdf_leaves_no_python_trace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _pdf_with(tmp_path / "raro.pdf", [[_line(80, "a")], [_line(80, "b")]])
    monkeypatch.setattr("pypdf._page.PageObject.extract_text", lambda self, *a, **k: None, raising=False)
    output = extract(path, MB_LIMIT)
    assert isinstance(output, Failure)
    assert output.state is DocumentState.WITHOUT_TEXT
    assert "NoneType" not in output.reason
