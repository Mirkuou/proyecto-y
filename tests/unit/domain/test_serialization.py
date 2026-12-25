import json
from datetime import UTC, datetime, timedelta, timezone

import pytest

from proyecto_y.domain.messages import (
    EventPart,
    ImagePart,
    MemoryPart,
    ReasoningPart,
    SeenChunk,
    SeenFragment,
    SeenMemory,
    TextPart,
    ToolResultPart,
    ToolUsePart,
)
from proyecto_y.domain.serialization import parts_from_json, parts_to_json


def test_round_trip_preserves_all_parts() -> None:
    original = (
        TextPart("hola"),
        ImagePart(b"\x89PNG\r\n\x1a\n", "image/png"),
        ToolUsePart(id="t1", name="buscar", input={"q": "gatos", "n": 3}),
        ToolResultPart(tool_use_id="t1", content="3 resultados", is_error=False),
        MemoryPart(
            memories=(SeenMemory(7, "usuario", "12/07/2026", "alergia"),),
            fragments=(SeenFragment("Casa", "05/07/2026", "Usuario: ..."),),
            no_vectors=True,
            trimmed_items=3,
        ),
    )
    assert parts_from_json(parts_to_json(original)) == original


def test_image_bytes_survive_the_trip() -> None:
    raw_items = bytes(range(256))
    (part,) = parts_from_json(parts_to_json((ImagePart(raw_items, "image/png"),)))
    assert isinstance(part, ImagePart)
    assert part.data == raw_items


def test_result_is_valid_json() -> None:
    text = parts_to_json((TextPart("con acentos: ñáé"),))
    assert json.loads(text)[0]["text"] == "con acentos: ñáé"


def test_an_unknown_type_fails_to_read_instead_of_getting_lost() -> None:
    with pytest.raises(ValueError, match="desconocido"):
        parts_from_json('[{"tipo": "inventado"}]')


def test_empty_list() -> None:
    assert parts_from_json(parts_to_json(())) == ()


def test_a_corrupt_row_raises_valueerror_not_keyerror() -> None:
    with pytest.raises(ValueError, match="ilegible"):
        parts_from_json('[{"tipo": "texto"}]')


def test_corrupt_base64_is_detected_instead_of_returning_erroneous_bytes() -> None:
    broken = '[{"tipo": "imagen", "data": "aG!!!VsbG8=", "media_type": "image/png"}]'
    with pytest.raises(ValueError):
        parts_from_json(broken)


def test_nested_tool_arguments_survive() -> None:
    original = (ToolUsePart(id="t1", name="buscar", input={"f": {"a": [1, 2, {"b": None}]}}),)
    assert parts_from_json(parts_to_json(original)) == original


def test_memory_part_survives_the_round_trip() -> None:
    original = (
        MemoryPart(
            memories=(SeenMemory(7, "usuario", "12/07/2026", "alergia"),),
            fragments=(SeenFragment("Casa", "05/07/2026", "Usuario: ..."),),
            no_vectors=True,
            trimmed_items=3,
        ),
    )
    assert parts_from_json(parts_to_json(original)) == original


def test_event_round_trip_part_preserves_everything() -> None:
    moment = datetime(2026, 9, 4, 9, 0, tzinfo=UTC)
    original = (
        EventPart(
            kind="carpeta",
            text="llego archivo.pdf",
            detail="Descargas: 1 archivo",
            moment=moment,
            for_model="[resultado de sistema:carpeta ...]",
            lost=True,
        ),
    )
    assert parts_from_json(parts_to_json(original)) == original


def test_empty_memory_part_survives_the_trip() -> None:
    original = (MemoryPart(memories=(), fragments=()),)
    assert parts_from_json(parts_to_json(original)) == original


def test_memory_part_serializes_with_memory_type() -> None:
    text = parts_to_json((MemoryPart(memories=(), fragments=(), no_vectors=False, trimmed_items=0),))
    raw_value = json.loads(text)[0]
    assert raw_value["tipo"] == "memoria"
    assert raw_value["recuerdos"] == []
    assert raw_value["fragmentos"] == []
    assert raw_value["sin_vectores"] is False
    assert raw_value["recortados"] == 0


def test_memory_part_without_trimmed_in_json_reads_zero() -> None:
    raw_value = '[{"tipo": "memoria", "recuerdos": [], "fragmentos": []}]'
    (part,) = parts_from_json(raw_value)
    assert isinstance(part, MemoryPart)
    assert part.trimmed_items == 0


def test_memory_part_without_missing_vectors_in_json_reads_false() -> None:
    raw_value = '[{"tipo": "memoria", "recuerdos": [], "fragmentos": []}]'
    (part,) = parts_from_json(raw_value)
    assert isinstance(part, MemoryPart)
    assert part.no_vectors is False


def test_memory_part_with_malformed_memories_fails_as_valueerror() -> None:
    raw_value = '[{"tipo": "memoria", "recuerdos": "no es una lista", "fragmentos": []}]'
    with pytest.raises(ValueError, match="ilegible"):
        parts_from_json(raw_value)


def test_default_lost_part_is_false_when_returning() -> None:
    moment = datetime(2026, 9, 4, 9, 0, tzinfo=UTC)
    original = (EventPart(kind="usb", text="", detail="E: llegó", moment=moment, for_model="x"),)
    (round_,) = parts_from_json(parts_to_json(original))
    assert round_.lost is False


def test_an_old_event_row_without_loss_is_read_as_false() -> None:
    text = (
        '[{"tipo": "evento", "tipo_evento": "usb", "texto": "", "detalle": "E: llegó",'
        ' "momento": "2026-09-04T09:00:00+00:00", "para_modelo": "x"}]'
    )
    (part,) = parts_from_json(text)
    assert isinstance(part, EventPart)
    assert part.lost is False


def test_moment_naive_part_event_rejects_on_write() -> None:
    naive = datetime(2026, 9, 4, 9, 0)
    with pytest.raises(ValueError, match="naive"):
        parts_to_json((EventPart(kind="usb", text="", detail="", moment=naive, for_model="x"),))


def test_moment_vulnerable_part_becomes_aware_in_utc() -> None:
    another_zone = datetime(2026, 9, 4, 4, 0, tzinfo=timezone(timedelta(hours=-5)))
    original = (EventPart(kind="usb", text="", detail="", moment=another_zone, for_model="x"),)
    raw_value = parts_to_json(original)
    (round_,) = parts_from_json(raw_value)
    assert round_.moment.tzinfo is not None
    assert round_.moment == another_zone
    assert round_.moment.utcoffset() == timedelta(0)
    assert '"momento": "2026-09-04T09:00:00+00:00"' in raw_value


def test_part_event_from_illisible_moment_exits_as_valueerror() -> None:
    text = (
        '[{"tipo": "evento", "tipo_evento": "usb", "texto": "", "detalle": "",'
        ' "momento": "ayer por la tarde", "para_modelo": "x"}]'
    )
    with pytest.raises(ValueError, match="Parte de tipo 'evento' ilegible"):
        parts_from_json(text)


def test_an_unknown_part_type_is_not_confused_with_an_illegible_row() -> None:
    with pytest.raises(ValueError, match="Tipo de parte desconocido: 'runa'"):
        parts_from_json('[{"tipo": "runa"}]')


_ROW_OF_4A = (
    '[{"tipo": "memoria", "recuerdos": [{"numero": 7, "origen": "usuario",'
    ' "fecha": "12/07/2026", "texto": "alergia"}], "fragmentos": [{"titulo": "Casa",'
    ' "fecha": "05/07/2026", "extracto": "Usuario: ..."}], "sin_vectores": true,'
    ' "recortados": 3}]'
)


def _part_of_4a() -> MemoryPart:
    return MemoryPart(
        memories=(SeenMemory(7, "usuario", "12/07/2026", "alergia"),),
        fragments=(SeenFragment("Casa", "05/07/2026", "Usuario: ..."),),
        no_vectors=True,
        trimmed_items=3,
    )


def test_memory_part_with_documents_survives_the_round_trip() -> None:
    original = (
        MemoryPart(
            memories=(SeenMemory(7, "usuario", "12/07/2026", "alergia"),),
            fragments=(SeenFragment("Casa", "05/07/2026", "Usuario: ..."),),
            documents=(
                SeenChunk(document_id=7, file="contrato.pdf", where="p. 3", excerpt="fianza"),
                SeenChunk(document_id=9, file="notas.md", where="l. 12-40", excerpt="ruta"),
            ),
            no_vectors=True,
            trimmed_items=3,
        ),
    )
    assert parts_from_json(parts_to_json(original)) == original


def test_documents_are_written_with_id_not_path() -> None:
    text = parts_to_json(
        (
            MemoryPart(
                memories=(),
                fragments=(),
                documents=(SeenChunk(document_id=7, file="contrato.pdf", where="p. 3", excerpt="fianza"),),
            ),
        )
    )
    raw_value = json.loads(text)[0]
    assert raw_value["documentos"] == [
        {
            "documento_id": 7,
            "fichero": "contrato.pdf",
            "donde": "p. 3",
            "extracto": "fianza",
            "seccion": "",
        }
    ]


def test_an_old_memory_row_without_documents_is_read_with_empty_tuple() -> None:
    (part,) = parts_from_json(_ROW_OF_4A)
    assert isinstance(part, MemoryPart)
    assert part.documents == ()
    assert part == _part_of_4a()


def test_partial_memory_without_documents_writes_same_as_before_4b() -> None:
    assert parts_to_json((_part_of_4a(),)) == _ROW_OF_4A
    assert "documentos" not in parts_to_json((MemoryPart(memories=(), fragments=()),))


def test_memory_part_with_malformed_documents_fails_as_valueerror() -> None:
    raw_value = '[{"tipo": "memoria", "recuerdos": [], "fragmentos": [], "documentos": "no es una lista"}]'
    with pytest.raises(ValueError, match="ilegible"):
        parts_from_json(raw_value)


def test_a_chunk_without_the_document_id_has_an_illegible_row() -> None:
    raw_value = (
        '[{"tipo": "memoria", "recuerdos": [], "fragmentos": [],'
        ' "documentos": [{"fichero": "c.pdf", "donde": "p. 1", "extracto": "x"}]}]'
    )
    with pytest.raises(ValueError, match="ilegible"):
        parts_from_json(raw_value)


def test_section_of_a_chunk_survives_the_outbound_and_return_trip() -> None:
    original = (
        MemoryPart(
            memories=(),
            fragments=(),
            documents=(
                SeenChunk(
                    document_id=7,
                    file="contrato.pdf",
                    where="p. 3",
                    excerpt="fianza",
                    section="Fianza y garantias",
                ),
            ),
        ),
    )
    (part,) = parts_from_json(parts_to_json(original))
    assert isinstance(part, MemoryPart)
    assert part.documents[0].section == "Fianza y garantias"
    assert parts_from_json(parts_to_json(original)) == original


def test_a_chunk_without_a_section_key_is_read_with_an_empty_string() -> None:
    raw_value = (
        '[{"tipo": "memoria", "recuerdos": [], "fragmentos": [],'
        ' "documentos": [{"documento_id": 7, "fichero": "notas.txt",'
        ' "donde": "l. 1-40", "extracto": "x"}]}]'
    )
    (part,) = parts_from_json(raw_value)
    assert isinstance(part, MemoryPart)
    assert part.documents[0].section == ""
    assert part.documents[0].where == "l. 1-40"


@pytest.mark.parametrize("is_finished", [True, False])
def test_reasoning_part_go_and_come(is_finished: bool) -> None:
    original = (ReasoningPart("Veamos: el usuario pide...", 17.5, is_finished=is_finished),)
    (round_,) = parts_from_json(parts_to_json(original))
    assert round_ == original[0]
    assert isinstance(round_, ReasoningPart)
    assert round_.is_finished is is_finished


@pytest.mark.parametrize("seconds", [0.96, 16.987654321])
def test_seconds_return_exactly(seconds: float) -> None:
    (round_,) = parts_from_json(parts_to_json((ReasoningPart("x", seconds),)))
    assert isinstance(round_, ReasoningPart)
    assert round_.seconds == seconds


def test_reasoning_part_is_written_with_its_exact_form() -> None:
    text = parts_to_json((ReasoningPart("Veamos", 17.5, is_finished=False),))
    assert json.loads(text) == [{"tipo": "razonamiento", "texto": "Veamos", "segundos": 17.5, "terminado": False}]
    assert text == ('[{"tipo": "razonamiento", "texto": "Veamos", "segundos": 17.5, "terminado": false}]')


def test_reasoning_text_returns_letter_by_letter() -> None:
    literal = "\n  Pienso en [x](toggle:0) y en plegar:3 — ¿ñandú?  \n\n"
    original = (ReasoningPart(literal, 2.25),)
    (round_,) = parts_from_json(parts_to_json(original))
    assert isinstance(round_, ReasoningPart)
    assert round_.text == literal


def test_zero_second_reasoning_is_readable() -> None:
    (round_,) = parts_from_json(parts_to_json((ReasoningPart("x", 0.0),)))
    assert isinstance(round_, ReasoningPart)
    assert round_.seconds == 0.0


def test_integer_seconds_in_row_are_read_as_float() -> None:
    raw_value = '[{"tipo": "razonamiento", "texto": "x", "segundos": 3, "terminado": true}]'
    (part,) = parts_from_json(raw_value)
    assert isinstance(part, ReasoningPart)
    assert part.seconds == 3.0
    assert isinstance(part.seconds, float)


def test_reasoning_part_coexists_with_memory_and_text_in_order() -> None:
    original = (
        MemoryPart(memories=(SeenMemory(7, "usuario", "12/07/2026", "alergia"),), fragments=()),
        ReasoningPart("Veamos...", 3.0),
        TextPart("respuesta"),
    )
    assert parts_from_json(parts_to_json(original)) == original


_WELL = {"tipo": "razonamiento", "texto": "x", "segundos": 1.5, "terminado": True}


def _row(**changes: object) -> str:
    return json.dumps([{**_WELL, **changes}])


def _sin(key: str) -> str:
    return json.dumps([{k: v for k, v in _WELL.items() if k != key}])


def test_the_reference_row_for_these_tests_is_readable() -> None:
    (part,) = parts_from_json(_row())
    assert part == ReasoningPart("x", 1.5, is_finished=True)


@pytest.mark.parametrize(
    "raw_value",
    [
        _row(segundos=-1.0),
        _row(segundos=-0.001),
        '[{"tipo": "razonamiento", "texto": "x", "segundos": NaN, "terminado": true}]',
        '[{"tipo": "razonamiento", "texto": "x", "segundos": Infinity, "terminado": true}]',
        '[{"tipo": "razonamiento", "texto": "x", "segundos": -Infinity, "terminado": true}]',
        _row(segundos="mucho"),
        _row(segundos=None),
        _row(segundos=True),
        _row(segundos="3.5"),
        _row(segundos=[1.5]),
        _row(segundos=10**400),
        _row(texto=5),
        _row(texto=None),
        _row(texto=["x"]),
        _row(terminado="false"),
        _row(terminado=0),
        _row(terminado=1),
        _row(terminado=None),
        _sin("texto"),
        _sin("segundos"),
        _sin("terminado"),
    ],
    ids=[
        "segundos-negativo",
        "segundos-casi-cero-negativo",
        "segundos-nan",
        "segundos-infinito",
        "segundos-menos-infinito",
        "segundos-texto",
        "segundos-null",
        "segundos-true",
        "segundos-cadena-numerica",
        "segundos-lista",
        "segundos-entero-gigante",
        "texto-numero",
        "texto-null",
        "texto-lista",
        "terminado-cadena-false",
        "terminado-cero",
        "terminado-uno",
        "terminado-null",
        "sin-texto",
        "sin-segundos",
        "sin-terminado",
    ],
)
def test_a_malformed_reasoning_row_is_illegible(raw_value: str) -> None:
    with pytest.raises(ValueError, match="Parte de tipo 'razonamiento' ilegible"):
        parts_from_json(raw_value)


def test_a_pre_reasoning_row_is_read_unchanged() -> None:
    raw_value = _ROW_OF_4A[:-1] + ', {"tipo": "texto", "text": "respuesta"}]'
    parts = parts_from_json(raw_value)
    assert parts == (_part_of_4a(), TextPart("respuesta"))
    assert not any(isinstance(p, ReasoningPart) for p in parts)
    assert parts_to_json(parts) == raw_value
