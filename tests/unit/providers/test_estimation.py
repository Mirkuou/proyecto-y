from datetime import UTC, datetime

from proyecto_y.domain.messages import ImagePart, Message, Role, TextPart, ToolUsePart
from proyecto_y.providers.estimation import estimate_tokens


def _conn(*parts: object) -> list[Message]:
    return [Message(role=Role.USER, content=parts, created_at=datetime.now(UTC))]  # type: ignore[arg-type]


def test_overestimates_relative_to_the_actual_average() -> None:
    text = "x" * 400
    assert estimate_tokens(_conn(TextPart(text))) > len(text) // 4


def test_add_message_does_not_duplicate_request_overhead() -> None:
    one = estimate_tokens(_conn(TextPart("hola")))
    two = estimate_tokens(_conn(TextPart("hola")) + _conn(TextPart("hola")))
    assert one < two < 2 * one


def test_a_small_image_costs_less_than_a_large_one() -> None:
    icon = estimate_tokens(_conn(ImagePart(b"x" * 2_000, "image/png")))
    capture = estimate_tokens(_conn(ImagePart(b"x" * 2_000_000, "image/png")))
    assert icon < capture


def test_an_image_always_costs_significantly_more_than_its_text_equivalent() -> None:
    assert estimate_tokens(_conn(ImagePart(b"x" * 100, "image/png"))) > 300


def test_tool_arguments_count() -> None:
    is_empty = estimate_tokens(_conn(ToolUsePart(id="t", name="b", input={})))
    fills = estimate_tokens(_conn(ToolUsePart(id="t", name="b", input={"q": "x" * 200})))
    assert fills > is_empty


def test_dense_content_is_estimated_more_expensive_than_prose() -> None:
    length = 800
    prose = "el asistente recuerda lo que le pides y lo puedes borrar cuando quieras "
    prose = (prose * 20)[:length]
    blob = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVowMTIzNDU2Nzg5" * 20
    assert estimate_tokens(_conn(TextPart(blob[:length]))) > estimate_tokens(_conn(TextPart(prose)))


def test_the_blob_is_not_underestimated_vs_real_consumption_measured() -> None:
    blob = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVowMTIzNDU2Nzg5" * 20
    assert estimate_tokens(_conn(TextPart(blob[:800]))) >= 576


def test_the_prosa_is_not_underestimated_in_front_of_real_consumption_measured() -> None:
    prose = (
        "El asistente debe recordar las preferencias del usuario entre sesiones, "
        "y permitir que las consulte, edite y borre en cualquier momento. "
    ) * 12
    assert estimate_tokens(_conn(TextPart(prose))) >= 336


def test_overload_covers_real_chat_template() -> None:
    assert estimate_tokens(_conn(TextPart(""))) >= 12
