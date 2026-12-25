import time

import pytest

from proyecto_y.boundary.patterns import (
    Mark,
    cover,
    detect_builtin,
    hints,
    valid_dni,
    valid_iban,
    valid_luhn,
    valid_nie,
)


def test_dni_letter_valid() -> None:
    assert valid_dni("12345678", "Z")
    assert valid_dni("12345678", "z")


def test_dni_letter_invalid() -> None:
    assert not valid_dni("12345678", "A")


def test_valid_and_invalid_iban() -> None:
    assert valid_iban("ES9121000418450200051332")
    assert not valid_iban("ES9121000418450200051333")


def test_luhn_valid_and_invalid() -> None:
    assert valid_luhn("4111111111111111")
    assert not valid_luhn("4111111111111112")


def test_valid_dni_in_prose_is_detected() -> None:
    marks = detect_builtin("mi gestor me pidio el 12345678Z para el alta")
    assert [m.kind for m in marks] == ["dni"]
    assert marks[0].action == "preguntar"


def test_invalid_letter_dni_is_not_detected() -> None:
    assert detect_builtin("el numero 12345678A no es de nadie") == []


def test_a_valid_nie_is_detected() -> None:
    assert [m.kind for m in detect_builtin("nie X1234567L")] == ["nie"]


def test_an_iban_with_spaces_is_detected() -> None:
    marks = detect_builtin("ingresa en ES91 2100 0418 4502 0005 1332 por favor")
    assert [m.kind for m in marks] == ["iban"]


def test_a_valid_card_is_detected_and_an_invalid_one_is_not() -> None:
    assert [m.kind for m in detect_builtin("paga con 4111111111111111")] == ["tarjeta"]
    assert detect_builtin("el numero 4111111111111112 esta mal") == []


def test_the_declared_action_travels_in_the_marking() -> None:
    conversation_actions = {"dni": "denegar", "nie": "preguntar", "iban": "preguntar", "tarjeta": "preguntar"}
    marks = detect_builtin("dni 12345678Z", conversation_actions=conversation_actions)
    assert marks[0].action == "denegar"


def test_covering_shows_as_much_as_five_and_the_last() -> None:
    assert cover("12345678Z") == "12345***Z"
    assert cover("abc") == "***"
    assert cover("ES9121000418450200051332") == "ES912***2"


def test_the_excerpt_hides_the_data_and_not_the_raw_value() -> None:
    marks = detect_builtin("mi gestor me pidio el 12345678Z para el alta")
    assert "12345***Z" in marks[0].excerpt
    assert "12345678Z" not in marks[0].excerpt
    assert "12345678Z" not in marks[0].hidden_datum


def test_marking_has_no_field_with_the_raw_data() -> None:
    assert "datum" not in Mark.__slots__


def test_phone_and_email_are_hints_not_marks() -> None:
    text = "llama al 612345678 o escribe a ana@ejemplo.com"
    assert detect_builtin(text) == []
    assert hints(text) == ["telefono", "correo"]


def test_nothing_no_clues() -> None:
    assert hints("hola, que tal") == []


def test_an_iban_followed_by_a_long_word_is_detected_as_an_integer() -> None:
    text = "transfiere a ES91 2100 0418 4502 0005 1332 para el alquiler"
    marks = detect_builtin(text)
    assert [m.kind for m in marks] == ["iban"]
    assert marks[0].hidden_datum.startswith("ES91")
    assert "para" not in marks[0].hidden_datum
    assert marks[0].excerpt.endswith("para el alquiler")


def test_an_iban_without_spaces_followed_by_a_word_is_detected() -> None:
    marks = detect_builtin("mi iban es BE68539007547034 gracias")
    assert [m.kind for m in marks] == ["iban"]
    assert marks[0].hidden_datum.startswith("BE68")
    assert marks[0].excerpt.endswith(" gracias")


def test_an_iban_length_not_multiple_of_four_is_detected() -> None:
    assert [m.kind for m in detect_builtin("mi cuenta noruega NO9386011117947 y ya")] == ["iban"]


def test_an_invalid_checksum_iban_is_not_detected() -> None:
    assert detect_builtin("el numero ES9121000418450200051333 esta mal") == []


@pytest.mark.parametrize(
    "text",
    [
        "transfiere ES91 210004184502 00051332 hoy",
        "transfiere ES912100 04184502 00051332 hoy",
        "mi cuenta DE893704 00440532 013000 para la nomina",
        "paga a GB82WEST 12345698 765432 por favor",
    ],
)
def test_an_iban_grouped_in_any_way_is_detected(text: str) -> None:
    assert [m.kind for m in detect_builtin(text)] == ["iban"]


@pytest.mark.parametrize(
    "text",
    [
        "FR1420041010050500013M02606",
        "MT84MALT011000012345MTLCAST001S",
    ],
)
def test_a_long_iban_is_detected(text: str) -> None:
    assert [m.kind for m in detect_builtin(text)] == ["iban"]


def test_a_long_string_without_at_sign_provides_no_clues_and_does_not_stall() -> None:
    startup = time.perf_counter()
    result = hints("a" * 100_000)
    elapsed = time.perf_counter() - startup
    assert result == []
    assert elapsed < 1.0


def test_the_excerpt_also_hides_repetition_of_the_same_data() -> None:
    marks = detect_builtin("mi dni 12345678Z, te lo repito: 12345678Z")
    assert [m.kind for m in marks] == ["dni", "dni"]
    assert all("12345678Z" not in m.excerpt for m in marks)


def test_the_excerpt_hides_other_window_data() -> None:
    marks = detect_builtin("dni 12345678Z tarjeta 4111111111111111")
    assert len(marks) == 2
    for m in marks:
        assert "12345678Z" not in m.excerpt
        assert "4111111111111111" not in m.excerpt


def test_a_date_with_time_is_not_a_card() -> None:
    assert detect_builtin("el log 2026-08-31 12-34-56 fallo") == []


def test_a_valid_mastercard_is_detected() -> None:
    assert [m.kind for m in detect_builtin("paga con 5555555555554444")] == ["tarjeta"]


def test_a_run_of_twenty_digits_is_not_a_card() -> None:
    assert detect_builtin("4" * 20) == []


def test_luhn_subtracts_nine_when_doubling() -> None:
    assert valid_luhn("5555555555554444")
    assert not valid_luhn("5555555555554445")


def test_does_not_map_each_initial_to_its_digit() -> None:
    assert valid_nie("X", "1234567", "L")
    assert valid_nie("Y", "1234567", "X")
    assert valid_nie("Z", "1234567", "R")
    assert not valid_nie("Y", "1234567", "L")


def test_a_nie_with_an_invalid_letter_is_not_detected() -> None:
    assert detect_builtin("el nie Y1234567L no es de nadie") == []


def test_limits_prevent_marking_a_dni_inside_another_object() -> None:
    assert detect_builtin("AB12345678Z") == []
    assert detect_builtin("112345678Z9") == []


def test_message_index_travels_in_marking() -> None:
    assert detect_builtin("dni 12345678Z", message_index=3)[0].message_index == 3


def test_the_excerpt_trims_to_radio_and_marks_slices() -> None:
    text = "." * 95 + "12345678Z" + "," * 96
    mark_chunk = detect_builtin(text)[0].excerpt
    assert mark_chunk.startswith("…")
    assert mark_chunk.endswith("…")
    assert len(mark_chunk) <= 2 + 2 * 40 + len("12345***Z")


def test_the_extracto_flattens_the_line_breaks() -> None:
    assert "\n" not in detect_builtin("a\n12345678Z\nb")[0].excerpt


def test_phone_hint_requests_nine_digits() -> None:
    assert hints("12345678") == []
    assert hints("612345678") == ["telefono"]


def test_an_iban_is_not_marked_as_a_card() -> None:
    assert [m.kind for m in detect_builtin("DK5000400440116243")] == ["iban"]


def test_checksums_do_not_launch_on_malformed_input() -> None:
    assert valid_luhn("") is False
    assert valid_luhn("abc") is False
    assert valid_nie("A", "1234567", "T") is False
    assert valid_iban("esto no es un iban") is False


def test_marks_appear_in_order_of_occurrence() -> None:
    marks = detect_builtin("tarjeta 4111111111111111 antes, dni 12345678Z despues")
    assert [m.kind for m in marks] == ["tarjeta", "dni"]
