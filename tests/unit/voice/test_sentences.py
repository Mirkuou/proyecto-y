from proyecto_y.voice.sentences import LIMIT, Segmenter
from proyecto_y.voice.spoken_text import for_speaking


def _feed_by_chunks(seg: Segmenter, text: str, n: int) -> list[str]:
    sentences: list[str] = []
    for i in range(0, len(text), n):
        sentences.extend(seg.feed(text[i : i + n]))
    rest = seg.empty_out()
    if rest:
        sentences.append(rest)
    return sentences


def test_three_character_deltas_cut_each_sentence() -> None:
    seg = Segmenter()
    sentences = _feed_by_chunks(seg, "Hola. ¿Qué tal? ¡Bien!", 3)
    assert sentences == ["Hola.", "¿Qué tal?", "¡Bien!"]


def test_does_not_cut_at_digits_of_a_number() -> None:
    seg = Segmenter()
    assert seg.feed("Son las 3.14 y el 1.500") == []
    assert seg.empty_out() == "Son las 3.14 y el 1.500"


def test_cipher_divided_by_space_also_does_not_cut() -> None:
    seg = Segmenter()
    assert seg.feed("El valor es 3. 5 y ya esta") == []
    assert seg.empty_out() == "El valor es 3. 5 y ya esta"


def test_digit_dot_space_digit_treated_as_number_not_sentence() -> None:
    seg = Segmenter()
    text = "Tengo 3. 5 de ellos son rojos."
    assert seg.feed(text) == []
    assert seg.empty_out() == text


def test_digit_dot_space_non_digit_if_cuts() -> None:
    seg = Segmenter()
    assert seg.feed("Son las 3. Vamos ya.") == ["Son las 3."]
    assert seg.empty_out() == "Vamos ya."


def test_abbreviations_produce_at_most_one_sentence() -> None:
    seg = Segmenter()
    text = "El Sr. Pérez y la Dra. Ruiz, p. ej., etc. vinieron."
    assert seg.feed(text) == []
    assert seg.empty_out() == text


def test_double_line_break_separates_paragraphs() -> None:
    seg = Segmenter()
    assert seg.feed("Uno\n\nDos") == ["Uno"]
    assert seg.empty_out() == "Dos"


def test_260_characters_without_punctuation_short_by_last_space() -> None:
    text = "casa " * 52
    assert len(text) == 260
    seg = Segmenter()
    sentences = seg.feed(text)
    assert len(sentences) == 1
    assert len(sentences[0]) == LIMIT - 1
    assert sentences[0] == ("casa " * 49 + "casa")
    assert seg.empty_out() == "casa casa"


def test_final_delta_without_closing_exits_via_empty() -> None:
    seg = Segmenter()
    assert seg.feed("Esto no termina") == []
    assert seg.empty_out() == "Esto no termina"


def test_clearing_with_none_returns_none() -> None:
    seg = Segmenter()
    assert seg.empty_out() is None


def test_open_and_closed_code_block_two_deltas_after() -> None:
    seg = Segmenter()
    assert seg.feed("Mira esto:\n```py\n") == ["Mira esto:"]
    assert seg.feed("x = 1. y = 2.\n") == []
    sentences = seg.feed("```\n\nListo ya.")
    assert sentences == ["```py\nx = 1. y = 2.\n```"]
    assert for_speaking(sentences[0]) == ""
    assert seg.empty_out() == "Listo ya."


def test_two_trailing_periods_after_them() -> None:
    seg = Segmenter()
    assert seg.feed("Atención: esto") == ["Atención:"]
    assert seg.empty_out() == "esto"


def test_never_returns_an_empty_segment() -> None:
    seg = Segmenter()
    sentences = seg.feed("\n\nHola. Adios.")
    assert "" not in sentences
    assert sentences == ["Hola."]
    assert seg.empty_out() == "Adios."


def test_bullets_cut_alone_by_their_own_line_break() -> None:
    seg = Segmenter()
    assert seg.feed("- uno\n- dos\n- tres\n") == ["- uno", "- dos", "- tres"]


def test_bullets_cut_alone_even_in_small_deltas() -> None:
    seg = Segmenter()
    sentences = _feed_by_chunks(seg, "- uno\n- dos\n- tres\n", 3)
    assert sentences == ["- uno", "- dos", "- tres"]


def test_short_header_of_next_sentence() -> None:
    seg = Segmenter()
    assert seg.feed("## Título\nTexto.") == ["## Título"]
    assert seg.empty_out() == "Texto."


def test_line_break_inside_normal_sentence_does_not_truncate() -> None:
    seg = Segmenter()
    text = "Esta frase es larga y\nsigue en la línea siguiente."
    assert seg.feed(text) == []
    assert seg.empty_out() == text


def test_numbered_list_truncates_a_sentence_by_element() -> None:
    seg = Segmenter()
    assert seg.feed("1. uno\n2. dos\n") == ["1. uno", "2. dos"]


def test_numbered_list_of_two_digits_also_truncates() -> None:
    seg = Segmenter()
    assert seg.feed("10. decimo\n11. once\n") == ["10. decimo", "11. once"]


def test_three_or_more_digit_number_is_not_a_phone_number_and_truncates_normally() -> None:
    seg = Segmenter()
    assert seg.feed("1985. Fue un buen año.") == ["1985."]
    assert seg.empty_out() == "Fue un buen año."


def test_limit_truncates_at_last_space_not_mid_word() -> None:
    text = "a" * 100 + " " + "b" * 200
    seg = Segmenter()
    assert seg.feed(text) == ["a" * 100]
    assert seg.empty_out() == "b" * 200


def test_nested_list_with_short_indent_each_element() -> None:
    seg = Segmenter()
    assert seg.feed("- uno\n  - sub\n- dos\n") == ["- uno", "- sub", "- dos"]


def test_clearing_resets_code_block_state() -> None:
    seg = Segmenter()
    seg._in_code = True
    seg.empty_out()
    assert seg._in_code is False


def test_limit_does_not_cut_inside_a_block_that_already_closed() -> None:
    code = "```py\n" + "clave = valor\n" * 14 + "```\n"
    text = code + "Y" + "a" * 45
    seg = Segmenter()
    sentences: list[str] = []
    for i in range(0, len(text), 3):
        sentences.extend(seg.feed(text[i : i + 3]))
    rest = seg.empty_out()

    for sentence in sentences:
        assert sentence.count("```") % 2 == 0, f"frase con valla suelta: {sentence!r}"

    spoken = "".join(for_speaking(f) for f in sentences)
    if rest:
        spoken += for_speaking(rest)
    assert ("Y" + "a" * 45) in spoken
    assert "valor" not in spoken
