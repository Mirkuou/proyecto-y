from proyecto_y.mcp.text import bound, visible, visible_in_block


def test_visible_does_not_allow_even_a_line_break() -> None:
    assert visible("a\nb\tc\rd\x1b[2Je") == "a␊b␉c␍d␛[2Je"
    assert visible("borrar\x7f") == "borrar␡"


def test_visible_removes_c1s_without_symbol() -> None:
    assert visible("a\x85b\x9bc") == "abc"


def test_visible_removes_bidi_that_wraps_the_line() -> None:
    assert visible("a‮b‬c") == "abc"
    assert visible("⁦izquierda⁩") == "izquierda"
    assert visible_in_block("uno\n‮dos") == "uno\ndos"


def test_visible_removes_zero_widths_and_order_marks() -> None:
    assert visible("ho​la‍qu﻿e") == "holaque"
    assert visible("a‎b‏c") == "abc"


def test_visible_removes_cf_part_of_tags_block() -> None:
    hidden = "".join(chr(0xE0060 + i) for i in range(5))
    assert visible(f"hola{hidden}") == "hola"
    assert visible_in_block(f"hola{hidden}") == "hola"
    assert visible(f"a{chr(0xE0001)}b") == "ab"


def test_visible_allows_cn_without_assignment_to_pass() -> None:
    assert visible(f"hola{chr(0xE0000)}") == f"hola{chr(0xE0000)}"
    assert visible(f"hola{chr(0xE0010)}") == f"hola{chr(0xE0010)}"


def test_visible_removes_line_and_paragraph_separators() -> None:
    line_separator, paragraph_separator = chr(0x2028), chr(0x2029)
    assert visible(f"arriba{line_separator}abajo") == "arribaabajo"
    assert visible(f"arriba{paragraph_separator}abajo") == "arribaabajo"
    assert visible_in_block(f"uno\n{line_separator}dos") == "uno\ndos"


def test_visible_removes_loose_substitutes() -> None:
    assert visible("a\ud800b\udfffc") == "abc"
    assert visible_in_block("a\ud800b") == "ab"


def test_visible_splits_emoji_connected_by_zwj() -> None:
    assert visible("me gusta 👩‍💻") == "me gusta 👩💻"
    assert visible("👍🏽 🇪🇸") == "👍🏽 🇪🇸"


def test_visible_in_block_forgives_line_break_and_tab() -> None:
    assert visible_in_block("uno\n\tdos") == "uno\n\tdos"
    assert visible_in_block("uno\rdos\x1b[2J") == "uno␍dos␛[2J"


def test_the_normal_passes_intact() -> None:
    text = "Busca en la web y devuelve resultados — con acentos, ñ y «comillas»."
    assert visible(text) == text
    assert visible_in_block(text) == text


def test_constrain_puts_ellipsis_within_limit() -> None:
    assert bound("abcdef", 4) == "abc…"
    assert len(bound("x" * 1000, 80)) == 80
    assert bound("corto", 80) == "corto"
