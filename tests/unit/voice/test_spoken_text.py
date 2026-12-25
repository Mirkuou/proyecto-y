from proyecto_y.voice.spoken_text import for_speaking


def test_closed_code_block_is_removed() -> None:
    assert for_speaking("Antes ```py\nx=1\n``` despues") == "Antes despues"


def test_open_code_block_at_end_removes_entire() -> None:
    assert for_speaking("Antes\n```py\nx = 1\n") == "Antes"


def test_table_line_is_removed() -> None:
    assert for_speaking("Texto\n| a | b |\nmas texto") == "Texto mas texto"


def test_image_is_removed() -> None:
    assert for_speaking("Mira ![alt](https://x.test/i.png) esto") == "Mira esto"


def test_loose_url_is_removed() -> None:
    assert for_speaking("Visita https://ejemplo.test/pagina ya") == "Visita ya"


def test_link_leaves_only_the_text() -> None:
    assert for_speaking("Mira [el panel](https://ejemplo.test/panel) ahora") == "Mira el panel ahora"


def test_header_is_removed() -> None:
    assert for_speaking("## Resumen\ntexto") == "Resumen texto"


def test_emphasis_with_asterisks_is_removed() -> None:
    assert for_speaking("Tu **pedido** esta listo") == "Tu pedido esta listo"


def test_emphasis_with_underline_is_removed() -> None:
    assert for_speaking("Tu _pedido_ esta listo") == "Tu pedido esta listo"


def test_line_code_is_removed() -> None:
    assert for_speaking("Usa `variable` aqui") == "Usa variable aqui"


def test_citation_is_removed() -> None:
    assert for_speaking("> una cita\ntexto") == "una cita texto"


def test_bullets_with_script_are_removed() -> None:
    assert for_speaking("- primero\n- segundo") == "primero segundo"


def test_numbered_bullets_are_removed() -> None:
    assert for_speaking("1. primero\n2. segundo") == "primero segundo"


def test_never_fails_with_empty_text() -> None:
    assert for_speaking("") == ""


def test_emoji_between_words_removes_leaving_only_one_space() -> None:
    assert for_speaking("Hola 👋 mundo ✨") == "Hola mundo"


def test_emoji_attached_to_punctuation_does_not_leave_a_gap_before() -> None:
    assert for_speaking("Listo ✅. ¿Seguimos? 🚀") == "Listo. ¿Seguimos?"


def test_accents_and_tildes_are_not_touched() -> None:
    assert for_speaking("¿Qué tal?") == "¿Qué tal?"


def test_variation_selector_fe_0_f_removed() -> None:
    assert for_speaking("Bandera \u2764\ufe0f roja") == "Bandera roja"


def test_zwj_assembler_is_removed() -> None:
    assert for_speaking("a\u200db") == "ab"


def test_underscore_between_letters_is_read_as_space() -> None:
    assert for_speaking("texto_hablado.py y total_ventas") == "texto hablado.py y total ventas"


def test_real_response_of_three_paragraphs_with_list_and_code() -> None:
    response = (
        "## Resumen\n"
        "\n"
        "Tu **pedido** de café está confirmado. Puedes verlo en "
        "[el panel](https://ejemplo.test/panel).\n"
        "\n"
        "- Llega mañana\n"
        "- Cuesta 12,50 euros\n"
        "\n"
        "| Producto | Cantidad |\n"
        "|---|---|\n"
        "| Café | 2 |\n"
        "\n"
        "```python\n"
        "total = 12.50\n"
        "```\n"
        "\n"
        "Gracias por tu compra, *vuelve pronto*.\n"
    )
    expected = (
        "Resumen Tu pedido de café está confirmado. Puedes verlo en el panel. "
        "Llega mañana Cuesta 12,50 euros Gracias por tu compra, vuelve pronto."
    )
    assert for_speaking(response) == expected
