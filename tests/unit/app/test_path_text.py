from proyecto_y.app.path_text import wrap_free_text, wrap_path


def test_inserts_a_zero_width_after_each_backslash() -> None:
    zero_width = chr(0x200B)
    assert wrap_path(r"C:\Users\maria") == f"C:\\{zero_width}Users\\{zero_width}maria"


def test_does_not_touch_path_without_backslash() -> None:
    assert wrap_path("relativo.txt") == "relativo.txt"


def test_is_reversible_by_removing_zero_width() -> None:
    original = r"C:\Users\maria\Documents\notas.txt"
    wrapped = wrap_path(original)
    assert wrapped.replace(chr(0x200B), "") == original


def test_wrap_free_text_inserts_a_zero_width_every_n_characters() -> None:
    zero_width = chr(0x200B)
    assert wrap_free_text("abcdefghij", each=4) == f"abcd{zero_width}efgh{zero_width}ij"


def test_wrap_free_text_does_not_touch_text_shorter_than_the_block() -> None:
    assert wrap_free_text("corto", each=40) == "corto"


def test_wrap_free_text_is_reversible() -> None:
    original = "n" * 250
    wrapped = wrap_free_text(original, each=40)
    assert wrapped.replace(chr(0x200B), "") == original


def test_wrap_free_text_does_not_touch_an_empty_string() -> None:
    assert wrap_free_text("", each=40) == ""
