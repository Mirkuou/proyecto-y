import unicodedata
from collections.abc import Callable

import pytest

from proyecto_y.mcp import text as mcp_text


def _as_before(text: str, table: dict[int, int | None]) -> str:
    clean_text = "".join(character for character in text if unicodedata.category(character) not in mcp_text.NO_GLYPH)
    return clean_text.translate(table)


@pytest.mark.parametrize(
    ("function", "table"),
    [
        (mcp_text.visible, mcp_text.VISIBLE_CONTROLS),
        (mcp_text.visible_in_block, mcp_text._IN_BLOCK),
    ],
    ids=["visible", "visible_in_block"],
)
def test_the_live_table_decides_the_same_for_each_code_point(
    function: Callable[[str], str], table: dict[int, int | None]
) -> None:
    different_ones = [code for code in range(0x110000) if function(chr(code)) != _as_before(chr(code), table)]
    assert not different_ones, f"difieren en {len(different_ones)} puntos, el primero U+{different_ones[0]:04X}"


def test_the_live_table_gives_the_same_result_as_the_two_previous_on_chains() -> None:
    pieces = [
        "",
        "a",
        "\n",
        "\t",
        "\r\n",
        "\x00",
        "\x07",
        "\x7f",
        "\x85",
        "\u00ad",
        "\u200b",
        "\u202e",
        "\u2066",
        "\ufeff",
        "\u2028",
        "\u2029",
        "\ud800",
        "\udfff",
        "\U000e0001",
        "\U000e0020",
        "\U0010ffff",
        "La reunión quedó: ¿qué tal?",
        "契約書の条項について",
        "á",
        "á",
        " " * 50,
    ]
    chains = [a + b for a in pieces for b in pieces]
    chains += [a + "texto de en medio" + b for a in pieces for b in pieces]
    chains += [
        f"hola{chr(code)}adios" for code in range(0x110000) if unicodedata.category(chr(code)) in mcp_text.NO_GLYPH
    ]
    for string in chains:
        assert mcp_text.visible(string) == _as_before(string, mcp_text.VISIBLE_CONTROLS)
        assert mcp_text.visible_in_block(string) == _as_before(string, mcp_text._IN_BLOCK)


def test_the_two_start_tables_are_not_fattened_by_anyone() -> None:
    assert len(mcp_text.VISIBLE_CONTROLS) == 0x20 + 1 + 0x20
    assert len(mcp_text._IN_BLOCK) == len(mcp_text.VISIBLE_CONTROLS) - 2


def test_the_live_table_does_not_grow_without_limit() -> None:
    table = mcp_text._LiveTable(mcp_text.VISIBLE_CONTROLS)
    many = "".join(chr(code) for code in range(0x10000, 0x10000 + mcp_text.CACHE_LIMIT * 2))

    many.translate(table)

    assert len(table) < mcp_text.CACHE_LIMIT + len(mcp_text.VISIBLE_CONTROLS)


def test_clearing_cache_does_not_lose_the_control_table() -> None:
    table = mcp_text._LiveTable(mcp_text.VISIBLE_CONTROLS)
    many = "".join(chr(code) for code in range(0x10000, 0x10000 + mcp_text.CACHE_LIMIT * 2))

    many.translate(table)

    assert all(code in table for code in mcp_text.VISIBLE_CONTROLS)
    assert mcp_text.visible("\x07") == "␇"
    assert mcp_text.visible_in_block("a\nb\tc") == "a\nb\tc"


class _TableSpyed(mcp_text._LiveTable):
    def __init__(self, base: dict[int, int | None]) -> None:
        self.absences: list[int] = []
        self.mutations = 0
        super().__init__(base)

    def _look(self) -> None:
        self.mutations += 1
        missing = [code for code in mcp_text.VISIBLE_CONTROLS if code not in self]
        if missing:
            self.absences.append(len(missing))

    def clear(self) -> None:
        super().clear()
        self._look()

    def update(self, *args: object, **kwargs: object) -> None:
        super().update(*args, **kwargs)  # type: ignore[arg-type]
        self._look()

    def pop(self, *args: object, **kwargs: object) -> object:
        output = super().pop(*args, **kwargs)  # type: ignore[arg-type]
        self._look()
        return output

    def __delitem__(self, key: int) -> None:
        super().__delitem__(key)
        self._look()


def test_clearing_cache_never_misses_the_control_table_even_halfway() -> None:
    table = _TableSpyed(mcp_text.VISIBLE_CONTROLS)
    many = "".join(chr(code) for code in range(0x10000, 0x10000 + mcp_text.CACHE_LIMIT * 2))

    many.translate(table)

    assert table.mutations > 0, "no hubo ni una purga: la prueba no probaria nada"
    assert table.absences == [], (
        f"la tabla de control falto en {len(table.absences)} estados intermedios, "
        f"hasta {max(table.absences)} claves a la vez"
    )
