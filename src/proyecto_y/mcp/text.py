"""Limpia el texto que escribe un servidor."""

from __future__ import annotations

import unicodedata

NO_GLYPH = frozenset({"Cf", "Cs", "Zl", "Zp"})

VISIBLE_CONTROLS: dict[int, int | None] = {
    **{code: 0x2400 + code for code in range(0x20)},
    0x7F: 0x2421,
    **dict.fromkeys(range(0x80, 0xA0)),
}

CACHE_LIMIT = 32_768


_IN_BLOCK = {code: destination for code, destination in VISIBLE_CONTROLS.items() if code not in (0x09, 0x0A)}


class _LiveTable(dict[int, "int | str | None"]):
    def __init__(self, base: dict[int, int | None]) -> None:
        super().__init__(base)
        self._starting = frozenset(base)

    def __missing__(self, code: int) -> str | None:
        if len(self) >= CACHE_LIMIT:
            self._forget_learned()
        character = chr(code)
        destination = None if unicodedata.category(character) in NO_GLYPH else character
        self[code] = destination
        return destination

    def _forget_learned(self) -> None:
        for learned in [code for code in list(self) if code not in self._starting]:
            self.pop(learned, None)


_VISIBLE = _LiveTable(VISIBLE_CONTROLS)
_VISIBLE_IN_BLOCK = _LiveTable(_IN_BLOCK)


def _clean_text(text: str, table: _LiveTable) -> str:
    return text.translate(table)


def visible(text: str) -> str:
    return _clean_text(text, _VISIBLE)


def visible_in_block(text: str) -> str:
    return _clean_text(text, _VISIBLE_IN_BLOCK)


def bound(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"
