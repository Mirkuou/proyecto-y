"""Limpia texto ajeno antes de mostrarlo."""

import re
import unicodedata
from collections.abc import Iterator

ELLIPSIS = "…"

_INVISIBLES = frozenset({"Cc", "Cf", "Cs"})

_JAMO_GAPS = frozenset({"\u115f", "\u1160"})

_MARKS = frozenset({"Mn", "Mc", "Me"})

MARKS_LIMIT = 3

_SEPARATE = frozenset({"\n", "\t"})

_BLANK_RUN = re.compile(r"\s+")


def _visible_items(text: str) -> Iterator[str]:
    marks = 0
    for character in text:
        if character in _SEPARATE:
            marks = 0
            yield " "
            continue
        if character in _JAMO_GAPS:
            continue
        category = unicodedata.category(character)
        if category in _INVISIBLES:
            continue
        if category not in _MARKS:
            marks = 0
            yield character
            continue
        marks += 1
        if marks <= MARKS_LIMIT:
            yield character


def neutralize(text: str, limit: int) -> str:
    if limit < 1:
        raise ValueError(f"«tope» tiene que dejar sitio al menos para la elipsis; llegó {limit}")
    normalized = unicodedata.normalize("NFKC", text)
    one_line = _BLANK_RUN.sub(" ", "".join(_visible_items(normalized))).strip()
    clean_text = unicodedata.normalize("NFKC", one_line)
    if len(clean_text) <= limit:
        return clean_text
    return clean_text[: limit - 1] + ELLIPSIS
