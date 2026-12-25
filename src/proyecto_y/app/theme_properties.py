"""Colores que un tema define en su .qss."""

import re
from collections.abc import Callable
from functools import cache
from typing import Any, NamedTuple, Protocol, cast

from PySide6.QtCore import Property
from PySide6.QtGui import QColor

COLOR = "color"
WHOLE = "entero"
TEXT = "texto"

_COLOR_FUNCTION = re.compile(r"^(?:rgba?|hsla?|hsva?|palette)\s*\(", re.IGNORECASE)
_WHOLE = re.compile(r"[+-]?[0-9]+")


class Kind(NamedTuple):
    category: str
    supports: Callable[[str], bool]


KINDS: dict[str, Kind] = {}


def accepted_color(text: str) -> bool:
    return bool(_COLOR_FUNCTION.match(text)) or QColor.isValidColorName(text)


def _allowed_integer(text: str, minimum: int, maximum: int) -> bool:
    if not _WHOLE.fullmatch(text):
        return False
    return minimum <= int(text) <= maximum


@cache
def _integer_rule(minimum: int, maximum: int) -> Callable[[str], bool]:
    def supports(text: str) -> bool:
        return _allowed_integer(text, minimum, maximum)

    return supports


@cache
def _text_rule(valid: Callable[[str], bool]) -> Callable[[str], bool]:
    def supports(text: str) -> bool:
        return valid(text.strip())

    return supports


_invalid_items: list[str] = []


class Themeable(Protocol):
    _theme: dict[str, object]

    def _theme_changed(self, name: str) -> None: ...


def note_invalid(category: str, name: str, value: object | None) -> None:
    what = "un color inválido" if value is None else f"«{value}»"
    line = f"{category}: qproperty-{name} no admite {what}; se conserva el valor anterior."
    if line not in _invalid_items:
        _invalid_items.append(line)


def invalid_items() -> list[str]:
    return list(_invalid_items)


def drain_invalid() -> None:
    _invalid_items.clear()


def _put(obj: Themeable, name: str, value: object) -> None:
    if obj._theme.get(name) == value:
        return
    obj._theme[name] = value
    obj._theme_changed(name)


class _Property(Property):
    def __init__(
        self,
        name: str,
        kind: Kind,
        qt_type: type,
        read: Callable[[Themeable], object],
        put: Callable[[Themeable, Any], None],
    ) -> None:
        super().__init__(qt_type, read, put)
        self._name = name
        self._kind = kind

    def __set_name__(self, owner: type, attribute: str) -> None:
        if attribute != self._name:
            raise TypeError(
                f"{owner.__name__}.{attribute}: la propiedad se llama {self._name!r}, "
                "y PySide6 la nombraria por el atributo; la hoja no la encontraria"
            )
        previous_one = KINDS.get(self._name)
        if previous_one is not None and previous_one.category != self._kind.category:
            raise TypeError(
                f"{owner.__name__}.{attribute}: {self._name!r} ya es de tipo "
                f"{previous_one.category!r} en otra clase, y aqui seria {self._kind.category!r}"
            )
        if previous_one is not None and previous_one.supports is not self._kind.supports:
            raise TypeError(
                f"{owner.__name__}.{attribute}: {self._name!r} ya esta en otra clase "
                "con otra regla (otro rango u otra validacion)"
            )
        KINDS[self._name] = self._kind


def color_property(name: str) -> Property:
    def read(obj: Themeable) -> QColor:
        return QColor(obj._theme[name])

    def put(obj: Themeable, value: QColor) -> None:
        color = QColor(value)
        if not color.isValid():
            note_invalid(type(obj).__name__, name, None)
            return
        _put(obj, name, color)

    return _Property(name, Kind(COLOR, accepted_color), QColor, read, put)


def integer_property(name: str, minimum: int, maximum: int) -> Property:
    def read(obj: Themeable) -> int:
        return cast("int", obj._theme[name])

    def put(obj: Themeable, value: int) -> None:
        if not minimum <= value <= maximum:
            note_invalid(type(obj).__name__, name, value)
            return
        _put(obj, name, value)

    return _Property(name, Kind(WHOLE, _integer_rule(minimum, maximum)), int, read, put)


def text_property(name: str, valid: Callable[[str], bool]) -> Property:
    def read(obj: Themeable) -> str:
        return str(obj._theme[name])

    def put(obj: Themeable, value: str) -> None:
        text = value.strip()
        if not valid(text):
            note_invalid(type(obj).__name__, name, value)
            return
        _put(obj, name, text)

    return _Property(name, Kind(TEXT, _text_rule(valid)), str, read, put)
