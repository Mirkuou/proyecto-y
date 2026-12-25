"""Guarda el tema elegido en interfaz.toml."""

import contextlib
import os
import tempfile
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from proyecto_y.appearance.catalog import DEFAULT_THEME as DEFAULT_THEME


class Mode(StrEnum):
    SYSTEM = "sistema"
    LIGHT = "claro"
    DARK = "oscuro"


@dataclass(frozen=True, slots=True)
class Preference:
    theme: str = DEFAULT_THEME
    mode: Mode = Mode.SYSTEM


def unreadable(reason: str) -> tuple[Preference, list[str]]:
    sentence = reason.rstrip().removesuffix(".")
    return Preference(), [f"{sentence}. Se usa «{DEFAULT_THEME}» y la apariencia del sistema."]


def interpret(
    data: Mapping[str, object] | None,
    themes: Collection[str],
    origin: str = "interfaz.toml",
) -> tuple[Preference, list[str]]:
    if data is None:
        return Preference(), []
    notices: list[str] = []
    theme = data.get("tema", DEFAULT_THEME)
    raw_mode = data.get("modo", Mode.SYSTEM.value)
    if isinstance(raw_mode, str) and raw_mode in {mode.value for mode in Mode}:
        mode = Mode(raw_mode)
    else:
        notices.append(f"La apariencia «{raw_mode}» de {origin} no existe: se usa la del sistema.")
        mode = Mode.SYSTEM
    if not isinstance(theme, str) or (theme not in themes and theme != DEFAULT_THEME):
        notices.append(
            f"El tema «{theme}» de {origin} no existe: se usa «{DEFAULT_THEME}» con la apariencia del sistema."
        )
        return Preference(), notices
    return Preference(theme, mode), notices


def _toml_string(text: str) -> str:
    chunks: list[str] = []
    for character in text:
        code = ord(character)
        if character in ('"', "\\"):
            chunks.append("\\" + character)
        elif code < 0x20 or code == 0x7F:
            chunks.append(f"\\u{code:04X}")
        else:
            chunks.append(character)
    return '"' + "".join(chunks) + '"'


def write(path: Path, preference: Preference) -> None:
    text = f"tema = {_toml_string(preference.theme)}\nmodo = {_toml_string(preference.mode.value)}\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_path = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with open(descriptor, "w", encoding="utf-8", newline="\n") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary_path)
        raise
