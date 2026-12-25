"""La sección [permisos]: carpetas permitidas y denegadas."""

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

from proyecto_y.config.toml_io import read_toml

FIELD_NAMES = ("carpetas", "denegadas", "anular_protegidos")


class InvalidPermissionsConfig(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class PermissionsConfig:
    folders: tuple[str, ...] = ()
    denied_folders: tuple[str, ...] = ()
    override_protected: tuple[str, ...] = ()


def permissions_config(data: dict[str, Any]) -> PermissionsConfig:
    section = data.get("permisos", {})
    if not isinstance(section, dict):
        raise InvalidPermissionsConfig("[permisos] debe ser una tabla, con UN par de corchetes")
    values = {field_name: _paths_list(section, field_name) for field_name in FIELD_NAMES}
    return PermissionsConfig(
        folders=values["carpetas"],
        denied_folders=values["denegadas"],
        override_protected=values["anular_protegidos"],
    )


def _paths_list(section: dict[str, Any], field_name: str) -> tuple[str, ...]:
    value = section.get(field_name, [])
    if not isinstance(value, list):
        raise InvalidPermissionsConfig(f"[permisos] {field_name} debe ser una lista de rutas")
    paths = []
    for entry in value:
        if not isinstance(entry, str):
            raise InvalidPermissionsConfig(
                f"[permisos] {field_name} debe contener solo texto, y una entrada era {entry!r}"
            )
        if not entry:
            raise InvalidPermissionsConfig(f"[permisos] {field_name} no admite entradas vacias")
        if not PureWindowsPath(entry).is_absolute():
            raise InvalidPermissionsConfig(f"[permisos] {field_name}: {entry!r} debe ser una ruta absoluta")
        paths.append(entry)
    return tuple(paths)


_PERMISSIONS_HEADER_PATTERN = re.compile(r"^[ \t]*\[[ \t]*permisos[ \t]*\][ \t]*(?:#.*)?[ \t\r]*$", re.MULTILINE)
_NEXT_HEADER_PATTERN = re.compile(r"^[ \t]*\[{1,2}[^\[\]\n]+\]{1,2}[ \t]*(?:#.*)?[ \t\r]*$", re.MULTILINE)
_KNOWN_FIELD_PATTERN = re.compile(r"^[ \t]*(" + "|".join(FIELD_NAMES) + r")\b")


def add_folder(path: Path, folder: str) -> None:
    _add_entry(path, "carpetas", folder)


def add_denied(path: Path, folder: str) -> None:
    _add_entry(path, "denegadas", folder)


def _add_entry(path: Path, field_name: str, value: str) -> None:
    text = _text_without_bom(path)
    original_data = read_toml(path) if path.exists() else {}
    section = original_data.get("permisos", {})
    if not isinstance(section, dict):
        section = {}

    current_ones = {c: _strict_raw_list(section, c) for c in FIELD_NAMES}
    if any(_same_path(existing, value) for existing in current_ones[field_name]):
        return
    current_ones[field_name] = [*current_ones[field_name], value]

    location = _locate_section(text)
    current_body = text[location[1] : location[2]] if location else ""
    preserved = _preserved_lines(current_body)

    new_text = _rewrite_section(text, _permissions_body(current_ones, preserved), location)
    _verify_rewrite(new_text, original_data, current_ones)
    path.write_text(new_text, encoding="utf-8", newline="\n")


def _same_path(a: str, b: str) -> bool:
    return PureWindowsPath(a) == PureWindowsPath(b)


def _strict_raw_list(section: dict[str, Any], field_name: str) -> list[str]:
    if field_name not in section:
        return []
    value = section[field_name]
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise InvalidPermissionsConfig(
            f"[permisos] {field_name} ya tiene un valor invalido en el fichero (debe ser una lista "
            f"de texto); no se modifica el fichero hasta que se arregle a mano"
        )
    return list(value)


def _permissions_body(current_ones: dict[str, list[str]], preserved: list[str]) -> str:
    lines = []
    for field_name in FIELD_NAMES:
        values = current_ones[field_name]
        if not values:
            continue
        listing = ", ".join(_toml_string(v) for v in values)
        lines.append(f"{field_name} = [{listing}]\n")
    lines.extend(preserved)
    return "".join(lines)


def _preserved_lines(raw_body: str) -> list[str]:
    preserved = []
    inside_known_array = False
    depth = 0
    for line in raw_body.splitlines():
        if inside_known_array:
            depth += line.count("[") - line.count("]")
            if depth <= 0:
                inside_known_array = False
            continue
        if not line.strip():
            continue
        if _KNOWN_FIELD_PATTERN.match(line):
            depth = line.count("[") - line.count("]")
            if depth > 0:
                inside_known_array = True
            continue
        preserved.append(f"{line}\n")
    return preserved


def _toml_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _text_without_bom(path: Path) -> str:
    if not path.exists():
        return ""
    raw_value = path.read_bytes().removeprefix(b"\xef\xbb\xbf")
    return raw_value.decode("utf-8")


def _locate_section(text: str) -> tuple[int, int, int] | None:
    match = _PERMISSIONS_HEADER_PATTERN.search(text)
    if match is None:
        return None
    body_start = match.end()
    if body_start < len(text) and text[body_start] == "\n":
        body_start += 1
    rest = text[body_start:]
    following = _NEXT_HEADER_PATTERN.search(rest)
    body_end = body_start + following.start() if following else len(text)
    return match.start(), body_start, body_end


def _rewrite_section(text: str, body: str, location: tuple[int, int, int] | None) -> str:
    block = f"[permisos]\n{body}"
    if location is None:
        if text == "":
            return block
        separator = "" if text.endswith("\n") else "\n"
        return f"{text}{separator}\n{block}"
    header_start, _body_start, body_end = location
    return text[:header_start] + block + text[body_end:]


def _verify_rewrite(new_text: str, original_data: dict[str, Any], intent: dict[str, list[str]]) -> None:
    try:
        reparsed = tomllib.loads(new_text)
    except tomllib.TOMLDecodeError as error:
        raise InvalidPermissionsConfig(
            f"La reescritura de [permisos] no produjo TOML valido; no se modifico el fichero: {error}"
        ) from error

    other_originals = {k: v for k, v in original_data.items() if k != "permisos"}
    other_new = {k: v for k, v in reparsed.items() if k != "permisos"}
    if other_originals != other_new:
        raise InvalidPermissionsConfig(
            "La reescritura de [permisos] altero otra seccion del fichero; no se modifico el fichero"
        )

    new_permissions = reparsed.get("permisos", {})
    if not isinstance(new_permissions, dict):
        raise InvalidPermissionsConfig("La reescritura de [permisos] no produjo una tabla; no se modifico el fichero")
    for field_name in FIELD_NAMES:
        if new_permissions.get(field_name, []) != intent.get(field_name, []):
            raise InvalidPermissionsConfig(
                f"La reescritura de [permisos] no guardo {field_name} como se esperaba; no se modifico el fichero"
            )

    original_permissions = original_data.get("permisos", {})
    if not isinstance(original_permissions, dict):
        original_permissions = {}
    for key, value in original_permissions.items():
        if key in FIELD_NAMES:
            continue
        if new_permissions.get(key) != value:
            raise InvalidPermissionsConfig(
                f"La reescritura de [permisos] perdio la clave {key!r}; no se modifico el fichero"
            )
