"""La sección [documentos] de proveedores.toml."""

import ntpath
import re
import tomllib
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from proyecto_y.config.toml_io import read_toml
from proyecto_y.permissions.paths import UNRESOLVED_REASON, EvaluatedPath, evaluate_path

FIELD_NAMES = frozenset({"activa", "trozos", "carpetas", "extensiones", "tope_mb"})
MAX_CHUNKS = 10
MIN_MB_LIMIT = 1
MAX_MB_LIMIT = 100
DEFAULT_EXTENSIONS = (".md", ".txt", ".rst", ".pdf", ".py", ".toml", ".csv")

NO_GLYPH = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})

_PROHIBITED_EXTENSION = frozenset("/\\*?")


class InvalidDocumentsConfig(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class DocumentsConfig:
    active: bool = True
    chunks: int = 3
    folders: tuple[Path, ...] = ()
    extensions: tuple[str, ...] = DEFAULT_EXTENSIONS
    mb_limit: int = 10


def documents_config(data: dict[str, Any]) -> DocumentsConfig:
    if "documentos" not in data:
        return DocumentsConfig()
    section = data["documentos"]
    if not isinstance(section, dict):
        raise InvalidDocumentsConfig("[documentos] debe ser una tabla, con UN par de corchetes")
    unknown = set(section) - FIELD_NAMES
    if unknown:
        raise InvalidDocumentsConfig(
            f"[documentos] no entiende: {', '.join(sorted(unknown))}. Campos: {', '.join(sorted(FIELD_NAMES))}."
        )
    defaults = DocumentsConfig()
    active = section.get("activa", defaults.active)
    if not isinstance(active, bool):
        raise InvalidDocumentsConfig(f"[documentos] activa debe ser true o false; era {active!r}")
    tolerant = not active
    return DocumentsConfig(
        active=active,
        chunks=_whole(section, "trozos", defaults.chunks, 0, MAX_CHUNKS, tolerant=tolerant),
        folders=_folders(section, tolerant=tolerant),
        extensions=_extensions(section, tolerant=tolerant),
        mb_limit=_whole(section, "tope_mb", defaults.mb_limit, MIN_MB_LIMIT, MAX_MB_LIMIT, tolerant=tolerant),
    )


def _whole(
    section: dict[str, Any], field_name: str, default: int, minimum: int, maximum: int, *, tolerant: bool
) -> int:
    value = section.get(field_name, default)
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        if tolerant:
            return default
        raise InvalidDocumentsConfig(
            f"[documentos] {field_name} debe ser un entero entre {minimum} y {maximum}; era {value!r}"
        )
    return value


def _folders(section: dict[str, Any], *, tolerant: bool) -> tuple[Path, ...]:
    value = section.get("carpetas", [])
    if not isinstance(value, list):
        if tolerant:
            return ()
        raise InvalidDocumentsConfig(f"[documentos] carpetas debe ser una lista de rutas absolutas; era {value!r}")
    folders: list[Path] = []
    seen_items: set[Path] = set()
    for entry in value:
        try:
            folder = _folder(entry)
        except InvalidDocumentsConfig:
            if not tolerant:
                raise
            continue
        if folder not in seen_items:
            seen_items.add(folder)
            folders.append(folder)
    return tuple(
        folder
        for folder in folders
        if not any(another != folder and folder.is_relative_to(another) for another in folders)
    )


def _folder(entry: Any) -> Path:
    if not isinstance(entry, str):
        raise InvalidDocumentsConfig(f"[documentos] carpetas debe contener solo texto, y una entrada era {entry!r}")
    raw_text = entry.strip()
    if not raw_text:
        raise InvalidDocumentsConfig("[documentos] carpetas no admite entradas vacías")
    invisible = _invisible(raw_text)
    if invisible is not None:
        raise InvalidDocumentsConfig(
            f"[documentos] carpetas: {entry!a} no vale como carpeta (lleva el carácter "
            f"invisible U+{ord(invisible):04X}, que no pinta nada y puede cambiar lo que se lee)"
        )
    if _has_colon(raw_text):
        raise InvalidDocumentsConfig(
            f"[documentos] carpetas: {raw_text!r} no vale como carpeta (lleva '..': escríbela "
            f"entera, sin subir de carpeta)"
        )
    evaluated = evaluate_path(raw_text)
    if isinstance(evaluated, EvaluatedPath):
        return evaluated.resolved
    if evaluated.reason != UNRESOLVED_REASON:
        raise InvalidDocumentsConfig(f"[documentos] carpetas: {raw_text!r} no vale como carpeta ({evaluated.reason})")
    return Path(ntpath.normpath(raw_text))


def _invisible(raw_text: str) -> str | None:
    for character in raw_text:
        if unicodedata.category(character) in NO_GLYPH:
            return character
    return None


def _has_colon(raw_text: str) -> bool:
    return ".." in ntpath.splitroot(raw_text)[2].replace("/", "\\").split("\\")


def _extensions(section: dict[str, Any], *, tolerant: bool) -> tuple[str, ...]:
    try:
        return _strict_extensions(section)
    except InvalidDocumentsConfig:
        if tolerant:
            return DEFAULT_EXTENSIONS
        raise


def _strict_extensions(section: dict[str, Any]) -> tuple[str, ...]:
    if "extensiones" not in section:
        return DEFAULT_EXTENSIONS
    value = section["extensiones"]
    if not isinstance(value, list):
        raise InvalidDocumentsConfig(f"[documentos] extensiones debe ser una lista de extensiones; era {value!r}")
    extensions: list[str] = []
    for entry in value:
        extension = _extension(entry)
        if extension not in extensions:
            extensions.append(extension)
    return tuple(extensions)


def _extension(entry: Any) -> str:
    if not isinstance(entry, str):
        raise InvalidDocumentsConfig(f"[documentos] extensiones debe contener solo texto, y una entrada era {entry!r}")
    extension = entry.strip().lower()
    if not extension.startswith("."):
        extension = f".{extension}"
    if extension == ".":
        raise InvalidDocumentsConfig(f"[documentos] extensiones no admite entradas vacías; una era {entry!r}")
    if any(c in _PROHIBITED_EXTENSION or c.isspace() for c in extension):
        raise InvalidDocumentsConfig(
            f"[documentos] extensiones no admite separadores, comodines ni espacios dentro; una era {entry!r}"
        )
    return extension


_DOCUMENTS_HEADER_PATTERN = re.compile(r"^[ \t]*\[[ \t]*documentos[ \t]*\][ \t]*(?:#.*)?[ \t\r]*$", re.MULTILINE)
_NEXT_HEADER_PATTERN = re.compile(r"^[ \t]*\[{1,2}[^\[\]\n]+\]{1,2}[ \t]*(?:#.*)?[ \t\r]*$", re.MULTILINE)
_FOLDERS_PATTERN = re.compile(r"^[ \t]*carpetas[ \t]*=")


def write_folders(path: Path, folders: Sequence[str]) -> None:
    text = _text_without_bom(path)
    originals = read_toml(path) if path.exists() else {}
    section = originals.get("documentos", {})
    if not isinstance(section, dict):
        raise InvalidDocumentsConfig(
            "[documentos] no es una tabla en el fichero (debe llevar UN par de corchetes); "
            "no se modifica hasta que se arregle a mano"
        )
    if "carpetas" in section and not (
        isinstance(section["carpetas"], list) and all(isinstance(v, str) for v in section["carpetas"])
    ):
        raise InvalidDocumentsConfig(
            "[documentos] carpetas ya tiene un valor inválido en el fichero (debe ser una "
            "lista de texto); no se modifica el fichero hasta que se arregle a mano"
        )
    location = _locate_documents(text)
    body = text[location[1] : location[2]] if location else ""
    listing = ", ".join(_toml_string(c) for c in folders)
    lines = [f"carpetas = [{listing}]\n", *_preserved_lines(body)]
    new = _rewrite_documents(text, "".join(lines), location)
    _verify(new, originals, list(folders))
    path.write_text(new, encoding="utf-8", newline="\n")


def _text_without_bom(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_bytes().removeprefix(b"\xef\xbb\xbf").decode("utf-8")


def _locate_documents(text: str) -> tuple[int, int, int] | None:
    match = _DOCUMENTS_HEADER_PATTERN.search(text)
    if match is None:
        return None
    beginning = match.end()
    if beginning < len(text) and text[beginning] == "\n":
        beginning += 1
    rest = text[beginning:]
    following = _NEXT_HEADER_PATTERN.search(rest)
    end = beginning + following.start() if following else len(text)
    return match.start(), beginning, end


def _preserved_lines(body: str) -> list[str]:
    preserved: list[str] = []
    inside = False
    depth = 0
    for line in body.splitlines():
        if inside:
            depth += line.count("[") - line.count("]")
            inside = depth > 0
            continue
        if not line.strip():
            continue
        if _FOLDERS_PATTERN.match(line):
            depth = line.count("[") - line.count("]")
            inside = depth > 0
            continue
        preserved.append(f"{line}\n")
    return preserved


def _rewrite_documents(text: str, body: str, location: tuple[int, int, int] | None) -> str:
    block = f"[documentos]\n{body}"
    if location is None:
        if text == "":
            return block
        separator = "" if text.endswith("\n") else "\n"
        return f"{text}{separator}\n{block}"
    header_start, _body_start, body_end = location
    queue = text[body_end:]
    separator = "\n" if queue and not block.endswith("\n\n") else ""
    return text[:header_start] + block + separator + queue


def _toml_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _verify(new: str, originals: dict[str, Any], intent: list[str]) -> None:
    try:
        reread = tomllib.loads(new)
    except tomllib.TOMLDecodeError as error:
        raise InvalidDocumentsConfig(
            f"La reescritura de [documentos] no produjo TOML válido; no se modificó el fichero: {error}"
        ) from error
    if {k: v for k, v in originals.items() if k != "documentos"} != {
        k: v for k, v in reread.items() if k != "documentos"
    }:
        raise InvalidDocumentsConfig(
            "La reescritura de [documentos] alteró otra sección del fichero; no se modificó el fichero"
        )
    section = reread.get("documentos", {})
    if not isinstance(section, dict):  # pragma: no cover
        raise InvalidDocumentsConfig("La reescritura de [documentos] no produjo una tabla; no se modificó el fichero")
    if section.get("carpetas", []) != intent:
        raise InvalidDocumentsConfig(
            "La reescritura de [documentos] no guardó carpetas como se esperaba; no se modificó el fichero"
        )
    previous = originals.get("documentos", {})
    if not isinstance(previous, dict):  # pragma: no cover
        previous = {}
    for key, value in previous.items():
        if key != "carpetas" and section.get(key) != value:
            raise InvalidDocumentsConfig(
                f"La reescritura de [documentos] perdió la clave {key!r}; no se modificó el fichero"
            )
