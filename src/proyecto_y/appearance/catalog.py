"""Los temas incluidos y los del usuario."""

import codecs
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import NamedTuple


class Variant(StrEnum):
    LIGHT = "claro"
    DARK = "oscuro"


FILES: Mapping[Variant, str] = {Variant.LIGHT: "claro.qss", Variant.DARK: "oscuro.qss"}
DEFAULT_THEME = "sobrio"
BUILTIN_ORDER = (DEFAULT_THEME, "alto-contraste")

SUBSTITUTE_NAME = 0x20000000
CLOUD_ATTRIBUTES = 0x00001000 | 0x00040000 | 0x00400000

_HEADER = re.compile(
    r"\A\s*/\*\s*tema:\s*(?:(?P<name>[^*·\s](?:[^*·\n]*[^*·\s])?)\s*)?"
    r"(?:·\s*versi[oó]n:\s*(?P<version>[0-9]{1,9})\s*)?\*/",
    re.IGNORECASE,
)
HEADER_LENGTH = 512
HEADER_BYTES = 4096
_FORBIDDEN_IN_NAME = re.compile(r"[*·]")
_MAX_VERSION = 999_999_999


@dataclass(frozen=True, slots=True)
class Theme:
    id: str
    name: str
    version: int | None
    builtin: bool
    files: Mapping[Variant, Path]

    def file(self, variant: Variant) -> Path:
        return self.files[variant]


class Discovery(NamedTuple):
    themes: list[Theme]
    notices: list[str]


class FileNotAllowed(OSError):
    pass


class FileTooLarge(OSError):
    pass


def error_reason(error: OSError) -> str:
    return error.strerror or str(error)


def _check(measure: os.stat_result) -> None:
    if getattr(measure, "st_reparse_tag", 0) & SUBSTITUTE_NAME:
        raise FileNotAllowed("es un enlace o una unión y no se sigue")
    if getattr(measure, "st_file_attributes", 0) & CLOUD_ATTRIBUTES:
        raise FileNotAllowed("está en la nube sin descargar y no se abre")


def _measure(path: Path) -> os.stat_result | None:
    try:
        measure = os.stat(path, follow_symlinks=False)
    except (FileNotFoundError, NotADirectoryError):
        return None
    _check(measure)
    return measure


def measure_without_following(path: Path) -> os.stat_result | None:
    return _measure(path)


def read_without_following(path: Path, maximum: int | None = None) -> bytes:
    _measure(path.parent)
    _measure(path)
    with path.open("rb") as open_it:
        raw_value = open_it.read(-1 if maximum is None else maximum + 1)
    if maximum is not None and len(raw_value) > maximum:
        raise FileTooLarge(f"pesa más de {maximum} bytes")
    return bytes(raw_value)


def read_qss(path: Path, maximum: int | None = None) -> str:
    raw_value = read_without_following(path, maximum).removeprefix(b"\xef\xbb\xbf")
    return raw_value.decode("utf-8").replace("\r\n", "\n")


def _read_beginning(file: Path) -> str:
    _measure(file.parent)
    _measure(file)
    with file.open("rb") as open_it:
        beginning = open_it.read(HEADER_BYTES)
    decoder = codecs.getincrementaldecoder("utf-8")()
    return decoder.decode(beginning.removeprefix(codecs.BOM_UTF8))


def read_header(text: str) -> tuple[str, int | None] | None:
    found_item = _HEADER.match(text[:HEADER_LENGTH])
    if found_item is None:
        return None
    name = found_item.group("name") or ""
    if not name:
        return None
    version = found_item.group("version")
    return name, None if version is None else int(version)


def with_header(text: str, name: str, version: int | None) -> str:
    clean_text = " ".join(_FORBIDDEN_IN_NAME.sub(" ", name).split())
    if not clean_text:
        raise ValueError(f"El nombre {name!r} queda vacío en la cabecera de un tema")
    if version is not None and not 0 <= version <= _MAX_VERSION:
        raise ValueError(f"La versión {version} no cabe en la cabecera de un tema")
    new = f"/* tema: {clean_text}" + (f" · version: {version}" if version is not None else "") + " */"
    found_item = _HEADER.match(text[:HEADER_LENGTH])
    if found_item is None:
        return f"{new}\n{text}"
    return new + text[found_item.end() :]


def _theme_of(folder: Path, builtin: bool, notices: list[str]) -> Theme | None:
    present: dict[Variant, Path] = {}
    for variant, name in FILES.items():
        file = folder / name
        try:
            measure = _measure(file)
        except FileNotAllowed as error:
            notices.append(f"El tema «{folder.name}» no se usa: {file} {error}.")
            return None
        except OSError as error:
            notices.append(f"No se pudo leer el tema «{folder.name}» ({file}): {error_reason(error)}")
            return None
        if measure is not None and stat.S_ISREG(measure.st_mode):
            present[variant] = file
    if not present:
        notices.append(f"La carpeta {folder} no tiene claro.qss ni oscuro.qss: se ignora.")
        return None
    origin = present.get(Variant.LIGHT) or present[Variant.DARK]
    try:
        header = read_header(_read_beginning(origin))
    except UnicodeDecodeError:
        notices.append(
            f"No se pudo leer el tema «{folder.name}»: {origin} no está en UTF-8. Guárdalo en UTF-8 para usarlo."
        )
        return None
    except OSError as error:
        notices.append(f"No se pudo leer el tema «{folder.name}» ({origin}): {error_reason(error)}")
        return None
    name, version = header if header is not None else (folder.name, None)
    files = {variant: present.get(variant, origin) for variant in Variant}
    return Theme(folder.name, name, version, builtin, files)


def _writable(name: str) -> bool:
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _folders(root: Path, notices: list[str]) -> list[Path]:
    try:
        if _measure(root) is None:
            return []
    except FileNotAllowed as error:
        notices.append(f"La carpeta de temas {root} {error}.")
        return []
    except OSError as error:
        notices.append(f"No se pudo leer la carpeta de temas {root}: {error_reason(error)}")
        return []
    try:
        with os.scandir(root) as listing:
            entries = sorted(listing, key=lambda entry: entry.name.casefold())
    except OSError as error:
        notices.append(f"No se pudo leer la carpeta de temas {root}: {error_reason(error)}")
        return []
    folders: list[Path] = []
    for entry in entries:
        visible = entry.name.encode("utf-8", "backslashreplace").decode("utf-8")
        try:
            measure = entry.stat(follow_symlinks=False)
            _check(measure)
        except FileNotAllowed as error:
            notices.append(f"«{visible}» en {root} {error}.")
            continue
        except OSError as error:
            notices.append(f"No se pudo mirar «{visible}» en {root}: {error_reason(error)}")
            continue
        if not stat.S_ISDIR(measure.st_mode):
            continue
        if not _writable(entry.name):
            notices.append(
                f"El tema «{visible}» en {root} tiene un nombre que no se puede guardar:"
                " cámbiale el nombre a la carpeta."
            )
            continue
        folders.append(root / entry.name)
    return folders


def _builtin_order(theme: Theme) -> tuple[int, str]:
    set_value = BUILTIN_ORDER.index(theme.id) if theme.id in BUILTIN_ORDER else len(BUILTIN_ORDER)
    return set_value, theme.id


def discover(builtin_root: Path, user: Path) -> Discovery:
    notices: list[str] = []
    builtin_folders = _folders(builtin_root, notices)
    builtin = [theme for folder in builtin_folders if (theme := _theme_of(folder, True, notices)) is not None]
    builtin.sort(key=_builtin_order)
    if not any(theme.id == DEFAULT_THEME for theme in builtin):
        notices.append(f"Falta el tema de serie «{DEFAULT_THEME}» en {builtin_root}: la instalación está incompleta.")
    reserved = {folder.name.casefold() for folder in builtin_folders} | {ident.casefold() for ident in BUILTIN_ORDER}
    own_items: list[Theme] = []
    for folder in _folders(user, notices):
        if folder.name.casefold() in reserved:
            notices.append(
                f"Tu tema «{folder.name}» se llama igual que uno de serie y no se usa: cambia el nombre de su carpeta."
            )
            continue
        theme = _theme_of(folder, False, notices)
        if theme is not None:
            own_items.append(theme)
    return Discovery([*builtin, *own_items], notices)
