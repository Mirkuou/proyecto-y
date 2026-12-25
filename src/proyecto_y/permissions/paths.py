"""Comprueba rutas de Windows antes de usarlas."""

import ntpath
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

NULL_BYTE_REASON = "byte nulo"
SCHEME_REASON = "esquema de dispositivo o red"
NOT_ABSOLUTE_REASON = "no es absoluta"
RESERVED_REASON = "nombre reservado o flujo alterno"
UNRESOLVED_REASON = "no resuelve"

_DEVICE_PREFIXES = ("\\\\?\\", "\\\\.\\", "//?/", "//./")


_reserved_chars = frozenset({chr(i) for i in range(32)} | {'"', "*", ":", "<", ">", "?", "|", "/", "\\"})

_reserved_names = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"COM{c}" for c in "123456789\xb9\xb2\xb3"}
    | {f"LPT{c}" for c in "123456789\xb9\xb2\xb3"}
)


def _isreservedname(name: str) -> bool:
    if name[-1:] in (".", " "):
        return name not in (".", "..")
    if _reserved_chars.intersection(name):
        return True
    return name.partition(".")[0].rstrip(" ").upper() in _reserved_names


@dataclass(frozen=True, slots=True)
class EvaluatedPath:
    raw_text: str
    requested: Path
    resolved: Path


@dataclass(frozen=True, slots=True)
class RejectedPath:
    reason: str
    raw_text: str


def _is_device_or_network_scheme(raw_text: str) -> bool:
    if raw_text.startswith(_DEVICE_PREFIXES):
        return True
    root = ntpath.splitroot(raw_text)[0]
    return len(root) >= 2 and root[0] in "\\/" and root[1] in "\\/"


def _has_reserved_name(raw_text: str) -> bool:
    queue = ntpath.splitroot(raw_text)[2].replace("/", "\\")
    return any(_isreservedname(part) for part in queue.split("\\"))


def evaluate_path(raw_text: str) -> EvaluatedPath | RejectedPath:
    if "\x00" in raw_text:
        return RejectedPath(NULL_BYTE_REASON, raw_text)
    if _is_device_or_network_scheme(raw_text):
        return RejectedPath(SCHEME_REASON, raw_text)
    if not PureWindowsPath(raw_text).is_absolute():
        return RejectedPath(NOT_ABSOLUTE_REASON, raw_text)
    if _has_reserved_name(raw_text):
        return RejectedPath(RESERVED_REASON, raw_text)
    try:
        resolved = Path(raw_text).resolve(strict=True)
    except OSError:
        # Si Windows no puede resolver la ruta, se rechaza.
        return RejectedPath(UNRESOLVED_REASON, raw_text)
    return EvaluatedPath(raw_text=raw_text, requested=Path(raw_text), resolved=resolved)


def is_inside(resolved: Path, roots: Iterable[Path]) -> bool:
    return any(resolved.is_relative_to(root) for root in roots)


def resolve_roots(raw_items: Iterable[str]) -> tuple[tuple[Path, ...], tuple[str, ...]]:
    resolved_items: list[Path] = []
    discarded_items: list[str] = []
    for raw_text in raw_items:
        evaluated = evaluate_path(raw_text)
        if isinstance(evaluated, EvaluatedPath):
            resolved_items.append(evaluated.resolved)
        else:
            discarded_items.append(raw_text)
    return tuple(resolved_items), tuple(discarded_items)
