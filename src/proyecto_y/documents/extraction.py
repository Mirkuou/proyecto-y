"""Saca el texto de un archivo."""

import io
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError

from proyecto_y.domain.documents import DocumentState
from proyecto_y.mcp.text import bound, visible, visible_in_block

MAX_MB_TEXT = 5

MIN_CHARS_PER_PAGE = 50

MAX_REASON = 200

PDF_EXTENSION = ".pdf"

_MB = 1024 * 1024


@dataclass(frozen=True, slots=True)
class Extracted:
    text_per_block: tuple[str, ...]
    pages: int | None


@dataclass(frozen=True, slots=True)
class Failure:
    state: DocumentState
    reason: str


def extract(path: Path, mb_limit: int) -> Extracted | Failure:
    try:
        size = path.stat().st_size
    except OSError as error:
        return Failure(DocumentState.UNREADABLE, _reason("no se pudo abrir: ", error))
    if size > mb_limit * _MB:
        return Failure(
            DocumentState.TOO_LARGE,
            f"ocupa {size / _MB:.1f} MB y el tope está en {mb_limit} MB",
        )
    try:
        data = path.read_bytes()
    except OSError as error:
        return Failure(DocumentState.UNREADABLE, _reason("no se pudo leer: ", error))
    if path.suffix.lower() == PDF_EXTENSION:
        return _pdf(data)
    return _text(data)


def _text(data: bytes) -> Extracted | Failure:
    try:
        raw_value = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raw_value = data.decode("cp1252", errors="replace")
    block = _clean_text(raw_value)
    too_much = _too_much_text((block,))
    return too_much if too_much is not None else Extracted((block,), None)


def _pdf(data: bytes) -> Extracted | Failure:
    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        blocks = [_clean_text(page.extract_text() or "") for page in reader.pages]
    except FileNotDecryptedError:
        return Failure(DocumentState.UNREADABLE, "está cifrado y pide una contraseña")
    except Exception as error:
        return Failure(DocumentState.UNREADABLE, _reason("no se pudo leer el PDF: ", error))
    if not blocks:
        return Failure(DocumentState.WITHOUT_TEXT, "el PDF no tiene ni una página")
    too_much = _too_much_text(blocks)
    if too_much is not None:
        return too_much
    half = sum(len(block) for block in blocks) / len(blocks)
    if half < MIN_CHARS_PER_PAGE:
        return Failure(
            DocumentState.WITHOUT_TEXT,
            f"solo tiene {half:.0f} caracteres por página de media: parece escaneado, sin capa de texto",
        )
    return Extracted(tuple(blocks), len(blocks))


def _clean_text(raw_value: str) -> str:
    return visible_in_block(raw_value.replace("\r\n", "\n").replace("\r", "\n"))


def _too_much_text(blocks: Sequence[str]) -> Failure | None:
    occupies = sum(len(block.encode("utf-8")) for block in blocks)
    if occupies <= MAX_MB_TEXT * _MB:
        return None
    return Failure(
        DocumentState.TOO_LARGE,
        f"su texto ocupa {occupies / _MB:.1f} MB y el tope está en {MAX_MB_TEXT} MB",
    )


def _reason(explanation: str, error: Exception) -> str:
    raw_value = getattr(error, "strerror", None) or str(error)
    return bound(f"{explanation}{visible(raw_value) or type(error).__name__}", MAX_REASON)
