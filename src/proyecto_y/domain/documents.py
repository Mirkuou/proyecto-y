import unicodedata
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

NAME_IN_PREFIX = 80

_NO_GLYPH = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})


class DocumentState(StrEnum):
    INDEXED = "indexado"
    WITHOUT_TEXT = "sin_texto"
    TOO_LARGE = "demasiado_grande"
    UNREADABLE = "ilegible"
    PENDING = "pendiente"


SEARCH_OPERATION = "buscar"
READ_OPERATION = "leer"


@dataclass(frozen=True, slots=True)
class DocumentsTurn:
    chunks: int


@dataclass(frozen=True, slots=True)
class Document:
    id: int
    folder: str
    path: str
    size: int
    mtime_ns: int
    hash: str
    pages: int | None
    state: DocumentState
    reason: str
    indexed_at: datetime


@dataclass(frozen=True, slots=True)
class Chunk:
    id: int
    document_id: int
    order: int
    where: str
    section: str
    text: str
    folder: str
    path: str
    indexed_at: datetime

    @property
    def moment(self) -> datetime:
        return self.indexed_at

    @property
    def text_to_vectorize(self) -> str:
        name = _name_in_prefix(self.path)
        if self.section:
            return f"«{name}» › {self.section}: {self.text}"
        return f"«{name}»: {self.text}"


def _name_in_prefix(path: str) -> str:
    name = path.replace("\\", "/").rsplit("/", 1)[-1]
    clean_text = "".join(character for character in name if unicodedata.category(character) not in _NO_GLYPH)
    clean_text = clean_text.translate({0xAB: "'", 0xBB: "'", 0x203A: "'"}).strip()
    if len(clean_text) > NAME_IN_PREFIX:
        clean_text = clean_text[: NAME_IN_PREFIX - 1] + "…"
    return clean_text or "(sin nombre)"
