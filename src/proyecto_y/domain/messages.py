"""Los mensajes. Esta capa no importa ninguna otra."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class MessageStatus(StrEnum):
    COMPLETE = "completo"
    TRUNCADO = "truncado"
    FAILED_ITEM = "fallido"


@dataclass(frozen=True, slots=True)
class TextPart:
    text: str


@dataclass(frozen=True, slots=True)
class ImagePart:
    data: bytes
    media_type: str


@dataclass(frozen=True, slots=True)
class ToolUsePart:
    id: str
    name: str
    input: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolResultPart:
    tool_use_id: str
    content: str
    is_error: bool = False


@dataclass(frozen=True, slots=True)
class SeenMemory:
    number: int
    origin: str
    date: str
    text: str


@dataclass(frozen=True, slots=True)
class SeenFragment:
    title: str
    date: str
    excerpt: str


@dataclass(frozen=True, slots=True)
class SeenChunk:
    document_id: int
    file: str
    where: str
    excerpt: str
    section: str = ""


@dataclass(frozen=True, slots=True)
class MemoryPart:
    memories: tuple[SeenMemory, ...]
    fragments: tuple[SeenFragment, ...]
    documents: tuple[SeenChunk, ...] = ()
    no_vectors: bool = False
    trimmed_items: int = 0


@dataclass(frozen=True, slots=True)
class ReasoningPart:
    text: str
    seconds: float
    is_finished: bool = True


@dataclass(frozen=True, slots=True)
class EventPart:
    kind: str
    text: str
    detail: str
    moment: datetime
    for_model: str
    lost: bool = False


ContentPart = TextPart | ImagePart | ToolUsePart | ToolResultPart | EventPart | MemoryPart | ReasoningPart


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: tuple[ContentPart, ...]
    created_at: datetime
    status: MessageStatus = MessageStatus.COMPLETE
    provider: str | None = None

    def plain_text(self) -> str:
        return "".join(p.text for p in self.content if isinstance(p, TextPart))
