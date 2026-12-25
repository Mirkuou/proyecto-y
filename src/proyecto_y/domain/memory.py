from dataclasses import dataclass
from datetime import datetime

USER_ORIGIN = "usuario"
ASSISTANT_ORIGIN = "asistente"
MEMORY_LIMIT = 300


@dataclass(frozen=True, slots=True)
class MemoryItem:
    id: int
    text: str
    origin: str
    conv_id: int | None
    message_id: int | None
    created: datetime
    updated: datetime
    active: bool


@dataclass(frozen=True, slots=True)
class Fragment:
    id: int
    conv_id: int
    title: str
    message_id: int
    text: str
    moment: datetime

    @property
    def text_to_vectorize(self) -> str:
        return self.text


@dataclass(frozen=True, slots=True)
class Retrieved:
    memories: tuple[MemoryItem, ...]
    fragments: tuple[Fragment, ...]
    no_vectors: bool = False
    trimmed_items: int = 0


@dataclass(frozen=True, slots=True)
class MemoryTurn:
    conv_id: int
    block: str
    memories: tuple[MemoryItem, ...]
    trimmed_items: int


@dataclass(frozen=True, slots=True)
class IndexState:
    model: str
    dims: int | None
    fragments: int
    pending_ones: int
    error: str
    vectors: bool
