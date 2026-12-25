from collections.abc import Awaitable, Sequence
from typing import Protocol, runtime_checkable

from proyecto_y.domain.documents import Chunk, DocumentsTurn
from proyecto_y.domain.messages import Message, SeenChunk
from proyecto_y.providers.base import ModelProvider


@runtime_checkable
class DocumentsSource(Protocol):
    def prepare_turn(self, conv_id: int) -> DocumentsTurn | None: ...

    def chunks_reserve(self, turn: DocumentsTurn | None, provider: ModelProvider) -> int: ...

    def retrieve(self, turn: DocumentsTurn, text: str) -> Awaitable[tuple[tuple[Chunk, ...], bool]]: ...

    def inject(
        self, context: list[Message], chunks: Sequence[Chunk]
    ) -> tuple[list[Message], tuple[SeenChunk, ...]]: ...
