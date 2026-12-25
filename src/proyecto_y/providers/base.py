"""Lo que debe cumplir todo proveedor."""

from collections.abc import AsyncIterator, Sequence
from typing import Protocol, runtime_checkable

from proyecto_y.domain.messages import Message
from proyecto_y.domain.streaming import CancelToken, StreamEvent, ToolSpec


@runtime_checkable
class ModelProvider(Protocol):
    name: str
    model: str
    supports_tools: bool
    supports_images: bool
    context_limit: int
    is_remote: bool

    def count_tokens(self, messages: Sequence[Message]) -> int: ...

    def stream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        cancel: CancelToken,
        think: bool = False,
    ) -> AsyncIterator[StreamEvent]: ...


@runtime_checkable
class KnowsIfItReasons(Protocol):
    async def can_reason(self) -> bool | None: ...
