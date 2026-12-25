"""Proveedor simulado para las pruebas."""

import asyncio
import hashlib
import math
import unicodedata
from collections.abc import AsyncIterator, Sequence

from proyecto_y.domain.errors import ProviderError, ProviderUnavailable
from proyecto_y.domain.messages import Message
from proyecto_y.domain.streaming import (
    CancelToken,
    Done,
    Failed,
    ReasoningDelta,
    StreamEvent,
    TextDelta,
    ToolSpec,
    ToolUseDelta,
    ToolUseStart,
    Usage,
)
from proyecto_y.providers.estimation import estimate_tokens


def _chunk_text_of(text: str, parts: int) -> list[str]:
    if len(text) <= parts:
        return [text]
    size = -(-len(text) // parts)
    return [text[i : i + size] for i in range(0, len(text), size)]


class FakeProvider:
    def __init__(
        self,
        *,
        deltas: Sequence[str] = (),
        tool_call: tuple[str, str, str] | None = None,
        fail_with: ProviderError | None = None,
        prefill_delay: float = 0.0,
        delta_delay: float = 0.0,
        context_limit: int = 8192,
        name: str = "fake",
        supports_tools: bool = True,
        supports_images: bool = True,
        stop_reason: str = "end_turn",
        raise_after: int | None = None,
        is_remote: bool = False,
        delayed_closing: float = 0.0,
        usd_cost: float | None = None,
        reasoning: Sequence[str] = (),
        reasons: bool | None = False,
    ) -> None:
        self.name = name
        self.model = "fake-1"
        self.supports_tools = supports_tools
        self.supports_images = supports_images
        self.context_limit = context_limit
        self.is_remote = is_remote

        self._deltas = list(deltas)
        self._tool_call = tool_call
        self._fail_with = fail_with
        self._prefill_delay = prefill_delay
        self._delta_delay = delta_delay
        self._stop_reason = stop_reason
        self._raise_after = raise_after
        self._delayed_closing = delayed_closing
        self._usd_cost = usd_cost
        self._reasoning = list(reasoning)
        self._reasons = reasons

        self.calls = 0
        self.reason_per_call: list[bool] = []
        self.last_messages: list[Message] | None = None
        self.last_tools: list[ToolSpec] | None = None

    def count_tokens(self, messages: Sequence[Message]) -> int:
        return estimate_tokens(messages)

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        cancel: CancelToken,
        think: bool = False,
    ) -> AsyncIterator[StreamEvent]:
        self.calls += 1
        self.reason_per_call.append(think)
        self.last_messages = list(messages)
        self.last_tools = list(tools)

        try:
            if self._fail_with is not None:
                yield Failed(self._fail_with)
                return

            if self._prefill_delay and await self._sleep_or_cancel(self._prefill_delay, cancel):
                return

            fragments: list[ReasoningDelta | TextDelta] = [
                ReasoningDelta(t) for t in (self._reasoning if think else ())
            ]
            fragments += [TextDelta(t) for t in self._deltas]
            issued_ones = 0
            for fragment in fragments:
                if self._delta_delay and await self._sleep_or_cancel(self._delta_delay, cancel):
                    return
                if cancel.cancelled:
                    return
                yield fragment
                issued_ones += 1
                if self._raise_after is not None and issued_ones >= self._raise_after:
                    raise RuntimeError(f"fallo crudo simulado tras {issued_ones} fragmentos")

            if self._tool_call is not None:
                identifier, name, arguments = self._tool_call
                yield ToolUseStart(id=identifier, name=name)
                for chunk in _chunk_text_of(arguments, 3):
                    yield ToolUseDelta(id=identifier, partial_json=chunk)

            characters = sum(len(m.plain_text()) for m in messages)
            yield Done(
                usage=Usage(
                    input_tokens=max(1, characters // 4),
                    output_tokens=issued_ones,
                    cost_usd=self._usd_cost,
                ),
                stop_reason=self._stop_reason,
            )
        except Exception as exc:
            yield Failed(ProviderUnavailable(self.name, str(exc)))
        finally:
            if self._delayed_closing:
                await asyncio.sleep(self._delayed_closing)

    async def can_reason(self) -> bool | None:
        return self._reasons

    @staticmethod
    async def _sleep_or_cancel(seconds: float, cancel: CancelToken) -> bool:
        try:
            await asyncio.wait_for(cancel.wait(), timeout=seconds)
        except TimeoutError:
            return False
        return True


class FakeEmbedder:
    def __init__(self, dims: int = 16, *, fail: ProviderError | None = None, delay: float = 0.0) -> None:
        self.model = "falso"
        self.dims = dims
        self.fail = fail
        self.delay = delay
        self.calls: list[tuple[tuple[str, ...], bool]] = []
        self.closed = False

    async def embed(self, texts: Sequence[str], *, consultation: bool) -> list[list[float]]:
        self.calls.append((tuple(texts), consultation))
        await asyncio.sleep(self.delay)
        if self.fail is not None:
            raise self.fail
        return [self._vector(t) for t in texts]

    async def close(self) -> None:
        self.closed = True

    def _vector(self, text: str) -> list[float]:
        v = [0.0] * self.dims
        clean_text = unicodedata.normalize("NFKD", text.lower())
        for word in "".join(c for c in clean_text if not unicodedata.combining(c)).split():
            h = int(hashlib.md5(word.encode()).hexdigest(), 16)
            v[h % self.dims] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]
