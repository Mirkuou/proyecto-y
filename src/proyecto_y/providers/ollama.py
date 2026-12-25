"""Cliente del modelo local."""

import base64
import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx

from proyecto_y.domain.errors import ProviderError, ProviderUnavailable, ReasoningNotSupported
from proyecto_y.domain.messages import ImagePart, Message, TextPart, ToolResultPart, ToolUsePart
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
from proyecto_y.providers.cancellation import until_cancelled
from proyecto_y.providers.estimation import estimate_tokens


class OllamaProvider:
    def __init__(
        self,
        model: str,
        base_url: str = "http://127.0.0.1:11434",
        context_limit: int = 32768,
        client: httpx.AsyncClient | None = None,
        name: str | None = None,
        is_remote: bool = False,
    ) -> None:
        self.name = name or "ollama"
        self.model = model
        self.supports_tools = True
        self.supports_images = True
        self.context_limit = context_limit
        self.is_remote = is_remote
        self.base_url = base_url.rstrip("/")
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0))
        self._reasons: bool | None = None

    def count_tokens(self, messages: Sequence[Message]) -> int:
        return estimate_tokens(messages)

    async def can_reason(self) -> bool | None:
        if self._reasons is not None:
            return self._reasons
        try:
            response = await self._client.post(f"{self.base_url}/api/show", json={"model": self.model})
            if response.status_code >= 400:
                return None
            data = response.json()
            if not isinstance(data, dict):
                return None
            capabilities = data.get("capabilities")
        except (httpx.HTTPError, httpx.InvalidURL, ValueError):
            return None
        if not isinstance(capabilities, list):
            return None
        self._reasons = "thinking" in capabilities
        return self._reasons

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        cancel: CancelToken,
        think: bool = False,
    ) -> AsyncIterator[StreamEvent]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [self._a_ollama(m) for m in messages],
            "stream": True,
            "think": think and self._reasons is True,
            "options": {"num_ctx": self.context_limit},
        }
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                    },
                }
                for t in tools
            ]

        try:
            async with self._client.stream("POST", f"{self.base_url}/api/chat", json=body) as response:
                if response.status_code >= 400:
                    raw_value = await response.aread()
                    if response.status_code == 400 and b"does not support thinking" in raw_value:
                        detail = raw_value[:200].decode("utf-8", "replace")
                        yield Failed(ReasoningNotSupported(self.name, detail))
                        return
                    yield Failed(ProviderUnavailable(self.name, f"HTTP {response.status_code}"))
                    return

                async def close() -> None:
                    await response.aclose()

                async for line in until_cancelled(response.aiter_lines(), cancel, on_cancel=close):
                    for event in self._translate(line):
                        yield event
        except httpx.HTTPError as error:
            yield Failed(ProviderUnavailable(self.name, str(error)))
        except ProviderError as error:
            yield Failed(error)
        except Exception as error:
            yield Failed(ProviderUnavailable(self.name, f"respuesta inesperada: {error}"))

    def _translate(self, line: str) -> list[StreamEvent]:
        if not line.strip():
            return []
        data = json.loads(line)
        events: list[StreamEvent] = []

        message = data.get("message") or {}
        if thought := message.get("thinking"):
            events.append(ReasoningDelta(thought))
        if content := message.get("content"):
            events.append(TextDelta(content))

        for index, call_made in enumerate(message.get("tool_calls") or []):
            function = call_made.get("function", {})
            identifier = call_made.get("id") or f"{self.name}-{index}"
            events.append(ToolUseStart(id=identifier, name=function.get("name", "")))
            events.append(ToolUseDelta(id=identifier, partial_json=json.dumps(function.get("arguments", {}))))

        if data.get("done"):
            events.append(
                Done(
                    usage=Usage(
                        input_tokens=int(data.get("prompt_eval_count", 0)),
                        output_tokens=int(data.get("eval_count", 0)),
                        cost_usd=None,
                    ),
                    stop_reason=str(data.get("done_reason", "stop")),
                )
            )
        return events

    @staticmethod
    def _a_ollama(message: Message) -> dict[str, Any]:
        text: list[str] = []
        images: list[str] = []
        for part in message.content:
            match part:
                case TextPart():
                    text.append(part.text)
                case ImagePart():
                    images.append(base64.b64encode(part.data).decode("ascii"))
                case ToolUsePart():
                    text.append(json.dumps({"tool": part.name, "input": part.input}))
                case ToolResultPart():
                    text.append(part.content)

        output: dict[str, Any] = {"role": str(message.role), "content": "".join(text)}
        if images:
            output["images"] = images
        return output
