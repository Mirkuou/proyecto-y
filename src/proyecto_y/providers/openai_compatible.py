"""Cliente de OpenAI y APIs compatibles."""

import base64
import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx

from proyecto_y.domain.errors import ProviderError, ProviderUnavailable
from proyecto_y.domain.messages import ImagePart, Message, TextPart, ToolResultPart, ToolUsePart
from proyecto_y.domain.streaming import (
    CancelToken,
    Done,
    Failed,
    StreamEvent,
    TextDelta,
    ToolSpec,
    ToolUseDelta,
    ToolUseStart,
    Usage,
)
from proyecto_y.providers.cancellation import until_cancelled
from proyecto_y.providers.estimation import estimate_text_tokens, estimate_tokens
from proyecto_y.providers.http_errors import calculate_cost, translate_error


class OpenAiCompatibleProvider:
    def __init__(
        self,
        name: str,
        model: str,
        base_url: str,
        api_key: str,
        context_limit: int = 128_000,
        supports_tools: bool = True,
        supports_images: bool = True,
        cost_per_mtok_in: float | None = None,
        cost_per_mtok_out: float | None = None,
        reasoning_effort: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self.supports_tools = supports_tools
        self.supports_images = supports_images
        self.context_limit = context_limit
        self.is_remote = True
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._cost_in = cost_per_mtok_in
        self._cost_out = cost_per_mtok_out
        self._reasoning_effort = reasoning_effort
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0))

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
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [self._a_openai(m) for m in messages],
            "stream": True,
            "stream_options": {"include_usage": True},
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
        if self._reasoning_effort is not None:
            body["reasoning_effort"] = self._reasoning_effort

        headers = {"Authorization": f"Bearer {self._api_key}"}
        in_progress: dict[int, str] = {}
        sequence = 0
        issued: list[str] = []
        usage: Usage | None = None
        reason = "stop"

        try:
            async with self._client.stream(
                "POST", f"{self._base_url}/chat/completions", json=body, headers=headers
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    yield Failed(translate_error(response, self.name, self.context_limit, self._api_key))
                    return

                async def close() -> None:
                    await response.aclose()

                async for line in until_cancelled(response.aiter_lines(), cancel, on_cancel=close):
                    if not line.startswith("data: "):
                        continue
                    loading = line[6:].strip()
                    if loading == "[DONE]":
                        break

                    data = json.loads(loading)
                    if raw := data.get("usage"):
                        usage = Usage(
                            input_tokens=int(raw.get("prompt_tokens", 0)),
                            output_tokens=int(raw.get("completion_tokens", 0)),
                            cost_usd=calculate_cost(
                                int(raw.get("prompt_tokens", 0)),
                                int(raw.get("completion_tokens", 0)),
                                self._cost_in,
                                self._cost_out,
                            ),
                        )

                    for choice in data.get("choices") or []:
                        if rationale := choice.get("finish_reason"):
                            reason = str(rationale)
                        delta = choice.get("delta") or {}
                        if content := delta.get("content"):
                            issued.append(content)
                            yield TextDelta(content)
                        for call_made in delta.get("tool_calls") or []:
                            index = int(call_made.get("index", 0))
                            function = call_made.get("function") or {}
                            name = function.get("name")
                            if name or index not in in_progress:
                                sequence += 1
                                in_progress[index] = call_made.get("id") or f"{self.name}-{sequence}"
                                yield ToolUseStart(id=in_progress[index], name=name or "")
                            if arguments := function.get("arguments"):
                                yield ToolUseDelta(id=in_progress[index], partial_json=arguments)

            if cancel.cancelled:
                return

            if usage is None:
                usage = Usage(
                    input_tokens=self.count_tokens(messages),
                    output_tokens=estimate_text_tokens("".join(issued)),
                    cost_usd=None,
                    estimated=True,
                )
            yield Done(usage=usage, stop_reason=reason)
        except httpx.HTTPError as error:
            yield Failed(ProviderUnavailable(self.name, str(error)))
        except ProviderError as error:
            yield Failed(error)
        except Exception as error:
            yield Failed(ProviderUnavailable(self.name, f"respuesta inesperada: {error}"))

    @staticmethod
    def _a_openai(message: Message) -> dict[str, Any]:
        parts: list[dict[str, Any]] = []
        for part in message.content:
            match part:
                case TextPart():
                    parts.append({"type": "text", "text": part.text})
                case ImagePart():
                    b64 = base64.b64encode(part.data).decode("ascii")
                    parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{part.media_type};base64,{b64}"},
                        }
                    )
                case ToolUsePart():
                    parts.append(
                        {
                            "type": "text",
                            "text": json.dumps({"tool": part.name, "input": part.input}),
                        }
                    )
                case ToolResultPart():
                    parts.append({"type": "text", "text": part.content})
        return {"role": str(message.role), "content": parts}
