"""Cliente de Anthropic."""

import base64
import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx

from proyecto_y.domain.errors import ProviderError, ProviderUnavailable
from proyecto_y.domain.messages import (
    ImagePart,
    Message,
    Role,
    TextPart,
    ToolResultPart,
    ToolUsePart,
)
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


class AnthropicProvider:
    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://api.anthropic.com/v1",
        context_limit: int = 200_000,
        max_tokens: int = 4096,
        cost_per_mtok_in: float | None = None,
        cost_per_mtok_out: float | None = None,
        client: httpx.AsyncClient | None = None,
        name: str | None = None,
    ) -> None:
        self.name = name or "anthropic"
        self.model = model
        self.supports_tools = True
        self.supports_images = True
        self.context_limit = context_limit
        self.is_remote = True
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._max_tokens = max_tokens
        self._cost_in = cost_per_mtok_in
        self._cost_out = cost_per_mtok_out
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
        system = " ".join(m.plain_text() for m in messages if m.role is Role.SYSTEM)
        conversation = [m for m in messages if m.role is not Role.SYSTEM]

        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self._max_tokens,
            "messages": [self._a_anthropic(m) for m in conversation],
            "stream": True,
        }
        if system:
            body["system"] = system
        if tools:
            body["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.input_schema} for t in tools
            ]

        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

        entry = output = 0
        reason = "end_turn"
        blocks: dict[int, str] = {}
        issued: list[str] = []

        try:
            async with self._client.stream(
                "POST", f"{self._base_url}/messages", json=body, headers=headers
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
                    data = json.loads(line[6:])
                    kind = data.get("type")

                    if kind == "message_start":
                        use = (data.get("message") or {}).get("usage") or {}
                        entry = int(use.get("input_tokens", 0))
                    elif kind == "content_block_start":
                        block = data.get("content_block") or {}
                        if block.get("type") == "tool_use":
                            index = int(data.get("index", 0))
                            blocks[index] = str(block.get("id", ""))
                            yield ToolUseStart(id=blocks[index], name=str(block.get("name", "")))
                    elif kind == "content_block_delta":
                        delta = data.get("delta") or {}
                        if delta.get("type") == "text_delta":
                            text = delta.get("text", "")
                            issued.append(text)
                            yield TextDelta(text)
                        elif delta.get("type") == "input_json_delta":
                            index = int(data.get("index", 0))
                            yield ToolUseDelta(
                                id=blocks.get(index, f"anthropic-{index}"),
                                partial_json=delta.get("partial_json", ""),
                            )
                    elif kind == "message_delta":
                        reason = str((data.get("delta") or {}).get("stop_reason") or reason)
                        output = int((data.get("usage") or {}).get("output_tokens", output))

            if cancel.cancelled:
                return

            if entry == 0 and output == 0:
                yield Done(
                    usage=Usage(
                        input_tokens=self.count_tokens(messages),
                        output_tokens=estimate_text_tokens("".join(issued)),
                        cost_usd=None,
                        estimated=True,
                    ),
                    stop_reason=reason,
                )
                return
            yield Done(
                usage=Usage(entry, output, calculate_cost(entry, output, self._cost_in, self._cost_out)),
                stop_reason=reason,
            )
        except httpx.HTTPError as error:
            yield Failed(ProviderUnavailable(self.name, str(error)))
        except ProviderError as error:
            yield Failed(error)
        except Exception as error:
            yield Failed(ProviderUnavailable(self.name, f"respuesta inesperada: {error}"))

    @staticmethod
    def _a_anthropic(message: Message) -> dict[str, Any]:
        blocks: list[dict[str, Any]] = []
        for part in message.content:
            match part:
                case TextPart():
                    blocks.append({"type": "text", "text": part.text})
                case ImagePart():
                    blocks.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": part.media_type,
                                "data": base64.b64encode(part.data).decode("ascii"),
                            },
                        }
                    )
                case ToolUsePart():
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": part.id,
                            "name": part.name,
                            "input": part.input,
                        }
                    )
                case ToolResultPart():
                    blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": part.tool_use_id,
                            "content": part.content,
                            "is_error": part.is_error,
                        }
                    )
        return {"role": str(message.role), "content": blocks}
