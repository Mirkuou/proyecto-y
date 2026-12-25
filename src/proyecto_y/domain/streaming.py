"""Eventos de la respuesta en directo y su cancelación."""

import asyncio
from dataclasses import dataclass
from datetime import datetime
from typing import Any, TypedDict

from proyecto_y.domain.errors import ProviderError
from proyecto_y.domain.messages import MemoryPart, ReasoningPart


@dataclass(frozen=True, slots=True)
class Usage:
    input_tokens: int
    output_tokens: int
    cost_usd: float | None = None
    estimated: bool = False


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True, slots=True)
class TextDelta:
    text: str


@dataclass(frozen=True, slots=True)
class ReasoningDelta:
    text: str


@dataclass(frozen=True, slots=True)
class ToolUseStart:
    id: str
    name: str


@dataclass(frozen=True, slots=True)
class ToolUseDelta:
    id: str
    partial_json: str


@dataclass(frozen=True, slots=True)
class Done:
    usage: Usage
    stop_reason: str


FULL_REASONS = frozenset(
    {
        "stop",
        "end_turn",
        "stop_sequence",
        "tool_use",
        "tool_calls",
        "function_call",
    }
)


def indicates_cut(stop_reason: str) -> bool:
    return stop_reason not in FULL_REASONS


@dataclass(frozen=True, slots=True)
class Failed:
    error: ProviderError


@dataclass(frozen=True, slots=True)
class Rerouted:
    original_target: str
    reason: str


@dataclass(frozen=True, slots=True)
class ConsultationStarted:
    destination: str


@dataclass(frozen=True, slots=True)
class ConsultationDone:
    destination: str
    question: str
    response: str
    input_tokens: int
    output_tokens: int
    usd_cost: float | None
    denied: bool = False
    left: bool = False
    reason: str = ""


@dataclass(frozen=True, slots=True)
class LocalActionDone:
    tool: str
    path: str
    detail: str
    reason: str


@dataclass(frozen=True, slots=True)
class McpActionDone:
    server: str
    tool: str
    result: str
    detail: str


TRANSCRIBE_ACTION = "transcribir"
SPEAK_ACTION = "hablar"

DENIED_REASON = "Frontera: no se envió"


@dataclass(frozen=True, slots=True)
class VoiceDone:
    destination: str
    action: str
    seconds: float
    characters: int
    usd_cost: float | None
    denied: bool = False
    reason: str = ""


@dataclass(frozen=True, slots=True)
class UsedMemory:
    part: MemoryPart


@dataclass(frozen=True, slots=True)
class ReasoningDone:
    part: ReasoningPart


@dataclass(frozen=True, slots=True)
class MemoryActionDone:
    operation: str
    number: int
    text: str
    reason: str


@dataclass(frozen=True, slots=True)
class DocumentAction:
    operation: str
    consultation: str
    file: str
    where: str
    how_many: int
    reason: str


@dataclass(frozen=True, slots=True)
class FiredEvent:
    event_id: int
    conv_id: int | None
    kind: str
    text: str
    detail: str
    moment: datetime
    lost: bool


@dataclass(frozen=True, slots=True)
class ScheduledEvent:
    tool: str
    description: str
    detail: str
    reason: str


StreamEvent = (
    TextDelta
    | ReasoningDelta
    | ToolUseStart
    | ToolUseDelta
    | Done
    | Failed
    | Rerouted
    | ConsultationStarted
    | ConsultationDone
    | LocalActionDone
    | McpActionDone
    | UsedMemory
    | ReasoningDone
    | MemoryActionDone
    | DocumentAction
    | FiredEvent
    | ScheduledEvent
)


class WithReasoning(TypedDict, total=False):
    think: bool


def with_reasoning(think: bool) -> WithReasoning:
    return {"think": True} if think else {}


class CancelToken:
    __slots__ = ("_event",)

    def __init__(self) -> None:
        self._event = asyncio.Event()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def cancel(self) -> None:
        self._event.set()

    async def wait(self) -> None:
        await self._event.wait()
