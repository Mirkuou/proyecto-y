"""Una consulta puntual a un modelo remoto."""

import contextlib
from collections.abc import Sequence
from datetime import UTC, datetime

from proyecto_y.domain.messages import Message, Role, TextPart
from proyecto_y.domain.streaming import (
    CancelToken,
    ConsultationDone,
    Done,
    Failed,
    Rerouted,
    TextDelta,
    Usage,
)
from proyecto_y.orchestration.policy_gate import PolicyGate
from proyecto_y.providers.base import ModelProvider

DRAFT_INSTRUCTION = (
    "Redacta UNA pregunta autocontenida para un modelo experto sobre lo que "
    "el usuario necesita. Solo la pregunta, sin preámbulo ni explicación."
)

TRIGGER = "consulta"

DRAFTER_NOTE = "el redactor local no respondió; se envió tu petición tal cual"

CANCELLED_REASON = "cancelado por el usuario"
NO_RESPONSE_REASON = "el consultor no devolvió ninguna respuesta"


class Consultation:
    def __init__(
        self,
        gate: PolicyGate,
        consultant: ModelProvider,
        remote_identity: Message,
        mode_context: str,
        messages_context: int,
    ) -> None:
        self._gate = gate
        self._consultant = consultant
        self._remote_identity = remote_identity
        self._mode_context = mode_context
        self._messages_context = messages_context

    @property
    def destination(self) -> str:
        return self._consultant.name

    async def run(
        self,
        history: list[Message],
        http_request: str,
        drafter: ModelProvider | None,
        *,
        conv_id: int,
        cancel: CancelToken,
        compose: bool = True,
    ) -> ConsultationDone:
        extra = self._context(history)
        if not compose:
            question, note = http_request, ""
        elif drafter is None:
            question, note = http_request, DRAFTER_NOTE
        else:
            question, note = await self._compose(extra, http_request, drafter, conv_id=conv_id, cancel=cancel)
        return await self._cross(extra, question, note, conv_id=conv_id, cancel=cancel)

    def _context(self, history: Sequence[Message]) -> list[Message]:
        match self._mode_context:
            case "reciente":
                return list(history[-self._messages_context :])
            case "todo":
                return list(history)
            case _:
                return []

    async def _compose(
        self,
        extra: Sequence[Message],
        http_request: str,
        drafter: ModelProvider,
        *,
        conv_id: int,
        cancel: CancelToken,
    ) -> tuple[str, str]:
        messages = [
            *extra,
            _user(f"{DRAFT_INSTRUCTION}\n\nPetición del usuario: {http_request}"),
        ]
        chunks: list[str] = []
        failure = False
        try:
            async with contextlib.aclosing(
                self._gate.send(
                    drafter,
                    messages,
                    conv_id=conv_id,
                    cancel=cancel,
                    trigger=TRIGGER,
                )
            ) as stream:
                async for event in stream:
                    match event:
                        case TextDelta():
                            chunks.append(event.text)
                        case Failed():
                            failure = True
        except Exception:
            return http_request, _note(cancel)

        question = "" if failure else "".join(chunks).strip()
        if not question:
            return http_request, _note(cancel)
        return question, ""

    async def _cross(
        self,
        extra: Sequence[Message],
        question: str,
        note: str,
        *,
        conv_id: int,
        cancel: CancelToken,
    ) -> ConsultationDone:
        outgoing = [self._remote_identity, *extra, _user(question)]

        chunks: list[str] = []
        done: Done | None = None
        outcome: Rerouted | Failed | None = None
        try:
            async with contextlib.aclosing(
                self._gate.send(
                    self._consultant,
                    outgoing,
                    conv_id=conv_id,
                    cancel=cancel,
                    trigger=TRIGGER,
                )
            ) as stream:
                async for event in stream:
                    match event:
                        case TextDelta():
                            chunks.append(event.text)
                        case Done():
                            done = event
                        case Rerouted() | Failed():
                            outcome = event
        except Exception as error:
            return self._done_item(question, "", denied=True, reason=_with_note(f"la consulta falló: {error}", note))

        match outcome:
            case Rerouted():
                return self._done_item(question, "", denied=True, reason=_with_note(outcome.reason, note))
            case Failed():
                return self._done_item(
                    question,
                    "",
                    denied=True,
                    reason=_with_note(outcome.error.user_message(), note),
                )

        response = "".join(chunks).strip()
        if done is None:
            return self._done_item(question, "", denied=True, reason=_with_note(CANCELLED_REASON, note))
        if not response:
            return self._done_item(
                question,
                "",
                denied=True,
                left=True,
                reason=_with_note(NO_RESPONSE_REASON, note),
                usage=done.usage,
            )
        return self._done_item(question, response, left=True, reason=note, usage=done.usage)

    def _done_item(
        self,
        question: str,
        response: str,
        *,
        denied: bool = False,
        left: bool = False,
        reason: str = "",
        usage: Usage | None = None,
    ) -> ConsultationDone:
        return ConsultationDone(
            destination=self._consultant.name,
            question=question,
            response=response,
            input_tokens=usage.input_tokens if usage is not None else 0,
            output_tokens=usage.output_tokens if usage is not None else 0,
            usd_cost=usage.cost_usd if usage is not None else None,
            denied=denied,
            left=left,
            reason=reason,
        )


def _user(text: str) -> Message:
    return Message(role=Role.USER, content=(TextPart(text),), created_at=datetime.now(UTC))


def _note(cancel: CancelToken) -> str:
    return "" if cancel.cancelled else DRAFTER_NOTE


def _with_note(reason: str, note: str) -> str:
    if not note:
        return reason
    return f"{reason} ({note})" if reason else note
