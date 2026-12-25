"""Paso obligatorio antes de llamar a cualquier modelo."""

import asyncio
import contextlib
from collections.abc import AsyncGenerator, Callable, Sequence
from datetime import UTC, datetime
from typing import NamedTuple

from proyecto_y.boundary.patterns import BUILTIN_TYPES, Mark
from proyecto_y.boundary.policy import (
    CONFIRMATION_SECONDS,
    BoundaryPolicy,
    ConfirmationRequest,
    ConfirmationResponse,
    Confirmer,
    UserDecision,
)
from proyecto_y.domain.messages import Message, Role, TextPart
from proyecto_y.domain.streaming import (
    CancelToken,
    Done,
    Rerouted,
    StreamEvent,
    ToolSpec,
    with_reasoning,
)
from proyecto_y.providers.base import ModelProvider
from proyecto_y.providers.estimation import estimate_tokens
from proyecto_y.storage.repositories import AuditRepository, BoundaryRepository

_CANCELLED = "cancelado"

AUDIO_MARK = "audio"


class _Outcome(NamedTuple):
    decision: str
    marks_label: str

    @property
    def can_leave(self) -> bool:
        return self.decision in ("enviado", "observado")


class PolicyGate:
    def __init__(
        self,
        audit: AuditRepository,
        *,
        policy: BoundaryPolicy | None = None,
        confirmer: Confirmer | None = None,
        boundary: BoundaryRepository | None = None,
        on_remember: Callable[[tuple[Mark, ...]], None] | None = None,
        confirmation_seconds: float = CONFIRMATION_SECONDS,
    ) -> None:
        self._audit = audit
        self._policy = policy
        self._confirmer = confirmer
        self._boundary = boundary
        self._on_remember = on_remember
        self._confirmation_seconds = confirmation_seconds

    async def send(
        self,
        provider: ModelProvider,
        messages: Sequence[Message],
        *,
        conv_id: int,
        tools: Sequence[ToolSpec] = (),
        cancel: CancelToken,
        trigger: str = "selector",
        ties: tuple[str, ...] = (),
        think: bool = False,
    ) -> AsyncGenerator[StreamEvent, None]:
        if provider.is_remote and self._policy is not None:
            step = await self._cross(
                self._policy,
                provider,
                messages,
                conv_id=conv_id,
                cancel=cancel,
                trigger=trigger,
                ties=ties,
            )
            if isinstance(step, Rerouted):
                yield step
                return
            if step == _CANCELLED:
                return

        effective_items = tools if provider.supports_tools else ()
        async for event in provider.stream(messages, tools=effective_items, cancel=cancel, **with_reasoning(think)):
            if isinstance(event, Done) and provider.is_remote:
                self._audit.record(
                    conv_id,
                    provider.name,
                    provider.model,
                    list(messages),
                    input_tokens=event.usage.input_tokens,
                    output_tokens=event.usage.output_tokens,
                    usd_cost=event.usage.cost_usd,
                    estimated_value=event.usage.estimated,
                )
            yield event

    async def cross_text(self, text: str, *, conv_id: int, destination: str, trigger: str, cancel: CancelToken) -> bool:
        if self._policy is None:
            return True
        messages = [Message(role=Role.USER, content=(TextPart(text),), created_at=datetime.now(UTC))]
        outcome = await self._decide(
            self._policy,
            messages,
            conv_id=conv_id,
            destination=destination,
            count_tokens=estimate_tokens,
            trigger=trigger,
            ties=(),
            cancel=cancel,
        )
        return outcome.can_leave

    def record_opaque_egress(self, conv_id: int, *, destination: str, trigger: str, excerpt: str) -> None:
        if self._boundary is None:
            raise RuntimeError("egreso opaco sin frontera: no hay donde anotar que el audio salió, y sin fila no sale")
        mode = self._policy.mode if self._policy is not None else "observar"
        self._boundary.record(
            conv_id,
            destination=destination,
            trigger=trigger,
            marks=AUDIO_MARK,
            decision="enviado",
            mode=mode,
            excerpt=excerpt,
        )

    async def _cross(
        self,
        policy: BoundaryPolicy,
        provider: ModelProvider,
        messages: Sequence[Message],
        *,
        conv_id: int,
        cancel: CancelToken,
        trigger: str,
        ties: tuple[str, ...],
    ) -> Rerouted | str | None:
        outcome = await self._decide(
            policy,
            messages,
            conv_id=conv_id,
            destination=provider.name,
            count_tokens=provider.count_tokens,
            trigger=trigger,
            ties=ties,
            cancel=cancel,
        )
        if outcome.can_leave:
            return None
        match outcome.decision:
            case "denegado":
                return Rerouted(
                    provider.name,
                    reason=f"La frontera nego la salida hacia {provider.name} "
                    f"({outcome.marks_label}): responde el modelo local.",
                )
            case "timeout":
                return Rerouted(
                    provider.name,
                    reason="Sin respuesta al aviso de la frontera: responde el modelo local.",
                )
            case "local":
                return Rerouted(
                    provider.name,
                    reason=f"Responde el modelo local en vez de {provider.name}, como pediste.",
                )
            case "cancelado":
                return _CANCELLED
            case _:
                raise AssertionError(f"decision sin traducir: {outcome.decision!r}")

    async def _decide(
        self,
        policy: BoundaryPolicy,
        messages: Sequence[Message],
        *,
        conv_id: int,
        destination: str,
        count_tokens: Callable[[Sequence[Message]], int],
        trigger: str,
        ties: tuple[str, ...],
        cancel: CancelToken,
    ) -> _Outcome:
        marks = await policy.evaluate(messages, cancel)
        trigger_label = f"{trigger} | empate: {', '.join(ties)}" if ties else trigger
        marks_label = ";".join(_label(m) for m in marks)
        excerpt = next((m.excerpt for m in marks if m.excerpt), "")

        def register(decision: str) -> _Outcome:
            if self._boundary is not None:
                self._boundary.record(
                    conv_id,
                    destination=destination,
                    trigger=trigger_label,
                    marks=marks_label,
                    decision=decision,
                    mode=policy.mode,
                    excerpt=excerpt,
                )
            return _Outcome(decision, marks_label)

        if not marks:
            return register("enviado")

        if any(m.action == "denegar" for m in marks):
            if policy.mode == "observar":
                return register("observado")
            return register("denegado")

        if policy.mode == "observar":
            return register("observado")

        response = await self._confirm(conv_id, destination, messages, marks, count_tokens, cancel)
        if response is None:
            return register("timeout")

        def remember_if_due() -> None:
            if not response.remember or response.decision is UserDecision.SEND or self._on_remember is None:
                return
            with contextlib.suppress(Exception):
                self._on_remember(marks)

        match response.decision:
            case UserDecision.SEND:
                outcome = register("enviado")
            case UserDecision.LOCAL:
                outcome = register("local")
            case UserDecision.CANCEL:
                outcome = register(_CANCELLED)
            case _:
                raise AssertionError(f"decision desconocida: {response.decision!r}")
        remember_if_due()
        return outcome

    async def _confirm(
        self,
        conv_id: int,
        destination: str,
        messages: Sequence[Message],
        marks: tuple[Mark, ...],
        count_tokens: Callable[[Sequence[Message]], int],
        cancel: CancelToken,
    ) -> ConfirmationResponse | None:
        index = next((m.message_index for m in marks if m.message_index >= 0), -1)
        hour = ""
        if 0 <= index < len(messages):
            hour = messages[index].created_at.astimezone().strftime("%H:%M")
        request = ConfirmationRequest(
            destination=destination,
            marks=marks,
            n_messages=len(messages),
            estimated_tokens=count_tokens(messages),
            message_time=hour,
            allows_remembering=all(m.kind in BUILTIN_TYPES for m in marks),
        )
        if self._confirmer is None:
            return None

        task = asyncio.ensure_future(self._confirmer(conv_id, request))
        wait_time = asyncio.create_task(cancel.wait())
        try:
            finished_items, _ = await asyncio.wait(
                {task, wait_time},
                timeout=self._confirmation_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            wait_time.cancel()

        if wait_time in finished_items:
            task.cancel()
            if task.done() and not task.cancelled():
                task.exception()
            return ConfirmationResponse(UserDecision.CANCEL)
        if not finished_items:
            task.cancel()
            return None
        try:
            return task.result()
        except (Exception, asyncio.CancelledError):
            return None


def _label(mark: Mark) -> str:
    base = mark.kind if mark.action == "preguntar" else f"{mark.kind}->denegar"
    return f"{base}({mark.reason})" if mark.kind.startswith("clasificador") else base
