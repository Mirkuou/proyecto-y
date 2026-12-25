"""Coordina un turno completo."""

import contextlib
import time
from collections.abc import AsyncGenerator, Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime

from proyecto_y.boundary.policy import BoundaryPolicy
from proyecto_y.boundary.rules import route
from proyecto_y.domain.documents import Chunk
from proyecto_y.domain.errors import ContextTooLong, ProviderError, ProviderUnavailable
from proyecto_y.domain.memory import Retrieved
from proyecto_y.domain.messages import (
    ContentPart,
    MemoryPart,
    Message,
    MessageStatus,
    ReasoningPart,
    Role,
    SeenChunk,
    TextPart,
)
from proyecto_y.domain.streaming import (
    CancelToken,
    ConsultationDone,
    ConsultationStarted,
    Done,
    Failed,
    ReasoningDelta,
    ReasoningDone,
    Rerouted,
    StreamEvent,
    TextDelta,
    ToolSpec,
    UsedMemory,
    indicates_cut,
    with_reasoning,
)
from proyecto_y.orchestration.agent import Agent
from proyecto_y.orchestration.consultation import TRIGGER as CONSULTATION_TRIGGER
from proyecto_y.orchestration.context_builder import ContextBuilder
from proyecto_y.orchestration.documents import DocumentsSource
from proyecto_y.orchestration.memory import MemorySource
from proyecto_y.orchestration.policy_gate import PolicyGate
from proyecto_y.orchestration.router import NoLocalProvider, Router
from proyecto_y.providers.base import ModelProvider
from proyecto_y.storage.repositories import MessageRepository

BROKEN_MEMORY_MESSAGE = "La memoria no pudo responder y el turno se detuvo."

BROKEN_DOCUMENTS_MESSAGE = "Los documentos no pudieron consultarse y el turno se detuvo."


class Conversation:
    def __init__(
        self,
        router: Router,
        context: ContextBuilder,
        gate: PolicyGate,
        messages: MessageRepository,
        *,
        policy: BoundaryPolicy | None = None,
        agent: Agent | None = None,
        memory: MemorySource | None = None,
        documents: DocumentsSource | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._router = router
        self._context = context
        self._gate = gate
        self._messages = messages
        self._policy = policy
        self._agent = agent
        self._memory = memory
        self._documents = documents
        self._clock = clock
        self._in_progress: set[int] = set()

    def _choose(
        self, provider_id: str | None, text: str, *, consult: bool
    ) -> tuple[ModelProvider, str, tuple[str, ...]]:
        if consult:
            local = self._router.local()
            if local is None:
                raise NoLocalProvider(
                    "consulta",
                    "Se pidio responder en local consultando a un remoto y no hay "
                    "ningun proveedor local declarado en proveedores.toml.",
                )
            return local, CONSULTATION_TRIGGER, ()
        if provider_id is not None:
            return self._router.choose(provider_id), "selector", ()
        rules = self._policy.rules if self._policy is not None else ()
        routed = route(text, rules)
        if routed.provider is not None:
            return (
                self._router.choose(routed.provider),
                routed.trigger,
                routed.ties,
            )
        local = self._router.local()
        return (local or self._router.choose(None)), "auto", routed.ties

    def _stream(
        self,
        provider: ModelProvider,
        context: list[Message],
        *,
        conv_id: int,
        tools: Sequence[ToolSpec],
        cancel: CancelToken,
        trigger: str,
        ties: tuple[str, ...],
        consult: bool,
        http_request: str,
        parts: list[ContentPart],
        offer_memory: bool,
        think: bool,
    ) -> AsyncGenerator[StreamEvent, None]:
        if self._agent is None:
            return self._gate.send(
                provider,
                context,
                conv_id=conv_id,
                tools=tools,
                cancel=cancel,
                trigger=trigger,
                ties=ties,
                **with_reasoning(think),
            )
        return self._agent.turn(
            provider,
            context,
            conv_id=conv_id,
            cancel=cancel,
            trigger=trigger,
            ties=ties,
            parts=parts,
            consult=consult,
            http_request=http_request,
            offer_memory=offer_memory,
            **with_reasoning(think),
        )

    async def send(
        self,
        conv_id: int,
        text: str,
        *,
        provider_id: str | None = None,
        tools: Sequence[ToolSpec] = (),
        cancel: CancelToken,
        consult: bool = False,
        think: bool = False,
    ) -> AsyncGenerator[StreamEvent, None]:
        if conv_id in self._in_progress:
            yield Failed(ProviderUnavailable("conversacion", "ya hay un turno en curso en esta conversacion"))
            return
        self._in_progress.add(conv_id)
        try:
            self._messages.append(
                conv_id,
                Message(role=Role.USER, content=(TextPart(text),), created_at=datetime.now(UTC)),
            )

            try:
                provider, trigger, ties = self._choose(provider_id, text, consult=consult)
                memory_turn = None if self._memory is None or provider.is_remote else self._memory.prepare_turn(conv_id)
                documents_turn = (
                    None if self._documents is None or provider.is_remote else self._documents.prepare_turn(conv_id)
                )
                block = "" if memory_turn is None else memory_turn.block
                fragments_turn = None if consult else memory_turn
                chunks_turn = None if consult else documents_turn
                reservation = (
                    0 if fragments_turn is None or self._memory is None else self._memory.fragments_reserve(provider)
                )
                if chunks_turn is not None and self._documents is not None:
                    reservation += self._documents.chunks_reserve(chunks_turn, provider)
                constructed = self._context.construct(conv_id, provider, system_block=block, reservation=reservation)
                context = constructed.messages
            except ProviderError as error:
                self._messages.append(
                    conv_id,
                    Message(
                        role=Role.ASSISTANT,
                        content=(TextPart(error.user_message()),),
                        created_at=datetime.now(UTC),
                        status=MessageStatus.FAILED_ITEM,
                    ),
                )
                yield Failed(error)
                return

            running_total: list[str] = []
            state = MessageStatus.TRUNCADO
            last_error: ProviderError | None = None
            parts_to_persist: list[ContentPart] = []
            reasoned: list[str] = []
            reasoning_start: float | None = None
            reasoning_seconds: float | None = None
            reasoning_now = False
            reasoning_part_of: ReasoningPart | None = None

            def close_reasoning() -> ReasoningPart | None:
                nonlocal reasoning_seconds
                if reasoning_start is None:
                    return None
                if reasoning_seconds is None:
                    reasoning_seconds = self._clock() - reasoning_start
                return ReasoningPart(
                    "".join(reasoned),
                    reasoning_seconds,
                    is_finished=not reasoning_now or state is MessageStatus.COMPLETE,
                )

            memory_part_of: MemoryPart | None = None
            broken_message = BROKEN_MEMORY_MESSAGE
            first_pass = True
            try:
                retrieved: Retrieved | None = None
                chunks: tuple[Chunk, ...] = ()
                chunks_without_vectors = False
                seen: tuple[SeenChunk, ...] = ()
                part: MemoryPart | None = None
                if memory_turn is not None and self._memory is not None:
                    try:
                        retrieved = (
                            await self._memory.retrieve(fragments_turn, text, exclude_from=constructed.first_id)
                            if fragments_turn is not None
                            else Retrieved(memory_turn.memories, (), trimmed_items=memory_turn.trimmed_items)
                        )
                    except Exception:
                        state = MessageStatus.FAILED_ITEM
                        raise

                if chunks_turn is not None and self._documents is not None:
                    try:
                        chunks, chunks_without_vectors = await self._documents.retrieve(chunks_turn, text)
                    except Exception:
                        state = MessageStatus.FAILED_ITEM
                        broken_message = BROKEN_DOCUMENTS_MESSAGE
                        raise

                if retrieved is not None and self._memory is not None:
                    try:
                        context, part = self._memory.inject(context, retrieved)
                    except Exception:
                        state = MessageStatus.FAILED_ITEM
                        raise

                if chunks_turn is not None and self._documents is not None:
                    try:
                        context, seen = self._documents.inject(context, chunks)
                    except Exception:
                        state = MessageStatus.FAILED_ITEM
                        broken_message = BROKEN_DOCUMENTS_MESSAGE
                        raise

                if chunks:
                    part = (
                        MemoryPart(
                            memories=(),
                            fragments=(),
                            documents=seen,
                            no_vectors=chunks_without_vectors,
                        )
                        if part is None
                        else replace(
                            part,
                            documents=seen,
                            no_vectors=part.no_vectors or chunks_without_vectors,
                        )
                    )
                elif part is not None and chunks_without_vectors:
                    part = replace(part, no_vectors=True)

                if part is not None:
                    memory_part_of = part
                    yield UsedMemory(memory_part_of)

                offer_memory = not chunks and (self._memory is None or memory_turn is not None)

                while True:
                    rerouted = False
                    for attempt in range(2):
                        running_total.clear()
                        state = MessageStatus.TRUNCADO
                        exceeded: ContextTooLong | None = None
                        parts: list[ContentPart] = []
                        consult_now = consult and first_pass
                        first_pass = False
                        attempt_reasoning = False

                        async with contextlib.aclosing(
                            self._stream(
                                provider,
                                context,
                                conv_id=conv_id,
                                tools=tools,
                                cancel=cancel,
                                trigger=trigger,
                                ties=ties,
                                consult=consult_now,
                                http_request=text,
                                parts=parts,
                                offer_memory=offer_memory,
                                think=think,
                            )
                        ) as stream:
                            async for event in stream:
                                match event:
                                    case ReasoningDelta():
                                        if not think:
                                            continue
                                        if not attempt_reasoning:
                                            attempt_reasoning = True
                                            reasoned.clear()
                                            reasoning_start = self._clock()
                                            reasoning_seconds = None
                                        reasoning_now = True
                                        reasoned.append(event.text)
                                    case TextDelta():
                                        reasoning_now = False
                                        if reasoning_seconds is None and (closed := close_reasoning()) is not None:
                                            reasoning_part_of = closed
                                            yield ReasoningDone(closed)
                                        running_total.append(event.text)
                                    case Done():
                                        state = (
                                            MessageStatus.TRUNCADO
                                            if indicates_cut(event.stop_reason)
                                            else MessageStatus.COMPLETE
                                        )
                                    case Rerouted():
                                        rerouted = True
                                    case ConsultationStarted() | ConsultationDone():
                                        pass
                                    case Failed():
                                        state = MessageStatus.FAILED_ITEM
                                        last_error = event.error
                                        if isinstance(event.error, ContextTooLong):
                                            exceeded = event.error
                                            continue
                                yield event

                        final = close_reasoning()
                        if final is not None and final != reasoning_part_of:
                            reasoning_part_of = final
                            yield ReasoningDone(final)

                        if parts:
                            parts_to_persist = parts

                        if rerouted:
                            break

                        if exceeded is None:
                            return

                        _, history = _split(context)
                        if attempt == 1 or len(history) <= 1:
                            yield Failed(exceeded)
                            return

                        context = self._trim_to(context, exceeded.limit, provider)

                    if not rerouted:
                        return

                    local = self._router.local()
                    if local is None:
                        no_local: ProviderError = NoLocalProvider(
                            "frontera",
                            "La frontera pidio responder en local y no hay ningun "
                            "proveedor local declarado en proveedores.toml.",
                        )
                        state = MessageStatus.FAILED_ITEM
                        last_error = no_local
                        yield Failed(no_local)
                        return

                    provider = local
                    trigger = "reencaminado"
                    ties = ()
                    context = self._context.build(conv_id, provider)
            finally:
                final_text = "".join(running_total)
                if not final_text and state is MessageStatus.FAILED_ITEM:
                    final_text = last_error.user_message() if last_error is not None else broken_message
                memory = () if memory_part_of is None else (memory_part_of,)
                rationale = reasoning_part_of if reasoning_part_of is not None else close_reasoning()
                reasoning = () if rationale is None else (rationale,)
                response_id = self._messages.append(
                    conv_id,
                    Message(
                        role=Role.ASSISTANT,
                        content=(
                            *memory,
                            *reasoning,
                            *parts_to_persist,
                            TextPart(final_text),
                        ),
                        created_at=datetime.now(UTC),
                        status=state,
                        provider=provider.name,
                    ),
                )
                if self._memory is not None:
                    self._memory.index_round(conv_id, response_id, text, final_text, datetime.now(UTC), state)
        finally:
            self._in_progress.discard(conv_id)

    @staticmethod
    def _trim_to(context: list[Message], boundary_limit: int, provider: ModelProvider) -> list[Message]:
        system, history = _split(context)
        trimmed = list(history)
        while len(trimmed) > 1 and provider.count_tokens([*system, *trimmed]) > boundary_limit:
            trimmed = trimmed[1:]
        if len(trimmed) == len(history) and len(trimmed) > 1:
            trimmed = trimmed[1:]
        return [*system, *trimmed]


def _split(context: list[Message]) -> tuple[list[Message], list[Message]]:
    if context and context[0].role is Role.SYSTEM:
        return context[:1], context[1:]
    return [], list(context)
