"""Un turno con herramientas."""

import contextlib
import json
from collections.abc import AsyncGenerator, Sequence
from datetime import UTC, datetime
from typing import Any

from proyecto_y.domain.messages import (
    ContentPart,
    Message,
    Role,
    TextPart,
    ToolResultPart,
    ToolUsePart,
)
from proyecto_y.domain.streaming import (
    CancelToken,
    ConsultationDone,
    ConsultationStarted,
    DocumentAction,
    Done,
    LocalActionDone,
    McpActionDone,
    MemoryActionDone,
    ScheduledEvent,
    StreamEvent,
    ToolSpec,
    ToolUseDelta,
    ToolUseStart,
    indicates_cut,
    with_reasoning,
)
from proyecto_y.orchestration.consultation import Consultation
from proyecto_y.orchestration.policy_gate import PolicyGate
from proyecto_y.providers.base import ModelProvider
from proyecto_y.tools.events import EventAction
from proyecto_y.tools.files import DoneAction
from proyecto_y.tools.registry import Registry, Tool

CONSULT_NAME = "consultar"

CONSULT_DESCRIPTION = (
    "Consulta puntual a un modelo experto remoto. Úsala SOLO si el usuario lo "
    "pide o estás genuinamente atascado; cuesta dinero y sale del equipo."
)

CONSULTATIONS_LIMIT = 1

EXPLICIT_CONSULTATION_ID = "consulta-1"

NO_CONSULTANT_REASON = "no hay consultor disponible"
CONSULTATION_LIMIT_RESULT = "tope alcanzado: responde con lo que tienes"
ITERATIONS_LIMIT_RESULT = "tope de iteraciones alcanzado: responde con lo que tienes"
UNREADABLE_RESULT = "argumentos ilegibles: responde sin la herramienta"
UNKNOWN_RESULT = "herramienta desconocida"
NO_QUESTION_RESULT = "falta el argumento «pregunta»: escríbela entera y autocontenida"

COMPOSE_OK_INSTRUCTION = (
    "Consultaste a {destination} y respondió: «{response}». Integra lo útil en tu "
    'respuesta al usuario, citando "según {destination}" donde corresponda.'
)

COMPOSE_WITHOUT_INSTRUCTION = (
    "La consulta a un modelo mayor no se realizó ({reason}). Responde tú con lo "
    "que sabes, sin inventar lo que no sepas."
)


class ConsultTool:
    def __init__(self, consultation: Consultation, conv_id: int = 0) -> None:
        self._consultation = consultation
        self._conv_id = conv_id
        self.last: ConsultationDone | None = None

    @property
    def destination(self) -> str:
        return self._consultation.destination

    def for_(self, conv_id: int) -> "ConsultTool":
        return ConsultTool(self._consultation, conv_id)

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=CONSULT_NAME,
            description=CONSULT_DESCRIPTION,
            input_schema={
                "type": "object",
                "properties": {
                    "pregunta": {
                        "type": "string",
                        "description": ("La pregunta, autocontenida: el experto no ve esta conversación."),
                    }
                },
                "required": ["pregunta"],
            },
        )

    async def run(self, arguments: dict[str, object], cancel: CancelToken) -> str:
        self.last = None
        question = arguments.get("pregunta")
        if not isinstance(question, str) or not question.strip():
            return NO_QUESTION_RESULT
        done_item = await self._consultation.run(
            [],
            question.strip(),
            None,
            conv_id=self._conv_id,
            cancel=cancel,
            compose=False,
        )
        self.last = done_item
        return _consultation_json(done_item)


class Agent:
    def __init__(
        self,
        gate: PolicyGate,
        registry: Registry,
        consultation: Consultation | None,
        *,
        iterations_limit: int = 3,
        active_tool: bool = False,
    ) -> None:
        self._gate = gate
        self._registry = registry
        self._consultation = consultation
        self._iterations_limit = iterations_limit
        self._active_tool = active_tool

    async def turn(
        self,
        provider: ModelProvider,
        context: list[Message],
        *,
        conv_id: int,
        cancel: CancelToken,
        trigger: str,
        ties: tuple[str, ...],
        parts: list[ContentPart],
        consult: bool = False,
        http_request: str = "",
        offer_memory: bool = True,
        think: bool = False,
    ) -> AsyncGenerator[StreamEvent, None]:
        if consult:
            path = self._explicit_path(
                provider,
                context,
                conv_id=conv_id,
                cancel=cancel,
                trigger=trigger,
                ties=ties,
                parts=parts,
                http_request=http_request,
                think=think,
            )
        elif self._active_tool:
            path = self._loop(
                provider,
                context,
                conv_id=conv_id,
                cancel=cancel,
                trigger=trigger,
                ties=ties,
                parts=parts,
                offer_memory=offer_memory,
                think=think,
            )
        else:
            path = self._send(
                provider,
                context,
                conv_id=conv_id,
                tools=(),
                cancel=cancel,
                trigger=trigger,
                ties=ties,
                think=think,
            )
        async with contextlib.aclosing(path) as stream:
            async for event in stream:
                yield event

    def _send(
        self,
        provider: ModelProvider,
        messages: Sequence[Message],
        *,
        conv_id: int,
        tools: Sequence[ToolSpec],
        cancel: CancelToken,
        trigger: str,
        ties: tuple[str, ...],
        think: bool = False,
    ) -> AsyncGenerator[StreamEvent, None]:
        return self._gate.send(
            provider,
            messages,
            conv_id=conv_id,
            tools=tools,
            cancel=cancel,
            trigger=trigger,
            ties=ties,
            **with_reasoning(think),
        )

    async def _explicit_path(
        self,
        provider: ModelProvider,
        context: list[Message],
        *,
        conv_id: int,
        cancel: CancelToken,
        trigger: str,
        ties: tuple[str, ...],
        parts: list[ContentPart],
        http_request: str,
        think: bool = False,
    ) -> AsyncGenerator[StreamEvent, None]:
        if self._consultation is None:
            done_item = ConsultationDone(
                destination="",
                question=http_request,
                response="",
                input_tokens=0,
                output_tokens=0,
                usd_cost=None,
                denied=True,
                reason=NO_CONSULTANT_REASON,
            )
        else:
            yield ConsultationStarted(self._consultation.destination)
            done_item = await self._consultation.run(
                [m for m in context if m.role is not Role.SYSTEM],
                http_request,
                provider,
                conv_id=conv_id,
                cancel=cancel,
            )
        yield done_item

        parts.extend(
            (
                ToolUsePart(
                    id=EXPLICIT_CONSULTATION_ID,
                    name=CONSULT_NAME,
                    input={"pregunta": done_item.question},
                ),
                ToolResultPart(
                    tool_use_id=EXPLICIT_CONSULTATION_ID,
                    content=_consultation_json(done_item),
                    is_error=done_item.denied,
                ),
            )
        )

        instruction = (
            COMPOSE_WITHOUT_INSTRUCTION.format(reason=done_item.reason)
            if done_item.denied
            else COMPOSE_OK_INSTRUCTION.format(destination=done_item.destination, response=done_item.response)
        )
        async with contextlib.aclosing(
            self._send(
                provider,
                [*context, _user(instruction)],
                conv_id=conv_id,
                tools=(),
                cancel=cancel,
                trigger=trigger,
                ties=ties,
                think=think,
            )
        ) as stream:
            async for event in stream:
                yield event

    async def _loop(
        self,
        provider: ModelProvider,
        context: list[Message],
        *,
        conv_id: int,
        cancel: CancelToken,
        trigger: str,
        ties: tuple[str, ...],
        parts: list[ContentPart],
        offer_memory: bool = True,
        think: bool = False,
    ) -> AsyncGenerator[StreamEvent, None]:
        messages = list(context)
        consultations = 0
        iteration = 0
        bound_items: dict[str, Tool] = {}

        while True:
            if cancel.cancelled:
                return

            with_tools = iteration < self._iterations_limit
            # Solo el modelo local recibe herramientas de archivos y MCP.
            specs: tuple[ToolSpec, ...] = ()
            if with_tools:
                specs = tuple(self._registry.specs())
                if provider.is_remote:
                    only_local = self._registry.local_only_names()
                    specs = tuple(spec for spec in specs if spec.name not in only_local)
                if iteration > 0 or not offer_memory:
                    first_round = self._registry.first_round_names()
                    specs = tuple(spec for spec in specs if spec.name not in first_round)
            calls: list[tuple[str, str]] = []
            fragments: dict[str, list[str]] = {}
            bucket: dict[str, str] = {}
            done: Done | None = None

            async with contextlib.aclosing(
                self._send(
                    provider,
                    messages,
                    conv_id=conv_id,
                    tools=specs,
                    cancel=cancel,
                    trigger=trigger,
                    ties=ties,
                    think=think,
                )
            ) as stream:
                async for event in stream:
                    match event:
                        case ToolUseStart():
                            key = event.id
                            repetition = 2
                            while key in fragments:
                                key = f"{event.id}-bis{repetition}"
                                repetition += 1
                            bucket[event.id] = key
                            calls.append((key, event.name))
                            fragments[key] = []
                        case ToolUseDelta():
                            key = bucket.get(event.id, event.id)
                            fragments.setdefault(key, []).append(event.partial_json)
                        case Done():
                            done = event
                            continue
                    yield event

            tool_round = bool(calls) and with_tools and done is not None and not indicates_cut(done.stop_reason)
            if not tool_round:
                if done is not None:
                    yield done
                return

            iteration += 1
            exhausted = iteration >= self._iterations_limit
            offered_names = {spec.name for spec in specs}

            for identifier, name in calls:
                arguments, raw_value = _arguments(fragments.get(identifier, []))
                tool = self._registry.get(name) if name in offered_names else None
                consulting = tool if isinstance(tool, ConsultTool) else None
                failure = True
                persisted: str | None = None
                persisted_failure = False
                action_event: (
                    LocalActionDone | McpActionDone | MemoryActionDone | DocumentAction | ScheduledEvent | None
                ) = None

                if exhausted:
                    result = ITERATIONS_LIMIT_RESULT
                elif tool is None:
                    result = UNKNOWN_RESULT
                elif arguments is None:
                    result = UNREADABLE_RESULT
                elif consulting is not None and consultations >= CONSULTATIONS_LIMIT:
                    result = CONSULTATION_LIMIT_RESULT
                else:
                    bound_item = bound_items.get(name)
                    if bound_item is None:
                        bound_item = tool.for_(conv_id) if hasattr(tool, "for_") else tool
                        bound_items[name] = bound_item
                    if isinstance(bound_item, ConsultTool):
                        yield ConsultationStarted(bound_item.destination)
                        result = await bound_item.run(arguments, cancel)
                        if bound_item.last is not None:
                            consultations += 1
                        done_item = bound_item.last or _not_done(bound_item.destination, result)
                        failure = done_item.denied
                        yield done_item
                    else:
                        result = await bound_item.run(arguments, cancel)
                        failure = False
                        action = getattr(bound_item, "last", None)
                        if isinstance(action, DoneAction):
                            persisted = _action_json(action, result)
                            persisted_failure = bool(action.reason)
                            action_event = LocalActionDone(
                                tool=name,
                                path=action.path,
                                detail=action.detail,
                                reason=action.reason,
                            )
                        elif isinstance(action, McpActionDone):
                            action_event = action
                        elif isinstance(action, EventAction):
                            persisted = _event_json(action, result)
                            persisted_failure = bool(action.reason)
                            action_event = ScheduledEvent(
                                tool=name,
                                description=action.description,
                                detail=action.detail,
                                reason=action.reason,
                            )
                        elif isinstance(action, DocumentAction):
                            persisted = _document_json(action)
                            persisted_failure = bool(action.reason)
                            action_event = action
                        elif isinstance(action, MemoryActionDone):
                            persisted = _memory_json(action)
                            persisted_failure = bool(action.reason)
                            action_event = action

                use = ToolUsePart(
                    id=identifier,
                    name=name,
                    input={"crudo": raw_value} if arguments is None else arguments,
                )
                yielded = ToolResultPart(tool_use_id=identifier, content=result, is_error=failure)
                saved = (
                    ToolResultPart(tool_use_id=identifier, content=persisted, is_error=persisted_failure)
                    if persisted is not None
                    else yielded
                )
                parts.extend((use, saved))
                if action_event is not None:
                    yield action_event
                messages = [
                    *messages,
                    Message(role=Role.ASSISTANT, content=(use,), created_at=datetime.now(UTC)),
                    Message(role=Role.USER, content=(yielded,), created_at=datetime.now(UTC)),
                ]


def _consultation_json(done_item: ConsultationDone) -> str:
    return json.dumps(
        {
            "destino": done_item.destination,
            "respuesta": done_item.response,
            "tokens_entrada": done_item.input_tokens,
            "tokens_salida": done_item.output_tokens,
            "coste_usd": done_item.usd_cost,
            "denegada": done_item.denied,
            "salio": done_item.left,
            "motivo": done_item.reason,
        },
        ensure_ascii=False,
    )


def _action_json(done_item: DoneAction, text: str) -> str:
    return json.dumps(
        {
            "ruta": done_item.path,
            "detalle": done_item.detail,
            "texto": text,
            "motivo": done_item.reason,
        },
        ensure_ascii=False,
    )


def _event_json(action: EventAction, text: str) -> str:
    return json.dumps(
        {
            "descripcion": action.description,
            "detalle": action.detail,
            "texto": text,
            "motivo": action.reason,
        },
        ensure_ascii=False,
    )


def _memory_json(action: MemoryActionDone) -> str:
    return json.dumps(
        {
            "operacion": action.operation,
            "numero": action.number,
            "texto": action.text,
            "motivo": action.reason,
        },
        ensure_ascii=False,
    )


def _document_json(action: DocumentAction) -> str:
    return json.dumps(
        {
            "consulta": action.consultation,
            "fichero": action.file,
            "donde": action.where,
            "cuantos": action.how_many,
            "motivo": action.reason,
        },
        ensure_ascii=False,
    )


def _not_done(destination: str, reason: str) -> ConsultationDone:
    return ConsultationDone(
        destination=destination,
        question="",
        response="",
        input_tokens=0,
        output_tokens=0,
        usd_cost=None,
        denied=True,
        reason=reason,
    )


def _arguments(fragments: Sequence[str]) -> tuple[dict[str, Any] | None, str]:
    raw_value = "".join(fragments)
    try:
        data = json.loads(raw_value.strip() or "{}")
    except ValueError:
        return None, raw_value
    if not isinstance(data, dict):
        return None, raw_value
    return data, raw_value


def _user(text: str) -> Message:
    return Message(role=Role.USER, content=(TextPart(text),), created_at=datetime.now(UTC))
