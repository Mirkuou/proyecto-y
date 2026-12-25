import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pytest

from proyecto_y.config.permissions import PermissionsConfig
from proyecto_y.domain.errors import ProviderUnavailable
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
    Failed,
    LocalActionDone,
    McpActionDone,
    MemoryActionDone,
    ReasoningDelta,
    Rerouted,
    ScheduledEvent,
    StreamEvent,
    TextDelta,
    ToolSpec,
    ToolUseDelta,
    ToolUseStart,
    Usage,
)
from proyecto_y.orchestration.agent import (
    COMPOSE_OK_INSTRUCTION,
    COMPOSE_WITHOUT_INSTRUCTION,
    CONSULT_DESCRIPTION,
    CONSULT_NAME,
    CONSULTATION_LIMIT_RESULT,
    EXPLICIT_CONSULTATION_ID,
    ITERATIONS_LIMIT_RESULT,
    NO_CONSULTANT_REASON,
    NO_QUESTION_RESULT,
    UNKNOWN_RESULT,
    UNREADABLE_RESULT,
    Agent,
    ConsultTool,
    _action_json,
)
from proyecto_y.orchestration.consultation import Consultation
from proyecto_y.orchestration.policy_gate import PolicyGate
from proyecto_y.permissions.guardian import (
    Guardian,
    PermissionDecision,
    PermissionRequest,
    PermissionResponse,
)
from proyecto_y.providers.base import ModelProvider
from proyecto_y.providers.fake import FakeProvider
from proyecto_y.storage.db import open_db
from proyecto_y.storage.repositories import AuditRepository, ConversationRepository
from proyecto_y.tools.events import SCHEDULE_NAME, WATCH_NAME, EventAction
from proyecto_y.tools.files import READ_NAME, DoneAction, ReadFile
from proyecto_y.tools.registry import Registry

REMOTE_IDENTITY = "Eres Nova. Responde de forma directa, en el idioma de la pregunta."
LOCAL_SYSTEM = "Eres Nova y los proveedores configurados son local, anthropic (remoto)."


def _message(text: str, rol: Role = Role.USER) -> Message:
    return Message(role=rol, content=(TextPart(text),), created_at=datetime.now(UTC))


@dataclass(frozen=True, slots=True)
class CallMade:
    messages: list[Message]
    tools: tuple[str, ...]
    trigger: str
    ties: tuple[str, ...]
    conv_id: int

    @property
    def texts(self) -> list[str]:
        return [m.plain_text() for m in self.messages]


@dataclass
class ScriptedDoor:
    scripts: list[list[StreamEvent]]
    calls: list[CallMade] = field(default_factory=list)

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
    ) -> AsyncIterator[StreamEvent]:
        self.calls.append(
            CallMade(
                list(messages),
                tuple(t.name for t in tools),
                trigger,
                ties,
                conv_id,
            )
        )
        index = min(len(self.calls) - 1, len(self.scripts) - 1)
        for event in self.scripts[index]:
            yield event


def _gate(*scripts: Sequence[StreamEvent]) -> ScriptedDoor:
    return ScriptedDoor([list(g) for g in scripts])


def _text(*chunks: str, stop: str = "end_turn") -> list[StreamEvent]:
    return [*(TextDelta(t) for t in chunks), Done(usage=Usage(1, 1), stop_reason=stop)]


def _asks_for(identifier: str, name: str, arguments: str, *, stop: str = "tool_use") -> list[StreamEvent]:
    half = len(arguments) // 2
    return [
        ToolUseStart(id=identifier, name=name),
        ToolUseDelta(id=identifier, partial_json=arguments[:half]),
        ToolUseDelta(id=identifier, partial_json=arguments[half:]),
        Done(usage=Usage(1, 1), stop_reason=stop),
    ]


async def _events(
    agent: Agent,
    provider: ModelProvider,
    context: list[Message],
    *,
    conv_id: int = 1,
    cancel: CancelToken | None = None,
    consult: bool = False,
    http_request: str = "",
    parts: list[ContentPart] | None = None,
    offer_memory: bool = True,
) -> list[StreamEvent]:
    return [
        event
        async for event in agent.turn(
            provider,
            context,
            conv_id=conv_id,
            cancel=cancel or CancelToken(),
            trigger="selector",
            ties=(),
            parts=[] if parts is None else parts,
            consult=consult,
            http_request=http_request,
            offer_memory=offer_memory,
        )
    ]


class Bank:
    def __init__(self, path: Path) -> None:
        conn = open_db(path)
        self.audit = AuditRepository(conn)
        self.conv = ConversationRepository(conn).create("c")

    def gate(self) -> PolicyGate:
        return PolicyGate(self.audit)


@pytest.fixture
def bank(tmp_path: Path) -> Bank:
    return Bank(tmp_path / "agente.db")


class ConsultationSpy(Consultation):
    times: int = 0

    async def run(self, *args: object, **kwargs: object) -> ConsultationDone:
        self.times += 1
        return await super().run(*args, **kwargs)  # type: ignore[arg-type]


class Echo:
    def __init__(self, *, cancel: bool = False) -> None:
        self.times = 0
        self.received: list[dict[str, object]] = []
        self._cancel = cancel

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="eco",
            description="devuelve lo que le mandes",
            input_schema={"type": "object", "properties": {"texto": {"type": "string"}}},
        )

    async def run(self, arguments: dict[str, object], cancel: CancelToken) -> str:
        self.times += 1
        self.received.append(arguments)
        if self._cancel:
            cancel.cancel()
        return f"eco: {arguments.get('texto', '')}"


class Linkable:
    def __init__(self, conv_id: int = 0) -> None:
        self.conv_id = conv_id
        self.times = 0
        self.bound_items: list[int] = []
        self.copies: list[Linkable] = []

    def for_(self, conv_id: int) -> "Linkable":
        self.bound_items.append(conv_id)
        copy = Linkable(conv_id)
        self.copies.append(copy)
        return copy

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="ligable",
            description="se liga al turno",
            input_schema={"type": "object", "properties": {"texto": {"type": "string"}}},
        )

    async def run(self, arguments: dict[str, object], cancel: CancelToken) -> str:
        self.times += 1
        return f"ligable({self.conv_id}): {arguments.get('texto', '')}"


class FakeFile:
    def __init__(self, *, reason: str = "") -> None:
        self.conv_id = 0
        self.last: DoneAction | None = None
        self._reason = reason

    def for_(self, conv_id: int) -> "FakeFile":
        copy = FakeFile(reason=self._reason)
        copy.conv_id = conv_id
        return copy

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=READ_NAME,
            description="doble de leer_fichero",
            input_schema={"type": "object", "properties": {"ruta": {"type": "string"}}},
        )

    async def run(self, arguments: dict[str, object], cancel: CancelToken) -> str:
        path = str(arguments.get("ruta", ""))
        if self._reason:
            self.last = DoneAction(path=path, detail="", reason=self._reason)
            return f"no se leyó «{path}»: {self._reason}"
        self.last = DoneAction(path=path, detail="12 bytes", reason="")
        return f"ruta: {path}\ntamaño: 12 bytes\ncodificación: utf-8\nrecortado: no\n---\nhola"


class McpFake:
    def __init__(self, *, name: str = "busqueda__buscar", error: str = "") -> None:
        self.conv_id = 0
        self.times = 0
        self.last: McpActionDone | None = None
        self._name = name
        self._error = error

    def for_(self, conv_id: int) -> "McpFake":
        copy = McpFake(name=self._name, error=self._error)
        copy.conv_id = conv_id
        return copy

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self._name,
            description="doble de una herramienta MCP",
            input_schema={"type": "object", "properties": {"q": {"type": "string"}}},
        )

    async def run(self, arguments: dict[str, object], cancel: CancelToken) -> str:
        self.times += 1
        server, _, tool = self._name.partition("__")
        if self._error:
            self.last = McpActionDone(
                server=server,
                tool=tool,
                result="denegado",
                detail=self._error,
            )
            return f"no se pudo usar {self._name}: {self._error}"
        self.last = McpActionDone(
            server=server,
            tool=tool,
            result="ok",
            detail="15 caracteres",
        )
        return f"[resultado de {server}:{tool}]\ntres resultados"


def _consultation(bank: Bank, consultant: FakeProvider, *, mode: str = "pregunta") -> Consultation:
    return Consultation(bank.gate(), consultant, _message(REMOTE_IDENTITY, Role.SYSTEM), mode, 6)


async def test_without_consultation_nor_tool_reissues_what_the_door_gives() -> None:
    script: list[StreamEvent] = [
        TextDelta("hola"),
        ToolUseStart(id="t1", name="eco"),
        ToolUseDelta(id="t1", partial_json="{}"),
        Rerouted("anthropic", reason="la frontera dijo que no"),
        Failed(ProviderUnavailable("anthropic", "caido")),
        Done(usage=Usage(3, 4), stop_reason="end_turn"),
    ]
    gate = _gate(script)
    agent = Agent(gate, Registry([Echo()]), None)  # type: ignore[arg-type]
    parts: list[ContentPart] = []

    events = await _events(agent, FakeProvider(), [_message("hola")], parts=parts)

    assert events == script
    assert all(a is b for a, b in zip(events, script, strict=True))
    assert parts == []


async def test_with_the_tool_shut_down_no_spec_comes_out() -> None:
    gate = _gate(_text("hola"))
    agent = Agent(gate, Registry([Echo()]), None, active_tool=False)  # type: ignore[arg-type]

    await _events(agent, FakeProvider(), [_message("hola")])

    assert gate.calls[0].tools == ()


async def test_the_passthrough_passes_the_context_and_tags_as_is() -> None:
    gate = _gate(_text("hola"))
    agent = Agent(gate, Registry(), None)  # type: ignore[arg-type]
    context = [_message(LOCAL_SYSTEM, Role.SYSTEM), _message("hola")]

    async for _ in agent.turn(
        FakeProvider(),
        context,
        conv_id=7,
        cancel=CancelToken(),
        trigger="regla",
        ties=("a", "b"),
        parts=[],
    ):
        pass

    call_made = gate.calls[0]
    assert call_made.messages == context
    assert (call_made.trigger, call_made.ties, call_made.conv_id) == ("regla", ("a", "b"), 7)


async def test_turn_abandonment_closes_door_stream() -> None:
    class ClosableDoor:
        closed = False

        async def send(self, *_a: object, **_k: object) -> AsyncIterator[StreamEvent]:
            try:
                yield TextDelta("hola")
                yield Done(usage=Usage(1, 1), stop_reason="end_turn")
            finally:
                self.closed = True

    gate = ClosableDoor()
    agent = Agent(gate, Registry(), None)  # type: ignore[arg-type]

    stream = agent.turn(
        FakeProvider(),
        [_message("hola")],
        conv_id=1,
        cancel=CancelToken(),
        trigger="selector",
        ties=(),
        parts=[],
    )
    assert await anext(stream) == TextDelta("hola")
    await stream.aclose()

    assert gate.closed is True


async def test_the_explicit_path_orders_events_and_composes_by_citing(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["42"], name="anthropic", is_remote=True)
    gate = _gate(_text("segun anthropic, 42"))
    agent = Agent(gate, Registry(), _consultation(bank, consultant))  # type: ignore[arg-type]
    local = FakeProvider(deltas=["¿Cuál es la respuesta?"])

    events = await _events(agent, local, [_message("hola")], consult=True, http_request="pregúntale")

    assert isinstance(events[0], ConsultationStarted)
    assert events[0].destination == "anthropic"
    assert isinstance(events[1], ConsultationDone)
    assert (events[1].response, events[1].denied) == ("42", False)
    assert events[2:] == _text("segun anthropic, 42")

    assert gate.calls[0].texts == [
        "hola",
        COMPOSE_OK_INSTRUCTION.format(destination="anthropic", response="42"),
    ]
    assert 'citando "según anthropic"' in gate.calls[0].texts[-1]
    assert gate.calls[0].tools == ()


async def test_denied_consultation_gives_local_reason_and_not_response(
    bank: Bank,
) -> None:
    consultant = FakeProvider(fail_with=ProviderUnavailable("anthropic", "caido"), name="anthropic", is_remote=True)
    gate = _gate(_text("te lo cuento yo"))
    agent = Agent(gate, Registry(), _consultation(bank, consultant))  # type: ignore[arg-type]

    events = await _events(
        agent,
        FakeProvider(deltas=["la pregunta"]),
        [_message("hola")],
        consult=True,
        http_request="pregúntale",
    )

    done_item = events[1]
    assert isinstance(done_item, ConsultationDone)
    assert done_item.denied is True
    instruction = gate.calls[0].texts[-1]
    assert instruction == COMPOSE_WITHOUT_INSTRUCTION.format(reason=done_item.reason)
    assert done_item.reason in instruction
    assert "anthropic" in instruction


async def test_no_consultant_no_announced_consultation() -> None:
    gate = _gate(_text("respondo solo"))
    agent = Agent(gate, Registry(), None)  # type: ignore[arg-type]

    events = await _events(agent, FakeProvider(), [_message("hola")], consult=True, http_request="pregúntale")

    assert not any(isinstance(e, ConsultationStarted) for e in events)
    done_item = events[0]
    assert isinstance(done_item, ConsultationDone)
    assert (done_item.denied, done_item.reason, done_item.destination) == (True, NO_CONSULTANT_REASON, "")
    assert done_item.question == "pregúntale"
    assert NO_CONSULTANT_REASON in gate.calls[0].texts[-1]


async def test_the_explicit_path_saves_parts_of_the_block(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["42"], name="anthropic", is_remote=True)
    gate = _gate(_text("ya esta"))
    agent = Agent(gate, Registry(), _consultation(bank, consultant))  # type: ignore[arg-type]
    parts: list[ContentPart] = []

    await _events(
        agent,
        FakeProvider(deltas=["¿Cuál es la respuesta?"]),
        [_message("hola")],
        consult=True,
        http_request="pregúntale",
        parts=parts,
    )

    use, result = parts
    assert isinstance(use, ToolUsePart)
    assert (use.id, use.name) == (EXPLICIT_CONSULTATION_ID, CONSULT_NAME)
    assert use.input == {"pregunta": "¿Cuál es la respuesta?"}
    assert isinstance(result, ToolResultPart)
    assert result.tool_use_id == EXPLICIT_CONSULTATION_ID
    assert result.is_error is False
    data = json.loads(result.content)
    assert data["destino"] == "anthropic"
    assert data["respuesta"] == "42"
    assert data["denegada"] is False
    assert data["salio"] is True
    assert data["tokens_salida"] == 1
    assert set(data) == {
        "destino",
        "respuesta",
        "tokens_entrada",
        "tokens_salida",
        "coste_usd",
        "denegada",
        "salio",
        "motivo",
    }


async def test_denied_consultation_saved_as_part_of_error(bank: Bank) -> None:
    consultant = FakeProvider(fail_with=ProviderUnavailable("anthropic", "caido"), name="anthropic", is_remote=True)
    gate = _gate(_text("ya esta"))
    agent = Agent(gate, Registry(), _consultation(bank, consultant))  # type: ignore[arg-type]
    parts: list[ContentPart] = []

    await _events(
        agent,
        FakeProvider(deltas=["la pregunta"]),
        [_message("hola")],
        consult=True,
        http_request="pregúntale",
        parts=parts,
    )

    result = parts[1]
    assert isinstance(result, ToolResultPart)
    assert result.is_error is True
    data = json.loads(result.content)
    assert data["denegada"] is True
    assert data["salio"] is False
    assert data["motivo"] != ""


async def test_the_local_system_message_does_not_travel_in_the_consultation(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["42"], name="anthropic", is_remote=True)
    gate = _gate(_text("ya esta"))
    agent = Agent(gate, Registry(), _consultation(bank, consultant, mode="todo"))  # type: ignore[arg-type]

    await _events(
        agent,
        FakeProvider(deltas=["¿Cuál es la respuesta?"]),
        [_message(LOCAL_SYSTEM, Role.SYSTEM), _message("hola")],
        conv_id=bank.conv,
        consult=True,
        http_request="pregúntale",
    )

    assert consultant.last_messages is not None
    texts = [m.plain_text() for m in consultant.last_messages]
    assert LOCAL_SYSTEM not in texts
    assert texts == [REMOTE_IDENTITY, "hola", "¿Cuál es la respuesta?"]


async def test_two_turns_at_once_parts_do_not_mix(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["42"], name="anthropic", is_remote=True)
    gate = _gate(_text("ya esta"))
    agent = Agent(gate, Registry(), _consultation(bank, consultant))  # type: ignore[arg-type]
    slows: list[ContentPart] = []
    fast: list[ContentPart] = []

    await asyncio.gather(
        _events(
            agent,
            FakeProvider(deltas=["pregunta lenta"], prefill_delay=0.05),
            [_message("hola")],
            conv_id=1,
            consult=True,
            http_request="la lenta",
            parts=slows,
        ),
        _events(
            agent,
            FakeProvider(deltas=["pregunta rapida"]),
            [_message("hola")],
            conv_id=2,
            consult=True,
            http_request="la rapida",
            parts=fast,
        ),
    )

    assert [ll.conv_id for ll in gate.calls] == [2, 1]
    assert [p.input["pregunta"] for p in slows if isinstance(p, ToolUsePart)] == ["pregunta lenta"]
    assert [p.input["pregunta"] for p in fast if isinstance(p, ToolUsePart)] == ["pregunta rapida"]
    assert (len(slows), len(fast)) == (2, 2)


async def test_with_the_tool_on_specs_arrive_at_the_door() -> None:
    gate = _gate(_text("hola"))
    echo = Echo()
    agent = Agent(gate, Registry([echo]), None, active_tool=True)  # type: ignore[arg-type]

    await _events(agent, FakeProvider(), [_message("hola")])

    assert gate.calls[0].tools == ("eco",)


async def test_a_chunked_call_is_reassembled_executed_and_the_loop_iterates() -> None:
    gate = _gate(_asks_for("t1", "eco", '{"texto": "hola"}'), _text("ya esta"))
    echo = Echo()
    agent = Agent(gate, Registry([echo]), None, active_tool=True)  # type: ignore[arg-type]
    parts: list[ContentPart] = []

    events = await _events(agent, FakeProvider(), [_message("di hola")], parts=parts)

    assert echo.received == [{"texto": "hola"}]
    assert [e for e in events if isinstance(e, Done)] == [Done(Usage(1, 1), "end_turn")]
    assert isinstance(events[0], ToolUseStart)
    second = gate.calls[1]
    assert [m.role for m in second.messages] == [Role.USER, Role.ASSISTANT, Role.USER]
    assert second.messages[1].content == (ToolUsePart(id="t1", name="eco", input={"texto": "hola"}),)
    assert second.messages[2].content == (ToolResultPart(tool_use_id="t1", content="eco: hola", is_error=False),)
    assert second.tools == ("eco",)
    assert parts == [
        ToolUsePart(id="t1", name="eco", input={"texto": "hola"}),
        ToolResultPart(tool_use_id="t1", content="eco: hola", is_error=False),
    ]


async def test_two_calls_with_same_id_do_not_mix() -> None:
    script: list[StreamEvent] = [
        ToolUseStart(id="t1", name="eco"),
        ToolUseDelta(id="t1", partial_json='{"texto": "una"}'),
        ToolUseStart(id="t1", name="eco"),
        ToolUseDelta(id="t1", partial_json='{"texto": "otra"}'),
        Done(usage=Usage(1, 1), stop_reason="tool_use"),
    ]
    gate = _gate(script, _text("ya esta"))
    echo = Echo()
    agent = Agent(gate, Registry([echo]), None, active_tool=True)  # type: ignore[arg-type]
    parts: list[ContentPart] = []

    await _events(agent, FakeProvider(), [_message("di hola")], parts=parts)

    assert echo.received == [{"texto": "una"}, {"texto": "otra"}]
    usages = [p for p in parts if isinstance(p, ToolUsePart)]
    fruits = [p for p in parts if isinstance(p, ToolResultPart)]
    assert [p.id for p in usages] == ["t1", "t1-bis2"]
    assert [p.tool_use_id for p in fruits] == ["t1", "t1-bis2"]
    assert [p.content for p in fruits] == ["eco: una", "eco: otra"]


async def test_cancel_during_a_tool_does_not_spend_another_round() -> None:
    gate = _gate(_asks_for("t1", "eco", '{"texto": "hola"}'), _text("ya esta"))
    echo = Echo(cancel=True)
    agent = Agent(gate, Registry([echo]), None, active_tool=True)  # type: ignore[arg-type]

    events = await _events(agent, FakeProvider(), [_message("di hola")], cancel=CancelToken())

    assert echo.times == 1
    assert len(gate.calls) == 1
    assert not any(isinstance(e, Done) for e in events)


async def test_ollama_asks_for_tool_without_saying_it_in_the_reason_for_stop() -> None:
    gate = _gate(_asks_for("t1", "eco", '{"texto": "hola"}', stop="stop"), _text("ya esta"))
    echo = Echo()
    agent = Agent(gate, Registry([echo]), None, active_tool=True)  # type: ignore[arg-type]

    await _events(agent, FakeProvider(), [_message("di hola")])

    assert echo.times == 1
    assert len(gate.calls) == 2


async def test_a_call_interrupted_by_the_token_limit_is_not_executed() -> None:
    gate = _gate(_asks_for("t1", "eco", '{"texto": "ho', stop="max_tokens"))
    echo = Echo()
    agent = Agent(gate, Registry([echo]), None, active_tool=True)  # type: ignore[arg-type]

    events = await _events(agent, FakeProvider(), [_message("di hola")])

    assert echo.times == 0
    assert len(gate.calls) == 1
    assert events[-1] == Done(usage=Usage(1, 1), stop_reason="max_tokens")


async def test_a_tool_with_params_runs_bound_to_the_turn() -> None:
    gate = _gate(_asks_for("t1", "ligable", '{"texto": "hola"}'), _text("ya esta"))
    linkable = Linkable()
    agent = Agent(gate, Registry([linkable]), None, active_tool=True)  # type: ignore[arg-type]

    await _events(agent, FakeProvider(), [_message("hola")], conv_id=7)

    assert linkable.bound_items == [7]
    assert linkable.times == 0
    assert [c.conv_id for c in linkable.copies] == [7]
    assert linkable.copies[0].times == 1


async def test_a_tool_without_params_executes_as_is() -> None:
    gate = _gate(_asks_for("t1", "eco", '{"texto": "hola"}'), _text("ya esta"))
    echo = Echo()
    assert not hasattr(echo, "for_")
    agent = Agent(gate, Registry([echo]), None, active_tool=True)  # type: ignore[arg-type]

    await _events(agent, FakeProvider(), [_message("hola")], conv_id=7)

    assert echo.times == 1


def _asks_for_two(first: tuple[str, str], second: tuple[str, str], name: str) -> list[StreamEvent]:
    events: list[StreamEvent] = []
    for identifier, arguments in (first, second):
        events.append(ToolUseStart(id=identifier, name=name))
        events.append(ToolUseDelta(id=identifier, partial_json=arguments))
    events.append(Done(usage=Usage(1, 1), stop_reason="tool_use"))
    return events


class CounterConfirmer:
    def __init__(self, decision: PermissionDecision = PermissionDecision.ONE_TIME) -> None:
        self.decision = decision
        self.requests: list[PermissionRequest] = []

    async def __call__(self, conv_id: int, request: PermissionRequest) -> PermissionResponse:
        self.requests.append(request)
        return PermissionResponse(self.decision)


async def test_two_files_from_same_folder_in_one_turn_open_single_dialog(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "fuera"
    folder.mkdir()
    one = folder / "uno.txt"
    other = folder / "otro.txt"
    one.write_text("contenido uno", encoding="utf-8")
    other.write_text("contenido otro", encoding="utf-8")
    confirmer = CounterConfirmer()
    guardian = Guardian(PermissionsConfig(), confirmer=confirmer, seconds=5.0)
    gate = _gate(
        _asks_for_two(
            ("t1", json.dumps({"ruta": str(one)})),
            ("t2", json.dumps({"ruta": str(other)})),
            READ_NAME,
        ),
        _text("ya esta"),
    )
    agent = Agent(gate, Registry([ReadFile(guardian)]), None, active_tool=True)  # type: ignore[arg-type]
    parts: list[ContentPart] = []

    await _events(agent, FakeProvider(), [_message("lee los dos")], conv_id=3, parts=parts)

    assert len(confirmer.requests) == 1
    fruits = [p.content for p in parts if isinstance(p, ToolResultPart)]
    assert len(fruits) == 2
    assert "contenido uno" in fruits[0]
    assert "contenido otro" in fruits[1]


async def test_the_next_turn_asks_again_about_the_same_folder(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "fuera"
    folder.mkdir()
    file = folder / "uno.txt"
    file.write_text("contenido uno", encoding="utf-8")
    confirmer = CounterConfirmer()
    guardian = Guardian(PermissionsConfig(), confirmer=confirmer, seconds=5.0)
    http_request = json.dumps({"ruta": str(file)})
    tool = ReadFile(guardian)

    for _ in range(2):
        gate = _gate(_asks_for("t1", READ_NAME, http_request), _text("ya esta"))
        agent = Agent(gate, Registry([tool]), None, active_tool=True)  # type: ignore[arg-type]
        await _events(agent, FakeProvider(), [_message("lee")], conv_id=3)

    assert len(confirmer.requests) == 2


async def test_a_read_emits_local_action_done(tmp_path: Path) -> None:
    folder = tmp_path / "fuera"
    folder.mkdir()
    file = folder / "uno.txt"
    file.write_text("contenido", encoding="utf-8")
    confirmer = CounterConfirmer()
    guardian = Guardian(PermissionsConfig(), confirmer=confirmer, seconds=5.0)
    gate = _gate(_asks_for("t1", READ_NAME, json.dumps({"ruta": str(file)})), _text("ya esta"))
    agent = Agent(gate, Registry([ReadFile(guardian)]), None, active_tool=True)  # type: ignore[arg-type]

    events = await _events(agent, FakeProvider(), [_message("lee")], conv_id=3)

    conversation_actions = [e for e in events if isinstance(e, LocalActionDone)]
    assert len(conversation_actions) == 1
    action = conversation_actions[0]
    assert action.tool == READ_NAME
    assert action.path == str(file.resolve())
    assert action.detail == "9 bytes"
    assert action.reason == ""
    done_index = next(i for i, e in enumerate(events) if isinstance(e, Done))
    assert events.index(action) < done_index


async def test_a_denied_emits_local_action_done_for_reason(tmp_path: Path) -> None:
    folder = tmp_path / "fuera"
    folder.mkdir()
    file = folder / "secreto.txt"
    file.write_text("shh", encoding="utf-8")
    guardian = Guardian(PermissionsConfig(), confirmer=None, seconds=5.0)
    requested_path = str(file)
    gate = _gate(_asks_for("t1", READ_NAME, json.dumps({"ruta": requested_path})), _text("ya esta"))
    agent = Agent(gate, Registry([ReadFile(guardian)]), None, active_tool=True)  # type: ignore[arg-type]

    events = await _events(agent, FakeProvider(), [_message("lee")], conv_id=3)

    conversation_actions = [e for e in events if isinstance(e, LocalActionDone)]
    assert len(conversation_actions) == 1
    action = conversation_actions[0]
    assert action.reason != ""
    assert action.path == requested_path


async def test_a_generic_tool_does_not_emit_local_action() -> None:
    gate = _gate(_asks_for("t1", "ligable", '{"texto": "hola"}'), _text("ya esta"))
    agent = Agent(gate, Registry([Linkable()]), None, active_tool=True)  # type: ignore[arg-type]

    events = await _events(agent, FakeProvider(), [_message("hola")], conv_id=7)

    assert not any(isinstance(e, LocalActionDone) for e in events)


async def test_the_local_action_arrives_with_the_pair_already_in_the_bag(tmp_path: Path) -> None:
    folder = tmp_path / "fuera"
    folder.mkdir()
    file = folder / "uno.txt"
    file.write_text("contenido", encoding="utf-8")
    confirmer = CounterConfirmer()
    guardian = Guardian(PermissionsConfig(), confirmer=confirmer, seconds=5.0)
    gate = _gate(_asks_for("t1", READ_NAME, json.dumps({"ruta": str(file)})), _text("ya esta"))
    agent = Agent(gate, Registry([ReadFile(guardian)]), None, active_tool=True)  # type: ignore[arg-type]
    parts: list[ContentPart] = []
    length_on_arrival: int | None = None

    async for event in agent.turn(
        FakeProvider(),
        [_message("lee")],
        conv_id=3,
        cancel=CancelToken(),
        trigger="selector",
        ties=(),
        parts=parts,
        consult=False,
        http_request="",
    ):
        if isinstance(event, LocalActionDone):
            length_on_arrival = len(parts)

    assert length_on_arrival == 2


async def test_a_mixed_turn_does_not_distribute_the_local_action_to_generic(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "fuera"
    folder.mkdir()
    file = folder / "uno.txt"
    file.write_text("contenido", encoding="utf-8")
    confirmer = CounterConfirmer()
    guardian = Guardian(PermissionsConfig(), confirmer=confirmer, seconds=5.0)
    gate = _gate(
        _asks_for_mixed(
            ("t1", READ_NAME, json.dumps({"ruta": str(file)})),
            ("t2", "ligable", '{"texto": "hola"}'),
        ),
        _text("ya esta"),
    )
    agent = Agent(
        gate,
        Registry([ReadFile(guardian), Linkable()]),
        None,
        active_tool=True,
    )  # type: ignore[arg-type]

    events = await _events(agent, FakeProvider(), [_message("lee y liga")], conv_id=3)

    conversation_actions = [e for e in events if isinstance(e, LocalActionDone)]
    assert len(conversation_actions) == 1
    assert conversation_actions[0].tool == READ_NAME


def _asks_for_mixed(first: tuple[str, str, str], second: tuple[str, str, str]) -> list[StreamEvent]:
    events: list[StreamEvent] = []
    for identifier, name, arguments in (first, second):
        events.append(ToolUseStart(id=identifier, name=name))
        events.append(ToolUseDelta(id=identifier, partial_json=arguments))
    events.append(Done(usage=Usage(1, 1), stop_reason="tool_use"))
    return events


async def test_an_mcp_call_emits_the_performed_mcp_action() -> None:
    mcp = McpFake()
    gate = _gate(_asks_for("t1", "busqueda__buscar", '{"q": "clima"}'), _text("ya esta"))
    agent = Agent(gate, Registry([mcp]), None, active_tool=True)  # type: ignore[arg-type]

    events = await _events(agent, FakeProvider(), [_message("busca")], conv_id=3)

    conversation_actions = [e for e in events if isinstance(e, McpActionDone)]
    assert conversation_actions == [
        McpActionDone(server="busqueda", tool="buscar", result="ok", detail="15 caracteres")
    ]
    done_index = next(i for i, e in enumerate(events) if isinstance(e, Done))
    assert events.index(conversation_actions[0]) < done_index


async def test_a_denied_mcp_call_is_also_narrated() -> None:
    mcp = McpFake(error="lo denegaste")
    gate = _gate(_asks_for("t1", "busqueda__buscar", '{"q": "clima"}'), _text("ya esta"))
    agent = Agent(gate, Registry([mcp]), None, active_tool=True)  # type: ignore[arg-type]

    events = await _events(agent, FakeProvider(), [_message("busca")], conv_id=3)

    conversation_actions = [e for e in events if isinstance(e, McpActionDone)]
    assert len(conversation_actions) == 1
    assert conversation_actions[0].result == "denegado"
    assert conversation_actions[0].detail == "lo denegaste"


async def test_the_mcp_action_arrives_with_the_pair_already_in_the_bag() -> None:
    mcp = McpFake()
    gate = _gate(_asks_for("t1", "busqueda__buscar", '{"q": "clima"}'), _text("ya esta"))
    agent = Agent(gate, Registry([mcp]), None, active_tool=True)  # type: ignore[arg-type]
    parts: list[ContentPart] = []
    length_on_arrival: int | None = None

    async for event in agent.turn(
        FakeProvider(),
        [_message("busca")],
        conv_id=3,
        cancel=CancelToken(),
        trigger="selector",
        ties=(),
        parts=parts,
        consult=False,
        http_request="",
    ):
        if isinstance(event, McpActionDone):
            length_on_arrival = len(parts)

    assert length_on_arrival == 2


async def test_a_mixed_turn_does_not_distribute_the_mcp_action_to_generic() -> None:
    mcp = McpFake()
    gate = _gate(
        _asks_for_mixed(
            ("t1", "busqueda__buscar", '{"q": "clima"}'),
            ("t2", "ligable", '{"texto": "hola"}'),
        ),
        _text("ya esta"),
    )
    agent = Agent(gate, Registry([mcp, Linkable()]), None, active_tool=True)  # type: ignore[arg-type]

    events = await _events(agent, FakeProvider(), [_message("busca y liga")], conv_id=3)

    conversation_actions = [e for e in events if isinstance(e, McpActionDone)]
    assert len(conversation_actions) == 1
    assert conversation_actions[0].server == "busqueda"


async def test_a_remote_does_not_see_local_declared_tools_only() -> None:
    registry = Registry(
        [McpFake(), Echo()],  # type: ignore[list-item]
        local_only_names={READ_NAME, "busqueda__buscar"},
    )
    gate = _gate(_text("hola"))
    agent = Agent(gate, registry, None, active_tool=True)  # type: ignore[arg-type]

    await _events(agent, FakeProvider(name="anthropic", is_remote=True), [_message("hola")], conv_id=3)

    assert gate.calls[0].tools == ("eco",)


async def test_is_local_if_only_locals_offered() -> None:
    registry = Registry(
        [McpFake(), Echo()],  # type: ignore[list-item]
        local_only_names={"busqueda__buscar"},
    )
    gate = _gate(_text("hola"))
    agent = Agent(gate, registry, None, active_tool=True)  # type: ignore[arg-type]

    await _events(agent, FakeProvider(), [_message("hola")], conv_id=3)

    assert gate.calls[0].tools == ("busqueda__buscar", "eco")


async def test_a_remote_cannot_execute_it_by_calling_it_by_its_name_either() -> None:
    mcp = McpFake()
    registry = Registry(
        [mcp],  # type: ignore[list-item]
        local_only_names={"busqueda__buscar"},
    )
    gate = _gate(_asks_for("t1", "busqueda__buscar", '{"q": "x"}'), _text("ya esta"))
    agent = Agent(gate, registry, None, active_tool=True)  # type: ignore[arg-type]
    parts: list[ContentPart] = []

    await _events(
        agent,
        FakeProvider(name="anthropic", is_remote=True),
        [_message("busca")],
        conv_id=3,
        parts=parts,
    )

    assert mcp.times == 0
    yielded = parts[1]
    assert isinstance(yielded, ToolResultPart)
    assert yielded.content == UNKNOWN_RESULT


async def test_a_normal_done_ends_the_turn_without_iterating() -> None:
    gate = _gate(_text("hola", "mundo"))
    agent = Agent(gate, Registry([Echo()]), None, active_tool=True)  # type: ignore[arg-type]

    events = await _events(agent, FakeProvider(), [_message("hola")])

    assert events == _text("hola", "mundo")
    assert len(gate.calls) == 1


async def test_a_halfway_round_exits_as_is_and_does_not_iterate() -> None:
    failure = Failed(ProviderUnavailable("ollama", "caido"))
    gate = _gate([failure])
    agent = Agent(gate, Registry([Echo()]), None, active_tool=True)  # type: ignore[arg-type]

    events = await _events(agent, FakeProvider(), [_message("hola")])

    assert events == [failure]
    assert len(gate.calls) == 1


async def test_unreadable_args_do_not_stop_the_loop() -> None:
    gate = _gate(_asks_for("t1", "eco", "{esto no es json"), _text("ya esta"))
    echo = Echo()
    agent = Agent(gate, Registry([echo]), None, active_tool=True)  # type: ignore[arg-type]
    parts: list[ContentPart] = []

    await _events(agent, FakeProvider(), [_message("di hola")], parts=parts)

    assert echo.times == 0
    use, result = parts
    assert isinstance(use, ToolUsePart)
    assert use.input == {"crudo": "{esto no es json"}
    assert isinstance(result, ToolResultPart)
    assert (result.content, result.is_error) == (UNREADABLE_RESULT, True)
    assert len(gate.calls) == 2


async def test_an_unknown_tool_is_an_error_and_the_loop_continues() -> None:
    gate = _gate(_asks_for("t1", "borrar_todo", "{}"), _text("ya esta"))
    agent = Agent(gate, Registry([Echo()]), None, active_tool=True)  # type: ignore[arg-type]
    parts: list[ContentPart] = []

    await _events(agent, FakeProvider(), [_message("hola")], parts=parts)

    result = parts[1]
    assert isinstance(result, ToolResultPart)
    assert (result.content, result.is_error) == (UNKNOWN_RESULT, True)
    assert len(gate.calls) == 2


async def test_the_iteration_limit_forces_final_round_without_tools() -> None:
    gate = _gate(_asks_for("t1", "eco", '{"texto": "otra vez"}'))
    echo = Echo()
    agent = Agent(gate, Registry([echo]), None, active_tool=True, iterations_limit=3)  # type: ignore[arg-type]
    parts: list[ContentPart] = []

    events = await _events(agent, FakeProvider(), [_message("hola")], parts=parts)

    assert len(gate.calls) == 4
    assert [ll.tools for ll in gate.calls] == [("eco",), ("eco",), ("eco",), ()]
    assert echo.times == 2
    last = parts[-1]
    assert isinstance(last, ToolResultPart)
    assert (last.content, last.is_error) == (ITERATIONS_LIMIT_RESULT, True)
    assert len([e for e in events if isinstance(e, Done)]) == 1


async def test_iteration_limit_can_be_lowered() -> None:
    gate = _gate(_asks_for("t1", "eco", '{"texto": "otra vez"}'))
    echo = Echo()
    agent = Agent(gate, Registry([echo]), None, active_tool=True, iterations_limit=1)  # type: ignore[arg-type]

    await _events(agent, FakeProvider(), [_message("hola")])

    assert len(gate.calls) == 2
    assert echo.times == 0


def test_json_action_path_detail_text_and_reason() -> None:
    done_item = DoneAction(path="c:/x.txt", detail="4 bytes", reason="")
    data = json.loads(_action_json(done_item, "contenido"))
    assert data == {
        "ruta": "c:/x.txt",
        "detalle": "4 bytes",
        "texto": "contenido",
        "motivo": "",
    }


async def test_a_file_tool_persists_json_and_the_model_continues_reading_text() -> None:
    gate = _gate(_asks_for("t1", READ_NAME, '{"ruta": "c:/notas.txt"}'), _text("ya esta"))
    file = FakeFile()
    agent = Agent(gate, Registry([file]), None, active_tool=True)  # type: ignore[arg-type]
    parts: list[ContentPart] = []

    await _events(agent, FakeProvider(), [_message("lee eso")], parts=parts)

    _use, saved = parts
    assert isinstance(saved, ToolResultPart)
    fruit_model = gate.calls[1].messages[-1].content[0]
    assert isinstance(fruit_model, ToolResultPart)
    model_text = fruit_model.content
    assert model_text.startswith("ruta: c:/notas.txt")
    assert "{" not in model_text, "el modelo no puede leer JSON donde antes leia texto plano"
    data = json.loads(saved.content)
    assert data == {
        "ruta": "c:/notas.txt",
        "detalle": "12 bytes",
        "texto": model_text,
        "motivo": "",
    }
    assert saved.is_error is False


async def test_a_denied_read_persists_as_error_but_text_does_not_change() -> None:
    gate = _gate(_asks_for("t1", READ_NAME, '{"ruta": "c:/secreto.txt"}'), _text("ya esta"))
    file = FakeFile(reason="fuera de lo permitido")
    agent = Agent(gate, Registry([file]), None, active_tool=True)  # type: ignore[arg-type]
    parts: list[ContentPart] = []

    await _events(agent, FakeProvider(), [_message("lee eso")], parts=parts)

    _use, saved = parts
    assert isinstance(saved, ToolResultPart)
    fruit_model = gate.calls[1].messages[-1].content[0]
    assert isinstance(fruit_model, ToolResultPart)
    model_text = fruit_model.content
    assert model_text == "no se leyó «c:/secreto.txt»: fuera de lo permitido"
    data = json.loads(saved.content)
    assert data == {
        "ruta": "c:/secreto.txt",
        "detalle": "",
        "texto": model_text,
        "motivo": "fuera de lo permitido",
    }
    assert saved.is_error is True


async def test_a_generic_tool_does_not_activate_the_file_json() -> None:
    gate = _gate(_asks_for("t1", "ligable", '{"texto": "hola"}'), _text("ya esta"))
    linkable = Linkable()
    agent = Agent(gate, Registry([linkable]), None, active_tool=True)  # type: ignore[arg-type]
    parts: list[ContentPart] = []

    await _events(agent, FakeProvider(), [_message("hola")], parts=parts)

    _use, yielded = parts
    assert isinstance(yielded, ToolResultPart)
    assert yielded.content == "ligable(1): hola"


async def test_the_consult_tool_notifies_cost(bank: Bank) -> None:
    tool = ConsultTool(_consultation(bank, FakeProvider(name="anthropic")))
    spec = tool.spec()

    assert spec.name == CONSULT_NAME
    assert spec.description == CONSULT_DESCRIPTION
    assert "SOLO" in spec.description
    assert spec.input_schema["required"] == ["pregunta"]
    assert spec.input_schema["properties"]["pregunta"]["type"] == "string"


async def test_the_tool_without_question_returns_error_without_spending(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["42"], name="anthropic", is_remote=True)
    tool = ConsultTool(_consultation(bank, consultant), conv_id=bank.conv)

    assert await tool.run({}, CancelToken()) == NO_QUESTION_RESULT
    assert await tool.run({"pregunta": "  "}, CancelToken()) == NO_QUESTION_RESULT
    assert consultant.calls == 0
    assert tool.last is None


async def test_the_consultant_forgets_the_previous_outcome_before_starting(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["42"], name="anthropic", is_remote=True)
    tool = ConsultTool(_consultation(bank, consultant), conv_id=bank.conv)

    await tool.run({"pregunta": "¿cuánto es 6 por 7?"}, CancelToken())
    assert tool.last is not None

    assert await tool.run({"pregunta": "   "}, CancelToken()) == NO_QUESTION_RESULT

    assert tool.last is None
    assert consultant.calls == 1


async def test_a_consultation_request_without_question_closes_like_the_announcement(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["42"], name="anthropic", is_remote=True)
    consultation = _consultation(bank, consultant)
    gate = _gate(_asks_for("t1", CONSULT_NAME, '{"otra_cosa": "x"}'), _text("ya"))
    agent = Agent(  # type: ignore[arg-type]
        gate, Registry([ConsultTool(consultation)]), consultation, active_tool=True
    )

    parts: list[ContentPart] = []
    events = await _events(agent, FakeProvider(), [_message("hola")], conv_id=bank.conv, parts=parts)

    assert len([e for e in events if isinstance(e, ConsultationStarted)]) == 1
    done_item = next(e for e in events if isinstance(e, ConsultationDone))
    assert (done_item.denied, done_item.reason, done_item.destination) == (
        True,
        NO_QUESTION_RESULT,
        "anthropic",
    )
    assert consultant.calls == 0
    result = parts[1]
    assert isinstance(result, ToolResultPart)
    assert (result.content, result.is_error) == (NO_QUESTION_RESULT, True)


async def test_loop_consults_emits_events_and_saves_block(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["42"], name="anthropic", is_remote=True)
    consultation = _consultation(bank, consultant)
    gate = _gate(_asks_for("t1", CONSULT_NAME, '{"pregunta": "¿respuesta?"}'), _text("segun anthropic, 42"))
    agent = Agent(  # type: ignore[arg-type]
        gate, Registry([ConsultTool(consultation)]), consultation, active_tool=True
    )

    parts: list[ContentPart] = []
    events = await _events(agent, FakeProvider(), [_message("hola")], conv_id=bank.conv, parts=parts)

    assert [type(e) for e in events if isinstance(e, ConsultationStarted | ConsultationDone)] == [
        ConsultationStarted,
        ConsultationDone,
    ]
    started = next(e for e in events if isinstance(e, ConsultationStarted))
    assert started.destination == "anthropic"
    done_item = next(e for e in events if isinstance(e, ConsultationDone))
    assert (done_item.response, done_item.denied) == ("42", False)
    assert done_item.reason == ""

    use, result = parts
    assert isinstance(use, ToolUsePart)
    assert (use.id, use.name, use.input) == ("t1", CONSULT_NAME, {"pregunta": "¿respuesta?"})
    assert isinstance(result, ToolResultPart)
    assert result.is_error is False
    assert json.loads(result.content)["respuesta"] == "42"
    assert [f["proveedor"] for f in bank.audit.for_conversation(bank.conv)] == ["anthropic"]


async def test_the_tool_does_not_redraft_model_question_again(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["42"], name="anthropic", is_remote=True)
    consultation = _consultation(bank, consultant, mode="todo")
    gate = _gate(_asks_for("t1", CONSULT_NAME, '{"pregunta": "¿respuesta?"}'), _text("ya"))
    agent = Agent(  # type: ignore[arg-type]
        gate, Registry([ConsultTool(consultation)]), consultation, active_tool=True
    )

    await _events(
        agent,
        FakeProvider(deltas=["NO DEBERIA REDACTAR"]),
        [_message(LOCAL_SYSTEM, Role.SYSTEM), _message("hola")],
        conv_id=bank.conv,
    )

    assert consultant.last_messages is not None
    assert [m.plain_text() for m in consultant.last_messages] == [REMOTE_IDENTITY, "¿respuesta?"]


async def test_only_consulted_once_per_turn(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["42"], name="anthropic", is_remote=True)
    consultation = ConsultationSpy(bank.gate(), consultant, _message(REMOTE_IDENTITY, Role.SYSTEM), "pregunta", 6)
    gate = _gate(
        _asks_for("t1", CONSULT_NAME, '{"pregunta": "una"}'),
        _asks_for("t2", CONSULT_NAME, '{"pregunta": "otra"}'),
        _text("ya esta"),
    )
    agent = Agent(  # type: ignore[arg-type]
        gate, Registry([ConsultTool(consultation)]), consultation, active_tool=True
    )

    parts: list[ContentPart] = []
    events = await _events(agent, FakeProvider(), [_message("hola")], conv_id=bank.conv, parts=parts)

    assert consultation.times == 1
    assert consultant.calls == 1
    assert len([e for e in events if isinstance(e, ConsultationDone)]) == 1
    second = parts[3]
    assert isinstance(second, ToolResultPart)
    assert (second.tool_use_id, second.content, second.is_error) == (
        "t2",
        CONSULTATION_LIMIT_RESULT,
        True,
    )


async def test_denied_consultation_from_tool_is_error_result(
    bank: Bank,
) -> None:
    consultant = FakeProvider(fail_with=ProviderUnavailable("anthropic", "caido"), name="anthropic", is_remote=True)
    consultation = _consultation(bank, consultant)
    gate = _gate(_asks_for("t1", CONSULT_NAME, '{"pregunta": "¿respuesta?"}'), _text("ya"))
    agent = Agent(  # type: ignore[arg-type]
        gate, Registry([ConsultTool(consultation)]), consultation, active_tool=True
    )

    parts: list[ContentPart] = []
    events = await _events(agent, FakeProvider(), [_message("hola")], conv_id=bank.conv, parts=parts)

    done_item = next(e for e in events if isinstance(e, ConsultationDone))
    assert done_item.denied is True
    result = parts[1]
    assert isinstance(result, ToolResultPart)
    assert result.is_error is True
    assert json.loads(result.content)["motivo"] == done_item.reason


async def test_full_loop_over_real_provider_ends_in_text(bank: Bank) -> None:
    provider = FakeProvider(
        deltas=["voy a mirar"], tool_call=("t1", "eco", '{"texto": "hola"}'), stop_reason="tool_use"
    )
    echo = Echo()
    agent = Agent(bank.gate(), Registry([echo]), None, active_tool=True)

    events = await _events(agent, provider, [_message("hola")], conv_id=bank.conv)

    assert provider.calls == 4
    assert provider.last_tools == []
    assert echo.times == 2
    assert echo.received == [{"texto": "hola"}, {"texto": "hola"}]
    assert len([e for e in events if isinstance(e, Done)]) == 1


async def test_a_provider_without_tools_receives_the_turn_without_them(bank: Bank) -> None:
    provider = FakeProvider(deltas=["hola"], supports_tools=False)
    agent = Agent(bank.gate(), Registry([Echo()]), None, active_tool=True)

    events = await _events(agent, provider, [_message("hola")], conv_id=bank.conv)

    assert provider.last_tools == []
    assert isinstance(events[-1], Done)


EVENT_NAMES = (
    "programar_recordatorio",
    "vigilar",
    "listar_eventos",
    "cancelar_evento",
)


class FakeEvent:
    def __init__(self, name: str = SCHEDULE_NAME, *, reason: str = "") -> None:
        self.conv_id = 0
        self.last: EventAction | None = None
        self._name = name
        self._reason = reason

    def for_(self, conv_id: int) -> "FakeEvent":
        copy = FakeEvent(self._name, reason=self._reason)
        copy.conv_id = conv_id
        return copy

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self._name,
            description="doble de una herramienta de eventos",
            input_schema={"type": "object", "properties": {"texto": {"type": "string"}}},
        )

    async def run(self, arguments: dict[str, object], cancel: CancelToken) -> str:
        if self._reason:
            self.last = EventAction(self._name, "", "", self._reason)
            return self._reason
        self.last = EventAction(self._name, "jueves 3 de septiembre, 09:00 (UTC-5), una vez", "la medicación", "")
        return "Programado (#1): jueves 3 de septiembre, 09:00 (UTC-5), una vez — «la medicación»"


async def test_an_event_tool_persists_json_and_the_model_reads_eco() -> None:
    gate = _gate(_asks_for("t1", SCHEDULE_NAME, '{"texto": "la medicación"}'), _text("ya esta"))
    agent = Agent(gate, Registry([FakeEvent()]), None, active_tool=True)  # type: ignore[arg-type]
    parts: list[ContentPart] = []

    events = await _events(agent, FakeProvider(), [_message("avísame")], parts=parts)

    _use, saved = parts
    assert isinstance(saved, ToolResultPart)
    fruit_model = gate.calls[1].messages[-1].content[0]
    assert isinstance(fruit_model, ToolResultPart)
    model_text = fruit_model.content
    assert model_text.startswith("Programado (#1): ")
    assert "{" not in model_text, "el modelo lee el eco, no un JSON"
    assert json.loads(saved.content) == {
        "descripcion": "jueves 3 de septiembre, 09:00 (UTC-5), una vez",
        "detalle": "la medicación",
        "texto": model_text,
        "motivo": "",
    }
    assert saved.is_error is False

    scheduled = [e for e in events if isinstance(e, ScheduledEvent)]
    assert scheduled == [
        ScheduledEvent(
            tool=SCHEDULE_NAME,
            description="jueves 3 de septiembre, 09:00 (UTC-5), una vez",
            detail="la medicación",
            reason="",
        )
    ]


async def test_an_event_that_was_not_created_persists_is_error_with_its_reason() -> None:
    gate = _gate(_asks_for("t1", WATCH_NAME, '{"tipo": "usb"}'), _text("ya esta"))
    tool = FakeEvent(WATCH_NAME, reason="lo denegaste")
    agent = Agent(gate, Registry([tool]), None, active_tool=True)  # type: ignore[arg-type]
    parts: list[ContentPart] = []

    events = await _events(agent, FakeProvider(), [_message("vigila")], parts=parts)

    _use, saved = parts
    assert isinstance(saved, ToolResultPart)
    assert json.loads(saved.content) == {
        "descripcion": "",
        "detalle": "",
        "texto": "lo denegaste",
        "motivo": "lo denegaste",
    }
    assert saved.is_error is True
    scheduled = [e for e in events if isinstance(e, ScheduledEvent)]
    assert scheduled[0].reason == "lo denegaste"


async def test_a_remote_does_not_see_any_of_the_four_events() -> None:
    tools = [FakeEvent(name) for name in EVENT_NAMES]
    registry = Registry([*tools, Echo()])  # type: ignore[list-item]
    gate = _gate(_text("hola"))
    agent = Agent(gate, registry, None, active_tool=True)  # type: ignore[arg-type]

    await _events(agent, FakeProvider(name="anthropic", is_remote=True), [_message("hola")], conv_id=3)

    assert gate.calls[0].tools == ("eco",)


async def test_is_local_if_four_events_offered() -> None:
    tools = [FakeEvent(name) for name in EVENT_NAMES]
    registry = Registry([*tools, Echo()])  # type: ignore[list-item]
    gate = _gate(_text("hola"))
    agent = Agent(gate, registry, None, active_tool=True)  # type: ignore[arg-type]

    await _events(agent, FakeProvider(), [_message("hola")], conv_id=3)

    assert set(gate.calls[0].tools) == {*EVENT_NAMES, "eco"}


REMEMBER_NAME = "recordar"


class FakeMemory:
    def __init__(self, name: str = REMEMBER_NAME, *, reason: str = "") -> None:
        self.conv_id = 0
        self.times = 0
        self.copies: list[FakeMemory] = []
        self.last: MemoryActionDone | None = None
        self._name = name
        self._reason = reason

    @property
    def executed(self) -> int:
        return sum(copy.times for copy in self.copies)

    def for_(self, conv_id: int) -> "FakeMemory":
        copy = FakeMemory(self._name, reason=self._reason)
        copy.conv_id = conv_id
        self.copies.append(copy)
        return copy

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self._name,
            description="doble de una herramienta de memoria",
            input_schema={"type": "object", "properties": {"texto": {"type": "string"}}},
        )

    async def run(self, arguments: dict[str, object], cancel: CancelToken) -> str:
        self.times += 1
        if self._reason:
            self.last = MemoryActionDone(self._name, 0, "", self._reason)
            return f"no se pudo: {self._reason}"
        self.last = MemoryActionDone(self._name, 14, "me gusta el té", "")
        return "Recordado (#14): «me gusta el té»"


async def test_remember_is_offered_in_first_round_and_not_in_second() -> None:
    gate = _gate(_asks_for("t1", "eco", '{"texto": "hola"}'), _text("ya esta"))
    registry = Registry(  # type: ignore[arg-type]
        [FakeMemory(), Echo()], first_round_names={REMEMBER_NAME}
    )
    agent = Agent(gate, registry, None, active_tool=True)  # type: ignore[arg-type]

    await _events(agent, FakeProvider(), [_message("acuérdate de esto")])

    assert gate.calls[0].tools == (REMEMBER_NAME, "eco")
    assert gate.calls[1].tools == ("eco",)


async def test_a_call_to_remember_outside_the_first_round_is_not_executed() -> None:
    gate = _gate(
        _asks_for("t1", "eco", '{"texto": "hola"}'),
        _asks_for("t2", REMEMBER_NAME, '{"texto": "algo"}'),
        _text("ya esta"),
    )
    memory = FakeMemory()
    registry = Registry(  # type: ignore[arg-type]
        [memory, Echo()], first_round_names={REMEMBER_NAME}
    )
    agent = Agent(gate, registry, None, active_tool=True)  # type: ignore[arg-type]
    parts: list[ContentPart] = []

    await _events(agent, FakeProvider(), [_message("acuérdate")], parts=parts)

    assert memory.executed == 0
    second = parts[3]
    assert isinstance(second, ToolResultPart)
    assert second.content == UNKNOWN_RESULT


async def test_no_memory_turn_offered_in_no_round() -> None:
    gate = _gate(_asks_for("t1", "eco", '{"texto": "hola"}'), _text("ya esta"))
    registry = Registry(  # type: ignore[arg-type]
        [FakeMemory(), Echo()], first_round_names={REMEMBER_NAME}
    )
    agent = Agent(gate, registry, None, active_tool=True)  # type: ignore[arg-type]

    await _events(agent, FakeProvider(), [_message("acuérdate de esto")], offer_memory=False)

    assert gate.calls[0].tools == ("eco",)
    assert gate.calls[1].tools == ("eco",)


async def test_no_memory_turn_call_to_remember_not_executed_either() -> None:
    gate = _gate(
        _asks_for("t1", REMEMBER_NAME, '{"texto": "algo de una privada"}'),
        _text("ya esta"),
    )
    memory = FakeMemory()
    registry = Registry(  # type: ignore[arg-type]
        [memory, Echo()], first_round_names={REMEMBER_NAME}
    )
    agent = Agent(gate, registry, None, active_tool=True)  # type: ignore[arg-type]
    parts: list[ContentPart] = []

    await _events(
        agent,
        FakeProvider(),
        [_message("acuérdate")],
        parts=parts,
        offer_memory=False,
    )

    assert memory.executed == 0
    yielded = parts[1]
    assert isinstance(yielded, ToolResultPart)
    assert yielded.content == UNKNOWN_RESULT


SEARCH_DOCUMENTS_NAME = "buscar_documentos"


async def test_offer_memory_false_does_not_take_document_memory_for_granted() -> None:
    gate = _gate(
        _asks_for("t1", SEARCH_DOCUMENTS_NAME, '{"texto": "fianza"}'),
        _text("ya esta"),
    )
    search = FakeMemory(SEARCH_DOCUMENTS_NAME)
    registry = Registry(  # type: ignore[arg-type]
        [FakeMemory(), search, Echo()], first_round_names={REMEMBER_NAME}
    )
    agent = Agent(gate, registry, None, active_tool=True)  # type: ignore[arg-type]

    await _events(
        agent,
        FakeProvider(),
        [_message("¿qué dice el contrato?")],
        offer_memory=False,
    )

    assert gate.calls[0].tools == (SEARCH_DOCUMENTS_NAME, "eco")
    assert gate.calls[1].tools == (SEARCH_DOCUMENTS_NAME, "eco")
    assert search.executed == 1


async def test_the_first_round_filters_nothing_if_the_record_declares_nothing() -> None:
    gate = _gate(_asks_for("t1", "eco", '{"texto": "hola"}'), _text("ya esta"))
    agent = Agent(gate, Registry([Echo()]), None, active_tool=True)  # type: ignore[arg-type]

    await _events(agent, FakeProvider(), [_message("hola")])

    assert gate.calls[0].tools == ("eco",)
    assert gate.calls[1].tools == ("eco",)


async def test_the_explicit_path_offers_no_tool(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["42"], name="anthropic", is_remote=True)
    gate = _gate(_text("ya esta"))
    registry = Registry(  # type: ignore[arg-type]
        [FakeMemory(), Echo()], first_round_names={REMEMBER_NAME}
    )
    agent = Agent(
        gate,  # type: ignore[arg-type]
        registry,
        _consultation(bank, consultant),
        active_tool=True,
    )

    await _events(
        agent,
        FakeProvider(deltas=["la pregunta"]),
        [_message("hola")],
        conv_id=bank.conv,
        consult=True,
        http_request="pregúntale",
    )

    assert [call_made.tools for call_made in gate.calls] == [()]


async def test_a_memory_tool_persists_json_and_the_model_reads_eco() -> None:
    gate = _gate(_asks_for("t1", REMEMBER_NAME, '{"texto": "me gusta el té"}'), _text("ya esta"))
    agent = Agent(gate, Registry([FakeMemory()]), None, active_tool=True)  # type: ignore[arg-type]
    parts: list[ContentPart] = []

    events = await _events(agent, FakeProvider(), [_message("acuérdate")], parts=parts)

    _use, saved = parts
    assert isinstance(saved, ToolResultPart)
    fruit_model = gate.calls[1].messages[-1].content[0]
    assert isinstance(fruit_model, ToolResultPart)
    model_text = fruit_model.content
    assert model_text.startswith("Recordado (#14): ")
    assert "{" not in model_text, "el modelo lee el eco, no un JSON"
    assert json.loads(saved.content) == {
        "operacion": REMEMBER_NAME,
        "numero": 14,
        "texto": "me gusta el té",
        "motivo": "",
    }
    assert saved.is_error is False

    done_items = [e for e in events if isinstance(e, MemoryActionDone)]
    assert done_items == [MemoryActionDone(REMEMBER_NAME, 14, "me gusta el té", "")]


async def test_memory_not_written_persists_with_error_and_its_reason() -> None:
    gate = _gate(_asks_for("t1", "olvidar", '{"numero": 99}'), _text("ya esta"))
    tool = FakeMemory("olvidar", reason="no hay ningún recuerdo #99")
    agent = Agent(gate, Registry([tool]), None, active_tool=True)  # type: ignore[arg-type]
    parts: list[ContentPart] = []

    events = await _events(agent, FakeProvider(), [_message("olvida")], parts=parts)

    _use, saved = parts
    assert isinstance(saved, ToolResultPart)
    assert json.loads(saved.content) == {
        "operacion": "olvidar",
        "numero": 0,
        "texto": "",
        "motivo": "no hay ningún recuerdo #99",
    }
    assert saved.is_error is True
    done_items = [e for e in events if isinstance(e, MemoryActionDone)]
    assert done_items[0].reason == "no hay ningún recuerdo #99"


SEARCH_DOCUMENTS_NAME = "buscar_documentos"
READ_DOCUMENT_NAME = "leer_documento"


class FakeDocument:
    def __init__(self, done_item: DocumentAction, *, echo: str = "") -> None:
        self.conv_id = 0
        self.last: DocumentAction | None = None
        self._done_item = done_item
        self._echo = echo or "Pasajes de tus documentos que vienen al caso"

    def for_(self, conv_id: int) -> "FakeDocument":
        copy = FakeDocument(self._done_item, echo=self._echo)
        copy.conv_id = conv_id
        return copy

    def spec(self) -> ToolSpec:
        name = SEARCH_DOCUMENTS_NAME if self._done_item.operation == "buscar" else READ_DOCUMENT_NAME
        return ToolSpec(
            name=name,
            description="doble de una herramienta de documentos",
            input_schema={"type": "object", "properties": {"consulta": {"type": "string"}}},
        )

    async def run(self, arguments: dict[str, object], cancel: CancelToken) -> str:
        self.last = self._done_item
        return self._echo


async def test_document_search_persists_its_json_and_emits_its_event() -> None:
    done_item = DocumentAction("buscar", "fianza", "", "", 3, "")
    gate = _gate(_asks_for("t1", SEARCH_DOCUMENTS_NAME, '{"consulta": "fianza"}'), _text("ya esta"))
    agent = Agent(gate, Registry([FakeDocument(done_item)]), None, active_tool=True)  # type: ignore[arg-type]
    parts: list[ContentPart] = []

    events = await _events(agent, FakeProvider(), [_message("busca")], parts=parts)

    _use, saved = parts
    assert isinstance(saved, ToolResultPart)
    fruit_model = gate.calls[1].messages[-1].content[0]
    assert isinstance(fruit_model, ToolResultPart)
    assert "{" not in fruit_model.content, "el modelo lee los pasajes, no un JSON"
    assert json.loads(saved.content) == {
        "consulta": "fianza",
        "fichero": "",
        "donde": "",
        "cuantos": 3,
        "motivo": "",
    }
    assert saved.is_error is False

    assert [e for e in events if isinstance(e, DocumentAction)] == [done_item]


async def test_a_document_read_that_did_not_read_persists_is_error_with_its_reason() -> None:
    done_item = DocumentAction("leer", "", "C:/fuera/x.txt", "", 0, "fuera de las carpetas indexadas")
    gate = _gate(_asks_for("t1", READ_DOCUMENT_NAME, '{"ruta": "C:/fuera/x.txt"}'), _text("ya esta"))
    agent = Agent(gate, Registry([FakeDocument(done_item)]), None, active_tool=True)  # type: ignore[arg-type]
    parts: list[ContentPart] = []

    events = await _events(agent, FakeProvider(), [_message("lee")], parts=parts)

    _use, saved = parts
    assert isinstance(saved, ToolResultPart)
    assert json.loads(saved.content) == {
        "consulta": "",
        "fichero": "C:/fuera/x.txt",
        "donde": "",
        "cuantos": 0,
        "motivo": "fuera de las carpetas indexadas",
    }
    assert saved.is_error is True
    done_items = [e for e in events if isinstance(e, DocumentAction)]
    assert done_items[0].reason == "fuera de las carpetas indexadas"


async def _reasoning_turn(
    agent: Agent,
    provider: ModelProvider,
    context: list[Message],
    *,
    consult: bool = False,
    http_request: str = "",
    parts: list[ContentPart] | None = None,
) -> list[StreamEvent]:
    return [
        event
        async for event in agent.turn(
            provider,
            context,
            conv_id=1,
            cancel=CancelToken(),
            trigger="selector",
            ties=(),
            parts=[] if parts is None else parts,
            consult=consult,
            http_request=http_request,
            think=True,
        )
    ]


async def test_the_direct_path_requests_reasoning(bank: Bank) -> None:
    local = FakeProvider(deltas=["hola"], reasoning=["pienso"])
    agent = Agent(bank.gate(), Registry(), None)

    events = await _reasoning_turn(agent, local, [_message("hola")])

    assert local.reason_per_call == [True]
    assert ReasoningDelta("pienso") in events


async def test_without_reasoning_the_direct_path_does_not_ask_for_it(bank: Bank) -> None:
    local = FakeProvider(deltas=["hola"], reasoning=["pienso"])
    agent = Agent(bank.gate(), Registry(), None)

    events = await _events(agent, local, [_message("hola")])

    assert local.reason_per_call == [False]
    assert not any(isinstance(e, ReasoningDelta) for e in events)


async def test_loop_requests_reasoning_each_round(bank: Bank) -> None:
    local = FakeProvider(deltas=["miro"], tool_call=("t1", "eco", '{"texto": "hola"}'), reasoning=["pienso"])
    echo = Echo()
    agent = Agent(bank.gate(), Registry([echo]), None, active_tool=True)

    await _reasoning_turn(agent, local, [_message("hola")])

    assert echo.times == 2
    assert local.reason_per_call == [True, True, True, True]


async def test_the_explicit_query_only_reasons_when_composing(bank: Bank) -> None:
    local = FakeProvider(deltas=["¿Cuál es la respuesta?"], reasoning=["pienso"])
    consultant = FakeProvider(deltas=["42"], name="anthropic", is_remote=True)
    agent = Agent(bank.gate(), Registry(), _consultation(bank, consultant))

    events = await _reasoning_turn(agent, local, [_message("hola")], consult=True, http_request="pregúntale")

    assert local.reason_per_call == [False, True]
    assert consultant.reason_per_call == [False]
    done_item = next(e for e in events if isinstance(e, ConsultationDone))
    assert done_item.question == "¿Cuál es la respuesta?"
    assert (done_item.response, done_item.denied) == ("42", False)


async def test_the_agent_does_not_include_reasoning_in_loop_messages() -> None:
    gate = _gate(
        [ReasoningDelta("ZZZ-SECRETO"), *_asks_for("t1", "eco", '{"texto": "hola"}')],
        _text("listo"),
    )
    agent = Agent(gate, Registry([Echo()]), None, active_tool=True)  # type: ignore[arg-type]

    events = await _events(agent, FakeProvider(), [_message("hola")])

    assert events[0] == ReasoningDelta("ZZZ-SECRETO")
    second = gate.calls[1]
    assert not any("ZZZ-SECRETO" in repr(part) for m in second.messages for part in m.content)
