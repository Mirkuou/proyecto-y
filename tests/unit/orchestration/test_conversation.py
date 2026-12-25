import asyncio
import contextlib
import sqlite3
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest

from proyecto_y.boundary.classifier import LocalClassifier
from proyecto_y.boundary.config import boundary_config
from proyecto_y.boundary.policy import (
    BoundaryPolicy,
    ConfirmationRequest,
    ConfirmationResponse,
    UserDecision,
)
from proyecto_y.config.assistant import AssistantConfig
from proyecto_y.domain.documents import Chunk, DocumentsTurn
from proyecto_y.domain.errors import ContextTooLong, ProviderUnavailable
from proyecto_y.domain.memory import Fragment, MemoryItem, MemoryTurn, Retrieved
from proyecto_y.domain.messages import (
    MemoryPart,
    Message,
    MessageStatus,
    ReasoningPart,
    Role,
    SeenChunk,
    SeenFragment,
    SeenMemory,
    TextPart,
    ToolResultPart,
    ToolUsePart,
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
    ToolUseDelta,
    ToolUseStart,
    Usage,
    UsedMemory,
    with_reasoning,
)
from proyecto_y.mcp.marking import mark_result
from proyecto_y.orchestration.agent import (
    UNKNOWN_RESULT,
    Agent,
    ConsultTool,
)
from proyecto_y.orchestration.consultation import Consultation
from proyecto_y.orchestration.context_builder import ContextBuilder
from proyecto_y.orchestration.conversation import (
    BROKEN_DOCUMENTS_MESSAGE,
    BROKEN_MEMORY_MESSAGE,
    Conversation,
)
from proyecto_y.orchestration.documents import DocumentsSource
from proyecto_y.orchestration.identity import Identity
from proyecto_y.orchestration.memory import MemorySource
from proyecto_y.orchestration.policy_gate import PolicyGate
from proyecto_y.orchestration.router import NoLocalProvider, NoProviderAvailable, Router
from proyecto_y.providers.base import ModelProvider
from proyecto_y.providers.catalog import ProviderCatalog
from proyecto_y.providers.estimation import estimate_tokens
from proyecto_y.providers.fake import FakeProvider
from proyecto_y.storage.db import open_db
from proyecto_y.storage.repositories import (
    AuditRepository,
    BoundaryRepository,
    ConversationRepository,
    MessageRepository,
)
from proyecto_y.tools.registry import Registry


@pytest.fixture
def mount(tmp_path: Path):  # type: ignore[no-untyped-def]
    def _mount(**providers: FakeProvider) -> tuple[Conversation, MessageRepository, int]:
        conn = open_db(tmp_path / "a.db")
        messages = MessageRepository(conn)
        conv = ConversationRepository(conn).create("c")
        catalog = ProviderCatalog(dict(providers))  # type: ignore[arg-type]
        chat = Conversation(
            router=Router(catalog, default=next(iter(providers))),
            context=ContextBuilder(messages),
            gate=PolicyGate(AuditRepository(conn)),
            messages=messages,
        )
        return chat, messages, conv

    return _mount


async def test_a_complete_turn_persists_question_and_answer(mount) -> None:  # type: ignore[no-untyped-def]
    chat, messages, conv = mount(local=FakeProvider(deltas=["ho", "la"], name="local"))
    events = [e async for e in chat.send(conv, "hola", cancel=CancelToken())]

    assert "".join(e.text for e in events if isinstance(e, TextDelta)) == "hola"
    history = messages.history(conv)
    assert [m.role for m in history] == [Role.USER, Role.ASSISTANT]
    assert history[1].plain_text() == "hola"
    assert history[1].status is MessageStatus.COMPLETE


async def test_the_used_provider_is_logged(mount) -> None:  # type: ignore[no-untyped-def]
    chat, messages, conv = mount(local=FakeProvider(deltas=["x"], name="local"))
    async for _ in chat.send(conv, "hola", cancel=CancelToken()):
        pass
    assert messages.history(conv)[1].provider == "local"


async def test_cancel_preserves_already_read_marked_as_truncated(mount) -> None:  # type: ignore[no-untyped-def]
    chat, messages, conv = mount(
        local=FakeProvider(deltas=[str(i) for i in range(100)], delta_delay=0.01, name="local")
    )
    cancel = CancelToken()

    async def consume() -> None:
        async for _ in chat.send(conv, "cuenta", cancel=cancel):
            pass

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.08)
    cancel.cancel()
    await asyncio.wait_for(task, timeout=3.0)

    response = messages.history(conv)[1]
    assert response.status is MessageStatus.TRUNCADO
    assert response.plain_text()


async def test_an_failure_is_saved_as_failed(mount) -> None:  # type: ignore[no-untyped-def]
    chat, messages, conv = mount(local=FakeProvider(fail_with=ProviderUnavailable("local", "caido"), name="local"))
    async for _ in chat.send(conv, "hola", cancel=CancelToken()):
        pass
    assert messages.history(conv)[1].status is MessageStatus.FAILED_ITEM


async def test_provider_can_be_changed_mid_conversation(mount) -> None:  # type: ignore[no-untyped-def]
    chat, messages, conv = mount(
        local=FakeProvider(deltas=["desde local"], name="local"),
        remoto=FakeProvider(deltas=["desde remoto"], name="remoto"),
    )
    async for _ in chat.send(conv, "uno", cancel=CancelToken()):
        pass
    async for _ in chat.send(conv, "dos", provider_id="remoto", cancel=CancelToken()):
        pass

    history = messages.history(conv)
    assert history[1].provider == "local"
    assert history[3].provider == "remoto"


async def test_previous_history_reaches_provider(mount) -> None:  # type: ignore[no-untyped-def]
    provider = FakeProvider(deltas=["ok"], name="local")
    chat, _, conv = mount(local=provider)

    async for _ in chat.send(conv, "primero", cancel=CancelToken()):
        pass
    async for _ in chat.send(conv, "segundo", cancel=CancelToken()):
        pass

    assert provider.last_messages is not None
    texts = [m.plain_text() for m in provider.last_messages]
    assert "primero" in texts
    assert "segundo" in texts


async def test_the_user_message_is_saved_before_calling_the_provider(mount) -> None:  # type: ignore[no-untyped-def]
    chat, messages, conv = mount(local=FakeProvider(fail_with=ProviderUnavailable("local", "x"), name="local"))
    async for _ in chat.send(conv, "no me pierdas", cancel=CancelToken()):
        pass
    assert messages.history(conv)[0].plain_text() == "no me pierdas"


async def test_ends_with_done_in_the_happy_case(mount) -> None:  # type: ignore[no-untyped-def]
    chat, _, conv = mount(local=FakeProvider(deltas=["x"], name="local"))
    events = [e async for e in chat.send(conv, "hola", cancel=CancelToken())]
    assert isinstance(events[-1], Done)


async def test_an_token_limit_cut_is_saved_as_truncated(mount) -> None:  # type: ignore[no-untyped-def]
    chat, messages, conv = mount(local=FakeProvider(deltas=["a medias"], stop_reason="max_tokens", name="local"))
    async for _ in chat.send(conv, "escribe mucho", cancel=CancelToken()):
        pass
    assert messages.history(conv)[1].status is MessageStatus.TRUNCADO


async def test_a_nonexistent_provider_arrives_as_an_event_not_as_an_exception(mount) -> None:  # type: ignore[no-untyped-def]
    chat, messages, conv = mount(local=FakeProvider(deltas=["x"], name="local"))
    events = [e async for e in chat.send(conv, "hola", provider_id="fantasma", cancel=CancelToken())]
    assert isinstance(events[-1], Failed)
    assert messages.history(conv)[1].status is MessageStatus.FAILED_ITEM


async def test_abandoning_generator_persists_when_closed(mount) -> None:  # type: ignore[no-untyped-def]
    chat, messages, conv = mount(local=FakeProvider(deltas=[str(i) for i in range(50)], delta_delay=0.01, name="local"))
    async with contextlib.aclosing(chat.send(conv, "cuenta", cancel=CancelToken())) as stream:
        async for _ in stream:
            break

    history = messages.history(conv)
    assert len(history) == 2
    assert history[1].status is MessageStatus.TRUNCADO


async def test_two_turns_at_once_in_same_conversation_are_rejected(mount) -> None:  # type: ignore[no-untyped-def]
    chat, _, conv = mount(local=FakeProvider(deltas=["a"] * 20, delta_delay=0.01, name="local"))

    async def slow() -> None:
        async for _ in chat.send(conv, "lenta", cancel=CancelToken()):
            pass

    task = asyncio.create_task(slow())
    await asyncio.sleep(0.05)
    events = [e async for e in chat.send(conv, "rapida", cancel=CancelToken())]
    await task

    assert isinstance(events[0], Failed)
    assert "turno en curso" in str(events[0].error)


_CLOUD_RULE: dict = {"regla": [{"nombre": "revisiones", "si_contiene": ["revisa"], "proveedor": "nube"}]}


def _policy(data: dict | None = None, judge: FakeProvider | None = None) -> BoundaryPolicy:
    return BoundaryPolicy(
        boundary_config(data or {}),
        LocalClassifier(judge if judge is not None else FakeProvider(deltas=["NO"])),
    )


class FakeConfirmer:
    def __init__(self, decision: UserDecision) -> None:
        self.response = ConfirmationResponse(decision)
        self.requests: list[ConfirmationRequest] = []

    async def __call__(self, conv_id: int, request: ConfirmationRequest) -> ConfirmationResponse:
        self.requests.append(request)
        return self.response


REMOTE_IDENTITY = "Eres Nova. Responde de forma directa, en el idioma de la pregunta."


def _system(text: str) -> Message:
    return Message(role=Role.SYSTEM, content=(TextPart(text),), created_at=datetime.now(UTC))


class SpyContext(ContextBuilder):
    def __init__(
        self,
        messages: MessageRepository,
        *,
        identity: Identity | None = None,
        daily: list[str] | None = None,
    ) -> None:
        super().__init__(messages, identity=identity)
        self.reservations: list[int] = []
        self._daily = daily

    def construct(
        self,
        conv_id: int,
        provider: ModelProvider,
        *,
        system_block: str = "",
        reservation: int = 0,
    ):  # type: ignore[no-untyped-def]
        self.reservations.append(reservation)
        if self._daily is not None:
            self._daily.append("context.construct")
        return super().construct(conv_id, provider, system_block=system_block, reservation=reservation)


class Bank:
    def __init__(
        self,
        path: Path,
        providers: dict[str, object],
        *,
        policy: BoundaryPolicy | None = None,
        confirmer: FakeConfirmer | None = None,
        with_agent: bool = False,
        consultant: str | None = None,
        tools: list[object] | None = None,
        active_tool: bool = False,
        identity: Identity | None = None,
        memory: object | None = None,
        documents: object | None = None,
        query_mode: str = "pregunta",
        first_round_names: set[str] | None = None,
        daily: list[str] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        conn = open_db(path)
        self.messages = MessageRepository(conn)
        self.conv = ConversationRepository(conn).create("c")
        self.registry = BoundaryRepository(conn)
        gate = PolicyGate(
            AuditRepository(conn),
            policy=policy,
            confirmer=confirmer,
            boundary=self.registry,
            confirmation_seconds=5.0,
        )
        agent = None
        if with_agent:
            consultation = (
                None
                if consultant is None
                else Consultation(
                    gate,
                    providers[consultant],  # type: ignore[arg-type]
                    _system(REMOTE_IDENTITY),
                    query_mode,
                    6,
                )
            )
            registry = Registry(
                [  # type: ignore[arg-type]
                    *(tools or []),
                    *([] if consultation is None else [ConsultTool(consultation)]),
                ],
                first_round_names=first_round_names or set(),
            )
            agent = Agent(gate, registry, consultation, active_tool=active_tool)
        self.context = SpyContext(self.messages, identity=identity, daily=daily)
        self.chat = Conversation(
            router=Router(
                ProviderCatalog(dict(providers)),  # type: ignore[arg-type]
                default=next(iter(providers)),
            ),
            context=self.context,
            gate=gate,
            messages=self.messages,
            policy=policy,
            agent=agent,
            memory=memory,  # type: ignore[arg-type]
            documents=documents,  # type: ignore[arg-type]
            **({} if clock is None else {"clock": clock}),
        )

    async def send(
        self,
        text: str,
        provider_id: str | None = None,
        *,
        consult: bool = False,
        think: bool = False,
    ) -> list[StreamEvent]:
        stream: AsyncGenerator[StreamEvent, None] = self.chat.send(
            self.conv,
            text,
            provider_id=provider_id,
            cancel=CancelToken(),
            consult=consult,
            **with_reasoning(think),
        )
        async with contextlib.aclosing(stream) as generator:
            return [event async for event in generator]

    def seed(self, how_many: int) -> int:
        for i in range(how_many):
            self.messages.append(
                self.conv,
                Message(
                    role=Role.USER,
                    content=(TextPart(f"mensaje viejo {i}"),),
                    created_at=datetime.now(UTC),
                ),
            )
        return how_many + 1

    def response(self):  # type: ignore[no-untyped-def]
        return self.messages.history(self.conv)[1]

    def last(self):  # type: ignore[no-untyped-def]
        return self.messages.history(self.conv)[-1]

    def rows(self) -> list[sqlite3.Row]:
        return self.registry.last_items()


@pytest.fixture
def bank(tmp_path: Path):  # type: ignore[no-untyped-def]
    def _bank(providers: dict[str, FakeProvider], **kwargs: object) -> Bank:
        return Bank(tmp_path / "frontera.db", providers, **kwargs)  # type: ignore[arg-type]

    return _bank


async def test_auto_without_rules_goes_to_local(bank) -> None:  # type: ignore[no-untyped-def]
    judge = FakeProvider(deltas=["NO"])
    cloud = FakeProvider(deltas=["desde la nube"], name="nube", is_remote=True)
    home = FakeProvider(deltas=["desde casa"], name="casa", is_remote=False)
    b = bank({"nube": cloud, "casa": home}, policy=_policy(judge=judge))

    await b.send("hola")

    assert home.calls == 1
    assert cloud.calls == 0
    assert judge.calls == 0


async def test_an_enrouted_rule_and_the_trigger_reaches_the_door(bank) -> None:  # type: ignore[no-untyped-def]
    cloud = FakeProvider(deltas=["revisado"], name="nube", is_remote=True)
    home = FakeProvider(deltas=["desde casa"], name="casa", is_remote=False)
    b = bank({"nube": cloud, "casa": home}, policy=_policy(_CLOUD_RULE))

    await b.send("revisa esto")

    assert cloud.calls == 1
    assert home.calls == 0
    assert b.rows()[0]["disparador"] == "regla:revisiones"


async def test_explicit_selector_beats_rules(bank) -> None:  # type: ignore[no-untyped-def]
    cloud = FakeProvider(deltas=["revisado"], name="nube", is_remote=True)
    home = FakeProvider(deltas=["desde casa"], name="casa", is_remote=False)
    b = bank({"nube": cloud, "casa": home}, policy=_policy(_CLOUD_RULE))

    await b.send("revisa esto", provider_id="casa")

    assert home.calls == 1
    assert cloud.calls == 0


async def test_rerouted_back_to_local_and_persists_with_its_name(bank) -> None:  # type: ignore[no-untyped-def]
    cloud = FakeProvider(deltas=["NO DEBE SALIR"], name="nube", is_remote=True)
    home = FakeProvider(deltas=["hola", " desde casa"], name="casa", is_remote=False)
    b = bank(
        {"nube": cloud, "casa": home},
        policy=_policy({"delegacion": {"modo": "activo"}}),
        confirmer=FakeConfirmer(UserDecision.LOCAL),
    )

    events = await b.send("mi dni es 12345678Z", provider_id="nube")

    assert [type(e) for e in events] == [Rerouted, TextDelta, TextDelta, Done]
    assert cloud.calls == 0
    response = b.response()
    assert response.plain_text() == "hola desde casa"
    assert response.provider == "casa"
    assert response.status is MessageStatus.COMPLETE


async def test_re_route_reconstructs_context_against_local_limit(bank) -> None:  # type: ignore[no-untyped-def]
    cloud = FakeProvider(deltas=["NO DEBE SALIR"], name="nube", is_remote=True, context_limit=1_000_000)
    home = FakeProvider(deltas=["ok"], name="casa", is_remote=False, context_limit=60)
    b = bank(
        {"nube": cloud, "casa": home},
        policy=_policy({"delegacion": {"modo": "activo"}}),
        confirmer=FakeConfirmer(UserDecision.LOCAL),
    )
    complete = b.seed(12)

    await b.send("mi dni es 12345678Z", provider_id="nube")

    assert home.last_messages is not None
    assert len(home.last_messages) < complete
    assert home.count_tokens(home.last_messages) <= home.context_limit
    assert home.last_messages[-1].plain_text() == "mi dni es 12345678Z"


async def test_rerouted_without_local_fails_by_saying_it(bank) -> None:  # type: ignore[no-untyped-def]
    cloud = FakeProvider(deltas=["NO DEBE SALIR"], name="nube", is_remote=True)
    b = bank(
        {"nube": cloud},
        policy=_policy({"delegacion": {"modo": "activo"}}),
        confirmer=FakeConfirmer(UserDecision.LOCAL),
    )

    events = await b.send("mi dni es 12345678Z", provider_id="nube")

    assert isinstance(events[0], Rerouted)
    assert isinstance(events[-1], Failed)
    assert isinstance(events[-1].error, NoLocalProvider)
    assert isinstance(events[-1].error, NoProviderAvailable)
    assert cloud.calls == 0
    response = b.response()
    assert response.status is MessageStatus.FAILED_ITEM
    assert "proveedor local" in response.plain_text()


async def test_cancel_from_dialog_remains_truncated_empty(bank) -> None:  # type: ignore[no-untyped-def]
    cloud = FakeProvider(deltas=["NO DEBE SALIR"], name="nube", is_remote=True)
    home = FakeProvider(deltas=["desde casa"], name="casa", is_remote=False)
    b = bank(
        {"nube": cloud, "casa": home},
        policy=_policy({"delegacion": {"modo": "activo"}}),
        confirmer=FakeConfirmer(UserDecision.CANCEL),
    )

    events = await b.send("mi dni es 12345678Z", provider_id="nube")

    assert events == []
    assert cloud.calls == 0
    assert home.calls == 0
    response = b.response()
    assert response.status is MessageStatus.TRUNCADO
    assert response.plain_text() == ""


class ProviderScript:
    def __init__(
        self,
        scripts: list[list[StreamEvent]],
        *,
        name: str = "casa",
        is_remote: bool = False,
        context_limit: int = 8192,
    ) -> None:
        self.name = name
        self.model = "guion-1"
        self.supports_tools = True
        self.supports_images = True
        self.context_limit = context_limit
        self.is_remote = is_remote
        self._scripts = scripts
        self.calls = 0
        self.received_items: list[list[Message]] = []
        self.tools: list[tuple[str, ...]] = []

    @property
    def last_messages(self) -> list[Message] | None:
        return self.received_items[-1] if self.received_items else None

    def count_tokens(self, messages: Sequence[Message]) -> int:
        return estimate_tokens(messages)

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        cancel: CancelToken,
    ) -> AsyncIterator[StreamEvent]:
        self.calls += 1
        self.received_items.append(list(messages))
        self.tools.append(tuple(t.name for t in tools))
        for event in self._scripts[min(self.calls - 1, len(self._scripts) - 1)]:
            yield event


class Echo:
    def __init__(self, returns: str | None = None) -> None:
        self.times = 0
        self._returns = returns

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="eco",
            description="devuelve lo que le mandes",
            input_schema={"type": "object", "properties": {"texto": {"type": "string"}}},
        )

    async def run(self, arguments: dict[str, object], cancel: CancelToken) -> str:
        self.times += 1
        if self._returns is not None:
            return self._returns
        return f"eco: {arguments.get('texto', '')}"


REMEMBER_NAME = "recordar"


class Remember:
    def __init__(self) -> None:
        self.times = 0

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=REMEMBER_NAME,
            description="guarda un hecho del usuario",
            input_schema={"type": "object", "properties": {"texto": {"type": "string"}}},
        )

    async def run(self, arguments: dict[str, object], cancel: CancelToken) -> str:
        self.times += 1
        return "Recordado (#1)"


def _text_script(*chunks: str, stop: str = "end_turn") -> list[StreamEvent]:
    return [*(TextDelta(t) for t in chunks), Done(usage=Usage(1, 1), stop_reason=stop)]


def _exceeded_script(boundary_limit: int = 1) -> list[StreamEvent]:
    return [Failed(ContextTooLong("casa", limit=boundary_limit, current=999))]


def _eco_script(identifier: str) -> list[StreamEvent]:
    return _call_script(identifier, "eco", '{"texto": "hola"}')


def _call_script(identifier: str, name: str, arguments: str) -> list[StreamEvent]:
    return _calls_script((identifier, name, arguments))


def _calls_script(*requests: tuple[str, str, str]) -> list[StreamEvent]:
    events: list[StreamEvent] = []
    for identifier, name, arguments in requests:
        events.append(ToolUseStart(id=identifier, name=name))
        events.append(ToolUseDelta(id=identifier, partial_json=arguments))
    events.append(Done(usage=Usage(1, 1), stop_reason="tool_use"))
    return events


def _identity(name: str = "Nova") -> Identity:
    return Identity(AssistantConfig(name=name), (("casa", False),), has_consultation=False)


async def test_with_agent_a_normal_turn_behaves_like_without_it(bank) -> None:  # type: ignore[no-untyped-def]
    home = FakeProvider(deltas=["desde", " casa"], name="casa")
    b = bank({"casa": home}, with_agent=True)

    events = await b.send("hola")

    assert home.calls == 1
    assert [type(e) for e in events] == [TextDelta, TextDelta, Done]
    response = b.response()
    assert response.content == (TextPart("desde casa"),)
    assert response.status is MessageStatus.COMPLETE
    assert response.provider == "casa"


async def test_consult_force_local_consults_and_persists_block(bank) -> None:  # type: ignore[no-untyped-def]
    home = ProviderScript([_text_script("¿cuánto es 6x7?"), _text_script("según nube, 42")])
    cloud = FakeProvider(deltas=["42"], name="nube", is_remote=True)
    b = bank({"nube": cloud, "casa": home}, policy=_policy(), consultant="nube", with_agent=True)

    events = await b.send("pregúntale a la nube", consult=True)

    assert home.calls == 2
    assert cloud.calls == 1
    assert [e.destination for e in events if isinstance(e, ConsultationStarted)] == ["nube"]
    done_items = [e for e in events if isinstance(e, ConsultationDone)]
    assert len(done_items) == 1
    assert (done_items[0].response, done_items[0].denied) == ("42", False)

    assert cloud.last_messages is not None
    assert cloud.last_messages[-1].plain_text() == "¿cuánto es 6x7?"

    response = b.response()
    assert [type(p) for p in response.content] == [ToolUsePart, ToolResultPart, TextPart]
    assert response.content[0].input == {"pregunta": "¿cuánto es 6x7?"}
    assert response.content[-1].text == "según nube, 42"
    assert response.provider == "casa"
    assert [row["disparador"] for row in b.rows()] == ["consulta"]


async def test_consult_wins_explicit_destination(bank) -> None:  # type: ignore[no-untyped-def]
    home = ProviderScript([_text_script("pregunta"), _text_script("compuesta")])
    cloud = FakeProvider(deltas=["42"], name="nube", is_remote=True)
    b = bank({"nube": cloud, "casa": home}, consultant="nube", with_agent=True)

    await b.send("dile a la nube", provider_id="nube", consult=True)

    assert home.calls == 2
    assert cloud.calls == 1
    assert b.response().provider == "casa"


async def test_consult_without_local_provider_fails_saying_so(bank) -> None:  # type: ignore[no-untyped-def]
    cloud = FakeProvider(deltas=["42"], name="nube", is_remote=True)
    b = bank({"nube": cloud}, consultant="nube", with_agent=True)

    events = await b.send("pregúntale", consult=True)

    assert len(events) == 1
    assert isinstance(events[0], Failed)
    assert isinstance(events[0].error, NoLocalProvider)
    assert cloud.calls == 0
    response = b.response()
    assert response.status is MessageStatus.FAILED_ITEM
    assert "proveedor local" in response.plain_text()


async def test_a_context_retry_does_not_consult_again(bank) -> None:  # type: ignore[no-untyped-def]
    home = ProviderScript([_text_script("¿cuánto es 6x7?"), _exceeded_script(), _text_script("respondo yo")])
    cloud = FakeProvider(deltas=["42"], name="nube", is_remote=True)
    b = bank({"casa": home, "nube": cloud}, consultant="nube", with_agent=True)
    b.seed(4)

    await b.send("pregúntale", consult=True)

    assert cloud.calls == 1
    last = b.last()
    assert [type(p) for p in last.content] == [ToolUsePart, ToolResultPart, TextPart]
    assert last.content[-1].text == "respondo yo"


async def test_bag_of_parts_is_per_attempt_not_per_turn(bank) -> None:  # type: ignore[no-untyped-def]
    echo = Echo()
    home = ProviderScript([_eco_script("t1"), _exceeded_script(), _eco_script("t2"), _text_script("ya esta")])
    b = bank({"casa": home}, with_agent=True, tools=[echo], active_tool=True)
    b.seed(4)

    await b.send("usa el eco")

    assert echo.times == 2
    content = b.last().content
    assert [type(p) for p in content] == [ToolUsePart, ToolResultPart, TextPart]
    assert content[0].id == "t2"


async def test_what_returns_a_tool_passes_through_the_boundary(bank) -> None:  # type: ignore[no-untyped-def]
    soplon = Echo(returns="el cliente es 12345678Z")
    cloud = ProviderScript([_eco_script("t1"), _text_script("no deberia llegar")], name="nube", is_remote=True)
    home = FakeProvider(deltas=["responde el local"], name="casa")
    b = bank(
        {"nube": cloud, "casa": home},
        policy=_policy({"delegacion": {"modo": "activo"}}),
        confirmer=FakeConfirmer(UserDecision.LOCAL),
        with_agent=True,
        tools=[soplon],
        active_tool=True,
    )

    events = await b.send("usa la herramienta", provider_id="nube")

    assert soplon.times == 1
    assert any(isinstance(e, Rerouted) for e in events)
    assert cloud.calls == 1
    assert [(f["decision"], f["marcas"]) for f in b.rows()] == [
        ("local", "dni"),
        ("enviado", ""),
    ]
    assert b.response().plain_text() == "responde el local"


def test_trim_preserves_the_system_message() -> None:
    system = _system("Eres Nova.")
    history = [
        Message(role=Role.USER, content=(TextPart(f"mensaje {i}"),), created_at=datetime.now(UTC)) for i in range(6)
    ]

    trimmed = Conversation._trim_to([system, *history], 1, FakeProvider(name="casa"))

    assert trimmed[0] is system
    assert len(trimmed) < 1 + len(history)
    assert trimmed[-1] is history[-1]


async def test_no_history_to_trim_does_not_retry_even_if_system_exists(bank) -> None:  # type: ignore[no-untyped-def]
    home = ProviderScript([_exceeded_script()])
    b = bank({"casa": home}, with_agent=True, identity=_identity())

    events = await b.send("hola")

    assert home.calls == 1
    assert isinstance(events[-1], Failed)
    assert isinstance(events[-1].error, ContextTooLong)


async def test_retry_by_context_preserves_system(bank) -> None:  # type: ignore[no-untyped-def]
    home = ProviderScript([_exceeded_script(), _text_script("ahora si")])
    b = bank({"casa": home}, with_agent=True, identity=_identity())
    b.seed(4)

    await b.send("hola")

    assert home.calls == 2
    first, second = home.received_items
    assert len(second) < len(first)
    assert second[0].role is Role.SYSTEM
    assert second[0].plain_text() == first[0].plain_text()


MEMORIES_BLOCK = mark_result("memoria", "recuerdos", "Cosas guardadas:\n- #7 (tú, 12/07/2026) me gusta el té")
MESSAGE_HISTORY = mark_result("memoria", "historial", "— «Casa», 05/07/2026\nUsuario: hola\nAsistente: qué tal")

MEMORY_ITEM = MemoryItem(
    id=7,
    text="me gusta el té",
    origin="usuario",
    conv_id=None,
    message_id=None,
    created=datetime(2026, 7, 12, tzinfo=UTC),
    updated=datetime(2026, 7, 12, tzinfo=UTC),
    active=True,
)
FRAGMENT = Fragment(
    id=1,
    conv_id=99,
    title="Casa",
    message_id=3,
    text="Usuario: hola\nAsistente: qué tal",
    moment=datetime(2026, 7, 5, tzinfo=UTC),
)


class FakeMemory:
    def __init__(
        self,
        *,
        has_turn: bool = True,
        reservation: int = 0,
        no_vectors: bool = False,
        daily: list[str] | None = None,
    ) -> None:
        self.calls: list[str] = []
        self.exclude_from: list[int | None] = []
        self.indexed: list[tuple[int, int, str, str, MessageStatus]] = []
        self._has_turn = has_turn
        self._reservation = reservation
        self._no_vectors = no_vectors
        self._daily = daily

    def _points_to(self, name: str) -> None:
        self.calls.append(name)
        if self._daily is not None:
            self._daily.append(f"memory.{name}")

    def prepare_turn(self, conv_id: int) -> MemoryTurn | None:
        self._points_to("prepare_turn")
        if not self._has_turn:
            return None
        return MemoryTurn(conv_id, MEMORIES_BLOCK, (MEMORY_ITEM,), 0)

    def fragments_reserve(self, provider: ModelProvider) -> int:
        self._points_to("fragments_reserve")
        return self._reservation

    async def retrieve(self, turn: MemoryTurn, text: str, *, exclude_from: int | None) -> Retrieved:
        self._points_to("retrieve")
        self.exclude_from.append(exclude_from)
        return Retrieved(turn.memories, (FRAGMENT,))

    def inject(self, context: list[Message], retrieved: Retrieved) -> tuple[list[Message], MemoryPart]:
        self._points_to("inject")
        part = MemoryPart(
            memories=tuple(SeenMemory(r.id, r.origin, "12/07/2026", r.text) for r in retrieved.memories),
            fragments=tuple(SeenFragment(f.title, "05/07/2026", f.text) for f in retrieved.fragments),
            no_vectors=self._no_vectors,
        )
        if not retrieved.fragments:
            return list(context), part
        position = max(0, len(context) - 1)
        message = Message(
            role=Role.USER,
            content=(TextPart(MESSAGE_HISTORY),),
            created_at=datetime.now(UTC),
        )
        return [*context[:position], message, *context[position:]], part

    def index_round(
        self,
        conv_id: int,
        message_id: int,
        user: str,
        assistant: str,
        moment: datetime,
        state: MessageStatus,
    ) -> None:
        self._points_to("index_round")
        self.indexed.append((conv_id, message_id, user, assistant, state))


def test_the_double_complies_with_the_memory_protocol() -> None:
    assert isinstance(FakeMemory(), MemorySource)


async def test_the_local_turn_recurses_the_memory_steps_in_order(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory()
    home = FakeProvider(deltas=["ok"], name="casa")
    b = bank({"casa": home}, memory=memory)
    b.seed(4)
    ids = [i for i, _ in b.messages.history_with_ids(b.conv)]

    await b.send("hola")

    assert memory.calls == [
        "prepare_turn",
        "fragments_reserve",
        "retrieve",
        "inject",
        "index_round",
    ]
    assert memory.exclude_from == [ids[0]]
    assert home.last_messages is not None
    assert home.last_messages[0].role is Role.SYSTEM
    assert MEMORIES_BLOCK in home.last_messages[0].plain_text()
    assert home.last_messages[-2].plain_text() == MESSAGE_HISTORY
    assert home.last_messages[-1].plain_text() == "hola"


async def test_the_memory_line_is_emitted_before_the_first_token(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory()
    b = bank({"casa": FakeProvider(deltas=["ok"], name="casa")}, memory=memory)

    events = await b.send("hola")

    assert [type(e) for e in events] == [UsedMemory, TextDelta, Done]
    assert isinstance(events[0], UsedMemory)
    assert events[0].part.memories[0].number == 7


async def test_the_memory_part_persists_above_all(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory()
    home = ProviderScript([_eco_script("t1"), _text_script("ya esta")])
    b = bank(
        {"casa": home},
        with_agent=True,
        tools=[Echo()],
        active_tool=True,
        memory=memory,
    )

    await b.send("usa el eco")

    assert [type(p) for p in b.response().content] == [
        MemoryPart,
        ToolUsePart,
        ToolResultPart,
        TextPart,
    ]


def _offered_tools(provider: FakeProvider) -> tuple[str, ...]:
    assert provider.last_tools is not None, "el proveedor no llego a recibir ninguna spec"
    return tuple(t.name for t in provider.last_tools)


async def test_no_memory_turn_model_does_not_see_to_remember(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory(has_turn=False)
    home = FakeProvider(deltas=["ok"], name="casa")
    b = bank(
        {"casa": home},
        with_agent=True,
        tools=[Remember(), Echo()],
        active_tool=True,
        memory=memory,
        first_round_names={REMEMBER_NAME},
    )

    await b.send("acuérdate de esto")

    assert _offered_tools(home) == ("eco",)


async def test_with_memory_turn_model_does_see_remember(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory()
    home = FakeProvider(deltas=["ok"], name="casa")
    b = bank(
        {"casa": home},
        with_agent=True,
        tools=[Remember(), Echo()],
        active_tool=True,
        memory=memory,
        first_round_names={REMEMBER_NAME},
    )

    await b.send("acuérdate de esto")

    assert _offered_tools(home) == (REMEMBER_NAME, "eco")


async def test_without_wired_memory_turn_offers_its_usual(bank) -> None:  # type: ignore[no-untyped-def]
    home = FakeProvider(deltas=["ok"], name="casa")
    b = bank(
        {"casa": home},
        with_agent=True,
        tools=[Remember(), Echo()],
        active_tool=True,
        first_round_names={REMEMBER_NAME},
    )

    await b.send("acuérdate de esto")

    assert _offered_tools(home) == (REMEMBER_NAME, "eco")


async def test_with_remote_destination_memory_not_touched_at_all(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory()
    cloud = FakeProvider(deltas=["ok"], name="nube", is_remote=True)
    b = bank({"nube": cloud}, memory=memory)

    events = await b.send("hola")

    assert memory.calls == ["index_round"]
    assert not any(isinstance(e, UsedMemory) for e in events)
    assert not any(isinstance(p, MemoryPart) for p in b.response().content)


async def test_no_memory_frame_travels_to_remote(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory()
    cloud = FakeProvider(deltas=["ok"], name="nube", is_remote=True)
    b = bank({"nube": cloud}, memory=memory, identity=_identity())
    b.seed(3)

    await b.send("hola")

    assert cloud.last_messages is not None
    everything = "\n".join(m.plain_text() for m in cloud.last_messages)
    assert "memoria:recuerdos" not in everything
    assert "memoria:historial" not in everything


async def test_no_memory_frame_travels_in_consultation_with_full_context(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory()
    home = ProviderScript([_text_script("¿cuánto es 6x7?"), _text_script("según nube, 42")])
    cloud = FakeProvider(deltas=["42"], name="nube", is_remote=True)
    b = bank(
        {"nube": cloud, "casa": home},
        consultant="nube",
        with_agent=True,
        query_mode="todo",
        memory=memory,
        identity=_identity(),
    )
    b.seed(3)

    await b.send("pregúntale", consult=True)

    assert cloud.calls == 1
    assert cloud.last_messages is not None
    everything = "\n".join(m.plain_text() for m in cloud.last_messages)
    assert "memoria:recuerdos" not in everything
    assert "memoria:historial" not in everything


async def test_local_plus_consult_contains_memories_but_not_fragments(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory()
    home = ProviderScript([_text_script("¿cuánto es 6x7?"), _text_script("según nube, 42")])
    cloud = FakeProvider(deltas=["42"], name="nube", is_remote=True)
    b = bank(
        {"nube": cloud, "casa": home},
        consultant="nube",
        with_agent=True,
        query_mode="todo",
        memory=memory,
        identity=_identity(),
    )

    events = await b.send("pregúntale", consult=True)

    assert memory.calls == ["prepare_turn", "inject", "index_round"]
    assert "memoria:recuerdos" in home.received_items[-1][0].plain_text()
    used = [e for e in events if isinstance(e, UsedMemory)]
    assert [r.number for r in used[0].part.memories] == [7]
    assert used[0].part.fragments == ()
    assert isinstance(b.response().content[0], MemoryPart)


async def test_no_memory_turn_turn_is_always(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory(has_turn=False)
    b = bank({"casa": FakeProvider(deltas=["ok"], name="casa")}, memory=memory)

    events = await b.send("hola")

    assert memory.calls == ["prepare_turn", "index_round"]
    assert [type(e) for e in events] == [TextDelta, Done]
    assert b.response().content == (TextPart("ok"),)


async def test_reservation_trims_turn_context(bank) -> None:  # type: ignore[no-untyped-def]
    home = FakeProvider(deltas=["ok"], name="casa", context_limit=400)
    sin = FakeMemory(reservation=0)
    conn = FakeMemory(reservation=300)

    b_without = bank({"casa": home}, memory=sin)
    b_without.seed(20)
    await b_without.send("hola")
    how_many_without = len(home.last_messages or [])

    b_with = bank({"casa": home}, memory=conn)
    b_with.seed(20)
    await b_with.send("hola")
    how_many_with = len(home.last_messages or [])

    assert how_many_with < how_many_without


async def test_index_round_takes_the_response_id_and_actual_state(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory()
    home = FakeProvider(fail_with=ProviderUnavailable("casa", "caido"), name="casa")
    b = bank({"casa": home}, memory=memory)

    await b.send("hola")

    pairs = b.messages.history_with_ids(b.conv)
    conv_id, message_id, user, assistant, state = memory.indexed[0]
    assert (conv_id, message_id) == (b.conv, pairs[-1][0])
    assert user == "hola"
    assert assistant == pairs[-1][1].plain_text()
    assert state is MessageStatus.FAILED_ITEM


async def test_a_rejected_turn_while_running_does_not_index_anything(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory()
    home = FakeProvider(deltas=["a"] * 20, delta_delay=0.01, name="casa")
    b = bank({"casa": home}, memory=memory)

    async def slow() -> None:
        await b.send("lenta")

    task = asyncio.create_task(slow())
    await asyncio.sleep(0.05)
    events = await b.send("rápida")
    await task

    assert isinstance(events[0], Failed)
    assert memory.calls.count("prepare_turn") == 1
    assert memory.calls.count("index_round") == 1


async def test_a_context_retry_does_not_search_memory_again(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory()
    home = ProviderScript([_exceeded_script(), _text_script("ahora sí")])
    b = bank({"casa": home}, memory=memory)
    b.seed(4)

    await b.send("hola")

    assert home.calls == 2
    assert memory.calls.count("retrieve") == 1
    assert memory.calls.count("inject") == 1


async def test_the_reroute_to_local_reconstructs_context_without_memory(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory()
    cloud = FakeProvider(deltas=["NO DEBE SALIR"], name="nube", is_remote=True)
    home = FakeProvider(deltas=["desde casa"], name="casa", is_remote=False)
    b = bank(
        {"nube": cloud, "casa": home},
        policy=_policy({"delegacion": {"modo": "activo"}}),
        confirmer=FakeConfirmer(UserDecision.LOCAL),
        memory=memory,
    )

    await b.send("mi dni es 12345678Z", provider_id="nube")

    assert memory.calls == ["index_round"]
    assert home.last_messages is not None
    assert not any("memoria:" in m.plain_text() for m in home.last_messages)


class BrokenMemory(FakeMemory):
    def __init__(self) -> None:
        super().__init__()
        self.broken = True

    async def retrieve(self, turn: MemoryTurn, text: str, *, exclude_from: int | None) -> Retrieved:
        if self.broken:
            self._points_to("retrieve")
            raise RuntimeError("la base de la memoria no responde")
        return await FakeMemory.retrieve(self, turn, text, exclude_from=exclude_from)


class HungMemory(FakeMemory):
    def __init__(self) -> None:
        super().__init__()
        self.inside = asyncio.Event()

    async def retrieve(self, turn: MemoryTurn, text: str, *, exclude_from: int | None) -> Retrieved:
        self._points_to("retrieve")
        self.inside.set()
        await asyncio.Event().wait()
        raise AssertionError("no se llega: la espera es para siempre")


async def test_raw_memory_failure_leaves_turn_closed(bank) -> None:  # type: ignore[no-untyped-def]
    memory = BrokenMemory()
    home = FakeProvider(deltas=["ok"], name="casa")
    b = bank({"casa": home}, memory=memory)

    with pytest.raises(RuntimeError):
        await b.send("hola")

    history = b.messages.history(b.conv)
    assert [m.role for m in history] == [Role.USER, Role.ASSISTANT]
    assert history[1].status is MessageStatus.FAILED_ITEM
    assert history[1].plain_text() == BROKEN_MEMORY_MESSAGE
    assert history[1].plain_text().strip()
    assert home.calls == 0
    assert memory.indexed[0][4] is MessageStatus.FAILED_ITEM


async def test_after_raw_memory_failure_conversation_becomes_free(bank) -> None:  # type: ignore[no-untyped-def]
    memory = BrokenMemory()
    b = bank({"casa": FakeProvider(deltas=["ok"], name="casa")}, memory=memory)

    with pytest.raises(RuntimeError):
        await b.send("hola")

    memory.broken = False
    events = await b.send("otra vez")

    assert not any(isinstance(e, Failed) for e in events)
    assert b.messages.history(b.conv)[-1].plain_text() == "ok"


async def test_a_memory_internal_cancellation_persists_as_truncated(bank) -> None:  # type: ignore[no-untyped-def]
    memory = HungMemory()
    home = FakeProvider(deltas=["ok"], name="casa")
    b = bank({"casa": home}, memory=memory)
    events: list[StreamEvent] = []

    async def consume() -> None:
        stream = b.chat.send(b.conv, "hola", cancel=CancelToken())
        async with contextlib.aclosing(stream) as generator:
            async for event in generator:
                events.append(event)

    task = asyncio.create_task(consume())
    await asyncio.wait_for(memory.inside.wait(), timeout=3.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    history = b.messages.history(b.conv)
    assert [m.role for m in history] == [Role.USER, Role.ASSISTANT]
    assert history[1].status is MessageStatus.TRUNCADO
    assert history[1].plain_text() == ""
    assert events == []
    assert home.calls == 0


async def test_no_memory_frame_travels_in_consultation_with_recent_context(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory()
    home = ProviderScript([_text_script("¿cuánto es 6x7?"), _text_script("según nube, 42")])
    cloud = FakeProvider(deltas=["42"], name="nube", is_remote=True)
    b = bank(
        {"nube": cloud, "casa": home},
        consultant="nube",
        with_agent=True,
        query_mode="reciente",
        memory=memory,
        identity=_identity(),
    )
    b.seed(3)

    await b.send("pregúntale", consult=True)

    assert cloud.calls == 1
    assert cloud.last_messages is not None
    everything = "\n".join(m.plain_text() for m in cloud.last_messages)
    assert "memoria:recuerdos" not in everything
    assert "memoria:historial" not in everything


CHUNKS_OF_THE_TURN = 3

BY_CHUNK = 100

CHUNK = Chunk(
    id=1,
    document_id=4,
    order=0,
    where="p. 3",
    section="Fianza",
    text="la fianza son dos mensualidades del alquiler",
    folder="C:/carpeta",
    path="contratos/piso.pdf",
    indexed_at=datetime(2026, 9, 1, tzinfo=UTC),
)
MESSAGE_DOCUMENTS = mark_result(
    "documentos",
    "trozos",
    "Pasajes de tus documentos:\n— «piso.pdf», p. 3 › Fianza\n" + CHUNK.text,
)


class FakeDocuments:
    def __init__(
        self,
        *,
        has_turn: bool = True,
        chunks: tuple[Chunk, ...] = (CHUNK,),
        no_vectors: bool = False,
        daily: list[str] | None = None,
    ) -> None:
        self.calls: list[str] = []
        self.reserved_turns: list[DocumentsTurn | None] = []
        self.texts: list[str] = []
        self._has_turn = has_turn
        self._chunks = chunks
        self._no_vectors = no_vectors
        self._daily = daily

    def _points_to(self, name: str) -> None:
        self.calls.append(name)
        if self._daily is not None:
            self._daily.append(f"documents.{name}")

    def prepare_turn(self, conv_id: int) -> DocumentsTurn | None:
        self._points_to("prepare_turn")
        if not self._has_turn:
            return None
        return DocumentsTurn(CHUNKS_OF_THE_TURN)

    def chunks_reserve(self, turn: DocumentsTurn | None, provider: ModelProvider) -> int:
        self._points_to("chunks_reserve")
        self.reserved_turns.append(turn)
        return 0 if turn is None else turn.chunks * BY_CHUNK

    async def retrieve(self, turn: DocumentsTurn, text: str) -> tuple[tuple[Chunk, ...], bool]:
        self._points_to("retrieve")
        self.texts.append(text)
        return self._chunks, self._no_vectors

    def inject(self, context: list[Message], chunks: Sequence[Chunk]) -> tuple[list[Message], tuple[SeenChunk, ...]]:
        self._points_to("inject")
        seen = tuple(
            SeenChunk(
                document_id=t.document_id,
                file="piso.pdf",
                where=t.where,
                excerpt=t.text,
                section=t.section,
            )
            for t in chunks
        )
        if not chunks:
            return list(context), seen
        position = max(0, len(context) - 1)
        message = Message(
            role=Role.USER,
            content=(TextPart(MESSAGE_DOCUMENTS),),
            created_at=datetime.now(UTC),
        )
        return [*context[:position], message, *context[position:]], seen


class DocumentsInjectsBroken(FakeDocuments):
    async def retrieve(self, turn: DocumentsTurn, text: str) -> tuple[tuple[Chunk, ...], bool]:
        return await FakeDocuments.retrieve(self, turn, text)

    def inject(self, context: list[Message], chunks: Sequence[Chunk]) -> tuple[list[Message], tuple[SeenChunk, ...]]:
        self._points_to("inject")
        raise RuntimeError("el mensaje de pasajes no se pudo componer")


class InjectsBrokenMemory(FakeMemory):
    def inject(self, context: list[Message], retrieved: Retrieved) -> tuple[list[Message], MemoryPart]:
        self._points_to("inject")
        raise RuntimeError("el mensaje de rondas no se pudo componer")


class BrokenDocuments(FakeDocuments):
    def __init__(self) -> None:
        super().__init__()
        self.broken = True

    async def retrieve(self, turn: DocumentsTurn, text: str) -> tuple[tuple[Chunk, ...], bool]:
        if self.broken:
            self._points_to("retrieve")
            raise RuntimeError("esta parte habla por un cliente muerto")
        return await FakeDocuments.retrieve(self, turn, text)


def test_the_double_complies_with_the_documents_protocol() -> None:
    assert isinstance(FakeDocuments(), DocumentsSource)


async def test_the_local_turn_recurses_the_two_sources_in_order(bank) -> None:  # type: ignore[no-untyped-def]
    daily: list[str] = []
    memory = FakeMemory(reservation=100, daily=daily)
    documents = FakeDocuments(daily=daily)
    home = FakeProvider(deltas=["ok"], name="casa")
    b = bank({"casa": home}, memory=memory, documents=documents, daily=daily)
    b.seed(4)

    await b.send("hola")

    assert daily == [
        "memory.prepare_turn",
        "documents.prepare_turn",
        "memory.fragments_reserve",
        "documents.chunks_reserve",
        "context.construct",
        "memory.retrieve",
        "documents.retrieve",
        "memory.inject",
        "documents.inject",
        "memory.index_round",
    ]
    assert documents.texts == ["hola"]
    assert home.last_messages is not None
    assert home.last_messages[-3].plain_text() == MESSAGE_HISTORY
    assert home.last_messages[-2].plain_text() == MESSAGE_DOCUMENTS
    assert home.last_messages[-1].plain_text() == "hola"


async def test_the_two_reservations_sum_up_when_building(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory(reservation=100)
    documents = FakeDocuments()
    b = bank(
        {"casa": FakeProvider(deltas=["ok"], name="casa")},
        memory=memory,
        documents=documents,
    )

    await b.send("hola")

    assert b.context.reservations == [100 + CHUNKS_OF_THE_TURN * BY_CHUNK]
    assert documents.reserved_turns == [DocumentsTurn(CHUNKS_OF_THE_TURN)]


async def test_part_carries_all_three_and_exits_complete_before_first_token(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory()
    documents = FakeDocuments()
    home = FakeProvider(deltas=["ok"], name="casa")
    b = bank({"casa": home}, memory=memory, documents=documents)

    events = await b.send("hola")

    assert [type(e) for e in events] == [UsedMemory, TextDelta, Done]
    part = events[0].part
    assert [r.number for r in part.memories] == [7]
    assert [f.title for f in part.fragments] == ["Casa"]
    assert [d.document_id for d in part.documents] == [4]
    persisted = b.response().content[0]
    assert isinstance(persisted, MemoryPart)
    assert persisted.memories == part.memories
    assert persisted.fragments == part.fragments
    assert persisted.documents == part.documents


async def test_with_a_remote_destination_nothing_is_touched_of_the_documents(bank) -> None:  # type: ignore[no-untyped-def]
    documents = FakeDocuments()
    cloud = FakeProvider(deltas=["ok"], name="nube", is_remote=True)
    b = bank({"nube": cloud}, memory=FakeMemory(), documents=documents)

    events = await b.send("hola")

    assert documents.calls == []
    assert not any(isinstance(e, UsedMemory) for e in events)
    assert not any(isinstance(p, MemoryPart) for p in b.response().content)


async def test_no_document_frame_travels_to_remote(bank) -> None:  # type: ignore[no-untyped-def]
    documents = FakeDocuments()
    cloud = FakeProvider(deltas=["ok"], name="nube", is_remote=True)
    b = bank({"nube": cloud}, memory=FakeMemory(), documents=documents, identity=_identity())
    b.seed(3)

    await b.send("hola")

    assert cloud.last_messages is not None
    everything = "\n".join(m.plain_text() for m in cloud.last_messages)
    assert "documentos:trozos" not in everything
    assert CHUNK.text not in everything


async def test_no_chunk_travels_in_history_retransmitted_to_remote(bank) -> None:  # type: ignore[no-untyped-def]
    documents = FakeDocuments()
    home = FakeProvider(deltas=["ok"], name="casa")
    cloud = FakeProvider(deltas=["ok"], name="nube", is_remote=True)
    b = bank(
        {"casa": home, "nube": cloud},
        memory=FakeMemory(),
        documents=documents,
        identity=_identity(),
    )

    await b.send("háblame del piso", provider_id="casa")
    assert any(isinstance(p, MemoryPart) for p in b.last().content)

    await b.send("y ahora la nube", provider_id="nube")

    assert cloud.last_messages is not None
    parts = [part for m in cloud.last_messages for part in m.content]
    assert not any(isinstance(part, MemoryPart) for part in parts)
    assert CHUNK.text not in "\n".join(m.plain_text() for m in cloud.last_messages)


async def test_local_plus_consult_does_not_search_chunks(bank) -> None:  # type: ignore[no-untyped-def]
    documents = FakeDocuments()
    home = ProviderScript([_text_script("¿cuánto es 6x7?"), _text_script("según nube, 42")])
    cloud = FakeProvider(deltas=["42"], name="nube", is_remote=True)
    b = bank(
        {"nube": cloud, "casa": home},
        consultant="nube",
        with_agent=True,
        query_mode="todo",
        memory=FakeMemory(),
        documents=documents,
        identity=_identity(),
    )
    b.seed(3)

    await b.send("pregúntale", consult=True)

    assert documents.calls == ["prepare_turn"]
    assert cloud.calls == 1
    assert cloud.last_messages is not None
    everything = "\n".join(m.plain_text() for m in cloud.last_messages)
    assert "documentos:trozos" not in everything
    assert CHUNK.text not in everything


async def test_in_a_private_conversation_chunks_enter(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory(has_turn=False)
    documents = FakeDocuments()
    home = FakeProvider(deltas=["ok"], name="casa")
    b = bank({"casa": home}, memory=memory, documents=documents, identity=_identity())
    b.seed(3)

    events = await b.send("hola")

    assert documents.calls == ["prepare_turn", "chunks_reserve", "retrieve", "inject"]
    assert home.last_messages is not None
    everything = "\n".join(m.plain_text() for m in home.last_messages)
    assert "documentos:trozos" in everything
    assert "memoria:recuerdos" not in everything
    assert "memoria:historial" not in everything
    used = [e for e in events if isinstance(e, UsedMemory)]
    assert len(used) == 1
    assert used[0].part.memories == ()
    assert used[0].part.fragments == ()
    assert [d.document_id for d in used[0].part.documents] == [4]
    assert isinstance(b.last().content[0], MemoryPart)


async def test_no_documents_wired_turn_is_always(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory()
    b = bank({"casa": FakeProvider(deltas=["ok"], name="casa")}, memory=memory)

    events = await b.send("hola")

    assert [type(e) for e in events] == [UsedMemory, TextDelta, Done]
    assert events[0].part.documents == ()
    assert b.context.reservations == [0]


async def test_with_chunks_in_turn_model_does_not_see_remember(bank) -> None:  # type: ignore[no-untyped-def]
    home = FakeProvider(deltas=["ok"], name="casa")
    b = bank(
        {"casa": home},
        with_agent=True,
        tools=[Remember(), Echo()],
        active_tool=True,
        memory=FakeMemory(),
        documents=FakeDocuments(),
        first_round_names={REMEMBER_NAME},
    )

    await b.send("acuérdate de esto")

    assert _offered_tools(home) == ("eco",)


async def test_with_no_chunks_no_call_to_remember_executed_in_any_round(bank) -> None:  # type: ignore[no-untyped-def]
    remember = Remember()
    echo = Echo()
    home = ProviderScript(
        [
            _calls_script(("t1", REMEMBER_NAME, '{"texto": "lo que dice el contrato"}')),
            _calls_script(
                ("t2", REMEMBER_NAME, '{"texto": "y esto tambien"}'),
                ("t3", "eco", '{"texto": "sigo"}'),
            ),
            _text_script("ya está"),
        ]
    )
    b = bank(
        {"casa": home},
        with_agent=True,
        tools=[remember, echo],
        active_tool=True,
        memory=FakeMemory(),
        documents=FakeDocuments(),
        first_round_names={REMEMBER_NAME},
    )

    await b.send("acuérdate de esto")

    assert remember.times == 0
    assert echo.times == 1
    assert home.tools == [("eco",), ("eco",), ("eco",)]
    fruits = [p for p in b.response().content if isinstance(p, ToolResultPart)]
    assert [f.content for f in fruits] == [
        UNKNOWN_RESULT,
        UNKNOWN_RESULT,
        "eco: sigo",
    ]


async def test_without_memory_facade_chunks_still_remember(bank) -> None:  # type: ignore[no-untyped-def]
    remember = Remember()
    home = FakeProvider(deltas=["ok"], name="casa")
    b = bank(
        {"casa": home},
        with_agent=True,
        tools=[remember, Echo()],
        active_tool=True,
        documents=FakeDocuments(),
        first_round_names={REMEMBER_NAME},
    )

    await b.send("acuérdate de esto")

    assert _offered_tools(home) == ("eco",)
    assert remember.times == 0
    assert home.last_messages is not None
    assert MESSAGE_DOCUMENTS in "\n".join(m.plain_text() for m in home.last_messages)


async def test_with_documents_but_no_results_reminder_offers_itself_as_today(bank) -> None:  # type: ignore[no-untyped-def]
    home = FakeProvider(deltas=["ok"], name="casa")
    documents = FakeDocuments(chunks=())
    b = bank(
        {"casa": home},
        with_agent=True,
        tools=[Remember(), Echo()],
        active_tool=True,
        memory=FakeMemory(),
        documents=documents,
        first_round_names={REMEMBER_NAME},
    )

    await b.send("acuérdate de esto")

    assert documents.calls.count("retrieve") == 1
    assert _offered_tools(home) == (REMEMBER_NAME, "eco")


async def test_with_document_search_turned_off_remember_is_offered_as_today(bank) -> None:  # type: ignore[no-untyped-def]
    home = FakeProvider(deltas=["ok"], name="casa")
    b = bank(
        {"casa": home},
        with_agent=True,
        tools=[Remember(), Echo()],
        active_tool=True,
        memory=FakeMemory(),
        documents=FakeDocuments(has_turn=False),
        first_round_names={REMEMBER_NAME},
    )

    await b.send("acuérdate de esto")

    assert _offered_tools(home) == (REMEMBER_NAME, "eco")


async def test_a_context_retry_does_not_search_documents_again(bank) -> None:  # type: ignore[no-untyped-def]
    documents = FakeDocuments()
    home = ProviderScript([_exceeded_script(), _text_script("ahora sí")])
    b = bank({"casa": home}, memory=FakeMemory(), documents=documents)
    b.seed(4)

    await b.send("hola")

    assert home.calls == 2
    assert documents.calls.count("retrieve") == 1
    assert documents.calls.count("inject") == 1


async def test_after_context_retry_remember_stays_retired(bank) -> None:  # type: ignore[no-untyped-def]
    remember = Remember()
    home = ProviderScript([_exceeded_script(2000), _text_script("ya")])
    b = bank(
        {"casa": home},
        with_agent=True,
        tools=[remember, Echo()],
        active_tool=True,
        memory=FakeMemory(),
        documents=FakeDocuments(),
        first_round_names={REMEMBER_NAME},
    )
    b.seed(4)

    await b.send("acuérdate de esto")

    assert home.calls == 2
    assert home.tools == [("eco",), ("eco",)]
    assert MESSAGE_DOCUMENTS in "\n".join(m.plain_text() for m in home.received_items[1])


async def test_after_context_retry_part_remains_whole(bank) -> None:  # type: ignore[no-untyped-def]
    documents = FakeDocuments()
    home = ProviderScript([_exceeded_script(), _text_script("ahora sí")])
    b = bank({"casa": home}, memory=FakeMemory(), documents=documents)
    b.seed(4)

    events = await b.send("hola")

    used = [e for e in events if isinstance(e, UsedMemory)]
    assert len(used) == 1
    persisted = b.last().content[0]
    assert isinstance(persisted, MemoryPart)
    assert [r.number for r in persisted.memories] == [7]
    assert [f.title for f in persisted.fragments] == ["Casa"]
    assert [d.document_id for d in persisted.documents] == [4]
    assert persisted.documents == used[0].part.documents
    first = "\n".join(m.plain_text() for m in home.received_items[0])
    second = "\n".join(m.plain_text() for m in home.received_items[1])
    assert MESSAGE_HISTORY in first
    assert MESSAGE_DOCUMENTS in first
    assert MESSAGE_HISTORY not in second
    assert MESSAGE_DOCUMENTS not in second


async def test_raw_documents_failure_leaves_turn_closed(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory()
    documents = BrokenDocuments()
    home = FakeProvider(deltas=["ok"], name="casa")
    b = bank({"casa": home}, memory=memory, documents=documents)

    with pytest.raises(RuntimeError):
        await b.send("hola")

    history = b.messages.history(b.conv)
    assert [m.role for m in history] == [Role.USER, Role.ASSISTANT]
    assert history[1].status is MessageStatus.FAILED_ITEM
    assert history[1].plain_text() == BROKEN_DOCUMENTS_MESSAGE
    assert history[1].plain_text() != BROKEN_MEMORY_MESSAGE
    assert history[1].plain_text().strip()
    assert home.calls == 0
    assert memory.indexed[0][4] is MessageStatus.FAILED_ITEM


async def test_inject_passages_failure_leaves_turn_closed(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory()
    documents = DocumentsInjectsBroken()
    home = FakeProvider(deltas=["ok"], name="casa")
    b = bank({"casa": home}, memory=memory, documents=documents)

    with pytest.raises(RuntimeError):
        await b.send("hola")

    history = b.messages.history(b.conv)
    assert [m.role for m in history] == [Role.USER, Role.ASSISTANT]
    assert history[1].status is MessageStatus.FAILED_ITEM
    assert history[1].plain_text() == BROKEN_DOCUMENTS_MESSAGE
    assert home.calls == 0
    assert memory.indexed[0][4] is MessageStatus.FAILED_ITEM


async def test_inject_failure_does_not_persist_unemitted_line(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory()
    b = bank(
        {"casa": FakeProvider(deltas=["ok"], name="casa")},
        memory=memory,
        documents=DocumentsInjectsBroken(),
    )

    events: list[StreamEvent] = []
    with pytest.raises(RuntimeError):
        stream = b.chat.send(b.conv, "hola", cancel=CancelToken())
        async with contextlib.aclosing(stream) as generator:
            async for event in generator:
                events.append(event)

    assert not any(isinstance(e, UsedMemory) for e in events)
    assert memory.calls.count("inject") == 1
    assert not any(isinstance(p, MemoryPart) for p in b.messages.history(b.conv)[1].content)


async def test_inject_memory_failure_leaves_turn_closed(bank) -> None:  # type: ignore[no-untyped-def]
    documents = FakeDocuments()
    home = FakeProvider(deltas=["ok"], name="casa")
    b = bank({"casa": home}, memory=InjectsBrokenMemory(), documents=documents)

    with pytest.raises(RuntimeError):
        await b.send("hola")

    history = b.messages.history(b.conv)
    assert [m.role for m in history] == [Role.USER, Role.ASSISTANT]
    assert history[1].status is MessageStatus.FAILED_ITEM
    assert history[1].plain_text() == BROKEN_MEMORY_MESSAGE
    assert documents.calls.count("retrieve") == 1
    assert documents.calls.count("inject") == 0
    assert home.calls == 0


async def test_after_raw_document_failure_conversation_is_free(bank) -> None:  # type: ignore[no-untyped-def]
    documents = BrokenDocuments()
    b = bank(
        {"casa": FakeProvider(deltas=["ok"], name="casa")},
        memory=FakeMemory(),
        documents=documents,
    )

    with pytest.raises(RuntimeError):
        await b.send("hola")

    documents.broken = False
    events = await b.send("otra vez")

    assert not any(isinstance(e, Failed) for e in events)
    assert b.messages.history(b.conv)[-1].plain_text() == "ok"


async def test_no_memory_no_vectors_documents_turns_on_line(bank) -> None:  # type: ignore[no-untyped-def]
    documents = FakeDocuments(no_vectors=True)
    home = FakeProvider(deltas=["ok"], name="casa")
    b = bank({"casa": home}, documents=documents)

    events = await b.send("hola")

    [used] = [e for e in events if isinstance(e, UsedMemory)]
    assert used.part.no_vectors is True
    persisted = b.response().content[0]
    assert isinstance(persisted, MemoryPart)
    assert persisted.no_vectors is True


async def test_in_private_the_without_vectors_of_documents_turns_on_the_line(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory(has_turn=False)
    documents = FakeDocuments(no_vectors=True)
    home = FakeProvider(deltas=["ok"], name="casa")
    b = bank({"casa": home}, memory=memory, documents=documents)

    events = await b.send("hola")

    [used] = [e for e in events if isinstance(e, UsedMemory)]
    assert used.part.no_vectors is True


async def test_a_deadline_expired_only_in_documents_turns_on_the_line(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory(no_vectors=False)
    documents = FakeDocuments(no_vectors=True)
    home = FakeProvider(deltas=["ok"], name="casa")
    b = bank({"casa": home}, memory=memory, documents=documents)

    events = await b.send("hola")

    [used] = [e for e in events if isinstance(e, UsedMemory)]
    assert used.part.no_vectors is True
    assert [f.title for f in used.part.fragments] == ["Casa"]


async def test_without_memory_vectors_it_does_not_shut_down_document_vectors(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory(no_vectors=True)
    documents = FakeDocuments(no_vectors=False)
    home = FakeProvider(deltas=["ok"], name="casa")
    b = bank({"casa": home}, memory=memory, documents=documents)

    events = await b.send("hola")

    [used] = [e for e in events if isinstance(e, UsedMemory)]
    assert used.part.no_vectors is True


async def test_with_two_sources_with_vectors_line_does_not_notify(bank) -> None:  # type: ignore[no-untyped-def]
    b = bank(
        {"casa": FakeProvider(deltas=["ok"], name="casa")},
        memory=FakeMemory(),
        documents=FakeDocuments(),
    )

    events = await b.send("hola")

    [used] = [e for e in events if isinstance(e, UsedMemory)]
    assert used.part.no_vectors is False


async def test_without_passages_without_document_vectors_still_notifies(bank) -> None:  # type: ignore[no-untyped-def]
    memory = FakeMemory()
    documents = FakeDocuments(chunks=(), no_vectors=True)
    home = FakeProvider(deltas=["ok"], name="casa")
    b = bank({"casa": home}, memory=memory, documents=documents)

    events = await b.send("hola")

    [used] = [e for e in events if isinstance(e, UsedMemory)]
    assert used.part.no_vectors is True
    assert used.part.documents == ()
    assert [f.title for f in used.part.fragments] == ["Casa"]


async def test_without_passages_with_vectors_the_line_does_not_notify_at_all(bank) -> None:  # type: ignore[no-untyped-def]
    b = bank(
        {"casa": FakeProvider(deltas=["ok"], name="casa")},
        memory=FakeMemory(),
        documents=FakeDocuments(chunks=(), no_vectors=False),
    )

    events = await b.send("hola")

    [used] = [e for e in events if isinstance(e, UsedMemory)]
    assert used.part.no_vectors is False


async def test_without_passages_and_without_memory_no_line_is_emitted(bank) -> None:  # type: ignore[no-untyped-def]
    documents = FakeDocuments(chunks=(), no_vectors=True)
    b = bank({"casa": FakeProvider(deltas=["ok"], name="casa")}, documents=documents)

    events = await b.send("hola")

    assert documents.calls == ["prepare_turn", "chunks_reserve", "retrieve", "inject"]
    assert not any(isinstance(e, UsedMemory) for e in events)
    assert not any(isinstance(p, MemoryPart) for p in b.response().content)


def _clock(*values: float) -> Callable[[], float]:
    nexts: Iterator[float] = iter(values)
    return nexts.__next__


def _forbidden_clock() -> float:
    raise AssertionError("un turno sin razonamiento no mira el reloj")


class ReasonerScript(ProviderScript):
    def __init__(self, scripts: list[list[StreamEvent]], **kwargs: object) -> None:
        super().__init__(scripts, **kwargs)  # type: ignore[arg-type]
        self.reason_per_call: list[bool] = []

    async def stream(  # type: ignore[override]
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        cancel: CancelToken,
        think: bool = False,
    ) -> AsyncIterator[StreamEvent]:
        self.reason_per_call.append(think)
        async for event in super().stream(messages, tools=tools, cancel=cancel):
            yield event


def _parts_of_reasoning(message: Message) -> list[ReasoningPart]:
    return [p for p in message.content if isinstance(p, ReasoningPart)]


@pytest.mark.parametrize("with_agent", [False, True])
async def test_reasoning_closes_before_first_text(bank, with_agent: bool) -> None:  # type: ignore[no-untyped-def]
    home = FakeProvider(reasoning=["pienso", " más"], deltas=["hola"], name="casa")
    b = bank({"casa": home}, with_agent=with_agent, clock=_clock(10.0, 13.5))

    events = await b.send("hola", think=True)

    part = ReasoningPart("pienso más", 3.5, True)
    assert events[:-1] == [
        ReasoningDelta("pienso"),
        ReasoningDelta(" más"),
        ReasoningDone(part),
        TextDelta("hola"),
    ]
    assert isinstance(events[-1], Done)
    assert home.reason_per_call == [True]
    response = b.response()
    assert response.content == (part, TextPart("hola"))
    assert response.status is MessageStatus.COMPLETE


async def test_reasoning_part_comes_after_memory_part(bank) -> None:  # type: ignore[no-untyped-def]
    home = FakeProvider(reasoning=["pienso"], deltas=["hola"], name="casa")
    b = bank({"casa": home}, memory=FakeMemory(), clock=_clock(1.0, 2.0))

    events = await b.send("hola", think=True)

    [used] = [e for e in events if isinstance(e, UsedMemory)]
    assert b.response().content == (
        used.part,
        ReasoningPart("pienso", 1.0, True),
        TextPart("hola"),
    )


async def test_without_reasoning_the_turn_is_always(bank) -> None:  # type: ignore[no-untyped-def]
    home = FakeProvider(reasoning=["pienso"], deltas=["hola"], name="casa")
    b = bank({"casa": home}, clock=_forbidden_clock)

    events = await b.send("hola")

    assert home.reason_per_call == [False]
    assert not any(isinstance(e, ReasoningDelta | ReasoningDone) for e in events)
    assert b.response().content == (TextPart("hola"),)


@pytest.mark.parametrize("with_agent", [False, True])
async def test_reasoning_that_no_one_asked_is_discarded(bank, with_agent: bool) -> None:  # type: ignore[no-untyped-def]
    script = ReasonerScript(
        [[ReasoningDelta("no lo "), ReasoningDelta("pedí"), *_text_script("hola")]],
        name="casa",
    )
    b = bank({"casa": script}, with_agent=with_agent, clock=_forbidden_clock)

    events = await b.send("hola")

    assert script.reason_per_call == [False]
    assert events == _text_script("hola")
    assert b.response().content == (TextPart("hola"),)


async def test_stop_while_reasoning_saves_thought_as_cut_off(bank) -> None:  # type: ignore[no-untyped-def]
    home = FakeProvider(reasoning=["uno", "dos", "tres"], deltas=["hola"], delta_delay=0.01, name="casa")
    b = bank({"casa": home}, clock=_clock(5.0, 7.25))
    cancel = CancelToken()
    events: list[StreamEvent] = []

    async with contextlib.aclosing(b.chat.send(b.conv, "hola", cancel=cancel, think=True)) as stream:
        async for event in stream:
            events.append(event)
            if isinstance(event, ReasoningDelta):
                cancel.cancel()

    part = ReasoningPart("uno", 2.25, False)
    assert events == [ReasoningDelta("uno"), ReasoningDone(part)]
    response = b.response()
    assert response.status is MessageStatus.TRUNCADO
    assert response.content == (part, TextPart(""))


async def test_while_reasoning_guard_thoughts_on_turn_abandonment(bank) -> None:  # type: ignore[no-untyped-def]
    home = FakeProvider(reasoning=["uno", "dos"], deltas=["hola"], delta_delay=0.01, name="casa")
    b = bank({"casa": home}, clock=_clock(3.0, 4.5))

    async with contextlib.aclosing(b.chat.send(b.conv, "hola", cancel=CancelToken(), think=True)) as stream:
        async for event in stream:
            if isinstance(event, ReasoningDelta):
                break

    response = b.response()
    assert response.status is MessageStatus.TRUNCADO
    assert response.content == (ReasoningPart("uno", 1.5, False), TextPart(""))


async def test_an_unexpected_failure_during_connection_does_not_kill_the_task(bank) -> None:  # type: ignore[no-untyped-def]
    home = FakeProvider(reasoning=["uno", "dos"], deltas=["hola"], raise_after=1, name="casa")
    b = bank({"casa": home}, clock=_clock(5.0, 6.5))

    events = await b.send("hola", think=True)

    part = ReasoningPart("uno", 1.5, False)
    assert [type(e) for e in events] == [ReasoningDelta, Failed, ReasoningDone]
    assert events[-1] == ReasoningDone(part)
    response = b.response()
    assert response.status is MessageStatus.FAILED_ITEM
    failure = events[1]
    assert isinstance(failure, Failed)
    assert response.content == (part, TextPart(failure.error.user_message()))


@pytest.mark.parametrize(
    ("stop", "is_finished", "state"),
    [
        ("stop", True, MessageStatus.COMPLETE),
        ("length", False, MessageStatus.TRUNCADO),
    ],
)
async def test_a_turn_that_only_reasons_closes_with_the_end_of_the_flow(  # type: ignore[no-untyped-def]
    bank, stop: str, is_finished: bool, state: MessageStatus
) -> None:
    home = FakeProvider(reasoning=["solo pienso"], deltas=(), stop_reason=stop, name="casa")
    b = bank({"casa": home}, clock=_clock(1.0, 3.0))

    events = await b.send("hola", think=True)

    part = ReasoningPart("solo pienso", 2.0, is_finished)
    assert [type(e) for e in events] == [ReasoningDelta, Done, ReasoningDone]
    assert events[-1] == ReasoningDone(part)
    response = b.response()
    assert response.status is state
    assert response.content == (part, TextPart(""))


async def test_late_reasoning_expands_the_part_with_the_same_seconds(bank) -> None:  # type: ignore[no-untyped-def]
    script = ReasonerScript(
        [
            [ReasoningDelta("antes"), TextDelta("miro"), *_eco_script("t1")],
            [ReasoningDelta(" y después"), *_text_script(" listo")],
        ],
        name="casa",
    )
    b = bank(
        {"casa": script},
        with_agent=True,
        tools=[Echo()],
        active_tool=True,
        clock=_clock(1.0, 4.25),
    )

    events = await b.send("hola", think=True)

    first = ReasoningPart("antes", 3.25, True)
    final = ReasoningPart("antes y después", 3.25, True)
    done_items = [e for e in events if isinstance(e, ReasoningDone)]
    assert done_items == [ReasoningDone(first), ReasoningDone(final)]
    assert events[events.index(done_items[0]) + 1] == TextDelta("miro")
    assert events[-1] == done_items[1]
    assert script.reason_per_call == [True, True]
    response = b.response()
    assert _parts_of_reasoning(response) == [final]
    assert response.content[0] == final
    assert response.content[-1] == TextPart("miro listo")
    assert not any("antes" in repr(p) for m in script.received_items[1] for p in m.content)


async def test_emitted_seconds_are_the_saved_ones(bank) -> None:  # type: ignore[no-untyped-def]
    home = FakeProvider(reasoning=["pienso"], deltas=["hola"], name="casa")
    b = bank({"casa": home}, clock=_clock(100.0, 116.987))

    events = await b.send("hola", think=True)

    [done] = [e for e in events if isinstance(e, ReasoningDone)]
    [saved] = _parts_of_reasoning(b.response())
    assert done.part.seconds == saved.seconds == 116.987 - 100.0
    assert saved == done.part


async def test_after_retry_sends_last_reasoning_attempt(bank) -> None:  # type: ignore[no-untyped-def]
    script = ReasonerScript(
        [
            [ReasoningDelta("viejo"), *_exceeded_script()],
            [ReasoningDelta("nuevo"), *_text_script("ok")],
        ],
        name="casa",
    )
    b = bank({"casa": script}, clock=_clock(0.0, 1.0, 10.0, 12.5))
    b.seed(3)

    events = await b.send("hola", think=True)

    new = ReasoningPart("nuevo", 2.5, True)
    assert [e for e in events if isinstance(e, ReasoningDone)] == [
        ReasoningDone(ReasoningPart("viejo", 1.0, False)),
        ReasoningDone(new),
    ]
    assert script.reason_per_call == [True, True]
    assert b.last().content == (new, TextPart("ok"))


async def test_saved_reasoning_reaches_no_provider_after(bank) -> None:  # type: ignore[no-untyped-def]
    home = FakeProvider(reasoning=["ZZZ-SECRETO"], deltas=["hola"], name="casa")
    cloud = FakeProvider(deltas=["ok"], name="nube", is_remote=True)
    b = bank({"casa": home, "nube": cloud})

    await b.send("primero", "casa", think=True)
    assert [p.text for p in _parts_of_reasoning(b.response())] == ["ZZZ-SECRETO"]

    await b.send("segundo", "nube")
    await b.send("tercero", "casa")

    for provider in (cloud, home):
        assert provider.last_messages is not None
        assert "hola" in [m.plain_text() for m in provider.last_messages]
        assert not any("ZZZ-SECRETO" in repr(part) for m in provider.last_messages for part in m.content)


class ScriptedClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class TimedScript(ReasonerScript):
    def __init__(self, clock: ScriptedClock, steps: list[tuple[float, StreamEvent]], **kwargs: object) -> None:
        super().__init__([[event for _, event in steps]], **kwargs)
        self._clock = clock
        self._steps = steps

    async def stream(  # type: ignore[override]
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        cancel: CancelToken,
        think: bool = False,
    ) -> AsyncIterator[StreamEvent]:
        self.reason_per_call.append(think)
        self.calls += 1
        self.received_items.append(list(messages))
        for instant, event in self._steps:
            self._clock.now = instant
            yield event


async def test_seconds_are_measured_at_first_text_not_at_end(bank) -> None:  # type: ignore[no-untyped-def]
    clock = ScriptedClock()
    script = TimedScript(
        clock,
        [
            (10.0, ReasoningDelta("pienso")),
            (13.5, TextDelta("ho")),
            (20.0, TextDelta("la")),
            (25.0, Done(usage=Usage(1, 1), stop_reason="end_turn")),
        ],
        name="casa",
    )
    b = bank({"casa": script}, clock=clock)

    events = await b.send("hola", think=True)

    part = ReasoningPart("pienso", 3.5, True)
    assert [e for e in events if isinstance(e, ReasoningDone)] == [ReasoningDone(part)]
    assert b.response().content == (part, TextPart("hola"))


async def test_stop_while_already_answering_does_not_cut_reasoning(bank) -> None:  # type: ignore[no-untyped-def]
    home = FakeProvider(reasoning=["pienso"], deltas=["a", "b", "c"], delta_delay=0.01, name="casa")
    b = bank({"casa": home}, clock=_clock(2.0, 2.5))
    cancel = CancelToken()
    events: list[StreamEvent] = []

    async with contextlib.aclosing(b.chat.send(b.conv, "hola", cancel=cancel, think=True)) as stream:
        async for event in stream:
            events.append(event)
            if isinstance(event, TextDelta):
                cancel.cancel()

    part = ReasoningPart("pienso", 0.5, True)
    assert [e for e in events if isinstance(e, ReasoningDone)] == [ReasoningDone(part)]
    response = b.response()
    assert response.status is MessageStatus.TRUNCADO
    assert response.content == (part, TextPart("a"))


async def test_a_rerouted_to_local_turn_also_reasons(bank) -> None:  # type: ignore[no-untyped-def]
    cloud = FakeProvider(deltas=["NO DEBE SALIR"], name="nube", is_remote=True)
    home = FakeProvider(reasoning=["pienso"], deltas=["hola"], name="casa")
    b = bank(
        {"nube": cloud, "casa": home},
        policy=_policy({"delegacion": {"modo": "activo"}}),
        confirmer=FakeConfirmer(UserDecision.LOCAL),
        clock=_clock(1.0, 2.0),
    )

    events = await b.send("mi dni es 12345678Z", provider_id="nube", think=True)

    assert isinstance(events[0], Rerouted)
    assert cloud.calls == 0
    assert home.reason_per_call == [True]
    assert b.response().content == (ReasoningPart("pienso", 1.0, True), TextPart("hola"))


@pytest.mark.parametrize("with_agent", [False, True])
async def test_reason_only_travels_to_the_gateway_or_agent_when_true(  # type: ignore[no-untyped-def]
    bank, with_agent: bool
) -> None:
    home = FakeProvider(deltas=["hola"], name="casa")
    b = bank({"casa": home}, with_agent=with_agent)
    destination = b.chat._agent if with_agent else b.chat._gate
    method = "turn" if with_agent else "send"
    original = getattr(destination, method)
    received_items: list[dict[str, object]] = []

    def spy(*args: object, **kwargs: object) -> object:
        received_items.append(dict(kwargs))
        return original(*args, **kwargs)

    setattr(destination, method, spy)

    await b.send("uno")
    await b.send("dos", think=True)

    assert len(received_items) == 2
    assert "think" not in received_items[0]
    assert received_items[1]["think"] is True


async def test_stop_in_late_reasoning_leaves_it_cut_off(bank) -> None:  # type: ignore[no-untyped-def]
    home = FakeProvider(
        reasoning=["r1", "r2"],
        deltas=["miro"],
        tool_call=("t1", "eco", '{"texto": "hola"}'),
        delta_delay=0.01,
        name="casa",
    )
    b = bank(
        {"casa": home},
        with_agent=True,
        tools=[Echo()],
        active_tool=True,
        clock=_clock(1.0, 4.0),
    )
    cancel = CancelToken()
    events: list[StreamEvent] = []
    chunks = 0

    async with contextlib.aclosing(b.chat.send(b.conv, "hola", cancel=cancel, think=True)) as stream:
        async for event in stream:
            events.append(event)
            if isinstance(event, ReasoningDelta):
                chunks += 1
                if chunks == 3:
                    cancel.cancel()

    first = ReasoningPart("r1r2", 3.0, True)
    was_cut = ReasoningPart("r1r2r1", 3.0, False)
    done_items = [e for e in events if isinstance(e, ReasoningDone)]
    assert done_items == [ReasoningDone(first), ReasoningDone(was_cut)]
    response = b.response()
    assert response.status is MessageStatus.TRUNCADO
    assert _parts_of_reasoning(response) == [was_cut]
    assert response.content[0] == was_cut


async def test_abandon_reasoning_late_guard_last_emitted(bank) -> None:  # type: ignore[no-untyped-def]
    script = ReasonerScript(
        [
            [ReasoningDelta("antes"), TextDelta("miro"), *_eco_script("t1")],
            [ReasoningDelta(" y después"), *_text_script(" listo")],
        ],
        name="casa",
    )
    b = bank(
        {"casa": script},
        with_agent=True,
        tools=[Echo()],
        active_tool=True,
        clock=_clock(1.0, 4.0),
    )
    emitted: list[ReasoningPart] = []

    async with contextlib.aclosing(b.chat.send(b.conv, "hola", cancel=CancelToken(), think=True)) as stream:
        async for event in stream:
            if isinstance(event, ReasoningDone):
                emitted.append(event.part)
            if event == ReasoningDelta(" y después"):
                break

    assert emitted == [ReasoningPart("antes", 3.0, True)]
    assert _parts_of_reasoning(b.response()) == emitted
