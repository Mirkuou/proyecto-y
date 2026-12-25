import asyncio
import sqlite3
import time
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest

from proyecto_y.boundary.classifier import LocalClassifier
from proyecto_y.boundary.config import boundary_config
from proyecto_y.boundary.patterns import Mark
from proyecto_y.boundary.policy import (
    BoundaryPolicy,
    ConfirmationRequest,
    ConfirmationResponse,
    UserDecision,
)
from proyecto_y.domain.errors import ProviderUnavailable
from proyecto_y.domain.messages import Message, Role, TextPart
from proyecto_y.domain.streaming import (
    CancelToken,
    Done,
    Rerouted,
    StreamEvent,
    TextDelta,
    ToolSpec,
    Usage,
)
from proyecto_y.orchestration.policy_gate import PolicyGate
from proyecto_y.providers.fake import FakeProvider
from proyecto_y.storage.db import open_db
from proyecto_y.storage.repositories import (
    AuditRepository,
    BoundaryRepository,
    ConversationRepository,
)


@pytest.fixture
def environment(tmp_path: Path) -> tuple[PolicyGate, AuditRepository, int]:
    conn = open_db(tmp_path / "a.db")
    audit = AuditRepository(conn)
    conv = ConversationRepository(conn).create("c")
    return PolicyGate(audit), audit, conv


def _messages() -> list[Message]:
    return [Message(role=Role.USER, content=(TextPart("hola"),), created_at=datetime.now(UTC))]


async def _consume(gate: PolicyGate, provider: FakeProvider, conv: int) -> list[object]:
    return [e async for e in gate.send(provider, _messages(), conv_id=conv, cancel=CancelToken())]


async def test_pass_events_through_without_altering_them(environment) -> None:  # type: ignore[no-untyped-def]
    gate, _, conv = environment
    events = await _consume(gate, FakeProvider(deltas=["ho", "la"]), conv)
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["ho", "la"]
    assert isinstance(events[-1], Done)


async def test_a_remote_provider_remains_registered(environment) -> None:  # type: ignore[no-untyped-def]
    gate, audit, conv = environment
    remote = FakeProvider(deltas=["x"], name="openai")
    remote.is_remote = True
    await _consume(gate, remote, conv)

    (row,) = audit.for_conversation(conv)
    assert row["proveedor"] == "openai"
    assert row["tokens_salida"] == 1


async def test_a_local_provider_leaves_no_trace(environment) -> None:  # type: ignore[no-untyped-def]
    gate, audit, conv = environment
    local = FakeProvider(deltas=["x"], name="ollama")
    local.is_remote = False
    await _consume(gate, local, conv)
    assert audit.for_conversation(conv) == []


async def test_what_doesnt_reach_done_is_not_registered(environment) -> None:  # type: ignore[no-untyped-def]
    gate, audit, conv = environment
    remote = FakeProvider(deltas=["a"] * 50, delta_delay=0.01, name="openai")
    remote.is_remote = True
    cancel = CancelToken()

    import asyncio

    async def consume() -> None:
        async for _ in gate.send(remote, _messages(), conv_id=conv, cancel=cancel):
            pass

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    cancel.cancel()
    await asyncio.wait_for(task, timeout=2.0)

    assert audit.for_conversation(conv) == []


async def test_summary_allows_knowing_that_it_came_out(environment) -> None:  # type: ignore[no-untyped-def]
    gate, audit, conv = environment
    remote = FakeProvider(deltas=["x"], name="openai")
    remote.is_remote = True
    await _consume(gate, remote, conv)
    assert "hola" in audit.for_conversation(conv)[0]["resumen"]


async def test_does_not_send_tools_to_unsupported_recipients(environment) -> None:  # type: ignore[no-untyped-def]
    gate, _, conv = environment
    no_tools = FakeProvider(deltas=["x"], supports_tools=False)
    tool = ToolSpec("buscar", "busca", {"type": "object"})

    async for _ in gate.send(no_tools, _messages(), conv_id=conv, tools=[tool], cancel=CancelToken()):
        pass

    assert no_tools.last_tools == []


async def test_a_remote_provider_failure_does_not_leave_a_log_entry(environment) -> None:  # type: ignore[no-untyped-def]
    gate, audit, conv = environment
    remote = FakeProvider(fail_with=ProviderUnavailable("openai", "caido"), name="openai")
    remote.is_remote = True
    await _consume(gate, remote, conv)
    assert audit.for_conversation(conv) == []


def _active_policy(data: dict | None = None, classifies: str = "NO") -> BoundaryPolicy:
    base: dict = {"delegacion": {"modo": "activo"}}
    base.update(data or {})
    return BoundaryPolicy(boundary_config(base), LocalClassifier(FakeProvider(deltas=[classifies])))


def _boundary_messages(text: str) -> list[Message]:
    return [Message(role=Role.USER, content=(TextPart(text),), created_at=datetime.now(UTC))]


class FakeConfirmer:
    def __init__(self, response: ConfirmationResponse) -> None:
        self.response = response
        self.requests: list[tuple[int, ConfirmationRequest]] = []

    async def __call__(self, conv_id: int, request: ConfirmationRequest) -> ConfirmationResponse:
        self.requests.append((conv_id, request))
        return self.response


class SpyPolicy(BoundaryPolicy):
    def __init__(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
        super().__init__(*args, **kwargs)
        self.cancels: list[CancelToken | None] = []

    async def evaluate(self, messages: Sequence[Message], cancel: CancelToken | None = None) -> tuple[Mark, ...]:
        self.cancels.append(cancel)
        return await super().evaluate(messages, cancel)


class Bank:
    def __init__(self, path: Path) -> None:
        conn = open_db(path)
        self.audit = AuditRepository(conn)
        self.registry = BoundaryRepository(conn)
        self.conv = ConversationRepository(conn).create("c")

    def gate(
        self,
        confirmer: object = None,
        *,
        policy: BoundaryPolicy | None = None,
        on_remember: Callable[[tuple[Mark, ...]], None] | None = None,
        seconds: float = 5.0,
    ) -> PolicyGate:
        return PolicyGate(
            self.audit,
            policy=policy if policy is not None else _active_policy(),
            confirmer=confirmer,  # type: ignore[arg-type]
            boundary=self.registry,
            on_remember=on_remember,
            confirmation_seconds=seconds,
        )

    async def cross(
        self,
        gate: PolicyGate,
        provider: FakeProvider,
        messages: list[Message],
        *,
        cancel: CancelToken | None = None,
        **kwargs: object,
    ) -> list[StreamEvent]:
        return [
            event
            async for event in gate.send(
                provider,
                messages,
                conv_id=self.conv,
                cancel=cancel or CancelToken(),
                **kwargs,  # type: ignore[arg-type]
            )
        ]

    def rows(self) -> list[sqlite3.Row]:
        return self.registry.last_items()


@pytest.fixture
def bank(tmp_path: Path) -> Bank:
    return Bank(tmp_path / "frontera.db")


async def test_a_local_turn_does_not_evaluate_or_register(bank: Bank) -> None:
    judge = FakeProvider(deltas=["NO"])
    policy = BoundaryPolicy(boundary_config({"delegacion": {"modo": "activo"}}), LocalClassifier(judge))
    provider = FakeProvider(deltas=["hola"], is_remote=False)
    events = await bank.cross(bank.gate(policy=policy), provider, _boundary_messages("hola"))
    assert any(isinstance(e, Done) for e in events)
    assert bank.rows() == []
    assert judge.calls == 0


async def test_remote_clean_exits_and_leaves_sent_row(bank: Bank) -> None:
    provider = FakeProvider(deltas=["ok"], is_remote=True)
    events = await bank.cross(bank.gate(), provider, _boundary_messages("hola"), trigger="regla:revisiones")
    assert any(isinstance(e, Done) for e in events)
    row = bank.rows()[0]
    assert row["decision"] == "enviado"
    assert row["disparador"] == "regla:revisiones"


async def test_dni_active_prompts_and_send_exits(bank: Bank) -> None:
    confirmer = FakeConfirmer(ConfirmationResponse(UserDecision.SEND))
    provider = FakeProvider(deltas=["ok"], is_remote=True)
    events = await bank.cross(bank.gate(confirmer), provider, _boundary_messages("mi dni es 12345678Z"))
    assert any(isinstance(e, Done) for e in events)
    assert bank.rows()[0]["decision"] == "enviado"
    conv_id, request = confirmer.requests[0]
    assert conv_id == bank.conv
    assert request.destination == "fake"
    assert request.marks[0].kind == "dni"
    assert request.allows_remembering is True
    assert "12345678Z" not in request.marks[0].excerpt


async def test_local_response_reroutes_without_streaming(bank: Bank) -> None:
    confirmer = FakeConfirmer(ConfirmationResponse(UserDecision.LOCAL))
    provider = FakeProvider(deltas=["NO DEBE SALIR"], is_remote=True)
    events = await bank.cross(bank.gate(confirmer), provider, _boundary_messages("dni 12345678Z"))
    assert [type(e) for e in events] == [Rerouted]
    assert provider.calls == 0
    assert bank.rows()[0]["decision"] == "local"


async def test_cancel_does_not_emit_anything_as_a_cancellation(bank: Bank) -> None:
    confirmer = FakeConfirmer(ConfirmationResponse(UserDecision.CANCEL))
    provider = FakeProvider(deltas=["x"], is_remote=True)
    events = await bank.cross(bank.gate(confirmer), provider, _boundary_messages("dni 12345678Z"))
    assert events == []
    assert provider.calls == 0
    assert bank.rows()[0]["decision"] == "cancelado"


async def test_deny_reroutes_without_dialog(bank: Bank) -> None:
    confirmer = FakeConfirmer(ConfirmationResponse(UserDecision.SEND))
    policy = _active_policy({"marcado": [{"tipo": "dni", "accion": "denegar"}]})
    provider = FakeProvider(deltas=["x"], is_remote=True)
    events = await bank.cross(
        bank.gate(confirmer, policy=policy),
        provider,
        _boundary_messages("mi dni es 12345678Z y el iban ES9121000418450200051332"),
    )
    assert [type(e) for e in events] == [Rerouted]
    assert confirmer.requests == []
    row = bank.rows()[0]
    assert row["decision"] == "denegado"
    assert row["marcas"] == "dni->denegar;iban"


async def test_observing_a_denied_is_noted_but_not_for(bank: Bank) -> None:
    policy = BoundaryPolicy(
        boundary_config({"marcado": [{"tipo": "dni", "accion": "denegar"}]}),
        LocalClassifier(FakeProvider(deltas=["NO"])),
    )
    confirmer = FakeConfirmer(ConfirmationResponse(UserDecision.CANCEL))
    provider = FakeProvider(deltas=["ok"], is_remote=True)
    events = await bank.cross(bank.gate(confirmer, policy=policy), provider, _boundary_messages("dni 12345678Z"))
    assert any(isinstance(e, Done) for e in events)
    assert confirmer.requests == []
    row = bank.rows()[0]
    assert row["decision"] == "observado"
    assert "->denegar" in row["marcas"]


async def test_observation_registers_and_passes_without_interrupting(bank: Bank) -> None:
    policy = BoundaryPolicy(boundary_config({}), LocalClassifier(FakeProvider(deltas=["NO"])))
    confirmer = FakeConfirmer(ConfirmationResponse(UserDecision.CANCEL))
    provider = FakeProvider(deltas=["ok"], is_remote=True)
    events = await bank.cross(bank.gate(confirmer, policy=policy), provider, _boundary_messages("dni 12345678Z"))
    assert any(isinstance(e, Done) for e in events)
    assert confirmer.requests == []
    assert bank.rows()[0]["decision"] == "observado"


async def test_dialog_timeout_resolves_as_local(bank: Bank) -> None:
    async def confirmer_mute(conv_id: int, request: ConfirmationRequest) -> None:
        await asyncio.sleep(60)
        raise AssertionError("no debio llegar aqui")

    provider = FakeProvider(deltas=["x"], is_remote=True)
    beginning = time.monotonic()
    events = await bank.cross(bank.gate(confirmer_mute, seconds=0.05), provider, _boundary_messages("dni 12345678Z"))
    elapsed = time.monotonic() - beginning
    assert [type(e) for e in events] == [Rerouted]
    assert bank.rows()[0]["decision"] == "timeout"
    assert elapsed < 1.0


async def test_without_confirmer_egress_is_safe(bank: Bank) -> None:
    provider = FakeProvider(deltas=["x"], is_remote=True)
    events = await bank.cross(bank.gate(None), provider, _boundary_messages("dni 12345678Z"))
    assert [type(e) for e in events] == [Rerouted]
    assert provider.calls == 0
    assert bank.rows()[0]["decision"] == "timeout"


async def test_a_dialog_that_blows_up_falls_to_safe_side(bank: Bank) -> None:
    async def confirmer_broken(conv_id: int, request: ConfirmationRequest) -> None:
        raise RuntimeError("la ventana se fue al garete")

    provider = FakeProvider(deltas=["x"], is_remote=True)
    events = await bank.cross(bank.gate(confirmer_broken), provider, _boundary_messages("dni 12345678Z"))
    assert [type(e) for e in events] == [Rerouted]
    assert provider.calls == 0
    assert bank.rows()[0]["decision"] == "timeout"


async def test_a_cancelled_dialog_by_another_falls_to_safe_side(bank: Bank) -> None:
    async def cancelled_confirmer(conv_id: int, request: ConfirmationRequest) -> ConfirmationResponse:
        raise asyncio.CancelledError

    provider = FakeProvider(deltas=["x"], is_remote=True)
    events = await bank.cross(bank.gate(cancelled_confirmer), provider, _boundary_messages("dni 12345678Z"))
    assert [type(e) for e in events] == [Rerouted]
    assert provider.calls == 0
    assert bank.rows()[0]["decision"] == "timeout"


async def test_an_unremembered_revienta_does_not_kill_the_turn(bank: Bank) -> None:
    def on_remember_broken(marks: tuple[Mark, ...]) -> None:
        raise OSError("el TOML es de solo lectura")

    confirmer = FakeConfirmer(ConfirmationResponse(UserDecision.LOCAL, remember=True))
    provider = FakeProvider(deltas=["x"], is_remote=True)
    events = await bank.cross(
        bank.gate(confirmer, on_remember=on_remember_broken),
        provider,
        _boundary_messages("dni 12345678Z"),
    )
    assert [type(e) for e in events] == [Rerouted]
    assert bank.rows()[0]["decision"] == "local"


async def test_stop_wins_open_dialog(bank: Bank) -> None:
    async def confirmer_mute(conv_id: int, request: ConfirmationRequest) -> None:
        await asyncio.sleep(60)
        raise AssertionError("no debio llegar aqui")

    cancel = CancelToken()

    async def click_stop() -> None:
        await asyncio.sleep(0.05)
        cancel.cancel()

    finger = asyncio.create_task(click_stop())
    provider = FakeProvider(deltas=["x"], is_remote=True)
    beginning = time.monotonic()
    events = await bank.cross(
        bank.gate(confirmer_mute, seconds=5.0),
        provider,
        _boundary_messages("dni 12345678Z"),
        cancel=cancel,
    )
    elapsed = time.monotonic() - beginning
    await finger

    assert events == []
    assert provider.calls == 0
    assert bank.rows()[0]["decision"] == "cancelado"
    assert elapsed < 1.0


async def test_an_own_marking_next_to_a_dni_does_not_allow_reminding(bank: Bank) -> None:
    policy = _active_policy({"marcado": [{"nombre": "proyecto", "regex": "Proyecto Y"}]})
    confirmer = FakeConfirmer(ConfirmationResponse(UserDecision.LOCAL))
    provider = FakeProvider(deltas=["x"], is_remote=True)
    await bank.cross(
        bank.gate(confirmer, policy=policy),
        provider,
        _boundary_messages("mi dni es 12345678Z del Proyecto Y"),
    )
    request = confirmer.requests[0][1]
    assert {m.kind for m in request.marks} == {"dni", "regex:proyecto"}
    assert request.allows_remembering is False


async def test_a_system_marking_does_not_set_time_in_the_dialog(bank: Bank) -> None:
    confirmer = FakeConfirmer(ConfirmationResponse(UserDecision.LOCAL))
    provider = FakeProvider(deltas=["x"], is_remote=True)
    system = Message(
        role=Role.SYSTEM,
        content=(TextPart("Eres Nova. Tono: mi dni es 12345678Z."),),
        created_at=datetime.now(UTC),
    )
    await bank.cross(
        bank.gate(confirmer, policy=_active_policy()),
        provider,
        [system, *_boundary_messages("hola")],
    )

    request = confirmer.requests[0][1]
    assert [m.kind for m in request.marks] == ["dni"]
    assert request.message_time == ""


async def test_classifier_fallen_asks_criterion_11(bank: Bank) -> None:
    policy = BoundaryPolicy(boundary_config({"delegacion": {"modo": "activo"}}), None)
    confirmer = FakeConfirmer(ConfirmationResponse(UserDecision.LOCAL))
    provider = FakeProvider(deltas=["x"], is_remote=True)
    await bank.cross(bank.gate(confirmer, policy=policy), provider, _boundary_messages("cualquier cosa"))
    assert confirmer.requests[0][1].marks[0].kind == "clasificador_caido"
    assert confirmer.requests[0][1].allows_remembering is False


async def test_ties_travel_to_registration_even_without_marks(bank: Bank) -> None:
    provider = FakeProvider(deltas=["ok"], is_remote=True)
    await bank.cross(
        bank.gate(),
        provider,
        _boundary_messages("hola"),
        trigger="regla:a",
        ties=("b",),
    )
    assert "empate: b" in bank.rows()[0]["disparador"]


async def test_remember_only_in_safe_direction(bank: Bank) -> None:
    remembered_items: list[tuple[Mark, ...]] = []
    provider = FakeProvider(deltas=["x"], is_remote=True)

    confirmer = FakeConfirmer(ConfirmationResponse(UserDecision.LOCAL, remember=True))
    await bank.cross(
        bank.gate(confirmer, on_remember=remembered_items.append),
        provider,
        _boundary_messages("dni 12345678Z"),
    )
    assert len(remembered_items) == 1

    remembered_items.clear()
    confirmer = FakeConfirmer(ConfirmationResponse(UserDecision.SEND, remember=True))
    await bank.cross(
        bank.gate(confirmer, on_remember=remembered_items.append),
        provider,
        _boundary_messages("dni 12345678Z"),
    )
    assert remembered_items == []


async def test_the_extract_from_the_row_is_covered(bank: Bank) -> None:
    confirmer = FakeConfirmer(ConfirmationResponse(UserDecision.LOCAL))
    provider = FakeProvider(deltas=["x"], is_remote=True)
    await bank.cross(bank.gate(confirmer), provider, _boundary_messages("mi dni es 12345678Z de verdad"))
    row = bank.rows()[0]
    assert "12345***Z" in row["extracto"]
    assert "12345678Z" not in row["extracto"]


async def test_the_door_passes_its_cancel_to_the_evaluation(bank: Bank) -> None:
    spy = SpyPolicy(
        boundary_config({"delegacion": {"modo": "activo"}}),
        LocalClassifier(FakeProvider(deltas=["NO"])),
    )
    cancel = CancelToken()
    provider = FakeProvider(deltas=["ok"], is_remote=True)
    await bank.cross(bank.gate(policy=spy), provider, _boundary_messages("hola"), cancel=cancel)
    assert spy.cancels == [cancel]


MCP_DESTINATION = "mcp:busqueda"
MCP_TRIGGER = "mcp:busqueda__buscar"


async def _cross_text(
    bank: Bank,
    gate: PolicyGate,
    text: str,
    *,
    cancel: CancelToken | None = None,
) -> bool:
    return await gate.cross_text(
        text,
        conv_id=bank.conv,
        destination=MCP_DESTINATION,
        trigger=MCP_TRIGGER,
        cancel=cancel or CancelToken(),
    )


async def test_clean_text_can_exit_and_leave_row_sent(bank: Bank) -> None:
    assert await _cross_text(bank, bank.gate(), "buscame el tiempo") is True
    row = bank.rows()[0]
    assert row["decision"] == "enviado"
    assert row["destino"] == MCP_DESTINATION
    assert row["disparador"] == MCP_TRIGGER
    assert row["marcas"] == ""


async def test_dni_in_arguments_with_counter_dialog_does_not_appear(bank: Bank) -> None:
    confirmer = FakeConfirmer(ConfirmationResponse(UserDecision.LOCAL))
    gate = bank.gate(confirmer)
    assert await _cross_text(bank, gate, "busca el dni 12345678Z") is False
    row = bank.rows()[0]
    assert row["decision"] == "local"
    assert row["destino"] == MCP_DESTINATION
    assert row["marcas"] == "dni"
    assert "12345***Z" in row["extracto"]
    assert confirmer.requests[0][1].destination == MCP_DESTINATION


async def test_dialog_that_says_send_allows_text_to_exit(bank: Bank) -> None:
    confirmer = FakeConfirmer(ConfirmationResponse(UserDecision.SEND))
    assert await _cross_text(bank, bank.gate(confirmer), "dni 12345678Z") is True
    assert bank.rows()[0]["decision"] == "enviado"


async def test_denying_in_arguments_does_not_open_dialog(bank: Bank) -> None:
    confirmer = FakeConfirmer(ConfirmationResponse(UserDecision.SEND))
    policy = _active_policy({"marcado": [{"tipo": "dni", "accion": "denegar"}]})
    gate = bank.gate(confirmer, policy=policy)
    assert await _cross_text(bank, gate, "dni 12345678Z") is False
    assert confirmer.requests == []
    row = bank.rows()[0]
    assert row["decision"] == "denegado"
    assert row["marcas"] == "dni->denegar"


async def test_observing_arguments_exit_but_remain_annotated(bank: Bank) -> None:
    policy = BoundaryPolicy(boundary_config({}), LocalClassifier(FakeProvider(deltas=["NO"])))
    confirmer = FakeConfirmer(ConfirmationResponse(UserDecision.CANCEL))
    gate = bank.gate(confirmer, policy=policy)
    assert await _cross_text(bank, gate, "dni 12345678Z") is True
    assert confirmer.requests == []
    assert bank.rows()[0]["decision"] == "observado"


async def test_no_timely_response_text_does_not_appear(bank: Bank) -> None:
    async def confirmer_mute(conv_id: int, request: ConfirmationRequest) -> None:
        await asyncio.sleep(60)
        raise AssertionError("no debio llegar aqui")

    beginning = time.monotonic()
    gate = bank.gate(confirmer_mute, seconds=0.05)
    assert await _cross_text(bank, gate, "dni 12345678Z") is False
    assert time.monotonic() - beginning < 1.0
    assert bank.rows()[0]["decision"] == "timeout"


async def test_stop_wins_arguments_dialog(bank: Bank) -> None:
    async def confirmer_mute(conv_id: int, request: ConfirmationRequest) -> None:
        await asyncio.sleep(60)
        raise AssertionError("no debio llegar aqui")

    cancel = CancelToken()

    async def click_stop() -> None:
        await asyncio.sleep(0.05)
        cancel.cancel()

    finger = asyncio.create_task(click_stop())
    beginning = time.monotonic()
    gate = bank.gate(confirmer_mute, seconds=5.0)
    left = await _cross_text(bank, gate, "dni 12345678Z", cancel=cancel)
    elapsed = time.monotonic() - beginning
    await finger

    assert left is False
    assert bank.rows()[0]["decision"] == "cancelado"
    assert elapsed < 1.0


async def test_without_policy_text_exits_without_scrutiny_or_row(bank: Bank) -> None:
    gate = PolicyGate(bank.audit, policy=None, boundary=bank.registry)
    assert await _cross_text(bank, gate, "dni 12345678Z") is True
    assert bank.rows() == []


async def test_remember_from_arguments_only_in_safe_direction(bank: Bank) -> None:
    remembered_items: list[tuple[Mark, ...]] = []
    confirmer = FakeConfirmer(ConfirmationResponse(UserDecision.LOCAL, remember=True))
    gate = bank.gate(confirmer, on_remember=remembered_items.append)
    assert await _cross_text(bank, gate, "dni 12345678Z") is False
    assert [m.kind for m in remembered_items[0]] == ["dni"]

    remembered_items.clear()
    confirmer = FakeConfirmer(ConfirmationResponse(UserDecision.SEND, remember=True))
    gate = bank.gate(confirmer, on_remember=remembered_items.append)
    assert await _cross_text(bank, gate, "dni 12345678Z") is True
    assert remembered_items == []


async def test_the_public_door_passes_its_cancel_to_the_evaluation(bank: Bank) -> None:
    spy = SpyPolicy(
        boundary_config({"delegacion": {"modo": "activo"}}),
        LocalClassifier(FakeProvider(deltas=["NO"])),
    )
    cancel = CancelToken()
    await _cross_text(bank, bank.gate(policy=spy), "hola", cancel=cancel)
    assert spy.cancels == [cancel]


VOICE_DESTINATION = "openai"
VOICE_TRIGGER = "voz:transcribir"
VOICE_CHUNK = "🎤 4,2 s"


async def test_opaque_egress_leaves_marked_audio_row(bank: Bank) -> None:
    gate = bank.gate()
    gate.record_opaque_egress(bank.conv, destination=VOICE_DESTINATION, trigger=VOICE_TRIGGER, excerpt=VOICE_CHUNK)
    row = bank.rows()[0]
    assert row["marcas"] == "audio"
    assert row["decision"] == "enviado"
    assert row["modo"] == "activo"
    assert row["extracto"] == VOICE_CHUNK
    assert row["destino"] == VOICE_DESTINATION
    assert row["disparador"] == VOICE_TRIGGER
    assert row["conv_id"] == bank.conv


async def test_opaque_egress_without_policy_notes_observe_mode(bank: Bank) -> None:
    gate = PolicyGate(bank.audit, boundary=bank.registry)
    gate.record_opaque_egress(bank.conv, destination=VOICE_DESTINATION, trigger=VOICE_TRIGGER, excerpt=VOICE_CHUNK)
    row = bank.rows()[0]
    assert row["modo"] == "observar"


async def test_opaque_egress_without_boundary_closes_instead_of_allowing_audio_egress(
    bank: Bank,
) -> None:
    gate = PolicyGate(bank.audit, policy=_active_policy(), boundary=None)
    with pytest.raises(RuntimeError, match="sin frontera"):
        gate.record_opaque_egress(bank.conv, destination=VOICE_DESTINATION, trigger=VOICE_TRIGGER, excerpt=VOICE_CHUNK)
    assert bank.rows() == []


class _PolicyThatBlowsUp(BoundaryPolicy):
    async def evaluate(self, messages: Sequence[Message], cancel: CancelToken | None = None) -> tuple[Mark, ...]:
        raise AssertionError("el egreso opaco no debe evaluar nada")


async def _confirmer_that_blows_up(conv_id: int, request: ConfirmationRequest) -> None:
    raise AssertionError("el egreso opaco no debe abrir dialogo")


async def test_opaque_egress_does_not_call_classifier_or_confirmer(
    bank: Bank,
) -> None:
    policy = _PolicyThatBlowsUp(boundary_config({"delegacion": {"modo": "activo"}}), LocalClassifier(FakeProvider()))
    gate = bank.gate(_confirmer_that_blows_up, policy=policy)
    gate.record_opaque_egress(bank.conv, destination=VOICE_DESTINATION, trigger=VOICE_TRIGGER, excerpt=VOICE_CHUNK)
    row = bank.rows()[0]
    assert row["marcas"] == "audio"
    assert row["decision"] == "enviado"


async def test_classifier_also_considers_public_gate_text(bank: Bank) -> None:
    policy = _active_policy(classifies="SI")
    confirmer = FakeConfirmer(ConfirmationResponse(UserDecision.LOCAL))
    gate = bank.gate(confirmer, policy=policy)
    assert await _cross_text(bank, gate, "manda esto a la direccion de Juan") is False
    row = bank.rows()[0]
    assert row["decision"] == "local"
    assert row["marcas"].startswith("clasificador(")
    assert confirmer.requests[0][1].marks[0].kind == "clasificador"


class _UnreasonedProvider:
    def __init__(self) -> None:
        self.name = "sin_razonar"
        self.model = "m"
        self.supports_tools = True
        self.supports_images = False
        self.context_limit = 8192
        self.is_remote = False
        self.arguments: list[dict[str, object]] = []

    def count_tokens(self, messages: Sequence[Message]) -> int:
        return 0

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        cancel: CancelToken,
    ) -> AsyncIterator[StreamEvent]:
        self.arguments.append({"tools": tools, "cancel": cancel})
        yield TextDelta("hola")
        yield Done(usage=Usage(1, 1), stop_reason="end_turn")


class _ProviderPointingArguments(_UnreasonedProvider):
    async def stream(  # type: ignore[override]
        self, messages: Sequence[Message], **kwargs: object
    ) -> AsyncIterator[StreamEvent]:
        self.arguments.append(dict(kwargs))
        yield TextDelta("hola")
        yield Done(usage=Usage(1, 1), stop_reason="end_turn")


async def test_reasoning_reaches_the_provider_when_requested(environment) -> None:  # type: ignore[no-untyped-def]
    gate, _, conv = environment
    local = FakeProvider(deltas=["hola"])

    async for _ in gate.send(local, _messages(), conv_id=conv, cancel=CancelToken(), think=True):
        pass

    assert local.reason_per_call == [True]


async def test_without_reasoning_the_door_does_not_add_any_argument(environment) -> None:  # type: ignore[no-untyped-def]
    gate, _, conv = environment
    spy = _ProviderPointingArguments()

    async for _ in gate.send(spy, _messages(), conv_id=conv, cancel=CancelToken()):  # type: ignore[arg-type]
        pass
    async for _ in gate.send(
        spy,  # type: ignore[arg-type]
        _messages(),
        conv_id=conv,
        cancel=CancelToken(),
        think=True,
    ):
        pass

    assert [sorted(a) for a in spy.arguments] == [
        ["cancel", "tools"],
        ["cancel", "think", "tools"],
    ]
    assert spy.arguments[1]["think"] is True


async def test_a_double_without_the_reason_parameter_still_works(environment) -> None:  # type: ignore[no-untyped-def]
    gate, _, conv = environment
    old = _UnreasonedProvider()

    events = [
        e
        async for e in gate.send(old, _messages(), conv_id=conv, cancel=CancelToken())  # type: ignore[arg-type]
    ]

    assert events == [TextDelta("hola"), Done(usage=Usage(1, 1), stop_reason="end_turn")]
    assert len(old.arguments) == 1
