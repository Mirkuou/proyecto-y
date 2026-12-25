import sqlite3
from collections.abc import AsyncIterator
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
from proyecto_y.domain.errors import ProviderUnavailable
from proyecto_y.domain.messages import Message, Role, TextPart
from proyecto_y.domain.streaming import CancelToken, StreamEvent
from proyecto_y.orchestration.consultation import (
    CANCELLED_REASON,
    DRAFT_INSTRUCTION,
    DRAFTER_NOTE,
    NO_RESPONSE_REASON,
    Consultation,
)
from proyecto_y.orchestration.policy_gate import PolicyGate
from proyecto_y.providers.fake import FakeProvider
from proyecto_y.storage.db import open_db
from proyecto_y.storage.repositories import (
    AuditRepository,
    BoundaryRepository,
    ConversationRepository,
)

IDENTITY = "Eres Nova. Responde de forma directa, en el idioma de la pregunta."


def _message(text: str, rol: Role = Role.USER) -> Message:
    return Message(role=rol, content=(TextPart(text),), created_at=datetime.now(UTC))


def _identity() -> Message:
    return _message(IDENTITY, Role.SYSTEM)


def _history(n: int = 5) -> list[Message]:
    return [_message(f"mensaje {i}") for i in range(n)]


def _policy(data: dict | None = None, classifies: str = "NO") -> BoundaryPolicy:
    base: dict = {"delegacion": {"modo": "activo"}}
    base.update(data or {})
    return BoundaryPolicy(boundary_config(base), LocalClassifier(FakeProvider(deltas=[classifies])))


class FakeConfirmer:
    def __init__(self, response: ConfirmationResponse) -> None:
        self.response = response
        self.requests: list[tuple[int, ConfirmationRequest]] = []

    async def __call__(self, conv_id: int, request: ConfirmationRequest) -> ConfirmationResponse:
        self.requests.append((conv_id, request))
        return self.response


class BrokenDoor:
    async def send(self, *_args: object, **_kwargs: object) -> AsyncIterator[StreamEvent]:
        raise sqlite3.OperationalError("database is locked")
        yield  # pragma: no cover


class Bank:
    def __init__(self, path: Path) -> None:
        conn = open_db(path)
        self.audit = AuditRepository(conn)
        self.registry = BoundaryRepository(conn)
        self.conv = ConversationRepository(conn).create("c")

    def gate(
        self,
        *,
        policy: BoundaryPolicy | None = None,
        confirmer: object = None,
    ) -> PolicyGate:
        return PolicyGate(
            self.audit,
            policy=policy,
            confirmer=confirmer,  # type: ignore[arg-type]
            boundary=self.registry,
            confirmation_seconds=5.0,
        )

    def rows(self) -> list[sqlite3.Row]:
        return self.registry.last_items()


@pytest.fixture
def bank(tmp_path: Path) -> Bank:
    return Bank(tmp_path / "consulta.db")


def _consultation(
    bank: Bank,
    consultant: FakeProvider,
    *,
    mode: str = "pregunta",
    messages: int = 2,
    policy: BoundaryPolicy | None = None,
    confirmer: object = None,
) -> Consultation:
    return Consultation(
        bank.gate(policy=policy, confirmer=confirmer),
        consultant,
        _identity(),
        mode,
        messages,
    )


async def test_in_question_mode_to_consultant_only_the_question_arrives(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["4"], name="anthropic", is_remote=True)
    drafter = FakeProvider(deltas=["¿Cuánto es 2+2?"])

    done_item = await _consultation(bank, consultant).run(
        _history(), "suma dos y dos", drafter, conv_id=bank.conv, cancel=CancelToken()
    )

    assert consultant.last_messages is not None
    assert [m.plain_text() for m in consultant.last_messages] == [IDENTITY, "¿Cuánto es 2+2?"]
    assert [m.role for m in consultant.last_messages] == [Role.SYSTEM, Role.USER]
    assert (done_item.destination, done_item.question, done_item.response) == ("anthropic", "¿Cuánto es 2+2?", "4")
    assert done_item.denied is False
    assert done_item.reason == ""

    assert drafter.last_messages is not None
    assert len(drafter.last_messages) == 1
    prompt = drafter.last_messages[0].plain_text()
    assert prompt.startswith(DRAFT_INSTRUCTION)
    assert "suma dos y dos" in prompt


async def test_recent_attachment_exactly_the_last(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["ok"], name="anthropic", is_remote=True)
    drafter = FakeProvider(deltas=["la pregunta"])

    await _consultation(bank, consultant, mode="reciente", messages=2).run(
        _history(5), "algo", drafter, conv_id=bank.conv, cancel=CancelToken()
    )

    assert consultant.last_messages is not None
    assert [m.plain_text() for m in consultant.last_messages] == [
        IDENTITY,
        "mensaje 3",
        "mensaje 4",
        "la pregunta",
    ]
    assert drafter.last_messages is not None
    texts = [m.plain_text() for m in drafter.last_messages]
    assert texts[:2] == ["mensaje 3", "mensaje 4"]
    assert len(texts) == 3
    assert texts[2].startswith(DRAFT_INSTRUCTION)


async def test_everything_attaches_the_full_history(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["ok"], name="anthropic", is_remote=True)
    drafter = FakeProvider(deltas=["la pregunta"])

    await _consultation(bank, consultant, mode="todo", messages=2).run(
        _history(5), "algo", drafter, conv_id=bank.conv, cancel=CancelToken()
    )

    assert consultant.last_messages is not None
    assert [m.plain_text() for m in consultant.last_messages] == [
        IDENTITY,
        *[f"mensaje {i}" for i in range(5)],
        "la pregunta",
    ]


async def test_without_redacting_the_question_is_the_request_as_is(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["ok"], name="anthropic", is_remote=True)
    drafter = FakeProvider(deltas=["NO DEBERIA REDACTAR"])

    done_item = await _consultation(bank, consultant).run(
        _history(),
        "¿Cuánto es 2+2?",
        drafter,
        conv_id=bank.conv,
        cancel=CancelToken(),
        compose=False,
    )

    assert drafter.calls == 0
    assert done_item.question == "¿Cuánto es 2+2?"
    assert done_item.reason == ""
    assert consultant.last_messages is not None
    assert consultant.last_messages[-1].plain_text() == "¿Cuánto es 2+2?"


async def test_running_out_of_editor_is_not_the_same_as_not_editing(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["ok"], name="anthropic", is_remote=True)

    done_item = await _consultation(bank, consultant).run(
        [], "suma dos y dos", None, conv_id=bank.conv, cancel=CancelToken()
    )

    assert done_item.question == "suma dos y dos"
    assert done_item.reason == DRAFTER_NOTE
    assert done_item.denied is False


def test_destination_is_consultant_name(bank: Bank) -> None:
    assert _consultation(bank, FakeProvider(name="anthropic")).destination == "anthropic"


async def test_a_down_editor_sends_the_request_as_is(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["ok"], name="anthropic", is_remote=True)
    drafter = FakeProvider(fail_with=ProviderUnavailable("ollama", "caido"))

    done_item = await _consultation(bank, consultant).run(
        _history(), "suma dos y dos", drafter, conv_id=bank.conv, cancel=CancelToken()
    )

    assert done_item.question == "suma dos y dos"
    assert consultant.last_messages is not None
    assert consultant.last_messages[-1].plain_text() == "suma dos y dos"
    assert done_item.response == "ok"
    assert done_item.denied is False
    assert "redactor" in done_item.reason


async def test_median_followed_question_after_a_failure_does_not_exit(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["ok"], name="anthropic", is_remote=True)
    drafter = FakeProvider(deltas=["¿Cuál es la mitad de ", "esta frase?"], raise_after=1)

    done_item = await _consultation(bank, consultant).run(
        [], "resume el documento", drafter, conv_id=bank.conv, cancel=CancelToken()
    )

    assert done_item.question == "resume el documento"
    assert done_item.reason == DRAFTER_NOTE
    assert done_item.response == "ok"
    assert consultant.last_messages is not None
    left = " ".join(m.plain_text() for m in consultant.last_messages)
    assert "¿Cuál es" not in left


async def test_an_editor_that_only_returns_degraded_spaces_equals(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["ok"], name="anthropic", is_remote=True)
    drafter = FakeProvider(deltas=["  ", "\n"])

    done_item = await _consultation(bank, consultant).run(
        [], "suma dos y dos", drafter, conv_id=bank.conv, cancel=CancelToken()
    )

    assert done_item.question == "suma dos y dos"
    assert done_item.denied is False
    assert "redactor" in done_item.reason


async def test_the_boundary_denies_the_consultation_and_leaves_its_row(bank: Bank) -> None:
    policy = _policy({"marcado": [{"tipo": "dni", "accion": "denegar"}]})
    consultant = FakeProvider(deltas=["NO DEBE SALIR"], name="anthropic", is_remote=True)
    drafter = FakeProvider(deltas=["¿Es válido el DNI 12345678Z?"])

    done_item = await _consultation(bank, consultant, policy=policy).run(
        [], "revisa mi documento", drafter, conv_id=bank.conv, cancel=CancelToken()
    )

    assert done_item.denied is True
    assert "anthropic" in done_item.reason
    assert done_item.response == ""
    assert consultant.calls == 0
    row = bank.rows()[0]
    assert row["decision"] == "denegado"
    assert row["disparador"] == "consulta"


async def test_the_boundary_also_evaluates_attached_context(bank: Bank) -> None:
    policy = _policy({"marcado": [{"tipo": "dni", "accion": "denegar"}]})
    consultant = FakeProvider(deltas=["NO DEBE SALIR"], name="anthropic", is_remote=True)
    drafter = FakeProvider(deltas=["¿Cuánto es 2+2?"])
    history = [_message("apunta esto: mi DNI es 12345678Z")]

    done_item = await _consultation(bank, consultant, mode="todo", policy=policy).run(
        history, "suma dos y dos", drafter, conv_id=bank.conv, cancel=CancelToken()
    )

    assert done_item.denied is True
    assert done_item.question == "¿Cuánto es 2+2?", "la pregunta estaba limpia: no es ella"
    assert consultant.calls == 0, "ni un byte salio"
    row = bank.rows()[0]
    assert (row["decision"], row["disparador"]) == ("denegado", "consulta")
    assert "dni" in str(row["marcas"])


async def test_the_denial_and_the_editor_note_coexist(bank: Bank) -> None:
    policy = _policy({"marcado": [{"tipo": "dni", "accion": "denegar"}]})
    question = "¿Es válido el DNI 12345678Z?"

    clean_text = await _consultation(
        bank,
        FakeProvider(deltas=["x"], name="anthropic", is_remote=True),
        policy=policy,
    ).run(
        [],
        "da igual lo que pida",
        FakeProvider(deltas=[question]),
        conv_id=bank.conv,
        cancel=CancelToken(),
    )
    broken = await _consultation(
        bank,
        FakeProvider(deltas=["x"], name="anthropic", is_remote=True),
        policy=policy,
    ).run(
        [],
        question,
        FakeProvider(fail_with=ProviderUnavailable("ollama", "caido")),
        conv_id=bank.conv,
        cancel=CancelToken(),
    )

    assert clean_text.denied is True
    assert broken.denied is True
    assert clean_text.reason != ""
    assert DRAFTER_NOTE not in clean_text.reason
    assert broken.question == question
    assert broken.reason == f"{clean_text.reason} ({DRAFTER_NOTE})"


async def test_the_editor_also_crosses_the_door(bank: Bank) -> None:
    policy = _policy({"marcado": [{"tipo": "dni", "accion": "denegar"}]})
    drafter = FakeProvider(deltas=["NO DEBE SALIR"], name="nube-redactora", is_remote=True)
    consultant = FakeProvider(deltas=["ok"], name="anthropic", is_remote=True)
    history = [_message("apunta esto: mi DNI es 12345678Z")]

    done_item = await _consultation(bank, consultant, mode="todo", policy=policy).run(
        history, "suma dos y dos", drafter, conv_id=bank.conv, cancel=CancelToken()
    )

    assert drafter.calls == 0, "ni un byte salio hacia el redactor remoto"
    decisions = [(f["destino"], f["decision"], f["disparador"]) for f in bank.rows()]
    assert ("nube-redactora", "denegado", "consulta") in decisions
    assert done_item.denied is True
    assert DRAFTER_NOTE in done_item.reason


async def test_a_local_editor_leaves_no_trace_at_the_boundary(bank: Bank) -> None:
    policy = _policy()
    consultant = FakeProvider(deltas=["42"], name="anthropic", is_remote=True)
    drafter = FakeProvider(deltas=["¿Cuál es la respuesta?"])

    done_item = await _consultation(bank, consultant, policy=policy).run(
        [], "pregunta lo de siempre", drafter, conv_id=bank.conv, cancel=CancelToken()
    )

    assert (done_item.response, drafter.calls) == ("42", 1)
    assert [(f["destino"], f["decision"]) for f in bank.rows()] == [("anthropic", "enviado")]
    assert len(bank.audit.for_conversation(bank.conv)) == 1


async def test_clean_consultation_leaves_sent_row_and_records_spending(bank: Bank) -> None:
    policy = _policy()
    consultant = FakeProvider(deltas=["cuarenta y dos"], name="anthropic", is_remote=True)
    drafter = FakeProvider(deltas=["¿Cuál es la respuesta?"])

    done_item = await _consultation(bank, consultant, policy=policy).run(
        [], "pregunta lo de siempre", drafter, conv_id=bank.conv, cancel=CancelToken()
    )

    assert done_item.denied is False
    assert done_item.response == "cuarenta y dos"
    row = bank.rows()[0]
    assert (row["decision"], row["disparador"]) == ("enviado", "consulta")
    egresses = bank.audit.for_conversation(bank.conv)
    assert len(egresses) == 1
    assert egresses[0]["proveedor"] == "anthropic"


async def test_a_fallen_consultant_does_not_kill_the_turn(bank: Bank) -> None:
    consultant = FakeProvider(fail_with=ProviderUnavailable("anthropic", "caido"), name="anthropic", is_remote=True)
    drafter = FakeProvider(deltas=["la pregunta"])

    done_item = await _consultation(bank, consultant).run([], "algo", drafter, conv_id=bank.conv, cancel=CancelToken())

    assert done_item.denied is True
    assert done_item.reason == "No se puede contactar con anthropic."
    assert (done_item.input_tokens, done_item.output_tokens, done_item.usd_cost) == (0, 0, None)
    assert done_item.response == ""


async def test_stop_before_starting_leaves_the_consultation_cancelled(bank: Bank) -> None:
    cancelled = CancelToken()
    cancelled.cancel()
    consultant = FakeProvider(deltas=["x"], name="anthropic", is_remote=True)
    drafter = FakeProvider(deltas=["la pregunta"])

    done_item = await _consultation(bank, consultant).run([], "algo", drafter, conv_id=bank.conv, cancel=cancelled)

    assert done_item.denied is True
    assert done_item.reason == CANCELLED_REASON
    assert done_item.response == ""


async def test_canceling_in_boundary_dialog_is_also_cancelled(bank: Bank) -> None:
    confirmer = FakeConfirmer(ConfirmationResponse(UserDecision.CANCEL))
    consultant = FakeProvider(deltas=["x"], name="anthropic", is_remote=True)
    drafter = FakeProvider(deltas=["¿Es válido el DNI 12345678Z?"])

    done_item = await _consultation(bank, consultant, policy=_policy(), confirmer=confirmer).run(
        [], "revisa mi documento", drafter, conv_id=bank.conv, cancel=CancelToken()
    )

    assert done_item.denied is True
    assert done_item.reason == "cancelado por el usuario"
    assert consultant.calls == 0
    assert bank.rows()[0]["decision"] == "cancelado"


async def test_the_spending_of_done_travels_in_the_result(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["a", "b", "c"], name="anthropic", is_remote=True)
    drafter = FakeProvider(deltas=["pregunta corta"])

    done_item = await _consultation(bank, consultant).run([], "algo", drafter, conv_id=bank.conv, cancel=CancelToken())

    assert done_item.response == "abc"
    assert done_item.output_tokens == 3
    assert done_item.input_tokens == max(1, (len(IDENTITY) + len("pregunta corta")) // 4)
    assert done_item.usd_cost is None


async def test_a_consultant_that_only_returns_spaces_is_not_a_response(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["  ", "\n"], name="anthropic", is_remote=True)
    drafter = FakeProvider(deltas=["la pregunta"])

    done_item = await _consultation(bank, consultant).run([], "algo", drafter, conv_id=bank.conv, cancel=CancelToken())

    assert done_item.denied is True
    assert done_item.reason == NO_RESPONSE_REASON
    assert done_item.response == ""
    assert done_item.output_tokens == 2


async def test_a_mute_consultant_does_not_pass_through_response(bank: Bank) -> None:
    consultant = FakeProvider(deltas=[], name="anthropic", is_remote=True)
    drafter = FakeProvider(deltas=["la pregunta"])

    done_item = await _consultation(bank, consultant).run([], "algo", drafter, conv_id=bank.conv, cancel=CancelToken())

    assert done_item.denied is True
    assert "no devolvió" in done_item.reason
    assert done_item.output_tokens == 0


async def test_a_door_that_blows_up_does_not_end_the_turn(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["x"], name="anthropic", is_remote=True)
    drafter = FakeProvider(deltas=["la pregunta"])
    consultation = Consultation(BrokenDoor(), consultant, _identity(), "pregunta", 2)  # type: ignore[arg-type]

    done_item = await consultation.run([], "algo", drafter, conv_id=bank.conv, cancel=CancelToken())

    assert done_item.denied is True
    assert (done_item.question, done_item.response) == ("algo", "")
    assert DRAFTER_NOTE in done_item.reason


async def test_consultation_with_response_says_it_succeeded(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["42"], name="anthropic", is_remote=True)
    drafter = FakeProvider(deltas=["la pregunta"])

    done_item = await _consultation(bank, consultant).run([], "algo", drafter, conv_id=bank.conv, cancel=CancelToken())

    assert (done_item.denied, done_item.left) == (False, True)


async def test_a_paid_empty_response_still_counts_as_an_egress(bank: Bank) -> None:
    consultant = FakeProvider(deltas=["  ", "\n"], name="anthropic", is_remote=True, usd_cost=0.002)
    drafter = FakeProvider(deltas=["la pregunta"])

    done_item = await _consultation(bank, consultant).run([], "algo", drafter, conv_id=bank.conv, cancel=CancelToken())

    assert (done_item.denied, done_item.left) == (True, True)
    assert done_item.reason == NO_RESPONSE_REASON
    assert (done_item.usd_cost, done_item.output_tokens) == (0.002, 2)


async def test_what_the_boundary_stopped_did_not_exit(bank: Bank) -> None:
    policy = _policy({"marcado": [{"tipo": "dni", "accion": "denegar"}]})
    consultant = FakeProvider(deltas=["NO DEBE SALIR"], name="anthropic", is_remote=True)
    drafter = FakeProvider(deltas=["¿Es válido el DNI 12345678Z?"])

    done_item = await _consultation(bank, consultant, policy=policy).run(
        [], "revisa mi documento", drafter, conv_id=bank.conv, cancel=CancelToken()
    )

    assert (done_item.denied, done_item.left) == (True, False)


async def test_stop_before_starting_neither_did_it_come_out(bank: Bank) -> None:
    cancelled = CancelToken()
    cancelled.cancel()
    consultant = FakeProvider(deltas=["x"], name="anthropic", is_remote=True)

    done_item = await _consultation(bank, consultant).run(
        [], "algo", FakeProvider(deltas=["la pregunta"]), conv_id=bank.conv, cancel=cancelled
    )

    assert (done_item.denied, done_item.left) == (True, False)


async def test_a_halfway_failure_does_not_claim_an_egress_it_doesnt_know(
    bank: Bank,
) -> None:
    consultant = FakeProvider(deltas=["media ", "respuesta"], raise_after=1, name="x", is_remote=True)
    drafter = FakeProvider(deltas=["la pregunta"])

    done_item = await _consultation(bank, consultant).run([], "algo", drafter, conv_id=bank.conv, cancel=CancelToken())

    assert (done_item.denied, done_item.left) == (True, False)
    assert (done_item.input_tokens, done_item.output_tokens, done_item.usd_cost) == (0, 0, None)
    assert done_item.reason != ""
