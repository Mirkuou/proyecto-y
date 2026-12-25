from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime

import pytest

from proyecto_y.boundary.classifier import LocalClassifier
from proyecto_y.boundary.config import boundary_config
from proyecto_y.boundary.policy import CONFIRMATION_SECONDS, BoundaryPolicy
from proyecto_y.domain.errors import ProviderUnavailable
from proyecto_y.domain.messages import Message, Role, TextPart, ToolResultPart, ToolUsePart
from proyecto_y.domain.streaming import CancelToken, StreamEvent, ToolSpec
from proyecto_y.providers.fake import FakeProvider


def _messages(*texts: str) -> list[Message]:
    return [Message(role=Role.USER, content=(TextPart(t),), created_at=datetime.now(UTC)) for t in texts]


def _policy(data: dict | None = None, provider: FakeProvider | None = None) -> BoundaryPolicy:
    classifier = None if provider is None else LocalClassifier(provider)
    return BoundaryPolicy(boundary_config(data or {}), classifier)


async def test_valid_dni_marks_without_paying_classifier() -> None:
    provider = FakeProvider(deltas=["NO"])
    policy = _policy(provider=provider)
    marks = await policy.evaluate(_messages("mi dni es 12345678Z"))
    assert [m.kind for m in marks] == ["dni"]
    assert marks[0].message_index == 0
    assert provider.calls == 0


async def test_invalid_dni_does_not_mark_and_classifier_decides() -> None:
    provider = FakeProvider(deltas=["NO"])
    policy = _policy(provider=provider)
    assert await policy.evaluate(_messages("el 12345678A no es de nadie")) == ()
    assert provider.calls == 1


async def test_the_dni_marks_notes_the_index_of_its_message() -> None:
    policy = _policy(provider=FakeProvider(deltas=["NO"]))
    marks = await policy.evaluate(_messages("hola", "toma: 12345678Z", "gracias"))
    assert marks[0].message_index == 1


VALID_DNI = "12345678Z"


def _with_parts(*parts: object, text: str = "") -> Message:
    content = ((TextPart(text),) if text else ()) + parts  # type: ignore[operator]
    return Message(role=Role.ASSISTANT, content=content, created_at=datetime.now(UTC))


async def test_dni_in_tool_result_marks() -> None:
    judge = FakeProvider(deltas=["NO"])
    policy = _policy(provider=judge)
    message = _with_parts(
        ToolResultPart(tool_use_id="t1", content=f"el cliente es {VALID_DNI}"),
        text="ahi lo tienes",
    )

    marks = await policy.evaluate([message])

    assert [m.kind for m in marks] == ["dni"]
    assert marks[0].message_index == 0
    assert VALID_DNI not in marks[0].excerpt
    assert VALID_DNI not in marks[0].hidden_datum
    assert "el cliente es" in marks[0].excerpt
    assert judge.calls == 0


async def test_dni_in_tool_arguments_marks() -> None:
    policy = _policy(provider=FakeProvider(deltas=["NO"]))
    message = _with_parts(ToolUsePart(id="t1", name="buscar", input={"consulta": f"expediente de {VALID_DNI}"}))

    marks = await policy.evaluate([message])

    assert [m.kind for m in marks] == ["dni"]
    assert VALID_DNI not in marks[0].excerpt


async def test_classifier_only_judges_prose() -> None:
    judge = FakeProvider(deltas=["NO"])
    policy = _policy(provider=judge)
    message = _with_parts(
        ToolResultPart(tool_use_id="t1", content='{"resultado": 4}'),
        text="mira esto",
    )

    await policy.evaluate([message])

    assert judge.calls == 1
    assert judge.last_messages is not None
    prompt = judge.last_messages[0].plain_text()
    assert "mira esto" in prompt
    assert "resultado" not in prompt


async def test_a_system_marking_does_not_blame_any_message() -> None:
    policy = _policy(provider=FakeProvider(deltas=["NO"]))
    system = Message(
        role=Role.SYSTEM,
        content=(TextPart(f"Eres Nova. Tono: el dni del usuario es {VALID_DNI}."),),
        created_at=datetime.now(UTC),
    )

    marks = await policy.evaluate([system, *_messages("hola")])

    assert [m.kind for m in marks] == ["dni"]
    assert marks[0].message_index == -1


async def test_the_system_message_is_not_passed_to_the_classifier() -> None:
    judge = FakeProvider(deltas=["NO"])
    policy = _policy(provider=judge)
    system = Message(
        role=Role.SYSTEM,
        content=(TextPart("Eres Nova. Responde de forma directa."),),
        created_at=datetime.now(UTC),
    )

    assert await policy.evaluate([system, *_messages("hola")]) == ()
    assert judge.calls == 1


async def test_patterns_look_at_system_message() -> None:
    system = Message(
        role=Role.SYSTEM,
        content=(TextPart("Eres Nova y tu dni es 12345678Z."),),
        created_at=datetime.now(UTC),
    )
    policy = _policy(provider=FakeProvider(deltas=["NO"]))

    marks = await policy.evaluate([system, *_messages("hola")])

    assert [m.kind for m in marks] == ["dni"]


async def test_a_own_regex_with_deny_marks() -> None:
    data = {"marcado": [{"nombre": "trabajo", "regex": "NominaEmpresa", "accion": "denegar"}]}
    policy = _policy(data, provider=FakeProvider(deltas=["NO"]))
    marks = await policy.evaluate(_messages("adjunto la nominaempresa de marzo"))
    assert [m.kind for m in marks] == ["regex:trabajo"]
    assert marks[0].action == "denegar"


async def test_classifier_marks_when_patterns_fall_silent() -> None:
    policy = _policy(provider=FakeProvider(deltas=["SI: datos medicos"]))
    marks = await policy.evaluate(_messages("me duele el pecho al respirar"))
    assert [m.kind for m in marks] == ["clasificador"]
    assert marks[0].reason == "datos medicos"


async def test_no_classifier_is_structural_marking() -> None:
    policy = _policy(provider=None)
    marks = await policy.evaluate(_messages("hola"))
    assert [m.kind for m in marks] == ["clasificador_caido"]
    assert marks[0].message_index == -1


async def test_classifier_that_fails_is_structural_marking() -> None:
    policy = _policy(provider=FakeProvider(fail_with=ProviderUnavailable("f", "caido")))
    marks = await policy.evaluate(_messages("hola"))
    assert [m.kind for m in marks] == ["clasificador_caido"]


class _SequentialProvider:
    name = "secuencial"
    model = "fake-seq"
    supports_tools = True
    supports_images = True
    context_limit = 8192
    is_remote = False

    def __init__(self, *providers: FakeProvider) -> None:
        self._providers = list(providers)
        self._call_made = 0

    def count_tokens(self, messages: Sequence[Message]) -> int:
        return sum(len(m.plain_text()) for m in messages)

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        cancel: CancelToken,
    ) -> AsyncIterator[StreamEvent]:
        provider = self._providers[self._call_made]
        self._call_made += 1
        async for event in provider.stream(messages, tools=tools, cancel=cancel):
            yield event


async def test_fallen_records_the_index_of_the_message_that_failed() -> None:
    sequential = _SequentialProvider(
        FakeProvider(deltas=["NO"]),
        FakeProvider(fail_with=ProviderUnavailable("f", "caido")),
    )
    policy = BoundaryPolicy(boundary_config({}), LocalClassifier(sequential))
    marks = await policy.evaluate(_messages("hola", "adios"))
    assert [m.kind for m in marks] == ["clasificador_caido"]
    assert marks[0].message_index == 1


async def test_remember_type_promotes_to_deny_in_memory() -> None:
    policy = _policy(provider=FakeProvider(deltas=["NO"]))
    policy.remember_kind("dni")
    marks = await policy.evaluate(_messages("dni 12345678Z"))
    assert marks[0].action == "denegar"


def test_remember_type_rejects_non_integrated_types() -> None:
    policy = _policy()
    with pytest.raises(ValueError):
        policy.remember_kind("regex:trabajo")


def test_dialog_deadline_is_120_seconds() -> None:
    assert CONFIRMATION_SECONDS == 120.0


def test_the_mode_comes_from_the_config() -> None:
    policy = _policy({"delegacion": {"modo": "activo"}})
    assert policy.mode == "activo"


def test_rules_come_from_config() -> None:
    data = {"regla": [{"nombre": "revisiones", "si_contiene": ["revision"], "proveedor": "x"}]}
    policy = _policy(data)
    assert [r.name for r in policy.rules] == ["revisiones"]


async def test_the_extract_from_a_regex_does_not_allow_escaping_a_neighbor_dni() -> None:
    data = {"marcado": [{"nombre": "trabajo", "regex": "NominaEmpresa", "accion": "preguntar"}]}
    policy = _policy(data, provider=FakeProvider(deltas=["NO"]))
    marks = await policy.evaluate(_messages("clave NominaEmpresa junto a un dni 12345678Z"))
    by_kind = {m.kind: m for m in marks}
    assert "12345678Z" not in by_kind["regex:trabajo"].excerpt
    assert "12345***Z" in by_kind["regex:trabajo"].excerpt
    assert "12345678Z" not in by_kind["dni"].excerpt
    assert "NominaEmpresa" not in by_kind["dni"].excerpt


async def test_a_repeated_regex_also_masks_its_second_occurrence() -> None:
    data = {"marcado": [{"nombre": "trabajo", "regex": "NominaEmpresa", "accion": "preguntar"}]}
    policy = _policy(data, provider=FakeProvider(deltas=["NO"]))
    text = "NominaEmpresa dni 12345678Z y otra NominaEmpresa"
    marks = await policy.evaluate(_messages(text))
    assert [m.kind for m in marks] == ["dni", "regex:trabajo"]
    assert all("NominaEmpresa" not in m.excerpt for m in marks)


async def test_regex_mark_notes_message_index() -> None:
    data = {"marcado": [{"nombre": "trabajo", "regex": "NominaEmpresa", "accion": "preguntar"}]}
    policy = _policy(data, provider=FakeProvider(deltas=["NO"]))
    marks = await policy.evaluate(_messages("hola", "nada aqui", "la NominaEmpresa de marzo"))
    assert [m.kind for m in marks] == ["regex:trabajo"]
    assert marks[0].message_index == 2


async def test_cancel_before_eval_causes_classifier_to_crash() -> None:
    cancel = CancelToken()
    cancel.cancel()
    policy = _policy(provider=FakeProvider(deltas=["NO"]))
    marks = await policy.evaluate(_messages("hola"), cancel=cancel)
    assert [m.kind for m in marks] == ["clasificador_caido"]
