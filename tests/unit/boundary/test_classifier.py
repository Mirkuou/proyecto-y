from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from pathlib import Path

from proyecto_y.boundary.classifier import LocalClassifier, Verdict
from proyecto_y.boundary.config import boundary_config
from proyecto_y.boundary.policy import BoundaryPolicy
from proyecto_y.domain.errors import ProviderUnavailable
from proyecto_y.domain.messages import Message, Role, TextPart
from proyecto_y.domain.streaming import CancelToken, Failed, StreamEvent, TextDelta, ToolSpec
from proyecto_y.orchestration.policy_gate import PolicyGate
from proyecto_y.providers.fake import FakeProvider
from proyecto_y.storage.db import open_db
from proyecto_y.storage.repositories import (
    AuditRepository,
    BoundaryRepository,
    ConversationRepository,
)


def _message(text: str) -> Message:
    return Message(role=Role.USER, content=(TextPart(text),), created_at=datetime.now(UTC))


class _ProviderHalfwayFailure:
    def __init__(self) -> None:
        self.name = "fallo_a_mitad"
        self.model = "m"
        self.supports_tools = False
        self.supports_images = False
        self.context_limit = 8192
        self.is_remote = False
        self.calls = 0

    def count_tokens(self, messages: Sequence[Message]) -> int:
        return 0

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        cancel: CancelToken,
    ) -> AsyncIterator[StreamEvent]:
        self.calls += 1
        yield TextDelta("NO")
        yield Failed(ProviderUnavailable("fallo_a_mitad", "caido a mitad de la respuesta"))


class _ProviderBlowsUp:
    def __init__(self) -> None:
        self.name = "revienta"
        self.model = "m"
        self.supports_tools = False
        self.supports_images = False
        self.context_limit = 8192
        self.is_remote = False
        self.calls = 0

    def count_tokens(self, messages: Sequence[Message]) -> int:
        return 0

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        cancel: CancelToken,
    ) -> AsyncIterator[StreamEvent]:
        self.calls += 1
        yield TextDelta("NO")
        raise RuntimeError("fallo crudo simulado a mitad de la respuesta")


async def test_if_with_reason_it_is_interpreted() -> None:
    provider = FakeProvider(deltas=["SI: datos", " medicos"])
    verdict = await LocalClassifier(provider).classify(_message("me duele aqui"))
    assert verdict == Verdict(True, reason="datos medicos")


async def test_no_interpreted() -> None:
    provider = FakeProvider(deltas=["NO"])
    verdict = await LocalClassifier(provider).classify(_message("hola"))
    assert verdict == Verdict(False, reason="")


async def test_unintelligible_response_is_none() -> None:
    provider = FakeProvider(deltas=["pues no sabria decirte"])
    assert await LocalClassifier(provider).classify(_message("hola")) is None


async def test_provider_failure_is_none() -> None:
    provider = FakeProvider(fail_with=ProviderUnavailable("fake", "caido"))
    assert await LocalClassifier(provider).classify(_message("hola")) is None


async def test_the_cache_causes_the_same_message_to_make_a_call() -> None:
    provider = FakeProvider(deltas=["NO"])
    classifier = LocalClassifier(provider)
    message = _message("hola")
    await classifier.classify(message)
    await classifier.classify(message)
    assert provider.calls == 1


async def test_an_unplanned_failure_is_not_cached_and_retries() -> None:
    provider = FakeProvider(deltas=["pues no se"])
    classifier = LocalClassifier(provider)
    message = _message("hola")
    assert await classifier.classify(message) is None
    await classifier.classify(message)
    assert provider.calls == 2


async def test_phone_clues_enter_the_prompt() -> None:
    provider = FakeProvider(deltas=["NO"])
    await LocalClassifier(provider).classify(_message("llama al 612345678"))
    assert provider.last_messages is not None
    prompt = provider.last_messages[0].plain_text()
    assert "PISTA" in prompt
    assert "telefono" in prompt


async def test_the_prompt_carries_the_message_text() -> None:
    provider = FakeProvider(deltas=["NO"])
    await LocalClassifier(provider).classify(_message("texto muy concreto"))
    assert provider.last_messages is not None
    assert "texto muy concreto" in provider.last_messages[0].plain_text()


async def test_note_with_two_colons_is_not_clean() -> None:
    provider = FakeProvider(deltas=["NOTA: contiene un DNI"])
    assert await LocalClassifier(provider).classify(_message("hola")) is None


async def test_no_doubt_it_is_not_clean() -> None:
    provider = FakeProvider(deltas=["No cabe duda: contiene datos medicos"])
    assert await LocalClassifier(provider).classify(_message("hola")) is None


async def test_name_is_not_clean() -> None:
    provider = FakeProvider(deltas=["NOMBRE: Juan Perez Garcia (dato personal)"])
    assert await LocalClassifier(provider).classify(_message("hola")) is None


async def test_without_dot_it_is_clean() -> None:
    provider = FakeProvider(deltas=["NO."])
    assert await LocalClassifier(provider).classify(_message("hola")) == Verdict(False)


async def test_not_decorated_with_asterisks_is_clean() -> None:
    provider = FakeProvider(deltas=["**NO**"])
    assert await LocalClassifier(provider).classify(_message("hola")) == Verdict(False)


async def test_no_text_following_on_another_line_is_clean() -> None:
    provider = FakeProvider(deltas=["NO\n\nEl mensaje no contiene nada"])
    assert await LocalClassifier(provider).classify(_message("hola")) == Verdict(False)


async def test_if_with_comma_without_extra_colons_extract_reason() -> None:
    provider = FakeProvider(deltas=["Si, contiene datos"])
    verdict = await LocalClassifier(provider).classify(_message("hola"))
    assert verdict == Verdict(True, reason="contiene datos")


async def test_if_decorated_with_asterisks_it_is_interpreted() -> None:
    provider = FakeProvider(deltas=["**SI**: telefono"])
    verdict = await LocalClassifier(provider).classify(_message("hola"))
    assert verdict == Verdict(True, reason="telefono")


async def test_if_accented_is_interpreted() -> None:
    provider = FakeProvider(deltas=["SÍ: telefono"])
    verdict = await LocalClassifier(provider).classify(_message("hola"))
    assert verdict == Verdict(True, reason="telefono")


async def test_the_reason_truncates_at_120_characters() -> None:
    provider = FakeProvider(deltas=["SI: " + "a" * 200])
    verdict = await LocalClassifier(provider).classify(_message("hola"))
    assert verdict is not None
    assert len(verdict.reason) == 120


async def test_failure_at_middle_of_stream_is_none_and_not_caught() -> None:
    provider = _ProviderHalfwayFailure()
    classifier = LocalClassifier(provider)
    message = _message("hola")
    assert await classifier.classify(message) is None
    assert await classifier.classify(message) is None
    assert provider.calls == 2


async def test_raw_exception_halfway_through_stream_is_none_and_not_cached() -> None:
    provider = _ProviderBlowsUp()
    classifier = LocalClassifier(provider)
    message = _message("hola")
    assert await classifier.classify(message) is None
    assert await classifier.classify(message) is None
    assert provider.calls == 2


async def test_pre_cancelled_token_returns_none_and_is_not_cached() -> None:
    provider = FakeProvider(deltas=["NO"])
    classifier = LocalClassifier(provider)
    message = _message("hola")
    token = CancelToken()
    token.cancel()

    assert await classifier.classify(message, cancel=token) is None
    assert await classifier.classify(message) == Verdict(False)


async def test_a_remote_turn_that_reasons_does_not_make_the_classifier_reason(
    tmp_path: Path,
) -> None:
    judge = FakeProvider(deltas=["NO"], reasoning=["lo pienso"], name="casa")
    cloud = FakeProvider(deltas=["hola"], name="nube", is_remote=True)
    conn = open_db(tmp_path / "a.db")
    conv = ConversationRepository(conn).create("c")
    gate = PolicyGate(
        AuditRepository(conn),
        policy=BoundaryPolicy(boundary_config({}), LocalClassifier(judge)),
        boundary=BoundaryRepository(conn),
    )

    events = [e async for e in gate.send(cloud, [_message("hola")], conv_id=conv, cancel=CancelToken(), think=True)]

    assert judge.reason_per_call == [False]
    assert cloud.reason_per_call == [True]
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["hola"]
