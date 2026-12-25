from datetime import UTC, datetime
from pathlib import Path

import pytest

from proyecto_y.domain.messages import (
    EventPart,
    ImagePart,
    MemoryPart,
    Message,
    ReasoningPart,
    Role,
    TextPart,
)
from proyecto_y.storage.db import open_db
from proyecto_y.storage.repositories import AuditRepository, ConversationRepository


@pytest.fixture
def audit(tmp_path: Path) -> tuple[AuditRepository, int]:
    conn = open_db(tmp_path / "a.db")
    return AuditRepository(conn), ConversationRepository(conn).create("c")


def _messages(text: str) -> list[Message]:
    return [Message(role=Role.USER, content=(TextPart(text),), created_at=datetime.now(UTC))]


def test_registers_output_from_machine(audit) -> None:  # type: ignore[no-untyped-def]
    repo, conv = audit
    repo.record(
        conv,
        "anthropic",
        "claude",
        _messages("hola"),
        input_tokens=100,
        output_tokens=50,
        usd_cost=0.003,
    )
    (row,) = repo.for_conversation(conv)
    assert row["proveedor"] == "anthropic"
    assert row["tokens_entrada"] == 100
    assert row["coste_usd"] == pytest.approx(0.003)


def test_summary_trims_to_200_characters_and_counts_parts(audit) -> None:  # type: ignore[no-untyped-def]
    repo, conv = audit
    messages = [
        Message(
            role=Role.USER,
            content=(TextPart("x" * 500), ImagePart(b"y", "image/png")),
            created_at=datetime.now(UTC),
        )
    ]
    repo.record(
        conv,
        "openai",
        "gpt",
        messages,
        input_tokens=1,
        output_tokens=1,
        usd_cost=None,
    )
    summary = repo.for_conversation(conv)[0]["resumen"]
    assert len(summary) < 300
    assert "1 texto" in summary
    assert "1 imagen" in summary


def test_summary_counts_memory_part_as_memory(audit) -> None:  # type: ignore[no-untyped-def]
    repo, conv = audit
    messages = [
        Message(
            role=Role.ASSISTANT,
            content=(
                MemoryPart(memories=(), fragments=()),
                TextPart("hola"),
            ),
            created_at=datetime.now(UTC),
        )
    ]
    repo.record(
        conv,
        "anthropic",
        "claude",
        messages,
        input_tokens=1,
        output_tokens=1,
        usd_cost=None,
    )
    summary = repo.for_conversation(conv)[0]["resumen"]
    assert "1 memoria" in summary
    assert "1 texto" in summary


def test_summary_counts_event_parts(audit) -> None:  # type: ignore[no-untyped-def]
    repo, conv = audit
    messages = [
        Message(
            role=Role.USER,
            content=(
                EventPart(
                    kind="carpeta",
                    text="llego archivo.pdf",
                    detail="Descargas",
                    moment=datetime.now(UTC),
                    for_model="x",
                ),
            ),
            created_at=datetime.now(UTC),
        )
    ]
    repo.record(conv, "local", "modelo", messages, input_tokens=1, output_tokens=1, usd_cost=None)
    summary = repo.for_conversation(conv)[0]["resumen"]
    assert "1 evento" in summary


def test_summary_counts_reasoning_as_reasoning(audit) -> None:  # type: ignore[no-untyped-def]
    assert AuditRepository._name(ReasoningPart("x", 1.5)) == "razonamiento"

    repo, conv = audit
    messages = [
        Message(
            role=Role.ASSISTANT,
            content=(ReasoningPart("ZZZ-SECRETO", 3.0), TextPart("hola")),
            created_at=datetime.now(UTC),
        )
    ]
    repo.record(conv, "local", "modelo", messages, input_tokens=1, output_tokens=1, usd_cost=None)
    summary = repo.for_conversation(conv)[0]["resumen"]
    assert "1 razonamiento" in summary
    assert "1 texto" in summary
    assert "ZZZ-SECRETO" not in summary


def test_unknown_cost_is_saved_as_null(audit) -> None:  # type: ignore[no-untyped-def]
    repo, conv = audit
    repo.record(
        conv,
        "ollama",
        "qwen3.5:9b",
        _messages("hola"),
        input_tokens=10,
        output_tokens=5,
        usd_cost=None,
    )
    assert repo.for_conversation(conv)[0]["coste_usd"] is None


def test_total_spending_sums_only_the_known(audit) -> None:  # type: ignore[no-untyped-def]
    repo, conv = audit
    repo.record(conv, "openai", "gpt", _messages("a"), input_tokens=1, output_tokens=1, usd_cost=0.01)
    repo.record(conv, "ollama", "qwen", _messages("b"), input_tokens=1, output_tokens=1, usd_cost=None)
    repo.record(conv, "openai", "gpt", _messages("c"), input_tokens=1, output_tokens=1, usd_cost=0.02)
    assert repo.total_cost() == pytest.approx(0.03)


def test_without_logs_spending_is_zero(audit) -> None:  # type: ignore[no-untyped-def]
    repo, _ = audit
    assert repo.total_cost() == 0.0


def test_the_estimated_consumption_is_marked_in_the_summary(audit) -> None:  # type: ignore[no-untyped-def]
    repo, conv = audit
    repo.record(
        conv,
        "openrouter",
        "x",
        _messages("hola"),
        input_tokens=10,
        output_tokens=5,
        usd_cost=None,
        estimated_value=True,
    )
    assert "(estimado)" in repo.for_conversation(conv)[0]["resumen"]


def test_spending_can_be_constrained_by_conversation(audit) -> None:  # type: ignore[no-untyped-def]
    repo, conv = audit
    another = ConversationRepository(repo._conn).create("otra")
    repo.record(conv, "openai", "gpt", _messages("a"), input_tokens=1, output_tokens=1, usd_cost=0.01)
    repo.record(another, "openai", "gpt", _messages("b"), input_tokens=1, output_tokens=1, usd_cost=0.05)

    assert repo.total_cost(conv_id=conv) == pytest.approx(0.01)
    assert repo.total_cost() == pytest.approx(0.06)


def test_an_explicit_summary_is_written_exactly_as_is(audit) -> None:  # type: ignore[no-untyped-def]
    repo, conv = audit
    repo.record(
        conv,
        "openai",
        "openai-stt:x",
        [],
        input_tokens=0,
        output_tokens=0,
        usd_cost=0.001,
        summary="🎤 4,2 s",
    )
    assert repo.for_conversation(conv)[0]["resumen"] == "🎤 4,2 s"


def test_an_explicit_summary_is_not_marked_as_estimated(audit) -> None:  # type: ignore[no-untyped-def]
    repo, conv = audit
    repo.record(
        conv,
        "openai",
        "openai-tts:x",
        [],
        input_tokens=0,
        output_tokens=0,
        usd_cost=None,
        estimated_value=True,
        summary="🔊 812 caracteres",
    )
    assert repo.for_conversation(conv)[0]["resumen"] == "🔊 812 caracteres"


def test_an_explicit_summary_also_respects_the_limit(audit) -> None:  # type: ignore[no-untyped-def]
    repo, conv = audit
    length = "🔊 " + "a" * 400
    repo.record(
        conv,
        "openai",
        "openai-tts:x",
        [],
        input_tokens=0,
        output_tokens=0,
        usd_cost=None,
        summary=length,
    )
    saved = repo.for_conversation(conv)[0]["resumen"]
    assert len(saved) == AuditRepository.MAX_SUMMARY
    assert saved == length[: AuditRepository.MAX_SUMMARY]
