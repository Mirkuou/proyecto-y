import asyncio

import pytest

from proyecto_y.domain.errors import ProviderUnavailable
from proyecto_y.domain.streaming import (
    CancelToken,
    Done,
    Failed,
    TextDelta,
    ToolSpec,
    ToolUseDelta,
    ToolUseStart,
    Usage,
    indicates_cut,
)


def test_usage_admits_unknown_cost_in_local_providers() -> None:
    local = Usage(input_tokens=10, output_tokens=5, cost_usd=None)
    remote = Usage(input_tokens=10, output_tokens=5, cost_usd=0.002)
    assert local.cost_usd is None
    assert remote.cost_usd == 0.002


def test_events_carry_what_consumer_needs() -> None:
    assert TextDelta("hola").text == "hola"
    assert ToolUseStart(id="t1", name="buscar").name == "buscar"
    assert ToolUseDelta(id="t1", partial_json='{"q":').partial_json == '{"q":'
    assert Done(usage=Usage(1, 1, None), stop_reason="end_turn").stop_reason == "end_turn"
    assert isinstance(Failed(ProviderUnavailable("fake", "caido")).error, ProviderUnavailable)


def test_recognizes_truncation_reasons_of_each_provider() -> None:
    assert indicates_cut("max_tokens")
    assert indicates_cut("length")
    assert not indicates_cut("stop")
    assert not indicates_cut("end_turn")


def test_an_unknown_stop_reason_is_treated_as_cut() -> None:
    assert indicates_cut("motivo_que_nadie_ha_visto")
    assert indicates_cut("content_filter")
    assert indicates_cut("")


def test_a_done_by_cut_is_distinguished_from_a_normal_one() -> None:
    truncated = Done(usage=Usage(1, 1, None), stop_reason="max_tokens")
    complete = Done(usage=Usage(1, 1, None), stop_reason="end_turn")
    assert indicates_cut(truncated.stop_reason)
    assert not indicates_cut(complete.stop_reason)


def test_tool_spec_carries_input_schema() -> None:
    spec = ToolSpec(
        name="buscar",
        description="Busca en la memoria",
        input_schema={"type": "object", "properties": {"q": {"type": "string"}}},
    )
    assert spec.input_schema["type"] == "object"


async def test_cancel_token_starts_without_canceling() -> None:
    assert CancelToken().cancelled is False


async def test_cancel_token_wakes_waiter() -> None:
    token = CancelToken()
    waiting = asyncio.create_task(token.wait())
    await asyncio.sleep(0)
    assert not waiting.done()

    token.cancel()
    await asyncio.wait_for(waiting, timeout=1.0)
    assert token.cancelled is True


async def test_cancel_twice_does_not_fail() -> None:
    token = CancelToken()
    token.cancel()
    token.cancel()
    assert token.cancelled is True


def test_rerouted_is_a_stream_event() -> None:
    from typing import get_args

    from proyecto_y.domain.streaming import Rerouted, StreamEvent

    event = Rerouted(original_target="anthropic", reason="hay un DNI")
    assert type(event) in get_args(StreamEvent)
    assert event.original_target == "anthropic"


def test_started_and_executed_consultation_events_are_stream_events() -> None:
    from typing import get_args

    from proyecto_y.domain.streaming import ConsultationDone, ConsultationStarted, StreamEvent

    started = ConsultationStarted(destination="anthropic")
    done_item = ConsultationDone(
        destination="anthropic",
        question="que es X",
        response="X es...",
        input_tokens=10,
        output_tokens=20,
        usd_cost=0.002,
    )
    denied = ConsultationDone(
        destination="anthropic",
        question="que es X",
        response="",
        input_tokens=0,
        output_tokens=0,
        usd_cost=None,
        denied=True,
        reason="hay un DNI",
    )

    assert type(started) in get_args(StreamEvent)
    assert type(done_item) in get_args(StreamEvent)
    assert started.destination == "anthropic"
    assert done_item.response == "X es..."
    assert done_item.denied is False
    assert done_item.reason == ""
    assert denied.denied is True
    assert denied.reason == "hay un DNI"


def test_fired_event_is_a_stream_event() -> None:
    from datetime import UTC, datetime
    from typing import get_args

    from proyecto_y.domain.streaming import FiredEvent, StreamEvent

    fired = FiredEvent(
        event_id=1,
        conv_id=2,
        kind="carpeta",
        text="llego archivo.pdf",
        detail="Descargas: 1 archivo",
        moment=datetime.now(UTC),
        lost=False,
    )
    assert type(fired) in get_args(StreamEvent)
    assert fired.kind == "carpeta"
    assert fired.lost is False


def test_scheduled_event_is_a_stream_event() -> None:
    from typing import get_args

    from proyecto_y.domain.streaming import ScheduledEvent, StreamEvent

    scheduled = ScheduledEvent(
        tool="programar_recordatorio",
        description="jueves 5 de septiembre, 09:00 (UTC-5), una vez",
        detail="tomar la medicacion",
        reason="",
    )
    denied = ScheduledEvent(
        tool="vigilar",
        description="Descargas",
        detail="",
        reason="para vigilar hace falta «Permitir siempre»",
    )
    assert type(scheduled) in get_args(StreamEvent)
    assert type(denied) in get_args(StreamEvent)
    assert scheduled.reason == ""
    assert denied.reason != ""


def test_consultation_made_does_not_claim_undeclared_egress() -> None:
    from proyecto_y.domain.streaming import ConsultationDone

    done_item = ConsultationDone(
        destination="anthropic",
        question="que es X",
        response="",
        input_tokens=0,
        output_tokens=0,
        usd_cost=None,
    )
    assert done_item.left is False


def test_used_memory_is_a_stream_event() -> None:
    import dataclasses
    from typing import get_args

    from proyecto_y.domain.messages import MemoryPart, SeenMemory
    from proyecto_y.domain.streaming import StreamEvent, UsedMemory

    part = MemoryPart(memories=(SeenMemory(1, "usuario", "12/07/2026", "alergia"),), fragments=())
    event = UsedMemory(part=part)

    assert type(event) in get_args(StreamEvent)
    assert event.__slots__
    assert event.part is part
    with pytest.raises(dataclasses.FrozenInstanceError):
        event.part = part  # type: ignore[misc]


def test_created_memory_action_is_a_stream_event() -> None:
    import dataclasses
    from typing import get_args

    from proyecto_y.domain.streaming import MemoryActionDone, StreamEvent

    done_item = MemoryActionDone(operation="recordar", number=3, text="alergia", reason="")
    denied = MemoryActionDone(operation="recordar", number=0, text="alergia", reason="tope")

    assert type(done_item) in get_args(StreamEvent)
    assert done_item.__slots__
    assert done_item.reason == ""
    assert denied.number == 0
    assert denied.reason == "tope"
    with pytest.raises(dataclasses.FrozenInstanceError):
        done_item.number = 0  # type: ignore[misc]


def test_created_voice_is_not_a_stream_event() -> None:
    from typing import get_args

    from proyecto_y.domain.streaming import StreamEvent, VoiceDone

    assert VoiceDone not in get_args(StreamEvent)


def test_created_voice_has_safe_defaults() -> None:
    from proyecto_y.domain.streaming import VoiceDone

    done_item = VoiceDone(
        destination="whisper-cpu",
        action="transcribir",
        seconds=1.5,
        characters=0,
        usd_cost=None,
    )
    assert done_item.denied is False
    assert done_item.reason == ""


def test_created_voice_is_frozen_and_has_slots() -> None:
    import dataclasses

    from proyecto_y.domain.streaming import VoiceDone

    done_item = VoiceDone(
        destination="piper",
        action="hablar",
        seconds=0.0,
        characters=12,
        usd_cost=None,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        done_item.destination = "otro"  # type: ignore[misc]

    field_names = tuple(field_name.name for field_name in dataclasses.fields(VoiceDone))
    assert VoiceDone.__slots__ == field_names


def test_document_action_is_a_stream_event() -> None:
    import dataclasses
    from typing import get_args

    from proyecto_y.domain.documents import READ_OPERATION, SEARCH_OPERATION
    from proyecto_y.domain.streaming import DocumentAction, StreamEvent

    searched = DocumentAction(
        operation=SEARCH_OPERATION,
        consultation="fianza",
        file="",
        where="",
        how_many=3,
        reason="",
    )
    read_item = DocumentAction(
        operation=READ_OPERATION,
        consultation="",
        file="contrato.pdf",
        where="p. 3-5",
        how_many=0,
        reason="",
    )

    assert type(searched) in get_args(StreamEvent)
    assert type(read_item) in get_args(StreamEvent)
    assert searched.how_many == 3
    assert read_item.file == "contrato.pdf"
    assert read_item.where == "p. 3-5"
    with pytest.raises(dataclasses.FrozenInstanceError):
        searched.how_many = 0  # type: ignore[misc]


def test_document_action_is_frozen_and_has_slots() -> None:
    import dataclasses

    from proyecto_y.domain.streaming import DocumentAction

    field_names = tuple(field_name.name for field_name in dataclasses.fields(DocumentAction))
    assert field_names == ("operation", "consultation", "file", "where", "how_many", "reason")
    assert DocumentAction.__slots__ == field_names


def test_a_denied_read_takes_its_reason_and_no_chunk() -> None:
    from proyecto_y.domain.documents import READ_OPERATION
    from proyecto_y.domain.streaming import DocumentAction

    denied = DocumentAction(
        operation=READ_OPERATION,
        consultation="",
        file="agenda.txt",
        where="",
        how_many=0,
        reason="fuera de las carpetas indexadas",
    )
    assert denied.how_many == 0
    assert denied.reason == "fuera de las carpetas indexadas"


def test_reasoning_delta_is_a_stream_event() -> None:
    import dataclasses
    from typing import get_args

    from proyecto_y.domain.streaming import ReasoningDelta, StreamEvent

    chunk = ReasoningDelta("Veamos: el usuario pide...")

    assert ReasoningDelta in get_args(StreamEvent)
    assert chunk.text == "Veamos: el usuario pide..."
    assert ReasoningDelta.__slots__ == ("text",)
    with pytest.raises(dataclasses.FrozenInstanceError):
        chunk.text = "otro"  # type: ignore[misc]


def test_reasoning_done_is_a_stream_event_and_carries_the_part() -> None:
    import dataclasses
    from typing import get_args

    from proyecto_y.domain.messages import ReasoningPart
    from proyecto_y.domain.streaming import ReasoningDone, StreamEvent

    part = ReasoningPart("Veamos...", 17.2, is_finished=False)
    done = ReasoningDone(part=part)

    assert ReasoningDone in get_args(StreamEvent)
    assert done.part is part
    assert ReasoningDone.__slots__ == ("part",)
    with pytest.raises(dataclasses.FrozenInstanceError):
        done.part = part  # type: ignore[misc]


def test_with_reasoning_shutdown_does_not_add_any_argument() -> None:
    from proyecto_y.domain.streaming import with_reasoning

    assert with_reasoning(False) == {}


def test_with_reasoning_on_requests_reasoning() -> None:
    from proyecto_y.domain.streaming import with_reasoning

    assert with_reasoning(True) == {"think": True}
    assert with_reasoning(True)["think"] is True
