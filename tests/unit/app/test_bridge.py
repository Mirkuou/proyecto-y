import ast
import asyncio
import json
import ntpath
import sqlite3
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QTimer
from PySide6.QtWidgets import QPushButton
from pytestqt.qtbot import QtBot

import proyecto_y.app.services as services_module
import proyecto_y.voice.wiring as module_wiring
from proyecto_y.app import bridge
from proyecto_y.app.bridge import Engine
from proyecto_y.app.notifier import MuteNotifier
from proyecto_y.app.services import REASON_CHECKING, REASON_FAILED, Services
from proyecto_y.boundary.config import boundary_config
from proyecto_y.boundary.policy import (
    ConfirmationRequest,
    ConfirmationResponse,
    UserDecision,
)
from proyecto_y.config.permissions import add_folder, permissions_config
from proyecto_y.config.toml_io import read_toml
from proyecto_y.documents import watch as watch_module
from proyecto_y.domain.errors import InternalFailure, ProviderUnavailable
from proyecto_y.domain.events import (
    Event,
    EventState,
    EventType,
    FolderTrigger,
    ReminderTrigger,
    Repetition,
)
from proyecto_y.domain.messages import (
    MemoryPart,
    Message,
    MessageStatus,
    ReasoningPart,
    TextPart,
    ToolResultPart,
    ToolUsePart,
)
from proyecto_y.domain.streaming import (
    CancelToken,
    Done,
    Failed,
    MemoryActionDone,
    ReasoningDelta,
    ReasoningDone,
    StreamEvent,
    TextDelta,
    ToolSpec,
    Usage,
    VoiceDone,
)
from proyecto_y.events.folders import FolderWatcher
from proyecto_y.events.native import Resumed
from proyecto_y.mcp.client import McpResult, McpTool
from proyecto_y.mcp.mcp_guardian import McpPermissionDecision, McpPermissionRequest, McpPermissionResponse
from proyecto_y.memory.index import CONSULTATION_SECONDS
from proyecto_y.permissions.guardian import PermissionDecision, PermissionRequest, PermissionResponse
from proyecto_y.providers.embeddings import EmbeddingsError
from proyecto_y.providers.estimation import estimate_tokens
from proyecto_y.providers.fake import FakeEmbedder, FakeProvider
from proyecto_y.providers.ollama import OllamaProvider
from proyecto_y.storage.db import open_db
from proyecto_y.storage.repositories import ConversationRepository, EventsRepository
from proyecto_y.tools.files import READ_NAME
from proyecto_y.voice.engines import Audio, AudioChunk, ModelFile, Transcription, VoiceError
from proyecto_y.voice.models import whisper_files
from unit.voice.doubles import (
    ONLY_LOCAL,
    WITH_VOICE,
    WITH_VOICE_IN_DICTATION,
    FakeFactory,
    FakeSttEngine,
    FakeTtsEngine,
    audio,
)


@pytest.fixture
def engine(tmp_path: Path, qapp: object) -> Iterator[Engine]:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    m = Engine(tmp_path / "t.db", config)
    m.start_up()
    yield m
    m.shut_down()


def _set_provider(engine: Engine, provider: FakeProvider) -> int:
    from proyecto_y.providers.catalog import ProviderCatalog

    catalog = ProviderCatalog({provider.name: provider})
    engine._on_engine(lambda: engine.services.use_catalog(catalog))
    return engine.create_conversation("prueba")


def test_a_short_question_returns_its_result(engine: Engine) -> None:
    conv = engine.create_conversation("hola")
    assert engine.list_conversations() == [(conv, "hola")]


def test_listing_with_activity_passes_through_engine(engine: Engine) -> None:
    before = datetime.now(UTC)
    conv = engine.create_conversation("hola")

    ((identifier, title, activity),) = engine.list_conversations_with_activity()

    assert (identifier, title) == (conv, "hola")
    assert activity.utcoffset() == timedelta(0)
    assert before <= activity <= datetime.now(UTC)


def test_rows_boundary_in_a_freshly_started_engine_grants_nothing(engine: Engine) -> None:
    assert engine.boundary_rows() == []


def test_action_rows_in_a_freshly_started_engine_do_nothing(engine: Engine) -> None:
    assert engine.action_rows() == []


def test_discarded_permissions_passes_through_engine(engine: Engine) -> None:
    assert engine.discarded_permissions() == ()


def test_occupied_reflects_if_there_is_a_turn_in_flight(qtbot: QtBot, engine: Engine) -> None:
    assert engine.busy() is False
    slow = FakeProvider(deltas=["a", "b"], delta_delay=0.4, name="lento")
    conv = _set_provider(engine, slow)
    with qtbot.waitSignal(engine.fragment, timeout=3000):
        engine.send(conv, "hola", None)
    assert engine.busy() is True
    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        pass
    qtbot.waitUntil(lambda: engine.busy() is False, timeout=3000)


def test_stop_effect_during_prefill(qtbot: QtBot, engine: Engine) -> None:
    slow = FakeProvider(deltas=["a", "b"], prefill_delay=5.0, name="lento")
    conv = _set_provider(engine, slow)
    beginning = time.perf_counter()
    with qtbot.waitSignal(engine.cancelled, timeout=1500):
        engine.send(conv, "hola", None)
        QTimer.singleShot(100, engine.halt)
    assert time.perf_counter() - beginning < 1.0


def test_a_complete_turn_emits_its_fragments_in_the_interface_thread(qtbot: QtBot, engine: Engine) -> None:
    received_items: list[tuple[str, int]] = []
    engine.fragment.connect(lambda _c, t: received_items.append((t, threading.get_ident())))
    fast = FakeProvider(deltas=["ho", "la"], delta_delay=0.01, name="rapido")
    conv = _set_provider(engine, fast)
    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        engine.send(conv, "hola", None)
    assert [t for t, _ in received_items] == ["ho", "la"]
    assert all(thread == threading.get_ident() for _, thread in received_items)


def test_cancelled_response_saved_as_truncated(qtbot: QtBot, engine: Engine) -> None:
    from proyecto_y.domain.messages import MessageStatus

    slow = FakeProvider(deltas=["ho", "la"], delta_delay=0.5, name="lento")
    conv = _set_provider(engine, slow)
    with qtbot.waitSignal(engine.cancelled, timeout=3000):
        engine.send(conv, "hola", None)
        QTimer.singleShot(200, engine.halt)
    history = engine.history(conv)
    assert history[-1].status is MessageStatus.TRUNCADO


def test_a_remote_provider_failure_arrives_as_a_signal(qtbot: QtBot, engine: Engine) -> None:
    from proyecto_y.domain.errors import AuthFailed

    broken = FakeProvider(fail_with=AuthFailed("roto"), name="roto")
    conv = _set_provider(engine, broken)
    with qtbot.waitSignal(engine.failure, timeout=3000) as captured:
        engine.send(conv, "hola", None)
    assert isinstance(captured.args[1], AuthFailed)


def test_finished_arrives_with_already_persisted_response(qtbot: QtBot, engine: Engine) -> None:
    slow_on_close = FakeProvider(deltas=["res", "puesta"], delayed_closing=0.05, name="slow_on_close")
    conv = _set_provider(engine, slow_on_close)

    seen_text: list[list[str]] = []
    engine.is_finished.connect(lambda c, _d: seen_text.append([m.plain_text() for m in engine.history(c)]))

    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        engine.send(conv, "pregunta", None)

    assert seen_text == [["pregunta", "respuesta"]], (
        "al recibir `terminado`, la respuesta tiene que estar ya escrita en la base"
    )


def test_failure_arrives_with_the_already_persisted_failed_message(qtbot: QtBot, engine: Engine) -> None:
    from proyecto_y.domain.errors import AuthFailed

    error = AuthFailed("roto")
    broken = FakeProvider(fail_with=error, delayed_closing=0.05, name="roto")
    conv = _set_provider(engine, broken)

    seen_text: list[list[str]] = []
    engine.failure.connect(lambda c, _e: seen_text.append([m.plain_text() for m in engine.history(c)]))

    with qtbot.waitSignal(engine.failure, timeout=3000):
        engine.send(conv, "pregunta", None)

    assert seen_text == [["pregunta", error.user_message()]], (
        "al recibir `fallo`, el mensaje del error tiene que estar ya escrito en la base"
    )


def test_a_complete_turn_persists_user_and_assistant(qtbot: QtBot, engine: Engine) -> None:
    fast = FakeProvider(deltas=["ho", "la"], name="rapido")
    conv = _set_provider(engine, fast)
    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        engine.send(conv, "hola", None)
    assert [(m.role.value, m.status.value, m.plain_text()) for m in engine.history(conv)] == [
        ("user", "completo", "hola"),
        ("assistant", "completo", "hola"),
    ]


def test_shut_down_is_idempotent(engine: Engine) -> None:
    engine.shut_down()
    engine.shut_down()


def test_stop_after_shutdown_does_not_blow_up(engine: Engine) -> None:
    engine.shut_down()
    engine.halt()


def test_send_after_shutdown_emits_failure(qtbot: QtBot, engine: Engine) -> None:
    engine.shut_down()
    with qtbot.waitSignal(engine.failure, timeout=1000) as captured:
        engine.send(1, "hola", None)
    assert type(captured.args[1]) is ProviderUnavailable
    assert captured.args[1].provider == "motor"


def test_a_raw_exception_in_the_turn_arrives_as_a_failure(qtbot: QtBot, engine: Engine) -> None:
    def _disk_full(*_args: object, **_kwargs: object) -> None:
        raise sqlite3.OperationalError("disco lleno (simulado)")

    fast = FakeProvider(deltas=["hola"], name="rapido")
    conv = _set_provider(engine, fast)
    engine._on_engine(lambda: setattr(engine.services._messages, "append", _disk_full))

    with qtbot.waitSignal(engine.failure, timeout=3000) as captured:
        engine.send(conv, "hola", None)
    assert "disco lleno" in str(captured.args[1])
    error = captured.args[1]
    assert type(error) is InternalFailure
    assert error.user_message() == ("Algo falló dentro de la aplicación: OperationalError: disco lleno (simulado)")


def test_trace_of_raw_exception_turn_stays_in_register(
    qtbot: QtBot, engine: Engine, capsys: pytest.CaptureFixture[str]
) -> None:
    def _disk_full(*_args: object, **_kwargs: object) -> None:
        raise sqlite3.OperationalError("disco lleno (simulado)")

    fast = FakeProvider(deltas=["hola"], name="rapido")
    conv = _set_provider(engine, fast)
    engine._on_engine(lambda: setattr(engine.services._messages, "append", _disk_full))

    with qtbot.waitSignal(engine.failure, timeout=3000):
        engine.send(conv, "hola", None)

    registry = capsys.readouterr().err
    assert "Traceback (most recent call last)" in registry
    assert "sqlite3.OperationalError: disco lleno (simulado)" in registry
    assert "_disk_full" in registry, "la traza tiene que llegar hasta donde se lanzo"


def test_two_turns_in_same_conversation_do_not_lose_first_cancel_token(qtbot: QtBot, engine: Engine) -> None:
    slow = FakeProvider(deltas=["a", "b"], delta_delay=0.5, name="lento")
    conv = _set_provider(engine, slow)

    engine.send(conv, "primero", None)
    engine._on_engine(lambda: None)

    with qtbot.waitSignal(engine.failure, timeout=1500):
        engine.send(conv, "segundo", None)

    with qtbot.waitSignal(engine.cancelled, timeout=1500):
        engine.halt(conv_id=conv)


def test_stop_with_conv_id_only_cancels_that_conversation(qtbot: QtBot, engine: Engine) -> None:
    slow = FakeProvider(deltas=["a", "b"], prefill_delay=5.0, name="lento")
    conv_a = _set_provider(engine, slow)
    conv_b = engine.create_conversation("otra")

    cancelled: list[int] = []
    engine.cancelled.connect(cancelled.append)

    with qtbot.waitSignal(engine.cancelled, timeout=1500):
        engine.send(conv_a, "hola", None)
        engine.send(conv_b, "hola", None)
        QTimer.singleShot(100, lambda: engine.halt(conv_id=conv_a))

    qtbot.wait(200)
    assert cancelled == [conv_a]


def test_stop_connected_to_a_button_cancels(qtbot: QtBot, engine: Engine) -> None:
    slow = FakeProvider(deltas=["a", "b"], prefill_delay=5.0, name="lento")
    conv = _set_provider(engine, slow)
    button = QPushButton()
    qtbot.addWidget(button)
    button.clicked.connect(engine.halt)

    with qtbot.waitSignal(engine.cancelled, timeout=1500):
        engine.send(conv, "hola", None)
        QTimer.singleShot(100, button.click)


def test_the_turn_consumes_the_generator_without_break_or_return() -> None:
    tree = ast.parse(Path(bridge.__file__).read_text(encoding="utf-8"), filename=bridge.__file__)
    turn = next(node for node in ast.walk(tree) if isinstance(node, ast.AsyncFunctionDef) and node.name == "_turn")
    loops = [node for node in ast.walk(turn) if isinstance(node, ast.AsyncFor)]
    assert loops, (
        "_turno ya no contiene ningun `async for`: si el consumo del generador "
        "se movio a un metodo auxiliar, mueve tambien este guardian a el"
    )

    forbidden_calls = (ast.Break, ast.Return)
    forbidden = [type(node).__name__ for loop in loops for node in ast.walk(loop) if isinstance(node, forbidden_calls)]
    assert not forbidden, (
        f"el cuerpo de un AsyncFor de _turno contiene {forbidden}: abandona el generador "
        "sin dejar que Conversation.send persista en su finally"
    )


def _without_pending_confirmations(qtbot: QtBot, engine: Engine) -> None:
    qtbot.waitUntil(lambda: engine._on_engine(lambda: list(engine._confirmations)) == [], timeout=3000)


def _set_boundary(engine: Engine) -> tuple[int, FakeProvider, FakeProvider]:
    from proyecto_y.providers.catalog import ProviderCatalog

    home = FakeProvider(name="casa", is_remote=False, deltas=["respuesta local"])
    cloud = FakeProvider(name="nube", is_remote=True, deltas=["esto no deberia salir"])
    catalog = ProviderCatalog({"casa": home, "nube": cloud})
    config = boundary_config({"delegacion": {"modo": "activo"}})
    engine._on_engine(lambda: engine.services.use_catalog(catalog, config))
    return engine.create_conversation("frontera"), home, cloud


def test_requested_confirmation_crosses_to_interface_thread(qtbot: QtBot, engine: Engine) -> None:
    conv, _home, cloud = _set_boundary(engine)

    with qtbot.waitSignal(engine.requested_confirmation, timeout=5000) as captured:
        engine.send(conv, "mi dni es 12345678Z", "nube")

    conv_id, request = captured.args
    assert conv_id == conv
    assert isinstance(request, ConfirmationRequest)
    assert request.destination == "nube"
    assert cloud.calls == 0

    with qtbot.waitSignal(engine.cancelled, timeout=5000):
        engine.cancel_confirmations()


def test_confirmation_response_resolves_future_and_turn_continues(qtbot: QtBot, engine: Engine) -> None:
    conv, _home, cloud = _set_boundary(engine)
    rerouted: list[tuple[int, str]] = []
    engine.rerouted.connect(lambda c, m: rerouted.append((c, m)))

    with qtbot.waitSignal(engine.requested_confirmation, timeout=5000):
        engine.send(conv, "mi dni es 12345678Z", "nube")

    with qtbot.waitSignals([engine.rerouted, engine.is_finished], timeout=5000):
        engine.answer_confirmation(conv, ConfirmationResponse(UserDecision.LOCAL))

    _without_pending_confirmations(qtbot, engine)
    assert len(rerouted) == 1
    conv_id, reason = rerouted[0]
    assert conv_id == conv
    assert "local" in reason
    assert cloud.calls == 0
    assert [(m.role.value, m.provider) for m in engine.history(conv)] == [
        ("user", None),
        ("assistant", "casa"),
    ]


def test_respond_without_pending_confirmation_does_nothing(engine: Engine) -> None:
    engine.answer_confirmation(99, ConfirmationResponse(UserDecision.SEND))

    assert engine.list_conversations() == []


def test_cancel_confirmations_resolves_like_cancel(qtbot: QtBot, engine: Engine) -> None:
    conv, _home, cloud = _set_boundary(engine)

    with qtbot.waitSignal(engine.requested_confirmation, timeout=5000):
        engine.send(conv, "mi dni es 12345678Z", "nube")

    with qtbot.waitSignal(engine.cancelled, timeout=5000) as captured:
        engine.cancel_confirmations()

    _without_pending_confirmations(qtbot, engine)
    assert captured.args == [conv]
    assert cloud.calls == 0


def test_gate_timeout_emits_expired_confirmation(qtbot: QtBot, engine: Engine) -> None:
    conv, _home, cloud = _set_boundary(engine)
    engine._on_engine(lambda: setattr(engine.services.chat._gate, "_confirmation_seconds", 0.05))
    expired: list[int] = []
    engine.expired_confirmation.connect(expired.append)

    with qtbot.waitSignals([engine.expired_confirmation, engine.rerouted, engine.is_finished], timeout=5000):
        engine.send(conv, "mi dni es 12345678Z", "nube")

    _without_pending_confirmations(qtbot, engine)
    assert expired == [conv]
    assert cloud.calls == 0
    assert engine.history(conv)[-1].provider == "casa"


def test_stop_with_pending_confirmation_expires_dialog(qtbot: QtBot, engine: Engine) -> None:
    conv, _home, _cloud = _set_boundary(engine)

    with qtbot.waitSignal(engine.requested_confirmation, timeout=5000):
        engine.send(conv, "mi dni es 12345678Z", "nube")

    with qtbot.waitSignals([engine.expired_confirmation, engine.cancelled], timeout=5000):
        engine.halt(conv_id=conv)

    _without_pending_confirmations(qtbot, engine)


def _set_consultation(engine: Engine) -> tuple[int, FakeProvider, FakeProvider]:
    from proyecto_y.providers.catalog import ProviderCatalog

    home = FakeProvider(name="casa", is_remote=False, deltas=["según nube, 42"])
    cloud = FakeProvider(name="nube", is_remote=True, deltas=["42"])
    catalog = ProviderCatalog({"casa": home, "nube": cloud})
    engine._on_engine(lambda: engine.services.use_catalog(catalog))
    return engine.create_conversation("consulta"), home, cloud


def test_consultor_says_who_to_consult_or_none(engine: Engine) -> None:
    assert engine.consultant() is None
    _conv, _home, _cloud = _set_consultation(engine)
    assert engine.consultant() == "nube"


def test_consult_sends_signals_in_order_and_persists_block(qtbot: QtBot, engine: Engine) -> None:
    from proyecto_y.domain.messages import TextPart, ToolResultPart, ToolUsePart
    from proyecto_y.domain.streaming import ConsultationDone

    conv, _home, cloud = _set_consultation(engine)
    order: list[tuple[str, int, object]] = []
    engine.consultation_started.connect(lambda c, d: order.append(("empezada", c, d)))
    engine.consultation_done.connect(lambda c, h: order.append(("hecha", c, h)))
    engine.is_finished.connect(lambda c, d: order.append(("terminado", c, d)))

    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        engine.send(conv, "pregúntale a la nube", None, consult=True)

    assert [label for label, _conv, _payload in order] == [
        "empezada",
        "hecha",
        "terminado",
    ]
    _, conversation_started, destination = order[0]
    assert (conversation_started, destination) == (conv, "nube")
    _, conversation_made, done_item = order[1]
    assert conversation_made == conv
    assert isinstance(done_item, ConsultationDone)
    assert (done_item.destination, done_item.question, done_item.response, done_item.denied) == (
        "nube",
        "según nube, 42",
        "42",
        False,
    )
    assert cloud.calls == 1

    last = engine.history(conv)[-1]
    assert [type(part) for part in last.content] == [
        MemoryPart,
        ToolUsePart,
        ToolResultPart,
        TextPart,
    ]


def test_no_consulting_no_consultation_signals(qtbot: QtBot, engine: Engine) -> None:
    conv, _home, _cloud = _set_consultation(engine)
    seen_items: list[str] = []
    engine.consultation_started.connect(lambda *_args: seen_items.append("empezada"))
    engine.consultation_done.connect(lambda *_args: seen_items.append("hecha"))

    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        engine.send(conv, "hola", None)

    assert seen_items == []


def test_consult_without_remote_in_catalog_responds_denied(qtbot: QtBot, engine: Engine) -> None:
    from proyecto_y.domain.streaming import ConsultationDone

    home = FakeProvider(name="casa", is_remote=False, deltas=["respondo solo"])
    conv = _set_provider(engine, home)
    done_items: list[ConsultationDone] = []
    started: list[int] = []
    engine.consultation_done.connect(lambda _c, h: done_items.append(h))
    engine.consultation_started.connect(lambda c, _d: started.append(c))

    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        engine.send(conv, "pregúntale a la nube", None, consult=True)

    assert started == []
    assert len(done_items) == 1
    assert done_items[0].denied is True
    assert done_items[0].reason == "no hay consultor disponible"
    assert engine.history(conv)[-1].plain_text() == "respondo solo"


def _set_denied_consultation(engine: Engine) -> tuple[int, FakeProvider, FakeProvider]:
    from proyecto_y.providers.catalog import ProviderCatalog

    home = FakeProvider(name="casa", is_remote=False, deltas=["¿Es válido el DNI 12345678Z?"])
    cloud = FakeProvider(name="nube", is_remote=True, deltas=["esto no deberia salir"])
    catalog = ProviderCatalog({"casa": home, "nube": cloud})
    config = boundary_config({"delegacion": {"modo": "activo"}, "marcado": [{"tipo": "dni", "accion": "denegar"}]})
    engine._on_engine(lambda: engine.services.use_catalog(catalog, config))
    return engine.create_conversation("consulta-denegada"), home, cloud


def test_denied_consultation_by_dni_local_answers_with_reason(qtbot: QtBot, engine: Engine) -> None:
    from proyecto_y.domain.messages import MessageStatus
    from proyecto_y.domain.streaming import ConsultationDone

    conv, _home, cloud = _set_denied_consultation(engine)
    done_items: list[ConsultationDone] = []
    engine.consultation_done.connect(lambda _c, h: done_items.append(h))

    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        engine.send(conv, "revisa mi documento", None, consult=True)

    assert len(done_items) == 1
    assert done_items[0].denied is True
    assert "nube" in done_items[0].reason
    assert cloud.calls == 0
    assert engine.history(conv)[-1].status is MessageStatus.COMPLETE


class _ToolProvider:
    def __init__(self, *, name: str, arguments: str, final_text: str = "listo") -> None:
        self.name = "casa"
        self.model = "fake-1"
        self.supports_tools = True
        self.supports_images = True
        self.context_limit = 8192
        self.is_remote = False
        self.first = FakeProvider(name="casa", tool_call=("t1", name, arguments))
        self.following = FakeProvider(name="casa", deltas=[final_text])
        self.calls = 0

    def count_tokens(self, messages: Sequence[Message]) -> int:
        return estimate_tokens(messages)

    async def stream(
        self, messages: Sequence[Message], *, tools: Sequence[ToolSpec] = (), cancel: CancelToken
    ) -> AsyncIterator[StreamEvent]:
        self.calls += 1
        double = self.first if self.calls == 1 else self.following
        async for event in double.stream(messages, tools=tools, cancel=cancel):
            yield event


def _set_permission(engine: Engine, tmp_path: Path) -> tuple[int, Path]:
    from proyecto_y.providers.catalog import ProviderCatalog

    folder = tmp_path / "fuera"
    folder.mkdir()
    file = folder / "notas.txt"
    file.write_text("contenido de prueba", encoding="utf-8")
    home = _ToolProvider(name=READ_NAME, arguments=json.dumps({"ruta": str(file)}))
    catalog = ProviderCatalog({"casa": home})
    engine._on_engine(lambda: engine.services.use_catalog(catalog))
    return engine.create_conversation("permiso"), file


def _no_pending_permissions(qtbot: QtBot, engine: Engine) -> None:
    qtbot.waitUntil(lambda: engine._on_engine(lambda: list(engine._permissions)) == [], timeout=3000)


def test_permission_request_crosses_to_interface_thread(qtbot: QtBot, engine: Engine, tmp_path: Path) -> None:
    conv, file = _set_permission(engine, tmp_path)

    with qtbot.waitSignal(engine.requested_permission, timeout=5000) as captured:
        engine.send(conv, "lee el fichero", None)

    conv_id, request = captured.args
    assert conv_id == conv
    assert isinstance(request, PermissionRequest)
    assert request.tool == READ_NAME
    assert Path(request.folder) == file.parent
    assert request.files == (file.name,)

    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        engine.cancel_permissions()
    _no_pending_permissions(qtbot, engine)


def test_respond_permission_resolves_future_and_turn_continues(qtbot: QtBot, engine: Engine, tmp_path: Path) -> None:
    conv, _file = _set_permission(engine, tmp_path)

    with qtbot.waitSignal(engine.requested_permission, timeout=5000):
        engine.send(conv, "lee el fichero", None)

    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        engine.answer_permission(conv, PermissionResponse(PermissionDecision.ONE_TIME))

    _no_pending_permissions(qtbot, engine)
    last = engine.history(conv)[-1]
    assert [type(part) for part in last.content] == [
        MemoryPart,
        ToolUsePart,
        ToolResultPart,
        TextPart,
    ]
    results = [part for part in last.content if isinstance(part, ToolResultPart)]
    assert any("contenido de prueba" in part.content for part in results)

    rows = engine.action_rows()
    assert len(rows) == 1
    assert rows[0]["resultado"] == "una_vez"


def test_respond_permission_without_pending_does_nothing(engine: Engine) -> None:
    engine.answer_permission(99, PermissionResponse(PermissionDecision.ALWAYS))

    assert engine.list_conversations() == []


def test_cancel_permissions_resolves_as_deny(qtbot: QtBot, engine: Engine, tmp_path: Path) -> None:
    conv, _file = _set_permission(engine, tmp_path)

    with qtbot.waitSignal(engine.requested_permission, timeout=5000):
        engine.send(conv, "lee el fichero", None)

    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        engine.cancel_permissions()

    _no_pending_permissions(qtbot, engine)
    rows = engine.action_rows()
    assert len(rows) == 1
    assert rows[0]["resultado"] == "denegado"


def test_guardian_timeout_emits_expired_permission(qtbot: QtBot, engine: Engine, tmp_path: Path) -> None:
    conv, _file = _set_permission(engine, tmp_path)
    engine._on_engine(lambda: setattr(engine.services._guardian, "_seconds", 0.2))
    expired: list[int] = []
    engine.expired_permission.connect(expired.append)

    with qtbot.waitSignals([engine.expired_permission, engine.is_finished], timeout=5000):
        engine.send(conv, "lee el fichero", None)

    _no_pending_permissions(qtbot, engine)
    assert expired == [conv]
    rows = engine.action_rows()
    assert len(rows) == 1
    assert rows[0]["resultado"] == "timeout"


DEMO_MCP_FINGERPRINT = "sha256:" + "e" * 64

MCP_A_SERVER = (
    ONLY_LOCAL
    + """
[[mcp]]
id      = "demo"
command = "servidor-de-mentira"
args    = ["--servir"]
"""
)


def _granted_mcp(toml: str, tools_fingerprint: str = DEMO_MCP_FINGERPRINT, id_: str = "demo") -> str:
    return toml + f'\n[[mcp_concedido]]\nid = "{id_}"\nfingerprint = "{tools_fingerprint}"\n'


_ECHO_MCP = McpTool(
    name="eco",
    title=None,
    description="Devuelve lo que le des",
    input_schema={"type": "object", "properties": {"texto": {"type": "string"}}},
    annotations={},
)


class _FakeMcpClientBridge:
    def __init__(
        self,
        server: object,
        *,
        tools: tuple[McpTool, ...] = (_ECHO_MCP,),
        tools_fingerprint: str = DEMO_MCP_FINGERPRINT,
    ) -> None:
        self.server = server
        self.tools = tools
        self.tools_fingerprint = tools_fingerprint
        self.listings = 0
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.closings = 0
        self.on_close: Callable[[], None] | None = None

    async def list_(self) -> tuple[McpTool, ...]:
        self.listings += 1
        return self.tools

    async def call(self, name: str, arguments: dict[str, object], cancel: CancelToken) -> McpResult:
        self.calls.append((name, dict(arguments)))
        return McpResult(text=f"eco de {arguments}", es_error=False, from_server=True)

    def fingerprint(self) -> str:
        return self.tools_fingerprint

    @property
    def resolved_command(self) -> str:
        return "C:\\falso\\servidor-de-mentira --servir"

    async def close(self) -> None:
        self.closings += 1
        if callable(self.on_close):
            self.on_close()


class _FakeMcpBridgeFactory:
    def __init__(self) -> None:
        self.all_items: list[_FakeMcpClientBridge] = []

    def __call__(self, server: object) -> _FakeMcpClientBridge:
        client = _FakeMcpClientBridge(server)
        self.all_items.append(client)
        return client

    @property
    def last(self) -> _FakeMcpClientBridge:
        return self.all_items[-1]


@pytest.fixture
def mcp_engine(tmp_path: Path, qapp: object) -> Iterator[tuple[Engine, _FakeMcpBridgeFactory]]:
    config = tmp_path / "proveedores.toml"
    config.write_text(MCP_A_SERVER, encoding="utf-8")
    factory = _FakeMcpBridgeFactory()
    m = Engine(tmp_path / "t.db", config, mcp_client_factory=factory)
    m.start_up()
    yield m, factory
    m.shut_down()


def _set_mcp_permission(engine: Engine) -> int:
    from proyecto_y.providers.catalog import ProviderCatalog

    home = _ToolProvider(name="demo__conectar", arguments="{}")
    catalog = ProviderCatalog({"casa": home})
    engine._on_engine(lambda: engine.services.use_catalog(catalog))
    return engine.create_conversation("permiso-mcp")


def _no_pending_mcp_permissions(qtbot: QtBot, engine: Engine) -> None:
    qtbot.waitUntil(lambda: engine._on_engine(lambda: list(engine._mcp_permissions)) == [], timeout=3000)


def test_mcp_requested_permission_crosses_to_interface_thread(
    qtbot: QtBot, mcp_engine: tuple[Engine, _FakeMcpBridgeFactory]
) -> None:
    engine, _factory = mcp_engine
    conv = _set_mcp_permission(engine)

    with qtbot.waitSignal(engine.requested_mcp_permission, timeout=5000) as captured:
        engine.send(conv, "conecta el servidor", None)

    conv_id, request = captured.args
    assert conv_id == conv
    assert isinstance(request, McpPermissionRequest)
    assert request.id == "demo"
    assert request.diff == ""

    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        engine.cancel_mcp_permissions()
    _no_pending_mcp_permissions(qtbot, engine)


def test_mcp_permission_response_resolves_future_and_turn_continues(
    qtbot: QtBot, mcp_engine: tuple[Engine, _FakeMcpBridgeFactory]
) -> None:
    engine, factory = mcp_engine
    conv = _set_mcp_permission(engine)

    with qtbot.waitSignal(engine.requested_mcp_permission, timeout=5000):
        engine.send(conv, "conecta el servidor", None)

    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        engine.answer_mcp_permission(conv, McpPermissionResponse(McpPermissionDecision.ONE_TIME))

    _no_pending_mcp_permissions(qtbot, engine)
    assert factory.last.listings >= 1

    rows = engine.mcp_action_rows()
    assert len(rows) == 1
    assert rows[0]["servidor"] == "demo"
    assert rows[0]["resultado"] == "una_vez"


def test_mcp_permission_response_with_no_pending_does_nothing(engine: Engine) -> None:
    engine.answer_mcp_permission(99, McpPermissionResponse(McpPermissionDecision.ALWAYS))

    assert engine.list_conversations() == []


def test_cancel_mcp_permissions_resolves_as_deny(
    qtbot: QtBot, mcp_engine: tuple[Engine, _FakeMcpBridgeFactory]
) -> None:
    engine, _factory = mcp_engine
    conv = _set_mcp_permission(engine)

    with qtbot.waitSignal(engine.requested_mcp_permission, timeout=5000):
        engine.send(conv, "conecta el servidor", None)

    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        engine.cancel_mcp_permissions()

    _no_pending_mcp_permissions(qtbot, engine)
    rows = engine.mcp_action_rows()
    assert len(rows) == 1
    assert rows[0]["resultado"] == "denegado"


def test_guardian_mcp_timeout_emits_expired_mcp_permission(
    qtbot: QtBot, mcp_engine: tuple[Engine, _FakeMcpBridgeFactory]
) -> None:
    engine, _factory = mcp_engine
    conv = _set_mcp_permission(engine)
    engine._on_engine(lambda: setattr(engine.services._mcp.guardian, "_seconds", 0.2))
    expired: list[int] = []
    engine.expired_mcp_permission.connect(expired.append)

    with qtbot.waitSignals([engine.expired_mcp_permission, engine.is_finished], timeout=5000):
        engine.send(conv, "conecta el servidor", None)

    _no_pending_mcp_permissions(qtbot, engine)
    assert expired == [conv]
    rows = engine.mcp_action_rows()
    assert len(rows) == 1
    assert rows[0]["resultado"] == "timeout"


def test_mcp_action_rows_in_a_freshly_started_engine_do_nothing(engine: Engine) -> None:
    assert engine.mcp_action_rows() == []


def test_mcp_notices_in_a_freshly_started_engine_grant_nothing(engine: Engine) -> None:
    assert engine.mcp_notices() == ()


def test_mcp_notices_shows_credential_notices_from_toml(tmp_path: Path, qapp: object) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(MCP_A_SERVER + '\n[mcp.env]\nAPI_TOKEN = "no-me-guardes-aqui"\n', encoding="utf-8")
    m = Engine(tmp_path / "t.db", config)
    try:
        m.start_up()
        assert any("API_TOKEN" in notice for notice in m.mcp_notices())
    finally:
        m.shut_down()


def test_start_mcp_when_program_starts_and_granted_reaches_listing(tmp_path: Path, qapp: object) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(_granted_mcp(MCP_A_SERVER), encoding="utf-8")
    factory = _FakeMcpBridgeFactory()
    m = Engine(tmp_path / "t.db", config, mcp_client_factory=factory)
    try:
        m.start_up()
        m._on_engine(lambda: None)

        assert len(factory.all_items) == 1
        assert factory.last.listings >= 1

        specs = m._on_engine(lambda: [spec.name for spec in m.services.chat._agent._registry.specs()])
        assert "demo__eco" in specs
    finally:
        m.shut_down()


def test_reload_catalog_starts_mcp_again(tmp_path: Path, qapp: object) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(_granted_mcp(MCP_A_SERVER), encoding="utf-8")
    factory = _FakeMcpBridgeFactory()
    m = Engine(tmp_path / "t.db", config, mcp_client_factory=factory)
    try:
        m.start_up()
        m._on_engine(lambda: None)
        assert len(factory.all_items) == 1
        first = factory.last

        m.reload_catalog()

        assert len(factory.all_items) == 2
        assert factory.last is not first
        assert factory.last.listings >= 1
    finally:
        m.shut_down()


def test_shutdown_closes_mcp_servers_before_services(tmp_path: Path, qapp: object) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(_granted_mcp(MCP_A_SERVER), encoding="utf-8")
    factory = _FakeMcpBridgeFactory()
    m = Engine(tmp_path / "t.db", config, mcp_client_factory=factory)
    m.start_up()
    m._on_engine(lambda: None)

    order: list[str] = []
    client = factory.last
    client.on_close = lambda: order.append("cliente")
    close_real = m.services.close

    def close_services() -> None:
        order.append("servicios")
        close_real()

    m._on_engine(lambda: setattr(m.services, "close", close_services))

    async def _background_task() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            order.append("cancelado")
            raise

    def _launch_background_task() -> None:
        m.loop.create_task(_background_task())

    m._on_engine(_launch_background_task)

    m.shut_down()

    assert order == ["cancelado", "cliente", "servicios"]


def test_shut_down_survives_mcp_close_that_blows_up(tmp_path: Path, qapp: object) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    m = Engine(tmp_path / "t.db", config)
    m.start_up()

    async def _close_mcp_that_blows_up() -> None:
        raise RuntimeError("boom en cerrar_mcp (simulado)")

    m._on_engine(lambda: setattr(m.services, "close_mcp", _close_mcp_that_blows_up))

    call: list[bool] = []
    close_real = m.services.close

    def close_services() -> None:
        call.append(True)
        close_real()

    m._on_engine(lambda: setattr(m.services, "close", close_services))

    m.shut_down()

    assert call == [True]
    assert m._loop is not None and m._loop.is_closed()


def test_unexpected_failure_on_starting_mcp_on_open_arrives_as_notice(tmp_path: Path, qapp: object) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(_granted_mcp(MCP_A_SERVER), encoding="utf-8")

    class _BlowsUpFactory:
        def __call__(self, server: object) -> _FakeMcpClientBridge:
            client = _FakeMcpClientBridge(server)

            async def broken_list() -> tuple[McpTool, ...]:
                raise RuntimeError("boom en listar (simulado)")

            client.list_ = broken_list  # type: ignore[method-assign]
            return client

    m = Engine(tmp_path / "t.db", config, mcp_client_factory=_BlowsUpFactory())
    try:
        m.start_up()
        m._on_engine(lambda: None)

        notices = m.mcp_notices()
        assert any("inesperada" in notice or "boom" in notice for notice in notices)
    finally:
        m.shut_down()


def _voice_engine(tmp_path: Path, factory: FakeFactory, toml: str = WITH_VOICE) -> Engine:
    config = tmp_path / "proveedores.toml"
    config.write_text(toml, encoding="utf-8")
    m = Engine(tmp_path / "t.db", config, engine_factory=factory)
    m.start_up()
    return m


def _wait_voice(qtbot: QtBot, engine: Engine) -> None:
    qtbot.waitUntil(lambda: engine.voice_available()[0], timeout=5000)


@pytest.fixture
def voice_engine(
    tmp_path: Path, qapp: object, qtbot: QtBot, without_missing_files: None
) -> Iterator[tuple[Engine, FakeFactory]]:
    factory = FakeFactory(stt=FakeSttEngine(text="hola"), tts=FakeTtsEngine())
    m = _voice_engine(tmp_path, factory)
    _wait_voice(qtbot, m)
    yield m, factory
    m.shut_down()


def _tts(factory: FakeFactory) -> FakeTtsEngine:
    assert factory.fake_tts is not None
    return factory.fake_tts


def _set_reader(engine: Engine, reader: FakeProvider) -> int:
    from proyecto_y.providers.catalog import ProviderCatalog

    home = FakeProvider(name="casa", is_remote=False, deltas=["NO"])
    catalog = ProviderCatalog({"casa": home, reader.name: reader})
    engine._on_engine(lambda: engine.services.use_catalog(catalog))
    return engine.create_conversation("lectura")


class _Order:
    def __init__(self, engine: Engine) -> None:
        self.events: list[str] = []
        self.chunks: list[tuple[int, AudioChunk]] = []
        self.done_items: list[tuple[int, VoiceDone]] = []
        self.failures: list[tuple[int, str]] = []
        self.transcribed: list[tuple[int, str, str]] = []
        engine.audio_ready.connect(self._audio)
        engine.is_finished.connect(lambda _c, _d: self.events.append("terminado"))
        engine.cancelled.connect(lambda _c: self.events.append("cancelado"))
        engine.voice_done.connect(self._done_item)
        engine.voice_failed.connect(self._failure)
        engine.transcribed.connect(self._transcribed)

    def _audio(self, conv_id: int, chunk: AudioChunk) -> None:
        self.chunks.append((conv_id, chunk))
        self.events.append("audio")

    def _done_item(self, conv_id: int, done_item: VoiceDone) -> None:
        self.done_items.append((conv_id, done_item))
        self.events.append("voice_done")

    def _failure(self, conv_id: int, reason: str) -> None:
        self.failures.append((conv_id, reason))
        self.events.append("voice_failed")

    def _transcribed(self, conv_id: int, text: str, mode: str) -> None:
        self.transcribed.append((conv_id, text, mode))
        self.events.append("transcrito")


def test_without_voice_in_the_toml_voice_questions_pass_through_the_engine(engine: Engine) -> None:
    available, reason = engine.voice_available()
    assert available is False
    assert "Configura [voz]" in reason
    assert engine.voice_config().active is False
    assert engine.voice_missing() == ()
    assert engine.voice_notices() == ()


def test_on_opening_voice_it_starts_in_background_in_its_executors(
    voice_engine: tuple[Engine, FakeFactory],
) -> None:
    engine, factory = voice_engine
    assert engine.voice_available() == (True, "")
    assert engine.voice_config().active is True
    assert engine.voice_notices() == ()
    assert factory.threads["stt"].startswith("voz-oir")
    assert factory.threads["tts"].startswith("voz-hablar")


def test_with_missing_models_engine_says_it_and_builds_nothing(
    tmp_path: Path, qapp: object, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROYECTO_Y_MODELOS_VOZ", str(tmp_path / "modelos"))
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())
    m = _voice_engine(tmp_path, factory)
    try:
        qtbot.waitUntil(lambda: m.voice_missing() != (), timeout=5000)

        available, reason = m.voice_available()
        assert available is False
        assert reason.startswith("faltan modelos: whisper:small")
        assert all(file.bytes > 0 for file in m.voice_missing())
        assert factory.calls == []
    finally:
        m.shut_down()


def test_transcribe_emits_transcribed_with_text_and_mode(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]
) -> None:
    engine, factory = voice_engine
    conv = engine.create_conversation("voz")

    with qtbot.waitSignal(engine.transcribed, timeout=3000) as captured:
        engine.transcribe(conv, audio(1.0), "conversacion")
    assert captured.args == [conv, "hola", "conversacion"]

    with qtbot.waitSignal(engine.transcribed, timeout=3000) as captured:
        engine.transcribe(conv, audio(1.0), "dictado")
    assert captured.args == [conv, "hola", "dictado"]
    assert factory.stt_fake is not None and len(factory.stt_fake.audios) == 2


def test_transcribe_remote_emits_done_voice_before_transcribed_and_leaves_trace(
    tmp_path: Path, qapp: object, qtbot: QtBot, without_missing_files: None
) -> None:
    factory = FakeFactory(stt=FakeSttEngine(text="hola", is_remote=True, cost=0.001), tts=FakeTtsEngine())
    m = _voice_engine(tmp_path, factory)
    try:
        _wait_voice(qtbot, m)
        order = _Order(m)
        conv = m.create_conversation("voz")

        with qtbot.waitSignal(m.transcribed, timeout=3000):
            m.transcribe(conv, audio(2.0), "conversacion")

        assert order.events == ["voice_done", "transcrito"]
        conversation_made, done_item = order.done_items[0]
        assert conversation_made == conv
        assert done_item.action == "transcribir"
        assert done_item.destination == "openai"
        assert done_item.seconds == 2.0
        assert done_item.usd_cost == 0.001
        rows = m.boundary_rows()
        assert len(rows) == 1
        assert rows[0]["marcas"] == "audio"
        assert rows[0]["disparador"] == "voz:transcribir"
        assert m.spending(conv) == pytest.approx(0.001)
    finally:
        m.shut_down()


def test_a_remote_failure_emits_made_voice_and_then_failed_voice(
    tmp_path: Path, qapp: object, qtbot: QtBot, without_missing_files: None
) -> None:
    factory = FakeFactory(stt=FakeSttEngine(is_remote=True, error="sin red"), tts=FakeTtsEngine())
    m = _voice_engine(tmp_path, factory)
    try:
        _wait_voice(qtbot, m)
        order = _Order(m)
        conv = m.create_conversation("voz")

        with qtbot.waitSignal(m.voice_failed, timeout=3000) as captured:
            m.transcribe(conv, audio(1.0), "conversacion")

        assert captured.args == [conv, "sin red"]
        assert order.events == ["voice_done", "voice_failed"]
        assert order.done_items[0][1].reason == "sin red"
        assert len(m.boundary_rows()) == 1
    finally:
        m.shut_down()


def test_an_unexpected_failure_while_reasoning_saves_thought_as_cut(
    tmp_path: Path, qapp: object, qtbot: QtBot, without_missing_files: None
) -> None:
    factory = FakeFactory(stt=FakeSttEngine(error="Whisper: kaputt"), tts=FakeTtsEngine())
    m = _voice_engine(tmp_path, factory)
    try:
        _wait_voice(qtbot, m)
        order = _Order(m)
        conv = m.create_conversation("voz")

        with qtbot.waitSignal(m.voice_failed, timeout=3000) as captured:
            m.transcribe(conv, audio(1.0), "conversacion")

        assert captured.args == [conv, "Whisper: kaputt"]
        assert order.events == ["voice_failed"]
        assert m.boundary_rows() == []
    finally:
        m.shut_down()


def test_silence_arrives_as_empty_text_without_row(qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]) -> None:
    engine, factory = voice_engine
    conv = engine.create_conversation("voz")

    with qtbot.waitSignal(engine.transcribed, timeout=3000) as captured:
        engine.transcribe(conv, audio(1.0, level=0), "conversacion")

    assert captured.args == [conv, "", "conversacion"]
    assert factory.stt_fake is not None and factory.stt_fake.audios == []
    assert engine.boundary_rows() == []


def test_transcribe_after_shut_down_emits_failed_voice(qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]) -> None:
    engine, _factory = voice_engine
    engine.shut_down()

    with qtbot.waitSignal(engine.voice_failed, timeout=1000) as captured:
        engine.transcribe(1, audio(1.0), "conversacion")

    assert captured.args[0] == 1
    assert captured.args[1] == bridge.ENGINE_OFF
    assert "La voz ya no está disponible" in captured.args[1]


class _End:
    def __init__(self, engine: Engine) -> None:
        self.events: list[str] = []
        self.finished: list[int] = []
        engine.transcribed.connect(lambda _c, _t, _m: self.events.append("transcrito"))
        engine.voice_done.connect(lambda _c, _h: self.events.append("voice_done"))
        engine.voice_failed.connect(lambda _c, _m: self.events.append("voice_failed"))
        engine.transcription_finished.connect(self._finished)

    def _finished(self, conv_id: int) -> None:
        self.finished.append(conv_id)
        self.events.append("acabada")


def _settle(engine: Engine) -> None:
    engine._on_engine(lambda: None)
    QCoreApplication.processEvents()


def test_a_well_transcribed_clip_ends_once_behind_transcribed(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]
) -> None:
    engine, _factory = voice_engine
    end = _End(engine)
    conv = engine.create_conversation("voz")

    with qtbot.waitSignal(engine.transcription_finished, timeout=3000):
        engine.transcribe(conv, audio(1.0), "dictado")
    _settle(engine)

    assert end.events == ["transcrito", "acabada"]
    assert end.finished == [conv]


def test_a_remote_failure_ends_after_made_voice_and_failed_voice(
    tmp_path: Path, qapp: object, qtbot: QtBot, without_missing_files: None
) -> None:
    factory = FakeFactory(stt=FakeSttEngine(is_remote=True, error="sin red"), tts=FakeTtsEngine())
    m = _voice_engine(tmp_path, factory)
    try:
        _wait_voice(qtbot, m)
        end = _End(m)
        conv = m.create_conversation("voz")

        with qtbot.waitSignal(m.transcription_finished, timeout=3000):
            m.transcribe(conv, audio(1.0), "conversacion")
        _settle(m)

        assert end.events == ["voice_done", "voice_failed", "acabada"]
        assert end.finished == [conv]
    finally:
        m.shut_down()


def test_a_local_voice_error_ends_behind_a_failed_voice(
    tmp_path: Path, qapp: object, qtbot: QtBot, without_missing_files: None
) -> None:
    factory = FakeFactory(stt=FakeSttEngine(error="Whisper: kaputt"), tts=FakeTtsEngine())
    m = _voice_engine(tmp_path, factory)
    try:
        _wait_voice(qtbot, m)
        end = _End(m)
        conv = m.create_conversation("voz")

        with qtbot.waitSignal(m.transcription_finished, timeout=3000):
            m.transcribe(conv, audio(1.0), "conversacion")
        _settle(m)

        assert end.events == ["voice_failed", "acabada"]
        assert end.finished == [conv]
    finally:
        m.shut_down()


class _SttThatBlowsUp(FakeSttEngine):
    def transcribe(self, audio: Audio) -> Transcription:
        self.audios.append(audio)
        raise ValueError("estado imposible")


def test_an_raw_failure_ends_behind_failed_voice(
    tmp_path: Path, qapp: object, qtbot: QtBot, without_missing_files: None
) -> None:
    factory = FakeFactory(stt=_SttThatBlowsUp(), tts=FakeTtsEngine())
    m = _voice_engine(tmp_path, factory)
    try:
        _wait_voice(qtbot, m)
        end = _End(m)
        reasons: list[str] = []
        m.voice_failed.connect(lambda _c, reason: reasons.append(reason))
        conv = m.create_conversation("voz")

        with qtbot.waitSignal(m.transcription_finished, timeout=3000):
            m.transcribe(conv, audio(1.0), "conversacion")
        _settle(m)

        assert end.events == ["voice_failed", "acabada"]
        assert end.finished == [conv]
        assert reasons == ["ValueError: estado imposible"]
    finally:
        m.shut_down()


def test_with_engine_shutdown_clip_ends_inside_call(
    voice_engine: tuple[Engine, FakeFactory],
) -> None:
    engine, _factory = voice_engine
    engine.shut_down()
    end = _End(engine)

    engine.transcribe(7, audio(1.0), "conversacion")

    assert end.events == ["voice_failed", "acabada"]
    assert end.finished == [7]


def test_a_cancelled_clip_by_shutdown_also_ends(
    tmp_path: Path, qapp: object, qtbot: QtBot, without_missing_files: None
) -> None:
    slow = threading.Event()
    stt = FakeSttEngine(slow=slow)
    factory = FakeFactory(stt=stt, tts=FakeTtsEngine())
    m = _voice_engine(tmp_path, factory)
    try:
        _wait_voice(qtbot, m)
        end = _End(m)
        conv = m.create_conversation("dictado")
        m.transcribe(conv, audio(1.0), "dictado")
        qtbot.waitUntil(lambda: stt.audios != [], timeout=5000)

        m.shut_down()
        qtbot.waitUntil(lambda: end.events != [], timeout=3000)
        QCoreApplication.processEvents()

        assert end.events == ["acabada"]
        assert end.finished == [conv]
    finally:
        slow.set()
        m.shut_down()


def test_the_response_is_read_phrase_by_phrase_before_finished(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]
) -> None:
    engine, factory = voice_engine
    order = _Order(engine)
    reader = FakeProvider(name="lector", deltas=["Hola. ", "Adiós. "], delta_delay=0.05, delayed_closing=0.4)
    conv = _set_reader(engine, reader)

    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        engine.send(conv, "hola", "lector")

    assert order.events == ["audio", "audio", "terminado"]
    assert [c for c, _ in order.chunks] == [conv, conv]
    assert _tts(factory).sentences == ["Hola.", "Adiós."]
    assert order.chunks[0][1].marks[0].text == "Hola."


def test_what_remains_without_punctuation_is_read_at_end(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]
) -> None:
    engine, factory = voice_engine
    order = _Order(engine)
    conv = _set_reader(engine, FakeProvider(name="lector", deltas=["Hola. ", "y adiós"]))

    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        engine.send(conv, "hola", "lector")
    qtbot.waitUntil(lambda: len(order.chunks) == 2, timeout=3000)

    assert _tts(factory).sentences == ["Hola.", "y adiós"]


def test_mute_shutdown_reading_and_restore_it(qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]) -> None:
    engine, factory = voice_engine
    order = _Order(engine)
    conv = _set_reader(engine, FakeProvider(name="lector", deltas=["Hola. ", "Adiós. "]))

    engine.put_silence(True)
    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        engine.send(conv, "hola", "lector")
    qtbot.wait(150)
    assert order.chunks == []
    assert _tts(factory).sentences == []

    engine.put_silence(False)
    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        engine.send(conv, "otra", "lector")
    qtbot.waitUntil(lambda: len(order.chunks) == 2, timeout=3000)


def test_in_dictation_not_read_and_in_conversation_yes(qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]) -> None:
    engine, factory = voice_engine
    order = _Order(engine)
    conv = _set_reader(engine, FakeProvider(name="lector", deltas=["Hola. ", "Adiós. "]))

    engine.put_mode("dictado")
    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        engine.send(conv, "hola", "lector")
    qtbot.wait(150)
    assert order.chunks == []
    assert _tts(factory).sentences == []

    engine.put_mode("conversacion")
    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        engine.send(conv, "otra", "lector")
    qtbot.waitUntil(lambda: len(order.chunks) == 2, timeout=3000)


def test_the_toml_mode_sends_to_start(tmp_path: Path, qapp: object, qtbot: QtBot, without_missing_files: None) -> None:
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())
    m = _voice_engine(tmp_path, factory, WITH_VOICE_IN_DICTATION)
    try:
        _wait_voice(qtbot, m)
        assert m.voice_config().mode == "dictado"
        order = _Order(m)
        conv = _set_reader(m, FakeProvider(name="lector", deltas=["Hola. "]))

        with qtbot.waitSignal(m.is_finished, timeout=3000):
            m.send(conv, "hola", "lector")
        qtbot.wait(150)

        assert order.chunks == []
    finally:
        m.shut_down()


def test_stop_silence_the_reading(tmp_path: Path, qapp: object, qtbot: QtBot, without_missing_files: None) -> None:
    slow = threading.Event()
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine(slow=slow))
    m = _voice_engine(tmp_path, factory)
    try:
        _wait_voice(qtbot, m)
        order = _Order(m)
        tts = _tts(factory)
        conv = _set_reader(m, FakeProvider(name="lector", deltas=["Hola. ", "Adiós. "], delta_delay=0.3))

        m.send(conv, "hola", "lector")
        qtbot.waitUntil(lambda: tts.sentences == ["Hola."], timeout=3000)
        with qtbot.waitSignal(m.cancelled, timeout=3000):
            m.halt()
        slow.set()
        qtbot.wait(200)

        assert order.chunks == []
        assert tts.sentences == ["Hola."]
        assert order.events == ["cancelado"]
    finally:
        slow.set()
        m.shut_down()


def test_silence_truncates_reading_without_canceling_turn(
    tmp_path: Path, qapp: object, qtbot: QtBot, without_missing_files: None
) -> None:
    slow = threading.Event()
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine(slow=slow))
    m = _voice_engine(tmp_path, factory)
    try:
        _wait_voice(qtbot, m)
        order = _Order(m)
        tts = _tts(factory)
        conv = _set_reader(m, FakeProvider(name="lector", deltas=["Hola. ", "Adiós. "], delta_delay=0.2))

        m.send(conv, "hola", "lector")
        qtbot.waitUntil(lambda: tts.sentences == ["Hola."], timeout=3000)
        m.silence()
        slow.set()
        with qtbot.waitSignal(m.is_finished, timeout=3000):
            pass
        qtbot.wait(150)

        assert order.chunks == []
        assert tts.sentences == ["Hola."]
        assert order.events == ["terminado"]
    finally:
        slow.set()
        m.shut_down()


class _TtsThatWaitsAfterTheFirst(FakeTtsEngine):
    def __init__(self) -> None:
        super().__init__()
        self.wait_time = threading.Event()

    def speak(self, sentence: str) -> AudioChunk:
        if self.sentences:
            self.wait_time.wait(5.0)
        return super().speak(sentence)


def _half_read_turn(qtbot: QtBot, engine: Engine, tts: _TtsThatWaitsAfterTheFirst) -> tuple[int, _Order]:
    order = _Order(engine)
    conv = _set_reader(engine, FakeProvider(name="lector", deltas=["Una. ", "Dos. ", "Tres. ", "Cuatro. "]))

    engine.send(conv, "hola", "lector")
    qtbot.waitUntil(lambda: len(order.chunks) == 1 and "terminado" in order.events, timeout=5000)
    return conv, order


@pytest.mark.parametrize(
    ("shut_down", "description"),
    [
        (lambda m: m.put_silence(True), "el interruptor de silencio"),
        (lambda m: m.put_mode("dictado"), "el cambio a dictado"),
    ],
)
def test_shut_down_mid_turn_emptying_queue(
    shut_down: Callable[[Engine], None],
    description: str,
    tmp_path: Path,
    qapp: object,
    qtbot: QtBot,
    without_missing_files: None,
) -> None:
    factory = FakeFactory(stt=FakeSttEngine(), tts=_TtsThatWaitsAfterTheFirst())
    tts = factory.fake_tts
    assert isinstance(tts, _TtsThatWaitsAfterTheFirst)
    m = _voice_engine(tmp_path, factory)
    try:
        _wait_voice(qtbot, m)
        _conv, order = _half_read_turn(qtbot, m, tts)

        shut_down(m)
        m._on_engine(lambda: None)
        tts.wait_time.set()
        qtbot.wait(200)

        assert len(order.chunks) == 1, description
        assert tts.sentences == ["Una.", "Dos."], description
    finally:
        tts.wait_time.set()
        m.shut_down()


class _TtsThatTakesTime(FakeTtsEngine):
    def __init__(self) -> None:
        super().__init__()
        self.started: list[str] = []

    def speak(self, sentence: str) -> AudioChunk:
        self.started.append(sentence)
        time.sleep(0.5)
        return super().speak(sentence)


def _new_threads(before: set[threading.Thread]) -> list[str]:
    return sorted(h.name for h in threading.enumerate() if h not in before and not h.name.startswith("Dummy-"))


def test_shutdown_with_a_chunk_in_the_executor_ends_and_does_not_leave_threads(
    tmp_path: Path, qapp: object, qtbot: QtBot, without_missing_files: None
) -> None:
    before = set(threading.enumerate())
    factory = FakeFactory(stt=FakeSttEngine(), tts=_TtsThatTakesTime())
    m = _voice_engine(tmp_path, factory)
    try:
        _wait_voice(qtbot, m)
        tts = factory.fake_tts
        assert isinstance(tts, _TtsThatTakesTime)
        conv = _set_reader(m, FakeProvider(name="lector", deltas=["Hola. ", "Adiós. "]))
        m.send(conv, "hola", "lector")
        qtbot.waitUntil(lambda: tts.started == ["Hola."], timeout=3000)
        assert {factory.threads["stt"], factory.threads["tts"]} <= set(_new_threads(before))

        begins = time.monotonic()
        m.shut_down()

        assert time.monotonic() - begins < 5.0
        assert _new_threads(before) == []
        assert tts.closings == 1
        assert factory.stt_fake is not None and factory.stt_fake.closings == 1
    finally:
        m.shut_down()


def test_shut_down_with_stuck_transcription_does_not_blow_up_deadline(
    tmp_path: Path, qapp: object, qtbot: QtBot, without_missing_files: None
) -> None:
    before = set(threading.enumerate())
    slow = threading.Event()
    stt = FakeSttEngine(slow=slow)
    factory = FakeFactory(stt=stt, tts=FakeTtsEngine())
    m = _voice_engine(tmp_path, factory)
    try:
        _wait_voice(qtbot, m)
        conv = m.create_conversation("dictado")
        m.transcribe(conv, audio(1.0), "dictado")
        qtbot.waitUntil(lambda: stt.audios != [], timeout=5000)
        hear_thread = next(h for h in threading.enumerate() if h not in before and h.name == factory.threads["stt"])

        begins = time.monotonic()
        m.shut_down()
        took = time.monotonic() - begins

        assert took < module_wiring.ENGINE_CLOSE_SECONDS * 2
        assert hear_thread.is_alive()
        slow.set()
        hear_thread.join(5.0)
        assert not hear_thread.is_alive()
    finally:
        slow.set()
        m.shut_down()


class _TtsWithHook(FakeTtsEngine):
    def __init__(self) -> None:
        super().__init__()
        self.on_close: Callable[[], None] | None = None

    def close(self) -> None:
        super().close()
        if callable(self.on_close):
            self.on_close()


def test_shutdown_closes_voice_before_mcp_and_services(
    tmp_path: Path, qapp: object, qtbot: QtBot, without_missing_files: None
) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(_granted_mcp(MCP_A_SERVER) + "\n[voz]\n", encoding="utf-8")
    mcp_factory = _FakeMcpBridgeFactory()
    tts = _TtsWithHook()
    factory = FakeFactory(stt=FakeSttEngine(), tts=tts)
    m = Engine(tmp_path / "t.db", config, mcp_client_factory=mcp_factory, engine_factory=factory)
    m.start_up()
    _wait_voice(qtbot, m)
    m._on_engine(lambda: None)

    order: list[str] = []
    tts.on_close = lambda: order.append("voz")
    mcp_factory.last.on_close = lambda: order.append("cliente")
    close_real = m.services.close

    def close_services() -> None:
        order.append("servicios")
        close_real()

    m._on_engine(lambda: setattr(m.services, "close", close_services))

    m.shut_down()

    assert order == ["voz", "cliente", "servicios"]


def test_shut_down_survives_voice_close_that_blows_up(qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]) -> None:
    engine, _factory = voice_engine

    async def _close_voice_that_blows_up() -> None:
        raise RuntimeError("boom en cerrar_voz (simulado)")

    engine._on_engine(lambda: setattr(engine.services, "close_voice", _close_voice_that_blows_up))
    call: list[bool] = []
    close_real = engine.services.close

    def close_services() -> None:
        call.append(True)
        close_real()

    engine._on_engine(lambda: setattr(engine.services, "close", close_services))

    engine.shut_down()

    assert call == [True]
    assert engine._loop is not None and engine._loop.is_closed()


def test_the_turn_with_remote_tts_crosses_the_boundary_once_and_records_the_spending(
    tmp_path: Path, qapp: object, qtbot: QtBot, without_missing_files: None
) -> None:
    tts = FakeTtsEngine(is_remote=True, cost=0.002, identifier="openai-tts:x")
    factory = FakeFactory(stt=FakeSttEngine(), tts=tts)
    m = _voice_engine(tmp_path, factory)
    try:
        _wait_voice(qtbot, m)
        order = _Order(m)
        conv = _set_reader(m, FakeProvider(name="lector", deltas=["Hola. ", "Adiós. "]))

        with qtbot.waitSignal(m.voice_done, timeout=5000) as captured:
            m.send(conv, "hola", "lector")
        qtbot.waitUntil(lambda: "terminado" in order.events, timeout=3000)

        done_item = captured.args[1]
        assert captured.args[0] == conv
        assert done_item.action == "hablar"
        assert done_item.destination == "openai"
        assert done_item.characters == len("Hola. Adiós. ")
        assert done_item.usd_cost == pytest.approx(0.004)
        assert done_item.denied is False
        assert len(order.chunks) == 2
        assert tts.sentences == ["Hola.", "Adiós."]
        rows = m.boundary_rows()
        assert len(rows) == 1
        assert rows[0]["disparador"] == "voz:hablar"
        assert rows[0]["destino"] == "openai"
        assert rows[0]["decision"] == "enviado"
        assert m.spending(conv) == pytest.approx(0.004)
    finally:
        m.shut_down()


def test_a_spending_that_blows_up_does_not_eat_the_chat_line(
    tmp_path: Path, qapp: object, qtbot: QtBot, without_missing_files: None
) -> None:
    tts = FakeTtsEngine(is_remote=True, cost=0.002)
    factory = FakeFactory(stt=FakeSttEngine(), tts=tts)
    m = _voice_engine(tmp_path, factory)
    try:
        _wait_voice(qtbot, m)
        order = _Order(m)
        conv = _set_reader(m, FakeProvider(name="lector", deltas=["Hola. "]))

        def spy(conv_id: int, done_item: VoiceDone, *, model: str) -> None:
            raise sqlite3.IntegrityError("FOREIGN KEY constraint failed")

        m._on_engine(lambda: setattr(m.services, "record_speech_spending", spy))

        with qtbot.waitSignal(m.voice_done, timeout=5000) as captured:
            m.send(conv, "hola", "lector")

        assert captured.args[0] == conv
        assert captured.args[1].action == "hablar"
        assert order.failures and order.failures[0][0] == conv
        assert order.failures[0][1] == (
            "el gasto de la lectura no se anotó: IntegrityError: FOREIGN KEY constraint failed"
        )
        assert order.events.index("voice_failed") < order.events.index("voice_done")
    finally:
        m.shut_down()


def test_the_spending_of_a_batch_carries_the_id_of_the_engine_that_spoke_it(
    tmp_path: Path, qapp: object, qtbot: QtBot, without_missing_files: None
) -> None:
    slow = threading.Event()
    tts = FakeTtsEngine(is_remote=True, cost=0.002, slow=slow, identifier="openai-tts:viejo")
    factory = FakeFactory(stt=FakeSttEngine(), tts=tts)
    m = _voice_engine(tmp_path, factory)
    try:
        _wait_voice(qtbot, m)
        order = _Order(m)
        conv = _set_reader(m, FakeProvider(name="lector", deltas=["Hola. "]))
        with qtbot.waitSignal(m.is_finished, timeout=5000):
            m.send(conv, "hola", "lector")
        qtbot.waitUntil(lambda: tts.sentences == ["Hola."], timeout=5000)
        with qtbot.waitSignal(m.is_finished, timeout=5000):
            m.send(conv, "otra", "lector")
        qtbot.waitUntil(lambda: order.events.count("terminado") == 2, timeout=5000)

        captured: list[str] = []
        real = m.services.record_speech_spending

        def spy(conv_id: int, done_item: VoiceDone, *, model: str) -> None:
            captured.append(model)
            slow.set()
            real(conv_id, done_item, model=model)

        m._on_engine(lambda: setattr(m.services, "record_speech_spending", spy))
        factory.fake_tts = FakeTtsEngine(is_remote=True, identifier="openai-tts:nuevo")

        m.reload_catalog()

        assert captured and set(captured) == {"openai-tts:viejo"}
    finally:
        slow.set()
        m.shut_down()


def test_remote_reading_crosses_the_current_boundary_not_the_one_of_its_birth(
    tmp_path: Path, qapp: object, qtbot: QtBot, without_missing_files: None
) -> None:
    from proyecto_y.providers.catalog import ProviderCatalog

    tts = FakeTtsEngine(is_remote=True, cost=0.002)
    factory = FakeFactory(stt=FakeSttEngine(), tts=tts)
    m = _voice_engine(tmp_path, factory)
    try:
        _wait_voice(qtbot, m)
        home = FakeProvider(name="casa", is_remote=False, deltas=["NO"])
        reader = FakeProvider(name="lector", is_remote=False, deltas=["Tu DNI es 12345678Z. "])
        catalog = ProviderCatalog({"casa": home, "lector": reader})
        config = boundary_config({"delegacion": {"modo": "activo"}, "marcado": [{"tipo": "dni", "accion": "denegar"}]})
        m._on_engine(lambda: m.services.use_catalog(catalog, config))
        conv = m.create_conversation("frontera-viva")
        order = _Order(m)

        with qtbot.waitSignal(m.voice_done, timeout=5000) as captured:
            m.send(conv, "dime mi dni", "lector")
        qtbot.waitUntil(lambda: "terminado" in order.events, timeout=3000)

        done_item = captured.args[1]
        assert done_item.denied is True
        assert done_item.reason == "Frontera: no se envió"
        assert tts.sentences == []
        assert order.chunks == []
        rows = m.boundary_rows()
        assert len(rows) == 1
        assert rows[0]["disparador"] == "voz:hablar"
        assert rows[0]["decision"] == "denegado"
        assert m.spending(conv) == 0.0
    finally:
        m.shut_down()


def test_reload_catalog_rearms_voice(qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]) -> None:
    engine, factory = voice_engine
    stt_old, old_tts = factory.stt_fake, factory.fake_tts
    assert stt_old is not None and old_tts is not None
    previous_threads = threading.active_count()
    factory.stt_fake, factory.fake_tts = FakeSttEngine(text="nuevo"), FakeTtsEngine()

    engine.reload_catalog()

    assert engine.voice_available() == (True, "")
    assert stt_old.closings == 1
    assert old_tts.closings == 1
    assert threading.active_count() <= previous_threads
    order = _Order(engine)
    conv = _set_reader(engine, FakeProvider(name="lector", deltas=["Hola. "]))
    with qtbot.waitSignal(engine.transcribed, timeout=3000) as captured:
        engine.transcribe(conv, audio(1.0), "dictado")
    assert captured.args[1] == "nuevo"
    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        engine.send(conv, "hola", "lector")
    qtbot.waitUntil(lambda: len(order.chunks) == 1, timeout=3000)
    assert factory.fake_tts.sentences == ["Hola."]
    assert old_tts.sentences == []


BYTES_WHISPER_SMALL = sum(file.bytes for file in whisper_files("small"))


def _install_fake_download(monkeypatch: pytest.MonkeyPatch, *, failure: str | None = None) -> None:
    async def _download(
        files: tuple[ModelFile, ...],
        base: Path,
        *,
        progress: Callable[[int, int], None],
        cancel: CancelToken,
    ) -> None:
        progress(0, BYTES_WHISPER_SMALL)
        if failure is not None:
            raise VoiceError(failure)
        progress(BYTES_WHISPER_SMALL, BYTES_WHISPER_SMALL)
        monkeypatch.setattr("proyecto_y.voice.models.missing", lambda _config, _base: ())

    monkeypatch.setattr("proyecto_y.voice.models.download", _download)


def test_two_simultaneous_voice_starts_build_a_single_speaker(
    tmp_path: Path,
    qapp: object,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    without_missing_files: None,
) -> None:
    constructed: list[object] = []
    real_speaker = bridge.Speaker

    def spy(*args: object, **kwargs: object) -> object:
        constructed.append(1)
        return real_speaker(*args, **kwargs)  # type: ignore[arg-type]

    close_real = Engine._close_speaker

    async def close_with_gap(self: Engine) -> None:
        await asyncio.sleep(0)
        await close_real(self)

    monkeypatch.setattr(bridge, "Speaker", spy)
    monkeypatch.setattr(Engine, "_close_speaker", close_with_gap)

    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())
    m = _voice_engine(tmp_path, factory)
    try:
        _wait_voice(qtbot, m)

        async def twice_at_once() -> None:
            constructed.clear()
            m._speaker = None
            m._speaker_wiring = None
            await asyncio.gather(m._start_voice(), m._start_voice())

        asyncio.run_coroutine_threadsafe(twice_at_once(), m.loop).result(10)

        assert len(constructed) == 1
        assert m._speaker is not None
    finally:
        m.shut_down()


def test_download_voice_models_emits_progress_ready_and_rearms(
    tmp_path: Path, qapp: object, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROYECTO_Y_MODELOS_VOZ", str(tmp_path / "modelos"))
    _install_fake_download(monkeypatch)
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())
    m = _voice_engine(tmp_path, factory)
    try:
        qtbot.waitUntil(lambda: m.voice_missing() != (), timeout=5000)
        issued_ones: list[str] = []
        m.download_progress.connect(issued_ones.append)

        m.download_voice_models()
        qtbot.waitUntil(lambda: bridge.PROGRESS_READY in issued_ones, timeout=5000)

        assert issued_ones == ["0 / 464 MB", "464 / 464 MB", bridge.PROGRESS_READY]
        assert m.voice_available() == (True, "")
        assert m.voice_missing() == ()
        order = _Order(m)
        conv = _set_reader(m, FakeProvider(name="lector", deltas=["Hola. "]))
        with qtbot.waitSignal(m.is_finished, timeout=3000):
            m.send(conv, "hola", "lector")
        qtbot.waitUntil(lambda: len(order.chunks) == 1, timeout=3000)
    finally:
        m.shut_down()


def test_download_failure_arrives_via_progress_download(
    tmp_path: Path, qapp: object, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROYECTO_Y_MODELOS_VOZ", str(tmp_path / "modelos"))
    _install_fake_download(monkeypatch, failure="sin conexión con huggingface.co")
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())
    m = _voice_engine(tmp_path, factory)
    try:
        qtbot.waitUntil(lambda: m.voice_missing() != (), timeout=5000)
        issued_ones: list[str] = []
        m.download_progress.connect(issued_ones.append)

        m.download_voice_models()
        qtbot.waitUntil(lambda: len(issued_ones) == 2, timeout=5000)

        assert issued_ones == ["0 / 464 MB", "sin conexión con huggingface.co"]
        assert m.voice_available()[0] is False
        assert factory.calls == []
    finally:
        m.shut_down()


def _install_slow_download(monkeypatch: pytest.MonkeyPatch, trigger: threading.Event) -> list[str]:
    calls: list[str] = []

    async def _download(
        files: tuple[ModelFile, ...],
        base: Path,
        *,
        progress: Callable[[int, int], None],
        cancel: CancelToken,
    ) -> None:
        calls.append("descargar")
        while not trigger.is_set():
            await asyncio.sleep(0.01)
        progress(3_000_000, 3_000_000)
        monkeypatch.setattr("proyecto_y.voice.models.missing", lambda _config, _base: ())

    monkeypatch.setattr("proyecto_y.voice.models.download", _download)
    return calls


def test_a_second_click_on_download_does_not_trigger_another_download(
    tmp_path: Path, qapp: object, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROYECTO_Y_MODELOS_VOZ", str(tmp_path / "modelos"))
    trigger = threading.Event()
    calls = _install_slow_download(monkeypatch, trigger)
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())
    m = _voice_engine(tmp_path, factory)
    try:
        qtbot.waitUntil(lambda: m.voice_missing() != (), timeout=5000)
        issued_ones: list[str] = []
        m.download_progress.connect(issued_ones.append)

        m.download_voice_models()
        qtbot.waitUntil(lambda: calls == ["descargar"], timeout=5000)
        m.download_voice_models()
        m._on_engine(lambda: None)
        trigger.set()
        qtbot.waitUntil(lambda: bridge.PROGRESS_READY in issued_ones, timeout=5000)
        qtbot.wait(150)

        assert calls == ["descargar"]
        assert issued_ones == ["3 / 3 MB", bridge.PROGRESS_READY]
    finally:
        trigger.set()
        m.shut_down()


def test_available_reading_crosses_to_engine_thread(qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]) -> None:
    engine, _factory = voice_engine

    assert engine.reading_available() is True


def test_no_speaking_engine_reading_not_available(
    tmp_path: Path, qapp: object, qtbot: QtBot, without_missing_files: None
) -> None:
    factory = FakeFactory(stt=FakeSttEngine(), tts_failure=RuntimeError("winrt se cayo"))
    m = _voice_engine(tmp_path, factory)
    try:
        _wait_voice(qtbot, m)
        assert m.voice_available() == (True, "")
        assert m.reading_available() is False
    finally:
        m.shut_down()


def test_download_after_shutdown_notifies_by_progress_download(
    qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]
) -> None:
    engine, _factory = voice_engine
    engine.shut_down()

    with qtbot.waitSignal(engine.download_progress, timeout=1000) as captured:
        engine.download_voice_models()

    assert captured.args[0] == bridge.ENGINE_OFF


def test_unexpected_failure_on_starting_voice_on_open_arrives_as_notice(
    tmp_path: Path, qapp: object, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROYECTO_Y_MODELOS_VOZ", str(tmp_path / "modelos"))

    def _missing_broken(_config: object, _base: object) -> tuple[ModelFile, ...]:
        raise RuntimeError("boom en faltan (simulado)")

    monkeypatch.setattr("proyecto_y.voice.models.missing", _missing_broken)
    m = _voice_engine(tmp_path, FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine()))
    try:
        qtbot.waitUntil(lambda: m.voice_notices() != (), timeout=5000)

        notices = m.voice_notices()
        assert any("inesperada" in notice and "boom" in notice for notice in notices)
        assert m.voice_available() == (False, "RuntimeError: boom en faltan (simulado)")
    finally:
        m.shut_down()


def _seed_events(tmp_path: Path, *events: Event) -> list[int]:
    conn = open_db(tmp_path / "t.db")
    try:
        if not ConversationRepository(conn).list_all():
            ConversationRepository(conn).create("origen")
        repo = EventsRepository(conn)
        return [repo.create(event) for event in events]
    finally:
        conn.close()


def _reminder(drift: timedelta, text: str = "tomar el jarabe") -> Event:
    expired = datetime.now(UTC) + drift
    return Event(
        id=None,
        conv_id=1,
        kind=EventType.REMINDER,
        trigger=ReminderTrigger(
            local_datetime=expired.strftime("%Y-%m-%dT%H:%M"),
            zone="UTC",
            repetition=Repetition.ONE_TIME,
        ),
        text=text,
        state=EventState.ARMED,
        created_at=expired - timedelta(days=1),
        next_in=expired,
        last_firing=None,
    )


def _watch_of(path: str) -> Event:
    return Event(
        id=None,
        conv_id=1,
        kind=EventType.FOLDER,
        trigger=FolderTrigger(path=path),
        text="",
        state=EventState.ARMED,
        created_at=datetime.now(UTC) - timedelta(days=1),
        next_in=None,
        last_firing=None,
    )


def _watch_threads() -> list[str]:
    return [h.name for h in threading.enumerate() if h.name.startswith("vigilante:")]


def test_events_and_notices_events_in_a_freshly_started_engine_do_nothing(
    engine: Engine,
) -> None:
    assert engine.event_rows() == []
    assert engine.events_notices() == ()
    assert engine.armed_events() == 0
    assert engine.cancel_event(1) is False
    assert engine.reactivate_event(1) is False


def test_armed_events_account_for_pending_wait(engine: Engine, tmp_path: Path) -> None:
    assert engine.armed_events() == 0

    armed, _other = _seed_events(tmp_path, _watch_of(str(tmp_path / "uno")), _watch_of(str(tmp_path / "dos")))
    assert engine.armed_events() == 2

    conn = open_db(tmp_path / "t.db")
    try:
        EventsRepository(conn).change_state(armed, EventState.MUTED)
    finally:
        conn.close()

    assert engine.armed_events() == 1


def test_add_notice_events_arrives_at_notices_events(engine: Engine) -> None:
    engine.add_events_notice("No se pudo registrar el AUMID: acceso denegado")
    assert engine.events_notices() == ("No se pudo registrar el AUMID: acceso denegado",)


def test_expired_reminder_on_open_arrives_at_interface_thread(tmp_path: Path, qtbot: QtBot) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    _seed_events(tmp_path, _reminder(-timedelta(hours=1)))
    m = Engine(tmp_path / "t.db", config)
    received_items: list[tuple[int, object, int]] = []
    m.fired_event.connect(lambda conv_id, firing: received_items.append((conv_id, firing, threading.get_ident())))
    try:
        m.start_up()
        qtbot.waitUntil(lambda: bool(received_items), timeout=8000)

        conv_id, firing, thread = received_items[0]
        assert conv_id == 1
        assert thread == threading.get_ident()
        assert firing.kind == "recordatorio"  # type: ignore[attr-defined]
        assert firing.text == "tomar el jarabe"  # type: ignore[attr-defined]
        assert firing.lost is True  # type: ignore[attr-defined]
        assert [f["estado"] for f in m.event_rows()] == ["disparado"]
    finally:
        m.shut_down()


def test_injected_clock_reaches_scheduler(tmp_path: Path, qtbot: QtBot) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    _seed_events(tmp_path, _reminder(timedelta(days=1500), text="la revision del coche"))

    clock = datetime.now(UTC) + timedelta(days=1700)
    m = Engine(tmp_path / "t.db", config, now=lambda: clock)
    received_items: list[object] = []
    m.fired_event.connect(lambda _conv_id, firing: received_items.append(firing))
    try:
        m.start_up()
        qtbot.waitUntil(lambda: bool(received_items), timeout=3000)
        assert received_items[0].text == "la revision del coche"  # type: ignore[attr-defined]
        assert received_items[0].lost is True  # type: ignore[attr-defined]
        assert str(m.event_rows()[0]["ultimo_disparo"]).startswith(str(clock.year))
    finally:
        m.shut_down()


def test_the_injected_active_window_reaches_delivery(tmp_path: Path, qtbot: QtBot) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    [event_ident] = _seed_events(tmp_path, _reminder(timedelta(days=1500), text="bajar la basura"))

    clock = datetime.now(UTC) + timedelta(days=1500, minutes=5)
    notifier = MuteNotifier()
    m = Engine(
        tmp_path / "t.db",
        config,
        notifier=notifier,
        active_window=lambda: True,
        now=lambda: clock,
    )
    received_items: list[object] = []
    m.fired_event.connect(lambda _conv_id, firing: received_items.append(firing))
    try:
        m.start_up()
        qtbot.waitUntil(lambda: bool(received_items), timeout=3000)
        assert received_items[0].text == "bajar la basura"  # type: ignore[attr-defined]

        assert notifier.notified_items == [], "con la ventana delante no se ensena un toast"
        conn = open_db(tmp_path / "t.db")
        try:
            deliveries = EventsRepository(conn).firings(event_ident)
        finally:
            conn.close()
        assert [str(d.delivered_as) for d in deliveries] == ["chat"]
    finally:
        m.shut_down()


def test_notify_native_crosses_from_qt_thread_to_loop(tmp_path: Path, qtbot: QtBot) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    m = Engine(tmp_path / "t.db", config)
    received_items: list[object] = []
    m.fired_event.connect(lambda _conv, firing: received_items.append(firing))
    try:
        m.start_up()
        m._on_engine(lambda: None)
        _seed_events(tmp_path, _reminder(-timedelta(hours=1), "apagar el horno"))

        m.notify_native(Resumed())

        qtbot.waitUntil(lambda: bool(received_items), timeout=8000)
        assert received_items[0].text == "apagar el horno"  # type: ignore[attr-defined]
    finally:
        m.shut_down()


def test_notify_native_without_live_engine_is_no_op(tmp_path: Path, qapp: object) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    m = Engine(tmp_path / "t.db", config)

    m.notify_native(Resumed())

    m.start_up()
    m.shut_down()

    m.notify_native(Resumed())


def test_open_conversation_from_toast_reaches_qt_thread_from_foreign_thread(engine: Engine, qtbot: QtBot) -> None:
    received_items: list[tuple[int, int]] = []
    engine.open_conversation.connect(lambda conv: received_items.append((conv, threading.get_ident())))

    thread = threading.Thread(target=lambda: engine.open_conversation_from_toast(7, 3))
    thread.start()
    thread.join(2.0)

    qtbot.waitUntil(lambda: bool(received_items), timeout=3000)
    assert received_items == [(3, threading.get_ident())]


def test_a_toast_without_a_conversation_opens_nothing(engine: Engine, qtbot: QtBot) -> None:
    received_items: list[int] = []
    engine.open_conversation.connect(received_items.append)

    engine.open_conversation_from_toast(7, None)

    qtbot.wait(50)
    assert received_items == []


def test_shutdown_with_a_live_watcher_ends_quickly_and_without_threads(
    tmp_path: Path, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "descargas"
    folder.mkdir()
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    add_folder(config, str(folder.resolve()))
    _seed_events(tmp_path, _watch_of(str(folder.resolve())))
    monkeypatch.setattr(
        services_module,
        "FolderWatcher",
        partial(FolderWatcher, window_s=0.2, stable_s=0.2, heartbeat_s=0.2),
    )
    before = set(threading.enumerate())
    m = Engine(tmp_path / "t.db", config)
    m.start_up()
    qtbot.waitUntil(lambda: _watch_threads() != [], timeout=8000)

    beginning = time.perf_counter()
    m.shut_down()

    assert time.perf_counter() - beginning < 5.0
    assert _watch_threads() == []
    unexecutor = [h.name for h in threading.enumerate() if h not in before and h.name.startswith("asyncio_")]
    assert unexecutor == []


class _SlowWatcher:
    def __init__(self, path: str, on_event: object, *, delay: float = 3.0, **_rest: object):
        self.path = path
        self.delay = delay
        self.alive = False
        self.ready = False

    def start_up(self) -> None:
        time.sleep(self.delay)
        self.alive = True
        self.ready = True

    def stop(self, deadline_s: float = 2.0) -> None:
        self.alive = False


def test_starting_watchings_does_not_freeze_the_engine(
    tmp_path: Path, qapp: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "una"
    second = tmp_path / "otra"
    first.mkdir()
    second.mkdir()
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    add_folder(config, str(first.resolve()))
    add_folder(config, str(second.resolve()))
    _seed_events(
        tmp_path,
        _watch_of(str(first.resolve())),
        _watch_of(str(second.resolve())),
    )
    monkeypatch.setattr(services_module, "FolderWatcher", partial(_SlowWatcher, delay=3.0))
    m = Engine(tmp_path / "t.db", config)
    try:
        m.start_up()

        beginning = time.perf_counter()
        rows = m.event_rows()
        notices = m.events_notices()
        lateness = time.perf_counter() - beginning

        assert lateness < 1.0
        assert [f["estado"] for f in rows] == ["armado", "armado"]
        assert notices == ()
    finally:
        m.shut_down(20000)
    assert _watch_threads() == []


def test_shutdown_closes_events_before_mcp_servers(tmp_path: Path, qapp: object) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(_granted_mcp(MCP_A_SERVER), encoding="utf-8")
    factory = _FakeMcpBridgeFactory()
    m = Engine(tmp_path / "t.db", config, mcp_client_factory=factory)
    m.start_up()
    m._on_engine(lambda: None)

    order: list[str] = []
    factory.last.on_close = lambda: order.append("mcp")
    close_real_events = m.services.close_events
    close_real = m.services.close

    async def close_spy_events() -> None:
        order.append("eventos")
        await close_real_events()

    def close_services() -> None:
        order.append("servicios")
        close_real()

    m._on_engine(lambda: setattr(m.services, "close_events", close_spy_events))
    m._on_engine(lambda: setattr(m.services, "close", close_services))

    m.shut_down()

    assert order == ["eventos", "mcp", "servicios"]


def test_unexpected_failure_on_starting_events_on_open_arrives_as_notice(
    tmp_path: Path, qapp: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _bursts(self: Services) -> None:
        raise RuntimeError("boom en arrancar_eventos (simulado)")

    monkeypatch.setattr(Services, "start_events", _bursts)
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    m = Engine(tmp_path / "t.db", config)
    try:
        m.start_up()
        m._on_engine(lambda: None)

        assert any("boom" in notice for notice in m.events_notices())
    finally:
        m.shut_down()


def test_cancel_an_event_via_the_bridge(tmp_path: Path, qapp: object) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    [event_ident] = _seed_events(tmp_path, _reminder(timedelta(days=1)))
    m = Engine(tmp_path / "t.db", config)
    try:
        m.start_up()

        assert m.cancel_event(event_ident) is True

        assert [f["estado"] for f in m.event_rows()] == ["cancelado"]
        assert m.cancel_event(event_ident) is False
    finally:
        m.shut_down()


class _EmbedderFactory:
    def __init__(self) -> None:
        self.done_items: list[FakeEmbedder] = []

    def __call__(self, model: str, base_url: str) -> FakeEmbedder:
        done = FakeEmbedder()
        self.done_items.append(done)
        return done


@pytest.fixture
def memory_engine(tmp_path: Path, qapp: object) -> Iterator[tuple[Engine, _EmbedderFactory]]:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    factory = _EmbedderFactory()
    m = Engine(tmp_path / "t.db", config, embedder_factory=factory)
    m.start_up()
    yield m, factory
    m.shut_down()


def _vectorizer_task(engine: Engine) -> asyncio.Task[None] | None:
    def look() -> asyncio.Task[None] | None:
        memory = engine.services.memory
        assert memory is not None
        return memory._index._task

    return engine._on_engine(look)


def test_on_start_vectorizer_remains_alive_in_the_loop(
    memory_engine: tuple[Engine, _EmbedderFactory],
) -> None:
    engine, factory = memory_engine

    task = _vectorizer_task(engine)

    assert task is not None
    assert task.done() is False
    assert len(factory.done_items) == 1


def test_shutdown_closes_memory_without_leaving_task_pending(tmp_path: Path, qapp: object) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    factory = _EmbedderFactory()
    m = Engine(tmp_path / "t.db", config, embedder_factory=factory)
    m.start_up()
    task = _vectorizer_task(m)
    assert task is not None

    m.shut_down()

    assert task.done() is True
    assert [e.closed for e in factory.done_items] == [True]


def test_reload_catalog_restart_memory(qtbot: QtBot, memory_engine: tuple[Engine, _EmbedderFactory]) -> None:
    engine, factory = memory_engine
    assert len(factory.done_items) == 1
    old = factory.done_items[0]

    engine.reload_catalog()

    qtbot.waitUntil(lambda: old.closed, timeout=3000)
    assert len(factory.done_items) == 2
    task = _vectorizer_task(engine)
    assert task is not None
    assert task.done() is False


def test_used_memory_reaches_the_interface_with_the_part(
    qtbot: QtBot, memory_engine: tuple[Engine, _EmbedderFactory]
) -> None:
    engine, _factory = memory_engine
    conv = _set_provider(engine, FakeProvider(name="casa", deltas=["hola"]))

    with qtbot.waitSignal(engine.used_memory, timeout=5000) as captured:
        engine.send(conv, "hola", None)

    conv_id, part = captured.args
    assert conv_id == conv
    assert isinstance(part, MemoryPart)


def test_the_model_recall_reaches_the_interface_with_its_echo(
    qtbot: QtBot, memory_engine: tuple[Engine, _EmbedderFactory]
) -> None:
    from proyecto_y.providers.catalog import ProviderCatalog

    engine, _factory = memory_engine
    home = _ToolProvider(name="recordar", arguments=json.dumps({"texto": "Soy alérgico a las nueces"}))
    catalog = ProviderCatalog({"casa": home})
    engine._on_engine(lambda: engine.services.use_catalog(catalog))
    conv = engine.create_conversation("memoria")

    with qtbot.waitSignal(engine.memory_action, timeout=5000) as captured:
        engine.send(conv, "recuérdalo", None)

    conv_id, done_item = captured.args
    assert conv_id == conv
    assert isinstance(done_item, MemoryActionDone)
    assert done_item.operation == "recordar"
    assert done_item.number >= 1
    assert done_item.text == "Soy alérgico a las nueces"
    assert done_item.reason == ""
    assert [f["texto"] for f in engine.memories()] == ["Soy alérgico a las nueces"]


def test_memories_go_and_return_via_the_bridge(
    memory_engine: tuple[Engine, _EmbedderFactory],
) -> None:
    engine, _factory = memory_engine

    memory_id = engine.add_memory("Soy alérgico a las nueces")

    assert memory_id == 1
    [row] = engine.memories()
    assert row["id"] == memory_id
    assert row["texto"] == "Soy alérgico a las nueces"

    engine.edit_memory(memory_id, "Soy alérgico a los cacahuetes")
    assert [f["texto"] for f in engine.memories()] == ["Soy alérgico a los cacahuetes"]

    engine.activate_memory(memory_id, False)
    assert [f["activa"] for f in engine.memories()] == [False]

    engine.delete_memory(memory_id)
    assert engine.memories() == []


def test_undo_record_and_undo_forget_pass_through_the_bridge(
    memory_engine: tuple[Engine, _EmbedderFactory],
) -> None:
    engine, _factory = memory_engine
    memory_id = engine.add_memory("uno")
    engine.activate_memory(memory_id, False)

    engine.undo_forget(memory_id)
    assert [f["activa"] for f in engine.memories()] == [True]

    engine.undo_remember(memory_id)
    assert engine.memories() == []

    engine.undo_remember(memory_id)
    engine.undo_forget(memory_id)


def _index_a_round(engine: Engine, conv: int, message_id: int = 1) -> None:
    def inside() -> None:
        memory = engine.services.memory
        assert memory is not None
        memory.index_round(conv, message_id, "hola", "qué tal", datetime.now(UTC), MessageStatus.COMPLETE)

    engine._on_engine(inside)


def test_the_memory_state_passes_through_the_bridge(
    memory_engine: tuple[Engine, _EmbedderFactory],
) -> None:
    engine, _factory = memory_engine

    state = engine.memory_state()

    assert state["vectors"] is True
    assert state["vectores_error"] is None
    assert state["pending_ones"] == 0


def test_reindex_passes_through_bridge_and_returns_everything_to_queue(
    qtbot: QtBot, memory_engine: tuple[Engine, _EmbedderFactory]
) -> None:
    engine, factory = memory_engine
    conv = engine.create_conversation("c")
    _index_a_round(engine, conv)
    qtbot.waitUntil(lambda: engine.memory_state()["pending_ones"] == 0, timeout=5000)
    [embedder] = factory.done_items
    embedder.fail = EmbeddingsError("bge-m3", "apagado")

    engine.reindex()

    assert engine.memory_state()["pending_ones"] == 1
    assert engine.memory_state()["fragments"] == 1


def test_mark_private_is_private_and_privates_pass_through_bridge(
    memory_engine: tuple[Engine, _EmbedderFactory],
) -> None:
    engine, _factory = memory_engine
    conv = engine.create_conversation("c")

    assert engine.is_private(conv) is False
    engine.mark_private(conv, True)

    assert engine.is_private(conv) is True
    assert engine.private_items() == frozenset({conv})


def test_write_memory_deadline_leaves_slack_over_index_deadline() -> None:
    assert bridge.MEMORY_SECONDS > CONSULTATION_SECONDS + 1
    assert bridge.MEMORY_SECONDS > bridge.QUESTION_SECONDS


def test_memory_reboots_before_waiting_for_mcp_servers(
    memory_engine: tuple[Engine, _EmbedderFactory], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, _factory = memory_engine
    with_task: list[bool] = []
    original = Services.start_mcp

    async def spy(self: Services) -> None:
        memory = self.memory
        with_task.append(memory is not None and memory._index._task is not None)
        await asyncio.sleep(0.05)
        await original(self)

    monkeypatch.setattr(Services, "start_mcp", spy)

    engine.reload_catalog()

    assert with_task == [True], "la memoria nueva no tenia vectorizador al llegar a los MCP"


def test_memory_notices_pass_through_the_bridge(
    memory_engine: tuple[Engine, _EmbedderFactory],
) -> None:
    engine, _factory = memory_engine

    assert engine.memory_notices() == ()


def test_writing_a_memory_crosses_with_index_deadline_not_short_term(
    memory_engine: tuple[Engine, _EmbedderFactory], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, _factory = memory_engine
    deadlines: list[float] = []
    original = Engine._on_engine_async

    def spy(
        self: Engine,
        function: Callable[[], object],
        seconds: float = bridge.QUESTION_SECONDS,
    ) -> object:
        deadlines.append(seconds)
        return original(self, function, seconds)  # type: ignore[arg-type]

    monkeypatch.setattr(Engine, "_on_engine_async", spy)

    memory_id = engine.add_memory("uno")
    engine.edit_memory(memory_id, "dos")

    assert deadlines == [bridge.MEMORY_SECONDS, bridge.MEMORY_SECONDS]


class _DocumentWatcher:
    def __init__(self, path: str, on_event: object) -> None:
        self.path = path
        self.on_event = on_event
        self.started = 0
        self.stopped = 0
        self.ready = True

    def start_up(self) -> None:
        self.started += 1

    def stop(self, deadline_s: float = 2.0) -> None:
        self.stopped += 1


class _FactoryOfWatchdogs:
    def __init__(self) -> None:
        self.created: dict[str, _DocumentWatcher] = {}

    def __call__(self, path: str, on_event: object) -> _DocumentWatcher:
        watcher = _DocumentWatcher(path, on_event)
        self.created[path] = watcher
        return watcher


def _seeded_folder(tmp_path: Path, name: str, *files: str) -> Path:
    folder = tmp_path / name
    folder.mkdir()
    for file in files:
        (folder / file).write_text(f"# {file}\n\nla fianza del piso\n", encoding="utf-8")
    return folder


def _toml_with_documents(folder: Path) -> str:
    return ONLY_LOCAL + f'\n[documentos]\ncarpetas = ["{folder.as_posix()}"]\n'


@pytest.fixture
def documents_engine(
    tmp_path: Path, qapp: object, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[Engine, Path, _FactoryOfWatchdogs]]:
    folder = _seeded_folder(tmp_path, "papeles", "contrato.md", "factura.md")
    config = tmp_path / "proveedores.toml"
    config.write_text(_toml_with_documents(folder), encoding="utf-8")
    add_folder(config, str(folder.resolve()))
    vigilante_factory = _FactoryOfWatchdogs()
    monkeypatch.setattr(watch_module, "_open_watcher", vigilante_factory)
    m = Engine(tmp_path / "t.db", config, embedder_factory=_EmbedderFactory())
    m.start_up()
    yield m, folder, vigilante_factory
    m.shut_down()


def _is(row: dict[str, object], folder: Path) -> bool:
    return ntpath.normcase(str(row["carpeta"])) == ntpath.normcase(str(folder.resolve()))


def _swept(engine: Engine, folder: Path) -> Callable[[], bool]:
    def look() -> bool:
        return any(
            f["indexados"] == 2
            for f in engine.documents_folders()
            if ntpath.normcase(str(f["carpeta"])) == ntpath.normcase(str(folder.resolve()))
        )

    return look


def test_on_start_document_vectorizer_remains_alive_in_the_loop(
    documents_engine: tuple[Engine, Path, _FactoryOfWatchdogs],
) -> None:
    engine, _folder, _factory = documents_engine

    def look() -> asyncio.Task[None] | None:
        documents = engine.services.documents
        assert documents is not None
        return documents._index._task

    task = engine._on_engine(look)

    assert task is not None
    assert task.done() is False


def test_the_sweep_and_watchdogs_start_on_opening(
    qtbot: QtBot, documents_engine: tuple[Engine, Path, _FactoryOfWatchdogs]
) -> None:
    engine, folder, factory = documents_engine

    qtbot.waitUntil(_swept(engine, folder), timeout=10000)
    qtbot.waitUntil(lambda: bool(factory.created), timeout=10000)

    assert list(factory.created) == [str(folder.resolve())]
    assert factory.created[str(folder.resolve())].started == 1


def test_shutdown_closes_documents_without_leaving_tasks_or_watchers(
    qtbot: QtBot, tmp_path: Path, qapp: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _seeded_folder(tmp_path, "papeles", "contrato.md")
    config = tmp_path / "proveedores.toml"
    config.write_text(_toml_with_documents(folder), encoding="utf-8")
    add_folder(config, str(folder.resolve()))
    vigilante_factory = _FactoryOfWatchdogs()
    monkeypatch.setattr(watch_module, "_open_watcher", vigilante_factory)
    factory = _EmbedderFactory()
    on_close_live: list[bool] = []
    for_real = Services.close_documents

    async def pointing(self: Services) -> None:
        on_close_live.append(not factory.done_items[0].closed)
        await for_real(self)

    monkeypatch.setattr(Services, "close_documents", pointing)
    m = Engine(tmp_path / "t.db", config, embedder_factory=factory)
    m.start_up()
    qtbot.waitUntil(lambda: bool(vigilante_factory.created), timeout=10000)

    def look() -> asyncio.Task[None] | None:
        documents = m.services.documents
        assert documents is not None
        return documents._index._task

    task = m._on_engine(look)
    assert task is not None

    m.shut_down()

    assert task.done() is True
    assert vigilante_factory.created[str(folder.resolve())].stopped == 1
    assert [e.closed for e in factory.done_items] == [True]
    assert on_close_live == [True], "la memoria se cerro antes que los documentos"


def test_reload_catalog_restart_document_guardian(
    qtbot: QtBot, documents_engine: tuple[Engine, Path, _FactoryOfWatchdogs]
) -> None:
    engine, folder, _factory = documents_engine
    qtbot.waitUntil(_swept(engine, folder), timeout=10000)

    engine.reload_catalog()

    def live_task() -> bool:
        def look() -> bool:
            documents = engine.services.documents
            assert documents is not None
            return documents._index._task is not None

        return engine._on_engine(look)

    qtbot.waitUntil(live_task, timeout=10000)


def test_folder_documents_brings_the_window_table(
    qtbot: QtBot, documents_engine: tuple[Engine, Path, _FactoryOfWatchdogs]
) -> None:
    engine, folder, _factory = documents_engine
    qtbot.waitUntil(_swept(engine, folder), timeout=10000)

    [row] = engine.documents_folders()

    assert ntpath.normcase(str(row["carpeta"])) == ntpath.normcase(str(folder.resolve()))
    assert row["indexados"] == 2
    assert row["estado"] == "barrida"


def test_add_folder_writes_toml_and_indexes_it(
    qtbot: QtBot, tmp_path: Path, documents_engine: tuple[Engine, Path, _FactoryOfWatchdogs]
) -> None:
    engine, folder, _factory = documents_engine
    qtbot.waitUntil(_swept(engine, folder), timeout=10000)
    new = _seeded_folder(tmp_path, "otros", "nota.md")
    config = tmp_path / "proveedores.toml"
    add_folder(config, str(new.resolve()))
    engine.reload_catalog()

    engine.add_folder(str(new.resolve()))

    assert str(new.resolve()) in read_toml(config)["documentos"]["carpetas"]
    qtbot.waitUntil(
        lambda: any(
            f["indexados"] == 1
            for f in engine.documents_folders()
            if ntpath.normcase(str(f["carpeta"])) == ntpath.normcase(str(new.resolve()))
        ),
        timeout=10000,
    )


def test_remove_folder_removes_it_from_toml_and_database(
    qtbot: QtBot, tmp_path: Path, documents_engine: tuple[Engine, Path, _FactoryOfWatchdogs]
) -> None:
    engine, folder, _factory = documents_engine
    qtbot.waitUntil(_swept(engine, folder), timeout=10000)

    engine.remove_folder(str(folder.resolve()))

    assert read_toml(tmp_path / "proveedores.toml")["documentos"]["carpetas"] == []
    assert engine.documents_folders() == []
    assert engine.documents_state()["fragments"] == 0


def test_reindex_folder_rescans_it(qtbot: QtBot, documents_engine: tuple[Engine, Path, _FactoryOfWatchdogs]) -> None:
    engine, folder, _factory = documents_engine
    qtbot.waitUntil(_swept(engine, folder), timeout=10000)
    (folder / "recibo.md").write_text("# recibo\n\nla fianza\n", encoding="utf-8")

    engine.reindex_folder(folder.resolve())

    qtbot.waitUntil(
        lambda: engine.documents_folders()[0]["indexados"] == 3,
        timeout=10000,
    )


def test_documents_state_counts_the_chunks_of_the_index(
    qtbot: QtBot, documents_engine: tuple[Engine, Path, _FactoryOfWatchdogs]
) -> None:
    engine, folder, _factory = documents_engine
    qtbot.waitUntil(_swept(engine, folder), timeout=10000)

    state = engine.documents_state()

    assert state["fragments"] >= 2
    assert state["model"] == "falso"
    assert set(state) >= {"dims", "pending_ones", "error", "vectors", "vectores_error"}


def test_document_returns_path_by_id_and_none_for_unrecognized_items(
    qtbot: QtBot, documents_engine: tuple[Engine, Path, _FactoryOfWatchdogs]
) -> None:
    engine, folder, _factory = documents_engine
    qtbot.waitUntil(_swept(engine, folder), timeout=10000)

    def ids() -> list[int]:
        return [d.id for d in engine.services._documents_repo.by_folder(str(folder.resolve()))]

    first = engine._on_engine(ids)[0]

    assert engine.document_path(first) is not None
    assert engine.document_path(first).name.endswith(".md")  # type: ignore[union-attr]
    assert engine.document_path(9999) is None


def test_granting_the_folder_allows_it_and_leaves_it_indexed(
    qtbot: QtBot, tmp_path: Path, documents_engine: tuple[Engine, Path, _FactoryOfWatchdogs]
) -> None:
    engine, folder, _factory = documents_engine
    qtbot.waitUntil(_swept(engine, folder), timeout=10000)
    foreign = _seeded_folder(tmp_path, "ajenos", "nota.md")
    config = tmp_path / "proveedores.toml"
    engine.add_folder(str(foreign.resolve()))
    [row] = [f for f in engine.documents_folders() if _is(f, foreign)]
    assert row["estado"] == "sin permiso"
    assert row["indexados"] == 0

    engine.grant_folder(str(foreign.resolve()))

    assert str(foreign.resolve()) in permissions_config(read_toml(config)).folders
    qtbot.waitUntil(
        lambda: any(f["indexados"] == 1 for f in engine.documents_folders() if _is(f, foreign)),
        timeout=10000,
    )


def test_reason_for_not_granting_goes_through_bridge(
    documents_engine: tuple[Engine, Path, _FactoryOfWatchdogs],
) -> None:
    engine, folder, _factory = documents_engine

    assert engine.reason_not_to_grant(str(folder.resolve())) == ""
    assert engine.reason_not_to_grant(folder.anchor) == "es la raíz de una unidad"


def test_document_notices_pass_through_the_bridge(
    documents_engine: tuple[Engine, Path, _FactoryOfWatchdogs],
) -> None:
    engine, _folder, _factory = documents_engine
    engine._on_engine(lambda: engine.services.add_documents_notice("una carpeta no se dejó vigilar"))

    assert engine.documents_notices() == ("una carpeta no se dejó vigilar",)


class _ScriptedConversation:
    def __init__(self, events: Sequence[object]) -> None:
        self._events = list(events)

    async def send(
        self,
        conv_id: int,
        text: str,
        *,
        provider_id: str | None = None,
        consult: bool = False,
        cancel: CancelToken,
    ) -> AsyncIterator[object]:
        for event in self._events:
            yield event


class _PointingConversation:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def send(self, conv_id: int, text: str, **kwargs: object) -> AsyncIterator[object]:
        self.calls.append(kwargs)
        yield Done(usage=Usage(input_tokens=1, output_tokens=1), stop_reason="stop")


def _install_chat(engine: Engine, chat: object) -> int:
    conv = engine.create_conversation("guion")
    engine._on_engine(lambda: setattr(engine.services, "_chat", chat))
    return conv


class _TurnOrder:
    def __init__(self, engine: Engine) -> None:
        self.events: list[tuple[str, int, object]] = []
        engine.reasoning.connect(lambda c, t: self.events.append(("razonamiento", c, t)))
        engine.reasoning_done.connect(lambda c, p: self.events.append(("reasoning_done", c, p)))
        engine.fragment.connect(lambda c, t: self.events.append(("fragmento", c, t)))
        engine.is_finished.connect(lambda c, d: self.events.append(("terminado", c, d)))
        engine.failure.connect(lambda c, e: self.events.append(("fallo", c, e)))
        engine.cancelled.connect(lambda c: self.events.append(("cancelado", c, None)))

    def names(self) -> list[str]:
        return [name for name, _c, _x in self.events]


def test_with_thinking_turn_reasons_and_signals_come_in_order(qtbot: QtBot, engine: Engine) -> None:
    thinker = FakeProvider(name="pensador", reasons=True, reasoning=["pien", "so"], deltas=["ho", "la"])
    conv = _set_provider(engine, thinker)
    order = _TurnOrder(engine)

    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        engine.send(conv, "hola", None, think=True)

    assert thinker.reason_per_call == [True]
    assert order.names() == [
        "razonamiento",
        "razonamiento",
        "reasoning_done",
        "fragmento",
        "fragmento",
        "terminado",
    ]
    assert all(c == conv for _n, c, _x in order.events)
    assert [x for n, _c, x in order.events if n == "razonamiento"] == ["pien", "so"]
    part = order.events[2][2]
    assert isinstance(part, ReasoningPart)
    assert part.text == "pienso"
    assert part.is_finished is True


def test_without_thinking_the_turn_does_not_request_reasoning_nor_emit_reasoning(qtbot: QtBot, engine: Engine) -> None:
    thinker = FakeProvider(name="pensador", reasons=True, reasoning=["pienso"], deltas=["hola"])
    conv = _set_provider(engine, thinker)
    order = _TurnOrder(engine)

    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        engine.send(conv, "hola", None)

    assert thinker.reason_per_call == [False]
    assert order.names() == ["fragmento", "terminado"]


def test_reason_only_reaches_conversation_when_true(qtbot: QtBot, engine: Engine) -> None:
    chat = _PointingConversation()
    conv = _install_chat(engine, chat)

    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        engine.send(conv, "hola", None)
    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        engine.send(conv, "hola", None, think=True)

    assert "think" not in chat.calls[0]
    assert chat.calls[1]["think"] is True


def test_a_conversation_without_the_reason_parameter_still_validates_as_thinking_disabled(
    qtbot: QtBot, engine: Engine
) -> None:
    chat = _ScriptedConversation(
        [TextDelta("hola"), Done(usage=Usage(input_tokens=1, output_tokens=1), stop_reason="stop")]
    )
    conv = _install_chat(engine, chat)
    order = _TurnOrder(engine)

    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        engine.send(conv, "hola", None, think=False)

    assert order.names() == ["fragmento", "terminado"]


def test_done_reasoning_that_arrives_after_done_exits_before_finished(qtbot: QtBot, engine: Engine) -> None:
    part = ReasoningPart("pienso", 1.5)
    chat = _ScriptedConversation(
        [
            ReasoningDelta("pienso"),
            TextDelta("hola"),
            Done(usage=Usage(input_tokens=1, output_tokens=1), stop_reason="stop"),
            ReasoningDone(part),
        ]
    )
    conv = _install_chat(engine, chat)
    order = _TurnOrder(engine)

    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        engine.send(conv, "hola", None)

    assert order.names() == ["razonamiento", "fragmento", "reasoning_done", "terminado"]
    assert order.events[2] == ("reasoning_done", conv, part)


def test_done_reasoning_that_arrives_after_a_failure_exits_before_failure(qtbot: QtBot, engine: Engine) -> None:
    part = ReasoningPart("pien", 0.5, is_finished=False)
    error = ProviderUnavailable("pensador", "se cayo")
    chat = _ScriptedConversation([ReasoningDelta("pien"), Failed(error), ReasoningDone(part)])
    conv = _install_chat(engine, chat)
    order = _TurnOrder(engine)

    with qtbot.waitSignal(engine.failure, timeout=3000):
        engine.send(conv, "hola", None)

    assert order.events == [
        ("razonamiento", conv, "pien"),
        ("reasoning_done", conv, part),
        ("fallo", conv, error),
    ]


def test_the_speaker_does_not_read_the_reasoning(qtbot: QtBot, voice_engine: tuple[Engine, FakeFactory]) -> None:
    engine, factory = voice_engine
    order = _Order(engine)
    reader = FakeProvider(
        name="lector",
        reasons=True,
        reasoning=["Pienso mucho. ", "Y algo más. "],
        deltas=["Hola. "],
        delta_delay=0.05,
        delayed_closing=0.4,
    )
    conv = _set_reader(engine, reader)

    with qtbot.waitSignal(engine.is_finished, timeout=3000):
        engine.send(conv, "hola", "lector", think=True)

    assert reader.reason_per_call == [True]
    assert order.events == ["audio", "terminado"]
    assert _tts(factory).sentences == ["Hola."]


def test_verified_reasoning_exits_on_start_and_again_after_reload(tmp_path: Path, qtbot: QtBot) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    m = Engine(tmp_path / "t.db", config)
    notices: list[int] = []
    m.reasoning_checked.connect(lambda: notices.append(threading.get_ident()))
    m.start_up()
    try:
        qtbot.waitUntil(lambda: len(notices) == 1, timeout=3000)
        qtbot.wait(200)
        assert len(notices) == 1
        assert m.reasoning_available("local") == (False, REASON_FAILED)
        assert m.reasoning_available(None) == (False, REASON_FAILED)

        m.reload_catalog()

        qtbot.waitUntil(lambda: len(notices) == 2, timeout=3000)
        qtbot.wait(200)
        assert len(notices) == 2
        assert all(thread == threading.get_ident() for thread in notices)
    finally:
        m.shut_down()


def test_reload_does_not_wait_for_ollama_response(
    qtbot: QtBot, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    qtbot.waitUntil(
        lambda: engine.reasoning_available("local") == (False, REASON_FAILED),
        timeout=3000,
    )
    qtbot.wait(100)
    notices: list[str] = []
    engine.reasoning_checked.connect(lambda: notices.append("comprobado"))
    release = threading.Event()

    async def responds_when_released(_self: OllamaProvider) -> bool | None:
        while not release.is_set():
            await asyncio.sleep(0.01)
        return True

    monkeypatch.setattr(OllamaProvider, "can_reason", responds_when_released)
    thread = threading.Thread(target=engine.reload_catalog)
    thread.start()
    thread.join(10.0)
    returned_without_waiting = not thread.is_alive()
    checking = engine.reasoning_available("local")
    qtbot.wait(100)
    notices_before_answering = list(notices)
    release.set()
    thread.join(10.0)

    assert returned_without_waiting, "recargar_catalogo() se quedo esperando la pregunta a Ollama"
    assert checking == (False, REASON_CHECKING)
    assert notices_before_answering == []
    qtbot.waitUntil(lambda: notices == ["comprobado"], timeout=3000)
    assert engine.reasoning_available("local") == (True, "")


def test_if_reload_blows_up_after_reload_check_exits_same(
    tmp_path: Path, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    m = Engine(tmp_path / "t.db", config)
    notices: list[str] = []
    m.reasoning_checked.connect(lambda: notices.append("comprobado"))
    m.start_up()
    try:
        qtbot.waitUntil(lambda: len(notices) == 1, timeout=3000)

        async def bursts(_self: Services) -> None:
            raise RuntimeError("mcp roto")

        monkeypatch.setattr(Services, "start_mcp", bursts)
        with pytest.raises(RuntimeError, match="mcp roto"):
            m.reload_catalog()

        qtbot.waitUntil(lambda: len(notices) == 2, timeout=3000)
        assert m.reasoning_available("local") == (False, REASON_FAILED)
    finally:
        m.shut_down()
