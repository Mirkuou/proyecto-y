import json
from collections.abc import AsyncIterator, Iterator, Sequence
from pathlib import Path

import pytest
from PySide6.QtCore import QUrl
from pytestqt.qtbot import QtBot

from proyecto_y.app import render
from proyecto_y.app.bridge import Engine
from proyecto_y.app.composer import CONSULT
from proyecto_y.app.main_window import MainWindow
from proyecto_y.app.settings_dialog import month_start
from proyecto_y.boundary.classifier import CLASSIFIER_PROMPT
from proyecto_y.boundary.config import BoundaryConfig, boundary_config
from proyecto_y.domain.errors import ProviderUnavailable
from proyecto_y.domain.messages import (
    MemoryPart,
    Message,
    MessageStatus,
    Role,
    TextPart,
    ToolResultPart,
    ToolUsePart,
)
from proyecto_y.domain.streaming import CancelToken, ConsultationDone, StreamEvent, ToolSpec
from proyecto_y.orchestration.consultation import CANCELLED_REASON, DRAFT_INSTRUCTION
from proyecto_y.providers.catalog import ProviderCatalog
from proyecto_y.providers.estimation import estimate_tokens
from proyecto_y.providers.fake import FakeProvider

WITH_ASSISTANT = """
[[proveedor]]
id            = "local"
tipo          = "ollama"
modelo        = "qwen3.5:9b"
context_limit = 32768

[asistente]
nombre = "Nova"
tono   = "directo"
"""

DNI = "12345678Z"

CLASSIFIER_MARKING = CLASSIFIER_PROMPT.splitlines()[0]


class LocalOfThreeDocuments:
    def __init__(
        self,
        *,
        drafting: str,
        response: str,
        verdict: str = "NO",
        delta_delay: float = 0.0,
    ) -> None:
        self.name = "casa"
        self.model = "fake-1"
        self.supports_tools = True
        self.supports_images = True
        self.context_limit = 8192
        self.is_remote = False
        self.doubles = {
            "redactar": FakeProvider(name="casa", deltas=[drafting], delta_delay=delta_delay),
            "clasificar": FakeProvider(name="casa", deltas=[verdict]),
            "componer": FakeProvider(name="casa", deltas=[response], delta_delay=delta_delay),
        }
        self.roles: list[str] = []

    @property
    def calls(self) -> int:
        return len(self.roles)

    def count_tokens(self, messages: Sequence[Message]) -> int:
        return estimate_tokens(messages)

    def _role(self, messages: Sequence[Message]) -> str:
        text = "\n".join(m.plain_text() for m in messages)
        if CLASSIFIER_MARKING in text:
            return "clasificar"
        if DRAFT_INSTRUCTION in text:
            return "redactar"
        return "componer"

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        cancel: CancelToken,
    ) -> AsyncIterator[StreamEvent]:
        role = self._role(messages)
        self.roles.append(role)
        async for event in self.doubles[role].stream(messages, tools=tools, cancel=cancel):
            yield event


@pytest.fixture
def engine(tmp_path: Path, qapp: object) -> Iterator[Engine]:
    config = tmp_path / "proveedores.toml"
    config.write_text(WITH_ASSISTANT, encoding="utf-8")
    m = Engine(tmp_path / "t.db", config)
    m.start_up()
    yield m
    m.shut_down()


def _install(
    engine: Engine,
    local: FakeProvider | LocalOfThreeDocuments,
    cloud: FakeProvider,
    config: BoundaryConfig | None = None,
) -> None:
    catalog = ProviderCatalog({"casa": local, "nube": cloud})
    engine._on_engine(lambda: engine.services.use_catalog(catalog, config or BoundaryConfig()))


def _egresses(engine: Engine, conv: int) -> list[dict[str, object]]:
    return engine._on_engine(lambda: [dict(row) for row in engine.services._audit.for_conversation(conv)])


def _open_window(qtbot: QtBot, engine: Engine) -> tuple[MainWindow, int]:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None
    return window, conv


def test_a_normal_local_turn_carries_the_full_block_and_no_sign_of_consultation(qtbot: QtBot, engine: Engine) -> None:
    home = FakeProvider(name="casa", is_remote=False, deltas=["respuesta local"])
    cloud = FakeProvider(name="nube", is_remote=True, deltas=["no deberia hablar"])
    _install(engine, home, cloud)
    window, conv = _open_window(qtbot, engine)

    consultations: list[str] = []
    engine.consultation_started.connect(lambda *_a: consultations.append("empezada"))
    engine.consultation_done.connect(lambda *_a: consultations.append("hecha"))

    window.composer.selector.setCurrentIndex(window.composer.selector.findData("casa"))
    window.composer.box.setPlainText("hola, ¿quién eres?")
    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        window.composer.button.click()

    assert consultations == [], "un turno normal no consulta nada"
    assert cloud.calls == 0
    assert home.calls == 1, "hacia un local la puerta no evalua: no se paga el clasificador"

    assert home.last_messages is not None
    system = home.last_messages[0]
    assert system.role is Role.SYSTEM, "el mensaje de sistema va el primero, siempre"
    text = system.plain_text()
    assert "Nova" in text and "directo" in text, "el [asistente] del TOML llega al prompt"
    assert "casa" in text and "nube (remoto)" in text, (
        "el inventario que ve el local es el MISMO que ve el usuario en el selector"
    )
    assert "consultar a un modelo mayor" in text, "hay consultor, asi que se anuncia"
    assert [m.role for m in home.last_messages] == [Role.SYSTEM, Role.USER]

    assert engine.boundary_rows() == [], "hacia un local no hay frontera que cruzar"
    assert engine.history(conv)[-1].plain_text() == "respuesta local"


def test_a_turn_toward_remote_carries_only_minimal_identity(qtbot: QtBot, engine: Engine) -> None:
    home = FakeProvider(name="casa", is_remote=False, deltas=["NO"])
    cloud = FakeProvider(name="nube", is_remote=True, deltas=["respuesta remota"])
    _install(engine, home, cloud, boundary_config({"delegacion": {"modo": "activo"}}))
    window, conv = _open_window(qtbot, engine)

    requested_items: list[int] = []
    engine.requested_confirmation.connect(lambda c, _s: requested_items.append(c))
    window.composer.selector.setCurrentIndex(window.composer.selector.findData("nube"))
    window.composer.box.setPlainText("hola, ¿qué tal?")
    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        window.composer.button.click()

    assert requested_items == [], "sin marcas, un turno remoto en activo no pregunta nada"
    assert home.calls == 1, "casa aqui solo clasifica: no responde a nadie"

    assert cloud.last_messages is not None
    system = cloud.last_messages[0]
    assert system.role is Role.SYSTEM
    text = system.plain_text()
    assert "Nova" in text and "directo" in text
    assert "casa" not in text and "proveedor" not in text.lower()
    assert "frontera" not in text.lower() and "confirma" not in text.lower()
    assert "consult" not in text.lower(), "el remoto no sabe que existe una consulta"
    assert [m.role for m in cloud.last_messages].count(Role.SYSTEM) == 1

    assert engine.history(conv)[-1].provider == "nube"
    assert [f["decision"] for f in engine.boundary_rows()] == ["enviado"]


def test_consult_via_window_narrates_persists_leaves_row_and_adds_spending(qtbot: QtBot, engine: Engine) -> None:
    home = LocalOfThreeDocuments(
        drafting="¿Cuánto es 6 por 7?",
        response="Según nube, 42.",
        delta_delay=0.01,
    )
    cloud = FakeProvider(name="nube", is_remote=True, deltas=["42"], delta_delay=0.01, usd_cost=0.0021)
    _install(engine, home, cloud, boundary_config({"delegacion": {"modo": "activo"}}))
    window, conv = _open_window(qtbot, engine)

    order: list[str] = []
    done_items: list[ConsultationDone] = []
    narration: list[str] = []
    engine.consultation_started.connect(lambda *_a: order.append("empezada"))
    engine.consultation_done.connect(lambda _c, h: (order.append("hecha"), done_items.append(h)))
    engine.consultation_done.connect(lambda *_a: narration.append(window.chat.accumulated_text))
    engine.is_finished.connect(lambda *_a: order.append("terminado"))

    index = window.composer.selector.findData(CONSULT)
    assert index >= 0, "con consultor disponible, la entrada tiene que estar"
    assert window.composer.selector.itemText(index) == "local + consultar a nube"
    window.composer.selector.setCurrentIndex(index)
    window.composer.box.setPlainText("pregúntale a la nube cuánto es 6 por 7")
    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        window.composer.button.click()

    assert order == ["empezada", "hecha", "terminado"]
    assert home.roles == ["redactar", "clasificar", "componer"], (
        "el local hace los tres papeles del turno consultado, y en ese orden"
    )
    assert home.doubles["componer"].last_tools == [], (
        "el sub-turno de composicion corre SIN herramientas: una instruccion "
        "inyectada en la respuesta del remoto no puede alcanzar ninguna"
    )

    done_item = done_items[0]
    assert (done_item.destination, done_item.question, done_item.response, done_item.denied) == (
        "nube",
        "¿Cuánto es 6 por 7?",
        "42",
        False,
    )
    assert cloud.last_messages is not None
    assert [m.plain_text() for m in cloud.last_messages if m.role is Role.USER] == ["¿Cuánto es 6 por 7?"], (
        "con consulta_contexto = «pregunta», SOLO la pregunta cruza"
    )

    assert "Consultando a nube" in narration[0]
    assert "Salió del equipo" in narration[0] and "sesión" in narration[0]

    text = window.chat.toPlainText()
    assert "Consultando a nube" not in text
    assert "Salió del equipo" in text and "nube" in text
    assert "0,0021 $" in text and render.EXPAND_TEXT in text
    assert "Según nube, 42." in text
    assert f"{render.EXPAND_SCHEME}:" in window.chat.document().toHtml()

    history = engine.history(conv)
    window.chat.anchorClicked.emit(QUrl(f"{render.EXPAND_SCHEME}:{len(history) - 1}"))
    expanded = window.chat.toPlainText()
    assert "¿Cuánto es 6 por 7?" in expanded and render.COLLAPSE_TEXT in expanded

    last = history[-1]
    assert [type(part) for part in last.content] == [
        MemoryPart,
        ToolUsePart,
        ToolResultPart,
        TextPart,
    ]
    _memory, use, yielded, _final_text = last.content
    assert isinstance(use, ToolUsePart) and isinstance(yielded, ToolResultPart)
    assert use.input == {"pregunta": "¿Cuánto es 6 por 7?"}
    assert yielded.is_error is False
    data = json.loads(yielded.content)
    assert (data["destino"], data["respuesta"], data["coste_usd"]) == ("nube", "42", 0.0021)

    row = engine.boundary_rows()[0]
    assert (row["decision"], row["disparador"], row["destino"]) == (
        "enviado",
        "consulta",
        "nube",
    )
    egresses = _egresses(engine, conv)
    assert [f["proveedor"] for f in egresses] == ["nube"]
    assert engine.spending(conv_id=conv) == pytest.approx(0.0021)
    assert engine.spending(since=month_start()) == pytest.approx(0.0021), "el gasto del mes incluye la consulta"


def test_dni_in_question_draft_opens_dialog_and_local_answers_only(qtbot: QtBot, engine: Engine) -> None:
    home = LocalOfThreeDocuments(
        drafting=f"¿Es válido el DNI {DNI}?",
        response="No pude consultar; te respondo con lo que sé.",
    )
    cloud = FakeProvider(name="nube", is_remote=True, deltas=["esto no debería salir"])
    _install(engine, home, cloud, boundary_config({"delegacion": {"modo": "activo"}}))
    window, conv = _open_window(qtbot, engine)

    done_items: list[ConsultationDone] = []
    engine.consultation_done.connect(lambda _c, h: done_items.append(h))

    window.composer.selector.setCurrentIndex(window.composer.selector.findData(CONSULT))
    window.composer.box.setPlainText("mira si mi documento está bien")
    with qtbot.waitSignal(engine.requested_confirmation, timeout=5000) as captured:
        window.composer.button.click()
    _conv_id, request = captured.args
    assert request.destination == "nube"
    assert cloud.calls == 0, "nada sale mientras se pregunta"
    chunks = [m.excerpt for m in request.marks if m.excerpt]
    assert chunks and DNI not in chunks[0], "el dialogo enseña la pregunta que iba a salir, y la enseña TAPADA"

    qtbot.waitUntil(lambda: window._boundary_dialog is not None, timeout=5000)
    assert window._boundary_dialog is not None
    _dialog_conv, dialog = window._boundary_dialog
    assert "nube" in dialog.windowTitle()
    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        dialog.local_button.click()

    assert cloud.calls == 0, "el boton por defecto del dialogo nunca envia"
    assert home.roles == ["redactar", "componer"], (
        "el DNI lo decidieron los patrones deterministas: el clasificador no se paga"
    )
    assert len(done_items) == 1
    assert done_items[0].denied is True
    assert "nube" in done_items[0].reason, "la denegacion vuelve al modelo CON su motivo"

    last = engine.history(conv)[-1]
    assert last.status is MessageStatus.COMPLETE, "el turno del usuario no falla por esto"
    assert last.plain_text() == "No pude consultar; te respondo con lo que sé."
    assert [type(part) for part in last.content] == [
        MemoryPart,
        ToolUsePart,
        ToolResultPart,
        TextPart,
    ]
    yielded = last.content[2]
    assert isinstance(yielded, ToolResultPart) and yielded.is_error is True

    assert render.DENIED_LABEL in window.chat.toPlainText()

    row = engine.boundary_rows()[0]
    assert (row["decision"], row["disparador"], row["destino"]) == ("local", "consulta", "nube")
    assert "dni" in str(row["marcas"])
    assert DNI not in str(row["extracto"]), "esta tabla tampoco guarda el dato crudo"
    assert _egresses(engine, conv) == [] and engine.spending(conv_id=conv) == 0.0


def test_with_consultant_down_turn_ends_well_and_local_answers_alone(qtbot: QtBot, engine: Engine) -> None:
    home = LocalOfThreeDocuments(
        drafting="¿Cuánto es 6 por 7?",
        response="No pude preguntar fuera, pero creo que 42.",
    )
    cloud = FakeProvider(name="nube", is_remote=True, fail_with=ProviderUnavailable("nube", "caido"))
    _install(engine, home, cloud, boundary_config({"delegacion": {"modo": "activo"}}))
    conv = engine.create_conversation("caido")

    done_items: list[ConsultationDone] = []
    failures: list[int] = []
    engine.consultation_done.connect(lambda _c, h: done_items.append(h))
    engine.failure.connect(lambda c, _e: failures.append(c))

    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        engine.send(conv, "pregúntale a la nube", None, consult=True)

    assert failures == [], "el turno del usuario NUNCA falla entero por culpa de la consulta"
    assert len(done_items) == 1
    assert done_items[0].denied is True
    assert done_items[0].reason == "No se puede contactar con nube."
    assert (done_items[0].input_tokens, done_items[0].output_tokens) == (0, 0)

    last = engine.history(conv)[-1]
    assert last.status is MessageStatus.COMPLETE
    assert last.plain_text() == "No pude preguntar fuera, pero creo que 42."
    yielded = last.content[2]
    assert isinstance(yielded, ToolResultPart) and yielded.is_error is True

    assert [f["decision"] for f in engine.boundary_rows()] == ["enviado"]
    assert _egresses(engine, conv) == [], "no llego ningun Done: no hay salida que auditar"
    assert engine.spending(conv_id=conv) == 0.0


def test_stop_with_flying_consultation_cancels_turn_and_leaves_its_row(qtbot: QtBot, engine: Engine) -> None:
    home = LocalOfThreeDocuments(drafting="¿Cuánto es 6 por 7?", response="esto no se llega a escribir")
    cloud = FakeProvider(name="nube", is_remote=True, deltas=["42"], prefill_delay=3.0)
    _install(engine, home, cloud, boundary_config({"delegacion": {"modo": "activo"}}))
    conv = engine.create_conversation("parada")

    done_items: list[ConsultationDone] = []
    engine.consultation_done.connect(lambda _c, h: done_items.append(h))

    with qtbot.waitSignal(engine.cancelled, timeout=10000):
        engine.send(conv, "pregúntale a la nube", None, consult=True)
        qtbot.waitUntil(lambda: cloud.calls == 1, timeout=5000)
        engine.halt(conv_id=conv)

    assert len(done_items) == 1
    assert done_items[0].denied is True
    assert done_items[0].reason == CANCELLED_REASON
    assert done_items[0].response == ""

    last = engine.history(conv)[-1]
    assert last.status is MessageStatus.TRUNCADO
    assert [type(part) for part in last.content] == [
        MemoryPart,
        ToolUsePart,
        ToolResultPart,
        TextPart,
    ]
    assert last.plain_text() == "", "el local ya no compuso nada: lo pararon"

    row = engine.boundary_rows()[0]
    assert (row["disparador"], row["destino"]) == ("consulta", "nube")
    assert _egresses(engine, conv) == [], "no hubo Done: nada que auditar como salida"
