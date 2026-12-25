import json
import os
import subprocess
import sys
from collections.abc import AsyncIterator, Iterator, Sequence
from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot

from proyecto_y.app import render
from proyecto_y.app.bridge import Engine
from proyecto_y.app.composer import CONSULT
from proyecto_y.app.main_window import MainWindow
from proyecto_y.boundary.config import BoundaryConfig
from proyecto_y.domain.memory import ASSISTANT_ORIGIN
from proyecto_y.domain.messages import MemoryPart, Message, TextPart
from proyecto_y.domain.streaming import CancelToken, StreamEvent, ToolSpec
from proyecto_y.memory.tools import FORGET_NAME, REMEMBER_NAME
from proyecto_y.providers.catalog import ProviderCatalog
from proyecto_y.providers.embeddings import EmbeddingsError
from proyecto_y.providers.estimation import estimate_tokens
from proyecto_y.providers.fake import FakeEmbedder, FakeProvider

WITH_MEMORY = """
[[proveedor]]
id            = "local"
tipo          = "ollama"
modelo        = "qwen3.5:9b"
context_limit = 32768

[memoria]
activa = true
"""

SHUTDOWN_MEMORY = WITH_MEMORY.replace("activa = true", "activa = false")

OTHER_MODEL = WITH_MEMORY + 'embeddings = "otro-modelo"\n'

DEADLINE_SUBPROCESS = 60.0

MEMORY_FRAME = "resultado de memoria:recuerdos"
HISTORY_FRAME = "resultado de memoria:historial"


class _Embedders:
    def __init__(self, *, fail: EmbeddingsError | None = None, only: str | None = None) -> None:
        self.fail = fail
        self.only = only
        self.requested_items: list[tuple[str, str]] = []
        self.done_items: list[FakeEmbedder] = []

    def __call__(self, model: str, base_url: str) -> FakeEmbedder:
        self.requested_items.append((model, base_url))
        fails = self.fail if self.only in (None, model) else None
        done = FakeEmbedder(fail=fails)
        done.model = model
        self.done_items.append(done)
        return done


def _of_engine(tmp_path: Path, toml: str = WITH_MEMORY, *, embedders: _Embedders | None = None) -> Engine:
    config = tmp_path / "proveedores.toml"
    config.write_text(toml, encoding="utf-8")
    return Engine(tmp_path / "t.db", config, embedder_factory=embedders or _Embedders())


@pytest.fixture
def engine(tmp_path: Path, qapp: object) -> Iterator[Engine]:
    m = _of_engine(tmp_path)
    m.start_up()
    yield m
    m.shut_down()


class _ToolProvider:
    def __init__(
        self,
        *,
        tool_name: str,
        arguments: str,
        final_text: str = "listo",
        name: str = "casa",
        is_remote: bool = False,
    ) -> None:
        self.name = name
        self.model = "fake-1"
        self.supports_tools = True
        self.supports_images = True
        self.context_limit = 8192
        self.is_remote = is_remote
        self.first = FakeProvider(name=name, tool_call=("t1", tool_name, arguments))
        self.following = FakeProvider(name=name, deltas=[final_text])
        self.calls = 0

    @property
    def last_messages(self) -> Sequence[Message] | None:
        return self.following.last_messages or self.first.last_messages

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
        double = self.first if self.calls == 1 else self.following
        async for event in double.stream(messages, tools=tools, cancel=cancel):
            yield event


def _install(
    engine: Engine,
    home: object,
    *,
    cloud: FakeProvider | None = None,
    config: BoundaryConfig | None = None,
    real_local: bool = True,
) -> None:
    def inside() -> None:
        providers: dict[str, object] = {}
        if real_local:
            current = engine.services.catalog
            assert current is not None, "Servicios no llego a construir el catalogo del TOML"
            providers["local"] = current.get("local")
        providers["casa"] = home
        if cloud is not None:
            providers["nube"] = cloud
        engine.services.use_catalog(ProviderCatalog(providers), config)  # type: ignore[arg-type]
        engine.services.start_memory()

    engine._on_engine(inside)


def _window(qtbot: QtBot, engine: Engine) -> MainWindow:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    return window


def _new(window: MainWindow) -> int:
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None
    return conv


def _turn(qtbot: QtBot, engine: Engine, window: MainWindow, text: str, destination: str = "casa") -> None:
    with qtbot.waitSignal(engine.is_finished, timeout=10000):
        window.composer.sent.emit(text, destination)


def _part_of_memory(engine: Engine, conv: int) -> MemoryPart | None:
    last = engine.history(conv)[-1]
    return next((p for p in last.content if isinstance(p, MemoryPart)), None)


def _received_by(provider: object) -> str:
    messages = getattr(provider, "last_messages", None)
    assert messages is not None, "el proveedor no llego a recibir nada"
    return "\n".join(m.plain_text() for m in messages)


def _fragments(engine: Engine) -> int:
    return int(engine.memory_state()["fragments"])  # type: ignore[arg-type]


def _pending_ones(engine: Engine) -> int:
    return int(engine.memory_state()["pending_ones"])  # type: ignore[arg-type]


def test_another_conversation_round_returns_to_next_turn(qtbot: QtBot, engine: Engine) -> None:
    _install(engine, FakeProvider(name="casa", deltas=["ya te lo dije"]))
    window = _window(qtbot, engine)
    _new(window)

    _turn(qtbot, engine, window, "el motor de persistencia que acordamos es sqlite")
    _turn(qtbot, engine, window, "y la ventana la hacemos con pyside")
    _turn(qtbot, engine, window, "el despliegue va con un instalador")
    _turn(qtbot, engine, window, "los iconos los dibuja alguien de fuera")
    _turn(qtbot, engine, window, "la licencia todavía no está decidida")

    second = _new(window)
    used: list[MemoryPart] = []
    engine.used_memory.connect(lambda _conv, part: used.append(part))

    _turn(qtbot, engine, window, "recuérdame el motor de persistencia que acordamos")

    assert used, "el turno no emitio memoria_usada"
    fragments = used[-1].fragments
    assert len(fragments) >= 1
    assert len(fragments) < 5, "con todas dentro, el puesto no mediria nada"
    assert "sqlite" in fragments[0].excerpt

    last = engine.history(second)[-1]
    assert isinstance(last.content[0], MemoryPart)
    assert isinstance(last.content[-1], TextPart)

    text = window.chat.toPlainText()
    assert "🧠" in text
    assert f"{render.COLLAPSED_ARROW} 🧠" in text
    assert f'href="{render.COLLAPSIBLE_SCHEME}:' in window.chat.toHtml()


def test_with_memory_on_and_nothing_saved_no_line_comes_out(qtbot: QtBot, engine: Engine) -> None:
    _install(engine, FakeProvider(name="casa", deltas=["hola"]))
    window = _window(qtbot, engine)
    conv = _new(window)

    _turn(qtbot, engine, window, "hola")

    part = _part_of_memory(engine, conv)
    assert part == MemoryPart(memories=(), fragments=(), no_vectors=False, trimmed_items=0)
    assert render.anchored_memory(part) is False
    assert "🧠" not in window.chat.toPlainText()


def _rememberer(text: str = "Soy alérgico a las nueces") -> _ToolProvider:
    return _ToolProvider(tool_name=REMEMBER_NAME, arguments=json.dumps({"texto": text}, ensure_ascii=False))


def test_what_the_model_points_at_is_seen_saved_and_returns_to_the_system(qtbot: QtBot, engine: Engine) -> None:
    home = _rememberer()
    _install(engine, home)
    window = _window(qtbot, engine)
    _new(window)

    _turn(qtbot, engine, window, "acuérdate de que soy alérgico a las nueces")

    [row] = engine.memories()
    assert row["texto"] == "Soy alérgico a las nueces"
    assert row["origen"] == ASSISTANT_ORIGIN
    assert row["activa"] is True

    text = window.chat.toPlainText()
    assert "🧠 Recordado #1: «Soy alérgico a las nueces»" in text
    assert "deshacer" in text

    _turn(qtbot, engine, window, "¿y qué me dijiste?")

    system = _received_by(home)
    assert MEMORY_FRAME in system
    assert "#1 (asistente, " in system
    assert "Soy alérgico a las nueces" in system


def test_live_eco_does_not_have_anchor_and_recharge_wins_it(qtbot: QtBot, engine: Engine) -> None:
    _install(engine, _rememberer())
    window = _window(qtbot, engine)
    _new(window)
    live: list[str] = []
    engine.memory_action.connect(lambda _conv, _done_item: live.append(window.chat.accumulated_text))

    _turn(qtbot, engine, window, "acuérdate de las nueces")

    assert live, "la ventana no llego a narrar el eco en vivo"
    assert "Recordado #1" in live[-1]
    assert "deshacer:recordar:1" not in live[-1]
    assert 'href="deshacer:recordar:1"' in window.chat.toHtml()


def test_undo_from_chat_removes_row_and_strikes_line(qtbot: QtBot, engine: Engine) -> None:
    _install(engine, _rememberer())
    window = _window(qtbot, engine)
    _new(window)
    _turn(qtbot, engine, window, "acuérdate de las nueces")
    assert len(engine.memories()) == 1

    window.chat.undo_request.emit(REMEMBER_NAME, 1)

    assert engine.memories() == []
    assert "(deshecho)" in window.chat.toPlainText()
    assert "deshacer:recordar:1" not in window.chat.toHtml()


def test_a_private_conversation_does_not_receive_memory_or_leave_a_trace(qtbot: QtBot, engine: Engine) -> None:
    home = FakeProvider(name="casa", deltas=["vale"])
    _install(engine, home)
    window = _window(qtbot, engine)
    engine.add_memory("Soy alérgico a las nueces")
    _new(window)
    _turn(qtbot, engine, window, "una ronda cualquiera para el indice")
    previous_fragments = _fragments(engine)

    private = _new(window)
    window.items.requested_private.emit(private, True)
    assert engine.is_private(private) is True
    used: list[MemoryPart] = []
    engine.used_memory.connect(lambda _conv, part: used.append(part))

    _turn(qtbot, engine, window, "otra ronda, esta en secreto")

    assert used == [], "una privada emitio memoria_usada"
    assert _part_of_memory(engine, private) is None
    assert _fragments(engine) == previous_fragments
    received = _received_by(home)
    assert MEMORY_FRAME not in received
    assert "Soy alérgico a las nueces" not in received


def test_from_private_model_cannot_write_to_memory(qtbot: QtBot, engine: Engine) -> None:
    home = _rememberer()
    _install(engine, home)
    window = _window(qtbot, engine)
    private = _new(window)
    window.items.requested_private.emit(private, True)

    _turn(qtbot, engine, window, "acuérdate de que soy alérgico a las nueces")

    assert home.first.last_tools is not None
    offered = {t.name for t in home.first.last_tools}
    assert offered.isdisjoint({REMEMBER_NAME, FORGET_NAME})
    assert engine.memories() == [], "una conversacion privada escribio un recuerdo"


def test_a_remote_turn_carries_no_memory_frame_at_all(qtbot: QtBot, engine: Engine) -> None:
    cloud = FakeProvider(name="nube", deltas=["remoto"], is_remote=True)
    _install(engine, FakeProvider(name="casa", deltas=["local"]), cloud=cloud)
    window = _window(qtbot, engine)
    engine.add_memory("Soy alérgico a las nueces")
    _new(window)
    _turn(qtbot, engine, window, "el motor de persistencia que acordamos es sqlite")
    _new(window)

    _turn(qtbot, engine, window, "recuérdame el motor de persistencia", destination="nube")

    received = _received_by(cloud)
    assert MEMORY_FRAME not in received
    assert HISTORY_FRAME not in received
    assert "Soy alérgico a las nueces" not in received


def test_not_even_with_full_context_consultation(qtbot: QtBot, engine: Engine) -> None:
    cloud = FakeProvider(name="nube", deltas=["42"], is_remote=True)
    _install(
        engine,
        FakeProvider(name="casa", deltas=["te pregunto"]),
        cloud=cloud,
        config=BoundaryConfig(consultant="nube", consultation_context="todo"),
        real_local=False,
    )
    window = _window(qtbot, engine)
    engine.add_memory("Soy alérgico a las nueces")
    _new(window)
    _turn(qtbot, engine, window, "el motor de persistencia que acordamos es sqlite")
    _new(window)
    _turn(qtbot, engine, window, "en esta conversación hablamos de otra cosa")

    _turn(qtbot, engine, window, "pregúntale por el motor de persistencia", destination=CONSULT)

    received = _received_by(cloud)
    assert MEMORY_FRAME not in received
    assert HISTORY_FRAME not in received
    assert "Soy alérgico a las nueces" not in received
    assert cloud.last_messages is not None
    assert len(cloud.last_messages) > 1
    assert "en esta conversación hablamos de otra cosa" in received


def test_without_vectors_the_turn_continues_and_the_screen_says_so(qtbot: QtBot, tmp_path: Path, qapp: object) -> None:
    embedders = _Embedders(fail=EmbeddingsError("modelo bge-m3 no descargado"))
    engine = _of_engine(tmp_path, embedders=embedders)
    engine.start_up()
    try:
        _install(engine, FakeProvider(name="casa", deltas=["vale"]))
        window = _window(qtbot, engine)
        _new(window)
        used: list[MemoryPart] = []
        engine.used_memory.connect(lambda _conv, part: used.append(part))

        _turn(qtbot, engine, window, "una ronda que no se va a poder vectorizar")

        assert used and used[-1].no_vectors is True
        assert "sin vectores este turno" in window.chat.toPlainText()
        qtbot.waitUntil(lambda: _pending_ones(engine) > 0, timeout=5000)

        window.memory.refresh()
        assert "modelo bge-m3 no descargado" in window.memory.footer.text()
    finally:
        engine.shut_down()


def test_the_first_startup_registers_rounds_that_already_existed(qtbot: QtBot, tmp_path: Path, qapp: object) -> None:
    engine = _of_engine(tmp_path, SHUTDOWN_MEMORY)
    engine.start_up()
    try:
        _install(engine, FakeProvider(name="casa", deltas=["vale"]))
        window = _window(qtbot, engine)
        _new(window)
        _turn(qtbot, engine, window, "una ronda vieja")
        _turn(qtbot, engine, window, "y otra ronda vieja")
        assert _fragments(engine) == 0
    finally:
        engine.shut_down()

    on = _of_engine(tmp_path, WITH_MEMORY)
    on.start_up()
    try:
        qtbot.waitUntil(lambda: _fragments(on) == 2, timeout=5000)
    finally:
        on.shut_down()


def test_reload_with_another_embedding_model_discards_vectors_and_leaves_everything_pending(
    qtbot: QtBot, tmp_path: Path, qapp: object
) -> None:
    embedders = _Embedders(fail=EmbeddingsError("modelo otro-modelo no descargado"), only="otro-modelo")
    engine = _of_engine(tmp_path, embedders=embedders)
    engine.start_up()
    try:
        _install(engine, FakeProvider(name="casa", deltas=["vale"]))
        window = _window(qtbot, engine)
        _new(window)
        _turn(qtbot, engine, window, "una ronda para tener algo que reindexar")
        qtbot.waitUntil(lambda: _pending_ones(engine) == 0, timeout=5000)
        assert engine.memory_state()["dims"] is not None

        engine.config_path().write_text(OTHER_MODEL, encoding="utf-8")
        engine.reload_catalog()

        assert embedders.requested_items[-1][0] == "otro-modelo"
        qtbot.waitUntil(lambda: engine.memory_state()["dims"] is None, timeout=5000)
        state = engine.memory_state()
        assert state["pending_ones"] == state["fragments"] == 1
    finally:
        engine.shut_down()


_CLOSE_SCRIPT = (
    "import gc, sys\n"
    "from pathlib import Path\n"
    "from PySide6.QtWidgets import QApplication\n"
    "from proyecto_y.app.bridge import Engine\n"
    "from proyecto_y.app.main_window import MainWindow\n"
    "from proyecto_y.providers.fake import FakeEmbedder\n"
    "from proyecto_y.providers.ollama import OllamaProvider\n"
    "async def _unknown_value(self):\n"
    "    return None\n"
    "OllamaProvider.can_reason = _unknown_value\n"
    "app = QApplication([])\n"
    "engine = Engine(\n"
    "    Path(sys.argv[1]),\n"
    "    Path(sys.argv[2]),\n"
    "    embedder_factory=lambda model, base_url: FakeEmbedder(),\n"
    ")\n"
    "engine.start_up()\n"
    "window = MainWindow(engine)\n"
    "engine.create_conversation('c')\n"
    "engine.add_memory('algo que recordar')\n"
    "engine.reindex()\n"
    "print('recuerdos', len(engine.memories()))\n"
    "window.close()\n"
    "engine.shut_down()\n"
    "app.processEvents()\n"
    "del window\n"
    "gc.collect()\n"
    "print('fin')\n"
)


def test_close_the_window_does_not_leave_a_live_memory_task(tmp_path: Path) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(WITH_MEMORY, encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-c", _CLOSE_SCRIPT, str(tmp_path / "t.db"), str(config)],
        capture_output=True,
        text=True,
        check=False,
        timeout=DEADLINE_SUBPROCESS,
        creationflags=subprocess.CREATE_NO_WINDOW,
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.split() == ["recuerdos", "1", "fin"]
    assert "Task was destroyed" not in result.stderr
    assert "Task exception was never retrieved" not in result.stderr
    assert result.stderr == ""
