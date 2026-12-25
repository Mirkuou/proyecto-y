from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from PySide6.QtCore import QUrl
from pytestqt.qtbot import QtBot

from proyecto_y.app import render
from proyecto_y.app.bridge import Engine
from proyecto_y.app.composer import CONVERSATION_MODE, THINK_HELP_TEXT
from proyecto_y.app.main_window import MainWindow
from proyecto_y.app.services import (
    REASON_FAILED,
    REASON_ONLY_LOCAL,
    REASON_UNKNOWN,
)
from proyecto_y.domain.messages import (
    MemoryPart,
    Message,
    MessageStatus,
    ReasoningPart,
)
from proyecto_y.providers.fake import FakeEmbedder, FakeProvider
from unit.app.window_helpers import (
    FakeAudio,
    wait_voice,
    window_with_voice,
    with_conversation,
)
from unit.app.window_helpers import choose_provider as _choose
from unit.app.window_helpers import install_catalog as _install
from unit.voice.doubles import (
    ONLY_LOCAL,
    WITH_VOICE_WITHOUT_MEMORY,
    FakeFactory,
    FakeSttEngine,
    FakeTtsEngine,
)

if TYPE_CHECKING:
    from proyecto_y.providers.embeddings import Embedder
    from proyecto_y.voice.factory import EngineFactory

NO_MEMORY = ONLY_LOCAL + "\n[memoria]\nactiva = false\n"
WITH_MEMORY = ONLY_LOCAL + "\n[memoria]\nactiva = true\n"

SECRET = "ZZZ-SECRETO-RAZONADO"

REASONING = ("Pienso en ", f"{SECRET} ", "y en el café.")
RESPONSE = ("Hola. ", "Adiós. ")

DEADLINE = 15000


@contextmanager
def _engine(
    qtbot: QtBot,
    tmp_path: Path,
    toml: str,
    *,
    engine_factory: EngineFactory | None = None,
    embedder_factory: Callable[[str, str], Embedder] | None = None,
) -> Iterator[Engine]:
    config = tmp_path / "proveedores.toml"
    config.write_text(toml, encoding="utf-8")
    engine = Engine(
        tmp_path / "t.db",
        config,
        engine_factory=engine_factory,
        embedder_factory=embedder_factory,
    )
    try:
        with qtbot.waitSignal(engine.reasoning_checked, timeout=DEADLINE):
            engine.start_up()
        yield engine
    finally:
        engine.shut_down()


def _home() -> FakeProvider:
    return FakeProvider(name="casa", deltas=["NO"])


def _thinker(**settings: object) -> FakeProvider:
    data: dict[str, object] = {
        "name": "pensador",
        "reasons": True,
        "reasoning": REASONING,
        "deltas": RESPONSE,
        "delta_delay": 0.3,
    }
    data.update(settings)
    return FakeProvider(**data)  # type: ignore[arg-type]


def _window(qtbot: QtBot, engine: Engine) -> MainWindow:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    return window


def _write(window: MainWindow, text: str) -> None:
    window.composer.box.setPlainText(text)


def _turn(qtbot: QtBot, engine: Engine, window: MainWindow, text: str) -> None:
    _write(window, text)
    with qtbot.waitSignal(engine.is_finished, timeout=DEADLINE):
        window.composer.button.click()


def _reasoning(message: Message) -> ReasoningPart:
    parts = [p for p in message.content if isinstance(p, ReasoningPart)]
    assert len(parts) == 1, f"se esperaba una ReasoningPart y hay {len(parts)}"
    return parts[0]


def _from_collapsible(text: str) -> str:
    where = text.rindex(f"{render.REASONING_ICON} Pensó")
    return text[text.rfind("\n", 0, where) + 1 :]


def _reopen(window: MainWindow, conv: int) -> None:
    with_conversation(window)
    assert window.items.choose(conv)
    assert window.items.active_conversation() == conv


def test_thinking_seen_live_folds_and_reopens_letter_by_letter(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _engine(qtbot, tmp_path, NO_MEMORY) as engine:
        thinker = _thinker()
        _install(engine, {"casa": _home(), "pensador": thinker})
        window = _window(qtbot, engine)
        conv = with_conversation(window)
        _choose(window, "pensador")
        button = window.composer.think_button
        assert button.isEnabled(), button.toolTip()
        assert not button.isChecked(), "«Pensar» arranca apagado"
        button.setChecked(True)

        done_items: list[ReasoningPart] = []
        engine.reasoning_done.connect(lambda _conv, part: done_items.append(part))
        ids: list[int] = []
        history = engine.history

        def _spy(conv_id: int) -> list[Message]:
            ids.append(conv_id)
            return history(conv_id)

        monkeypatch.setattr(engine, "history", _spy)

        _write(window, "piensa esto")
        with qtbot.waitSignal(engine.is_finished, timeout=DEADLINE):
            window.composer.button.click()
            qtbot.waitUntil(
                lambda: SECRET in window.chat.toPlainText(),
                timeout=DEADLINE,
            )
            live = window.chat.toPlainText()
            assert f"{render.REASONING_ICON} Pensando…" in live
            assert f'href="{render.COLLAPSIBLE_SCHEME}:' not in window.chat.toHtml()

        assert ids == [], "el razonamiento no anade ninguna recarga"
        assert thinker.reason_per_call == [True]
        saved = history(conv)[-1]
        part = _reasoning(saved)
        assert part.text == "".join(REASONING)
        assert part.is_finished is True
        assert done_items[-1] == part, "los segundos que se ven en vivo son los guardados"

        index = len(window.chat._messages) - 1
        line = f"{render.COLLAPSED_ARROW} {render.reasoning_line(part)}"
        collapsed = window.chat.toPlainText()
        assert line in collapsed
        assert "Pensando" not in collapsed
        assert SECRET not in collapsed, "plegado, el razonamiento no se ve"
        assert f'href="{render.COLLAPSIBLE_SCHEME}:{index}"' in window.chat.toHtml()

        window.chat.anchorClicked.emit(QUrl(f"{render.COLLAPSIBLE_SCHEME}:{index}"))
        open_it = window.chat.toPlainText()
        assert SECRET in open_it
        assert "Adiós." in _from_collapsible(open_it)
        assert ids == [], "desplegar tampoco vuelve a leer la conversacion"

        _reopen(window, conv)
        assert _from_collapsible(window.chat.toPlainText()) == _from_collapsible(collapsed)
        window.chat.anchorClicked.emit(QUrl(f"{render.COLLAPSIBLE_SCHEME}:{index}"))
        assert _from_collapsible(window.chat.toPlainText()) == _from_collapsible(open_it)


def test_memory_with_nothing_does_not_render_line_and_thinking_only_outputs_thought(
    qtbot: QtBot, tmp_path: Path
) -> None:
    with _engine(
        qtbot,
        tmp_path,
        WITH_MEMORY,
        embedder_factory=lambda _model, _url: FakeEmbedder(),
    ) as engine:
        thinker = _thinker(delta_delay=0.0)
        _install(engine, {"pensador": thinker}, untoml=True)
        window = _window(qtbot, engine)
        conv = with_conversation(window)
        _choose(window, "pensador")

        _turn(qtbot, engine, window, "hola")

        is_empty = MemoryPart(memories=(), fragments=(), no_vectors=False, trimmed_items=0)
        assert is_empty in engine.history(conv)[-1].content, "la memoria SI estuvo en el turno"
        text = window.chat.toPlainText()
        assert "🧠" not in text
        assert render.REASONING_ICON not in text
        assert thinker.reason_per_call == [False]

        window.composer.think_button.setChecked(True)
        _turn(qtbot, engine, window, "piensa esto")

        last = engine.history(conv)[-1]
        assert is_empty in last.content
        part = _reasoning(last)
        lines = window.chat.toPlainText().splitlines()
        with_icon = [x for x in lines if render.REASONING_ICON in x]
        assert with_icon == [f"{render.COLLAPSED_ARROW} {render.reasoning_line(part)}"]
        assert "🧠" not in window.chat.toPlainText()

        used: list[MemoryPart] = []
        engine.used_memory.connect(lambda _conv, memory: used.append(memory))
        with_conversation(window)
        _turn(qtbot, engine, window, f"piensa esto {SECRET} café")

        assert used, "el turno no emitio memoria_usada"
        chunks = [f.excerpt for f in used[-1].fragments]
        assert any("piensa esto" in e for e in chunks), "las rondas de antes SI vuelven"
        assert all(SECRET not in e for e in chunks)


def test_the_next_turn_after_a_remote_does_not_carry_the_reasoning(qtbot: QtBot, tmp_path: Path) -> None:
    with _engine(qtbot, tmp_path, NO_MEMORY) as engine:
        home = _home()
        thinker = _thinker(delta_delay=0.0)
        cloud = FakeProvider(name="nube", is_remote=True, deltas=["vale"])
        _install(engine, {"casa": home, "pensador": thinker, "nube": cloud})
        assert engine._on_engine(lambda: engine.services.policy.mode) == "observar"
        window = _window(qtbot, engine)
        conv = with_conversation(window)
        _choose(window, "pensador")
        window.composer.think_button.setChecked(True)
        _turn(qtbot, engine, window, "piensa esto")
        assert SECRET in _reasoning(engine.history(conv)[-1]).text

        _choose(window, "nube")
        assert not window.composer.think_button.isEnabled()
        _turn(qtbot, engine, window, "y ahora tú")

        assert cloud.last_messages is not None
        received = "\n".join(repr(m) for m in cloud.last_messages)
        assert SECRET not in received
        assert "Pienso en" not in received
        assert "ReasoningPart" not in received
        assert "Adiós." in received, "la respuesta anterior si viaja"
        assert "piensa esto" in received
        assert cloud.reason_per_call == [False]
        assert home.reason_per_call, "el clasificador miro lo que salia"
        assert set(home.reason_per_call) == {False}, "el clasificador no razona"


@pytest.mark.usefixtures("without_missing_files")
@pytest.mark.parametrize("remote", [False, True], ids=["tts-local", "tts-remoto"])
def test_in_conversation_mode_only_the_answer_is_read(qtbot: QtBot, tmp_path: Path, remote: bool) -> None:
    tts = FakeTtsEngine(is_remote=remote)
    factory = FakeFactory(stt=FakeSttEngine(), tts=tts)
    with _engine(qtbot, tmp_path, WITH_VOICE_WITHOUT_MEMORY, engine_factory=factory) as engine:
        wait_voice(qtbot, engine)
        thinker = _thinker(delta_delay=0.05)
        _install(engine, {"casa": _home(), "pensador": thinker})
        audio = FakeAudio()
        window = window_with_voice(qtbot, engine, audio)
        assert window.composer.current_mode() == CONVERSATION_MODE
        conv = with_conversation(window)
        _choose(window, "pensador")
        window.composer.think_button.setChecked(True)

        _turn(qtbot, engine, window, "piensa y dímelo")

        assert SECRET in _reasoning(engine.history(conv)[-1]).text
        qtbot.waitUntil(lambda: audio.written() > 0, timeout=DEADLINE)
        assert tts.sentences == ["Hola.", "Adiós."]
        assert thinker.reason_per_call == [True]


def test_stop_while_thinking_cuts_live_and_on_reopen(qtbot: QtBot, tmp_path: Path) -> None:
    with _engine(qtbot, tmp_path, NO_MEMORY) as engine:
        thinker = _thinker(
            reasoning=[f"{SECRET} ", *(["sigo pensando "] * 60)],
            deltas=["esto no llega"],
            delta_delay=0.1,
        )
        _install(engine, {"casa": _home(), "pensador": thinker})
        window = _window(qtbot, engine)
        conv = with_conversation(window)
        _choose(window, "pensador")
        window.composer.think_button.setChecked(True)

        _write(window, "piensa mucho")
        window.composer.button.click()
        qtbot.waitUntil(lambda: SECRET in window.chat.toPlainText(), timeout=DEADLINE)
        assert f"{render.REASONING_ICON} Pensando…" in window.chat.toPlainText()
        assert window.composer.button.text() == "Parar"
        with qtbot.waitSignal(engine.cancelled, timeout=DEADLINE):
            window.composer.button.click()

        saved = engine.history(conv)[-1]
        assert saved.status is MessageStatus.TRUNCADO
        part = _reasoning(saved)
        assert part.is_finished is False
        assert part.text.startswith(SECRET)
        line = render.reasoning_line(part)
        assert line.endswith(render.CUT_MARK)

        live = window.chat.toPlainText()
        assert f"{render.COLLAPSED_ARROW} {line}" in live
        assert "Pensando" not in live
        assert "esto no llega" not in live

        _reopen(window, conv)
        reopened = window.chat.toPlainText()
        assert f"{render.COLLAPSED_ARROW} {line}" in reopened
        assert _from_collapsible(reopened) == _from_collapsible(live)


@pytest.mark.parametrize(
    ("reasons", "remote", "reason"),
    [
        (False, False, REASON_UNKNOWN),
        (None, False, REASON_FAILED),
        (True, True, REASON_ONLY_LOCAL),
    ],
    ids=["no-sabe", "no-se-pudo-preguntar", "remoto"],
)
def test_without_a_local_that_can_think_the_button_is_disabled_with_reason(
    qtbot: QtBot, tmp_path: Path, reasons: bool | None, remote: bool, reason: str
) -> None:
    with _engine(qtbot, tmp_path, NO_MEMORY) as engine:
        other = FakeProvider(
            name="otro",
            reasons=reasons,
            is_remote=remote,
            reasoning=REASONING,
            deltas=RESPONSE,
        )
        _install(engine, {"casa": _home(), "pensador": _thinker(), "otro": other})
        window = _window(qtbot, engine)
        with_conversation(window)
        button = window.composer.think_button
        _choose(window, "pensador")
        assert button.isEnabled()
        button.setChecked(True)

        _choose(window, "otro")

        assert not button.isEnabled()
        assert button.toolTip() == f"{reason}\n{THINK_HELP_TEXT}"
        _turn(qtbot, engine, window, "hola")
        assert other.reason_per_call == [False]
        assert SECRET not in window.chat.toPlainText()

        _choose(window, "pensador")
        assert button.isEnabled()
        assert button.isChecked(), "vuelve con el estado en que estaba"
        assert button.toolTip() == THINK_HELP_TEXT


def test_thinking_not_written_to_disk_starts_shutdown_on_reopen(qtbot: QtBot, tmp_path: Path) -> None:
    config = tmp_path / "proveedores.toml"
    with _engine(qtbot, tmp_path, NO_MEMORY) as engine:
        _install(engine, {"casa": _home(), "pensador": _thinker()})
        window = _window(qtbot, engine)
        with_conversation(window)
        _choose(window, "pensador")
        before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
        window.composer.think_button.setChecked(True)
        assert window.composer.think() is True
        window.close()
    after = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    assert after.keys() - before.keys() <= {"t.db-wal", "t.db-shm"}
    assert after[config.name] == before[config.name]

    with _engine(qtbot, tmp_path, NO_MEMORY) as engine:
        _install(engine, {"casa": _home(), "pensador": _thinker()})
        window = _window(qtbot, engine)
        with_conversation(window)
        _choose(window, "pensador")
        assert window.composer.think_button.isEnabled()
        assert not window.composer.think_button.isChecked()
        assert window.composer.think() is False
