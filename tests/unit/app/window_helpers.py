from collections.abc import Mapping, Sequence
from pathlib import Path

from pytestqt.qtbot import QtBot

from proyecto_y.app.bridge import Engine
from proyecto_y.app.main_window import MainWindow
from proyecto_y.app.status_line import StatusLine
from proyecto_y.providers.catalog import ProviderCatalog
from proyecto_y.providers.fake import FakeProvider
from proyecto_y.voice.engines import AudioChunk
from unit.app.audio_doubles import (
    FakeEgressFactory,
    FakeInputFactory,
    FalseEgress,
    FalseEntry,
)
from unit.voice.doubles import WITH_VOICE, FakeFactory


def engine_with_voice(tmp_path: Path, factory: FakeFactory, toml: str = WITH_VOICE) -> Engine:
    config = tmp_path / "proveedores.toml"
    config.write_text(toml, encoding="utf-8")
    engine = Engine(tmp_path / "t.db", config, engine_factory=factory)
    engine.start_up()
    return engine


def wait_voice(qtbot: QtBot, engine: Engine) -> None:
    qtbot.waitUntil(lambda: engine.voice_available()[0], timeout=10000)


def install_reader(
    engine: Engine,
    deltas: Sequence[str] = ("Hola. ", "Adiós. "),
    *,
    delta_delay: float = 0.05,
    delayed_closing: float = 0.4,
) -> None:
    home = FakeProvider(name="casa", is_remote=False, deltas=["NO"])
    reader = FakeProvider(
        name="lector",
        deltas=list(deltas),
        delta_delay=delta_delay,
        delayed_closing=delayed_closing,
    )
    catalog = ProviderCatalog({"casa": home, "lector": reader})
    engine._on_engine(lambda: engine.services.use_catalog(catalog))


def install_catalog(engine: Engine, providers: Mapping[str, object], *, untoml: bool = False) -> None:
    def inside() -> None:
        all_items: dict[str, object] = {}
        if untoml:
            current = engine.services.catalog
            assert current is not None
            all_items["local"] = current.get("local")
        all_items.update(providers)
        engine.services.use_catalog(ProviderCatalog(all_items))  # type: ignore[arg-type]
        engine.services.start_memory()

    engine._on_engine(inside)
    engine._on_engine_async(engine.services.check_reasoning)


def choose_provider(window: MainWindow, provider: str) -> None:
    index = window.composer.selector.findData(provider)
    assert index >= 0, f"el selector no ofrece {provider!r}"
    window.composer.selector.setCurrentIndex(index)


def chunk(frequency: int = 22050, seconds: float = 0.1) -> AudioChunk:
    return AudioChunk(pcm=b"\x00\x00" * int(frequency * seconds), frequency=frequency, marks=())


class FakeAudio:
    def __init__(
        self,
        clip: bytes = b"",
        *,
        clips: Sequence[bytes] = (),
        names: Sequence[str] = ("Micrófono (Realtek)",),
    ):
        self.entry = FalseEntry(chunks=([clip] if clip else []) + list(clips))
        self.input_factory = FakeInputFactory(self.entry, names=names)
        self.output_factory = FakeEgressFactory(free_ones=1_000_000)

    @property
    def egresses(self) -> list[FalseEgress]:
        return self.output_factory.egresses

    def written(self) -> int:
        return sum(len(output.written) for output in self.egresses)


def window_with_voice(qtbot: QtBot, engine: Engine, audio: FakeAudio, *, has_tray: bool = False) -> MainWindow:
    window = MainWindow(
        engine,
        has_tray=lambda: has_tray,
        input_factory=audio.input_factory,
        output_factory=audio.output_factory,
    )
    qtbot.addWidget(window)
    return window


def with_conversation(window: MainWindow) -> int:
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None
    return conv


def speak(window: MainWindow) -> None:
    window.composer.listening_started.emit()
    window.composer.listening_finished.emit()


def point_columns(line: StatusLine) -> list[int]:
    image = line.grab().toImage()
    middle = image.height() // 2
    background = image.pixelColor(0, middle)
    return [x for x in range(line.contentsRect().left()) if image.pixelColor(x, middle) != background]
