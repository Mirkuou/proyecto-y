import time

import pytest
from pytestqt.qtbot import QtBot

from proyecto_y.app import audio
from proyecto_y.app.audio import Recorder

pytestmark = pytest.mark.integration


def test_the_real_recorder_captures_a_second_from_the_micro_by_default(qtbot: QtBot) -> None:
    recorder = Recorder()
    if not recorder.available():
        pytest.skip(f"sin micrófono: {recorder.unavailable_reason()}")

    levels: list[float] = []
    recorder.level.connect(levels.append)
    recorder.begin()
    qtbot.wait(1000)
    captured = recorder.halt()
    recorder.close()

    print(
        f"\ncapturado {captured.duration_s:.2f} s a {captured.frequency} Hz "
        f"({captured.channels} canal); RMS {captured.rms():.0f} de 32767; "
        f"{len(levels)} niveles, maximo {max(levels, default=0.0):.3f}"
    )
    assert captured.frequency == 16000
    assert captured.channels == 1
    assert len(captured.pcm) % 2 == 0
    assert captured.duration_s == pytest.approx(1.0, rel=0.2)
    assert len(levels) >= 10


def test_real_outputs_open_on_both_frequencies_and_silence(qtbot: QtBot) -> None:
    factory = audio._QtOutputFactory()
    for frequency in (22050, 24000):
        output = factory.create(frequency)
        try:
            qtbot.wait(50)
            print(f"\nsalida a {frequency} Hz: {output.free_bytes()} bytes libres")
            assert output.free_bytes() > 0
            assert not output.is_finished
        finally:
            output.silence()


def test_a_real_egress_ends_what_it_writes_to(qtbot: QtBot) -> None:
    output = audio._QtOutputFactory().create(22050)
    try:
        silence = b"\x00" * (22050 * 2 // 10)
        written_ones = output.write(silence)
        assert written_ones == len(silence)
        assert not output.is_finished

        begun = time.perf_counter()
        qtbot.waitUntil(lambda: output.is_finished, timeout=2000)
        print(
            f"\n100 ms de silencio terminados en {time.perf_counter() - begun:.2f} s; "
            f"{output.played_us()} us reproducidos"
        )
    finally:
        output.silence()
