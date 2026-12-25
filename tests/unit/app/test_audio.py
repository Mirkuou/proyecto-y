import array
import itertools
import math
import random
import time
from collections.abc import Iterable

import pytest
from PySide6.QtMultimedia import QAudioFormat
from pytestqt.qtbot import QtBot

from proyecto_y.app.audio import (
    NO_LOUDSPEAKER,
    NO_MICROPHONE,
    Player,
    Recorder,
    _Converter,
    a_16k_mono,
    buffer_bytes,
    microphone_reason,
)
from proyecto_y.voice.engines import Audio, AudioChunk, WordMark
from unit.app.audio_doubles import (
    FakeEgressFactory,
    FakeInputFactory,
    FalseEntry,
)


def _seno(hz: float, frequency: int, seconds: float) -> list[float]:
    n = int(frequency * seconds)
    return [math.sin(2 * math.pi * hz * i / frequency) for i in range(n)]


def _float32(values: Iterable[float]) -> bytes:
    return array.array("f", values).tobytes()


def _int16(values: Iterable[int]) -> bytes:
    return array.array("h", values).tobytes()


def _samples(pcm: bytes) -> array.array[int]:
    samples = array.array("h")
    samples.frombytes(pcm)
    return samples


def _hz_per_crosses(pcm: bytes, frequency: int) -> float:
    samples = _samples(pcm)
    uploads = sum(1 for a, b in itertools.pairwise(samples) if a < 0 <= b)
    return uploads / (len(samples) / frequency)


def test_16k_mono_int16_passes_through_unchanged() -> None:
    pcm = _int16([100, -100, 200, -200])
    assert a_16k_mono(pcm, 16000, 1, "int16") == pcm


def test_a_sine_of_48k_stereo_float_outputs_to_16k_mono_int16() -> None:
    values = _seno(440, 48000, 0.5)
    stereo = [v * 0.5 for v in values for _ in range(2)]
    output = a_16k_mono(_float32(stereo), 48000, 2, "float32")

    assert len(output) == 8000 * 2
    assert _hz_per_crosses(output, 16000) == pytest.approx(440, rel=0.02)
    peak = max(abs(m) for m in _samples(output))
    assert peak == pytest.approx(0.5 * 32767, rel=0.05)


def test_44100_downsamples_to_16k_via_interpolation() -> None:
    values = _seno(440, 44100, 0.5)
    pcm = _int16([int(v * 20000) for v in values])
    output = a_16k_mono(pcm, 44100, 1, "int16")

    assert len(output) == pytest.approx(8000 * 2, rel=0.01)
    assert _hz_per_crosses(output, 16000) == pytest.approx(440, rel=0.03)
    peak = max(abs(m) for m in _samples(output))
    assert peak == pytest.approx(20000, rel=0.05)


def test_the_average_decimation_of_the_three_samples_in_the_group() -> None:
    tone = _int16([0, 20000, 0, -20000] * 300)
    output = a_16k_mono(tone, 48000, 1, "int16")

    peak = max(abs(m) for m in _samples(output))
    assert peak == pytest.approx(20000 / 3, rel=0.02)


def test_the_interpolation_weights_the_two_neighbor_samples() -> None:
    output = a_16k_mono(_int16([0, 300, 600, 900]), 24000, 1, "int16")
    assert list(_samples(output)) == [0, 450]


def test_channels_are_averaged() -> None:
    entangled = _int16([1000, -1000] * 400)
    output = a_16k_mono(entangled, 16000, 2, "int16")

    assert len(output) == 400 * 2
    assert set(_samples(output)) == {0}


def test_the_float_is_trimmed_to_plus_minus_one() -> None:
    output = a_16k_mono(_float32([2.5, -2.5, 0.0]), 16000, 1, "float32")
    assert list(_samples(output)) == [32767, -32767, 0]


def test_other_two_qaudioformat_sample_formats() -> None:
    no_sign = a_16k_mono(bytes([128, 255, 0]), 16000, 1, "uint8")
    assert list(_samples(no_sign)) == [0, 32512, -32768]

    lengths = a_16k_mono(array.array("i", [65536, -65536]).tobytes(), 16000, 1, "int32")
    assert list(_samples(lengths)) == [1, -1]


def test_an_unknown_format_is_denied_instead_of_inventing() -> None:
    with pytest.raises(ValueError, match="no soportado"):
        a_16k_mono(b"\x00\x00", 16000, 1, "int24")


def test_empty_and_odd_do_not_break() -> None:
    assert a_16k_mono(b"", 16000, 1, "int16") == b""
    assert a_16k_mono(b"\x01", 16000, 1, "int16") == b""
    assert a_16k_mono(b"\x01\x02\x03", 48000, 1, "int16") == b""


def test_input_buffer_is_100_ms_of_real_format() -> None:
    fmt = QAudioFormat()
    fmt.setSampleRate(16000)
    fmt.setChannelCount(1)
    fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
    assert buffer_bytes(fmt) == 3200

    fmt.setSampleRate(48000)
    fmt.setChannelCount(2)
    fmt.setSampleFormat(QAudioFormat.SampleFormat.Float)
    assert buffer_bytes(fmt) == 38400


def test_the_requested_microphone_that_is_not_listed_among_those_available() -> None:
    reason = microphone_reason("Yeti", ["Micrófono (Realtek)", "Webcam C920"])
    assert "Yeti" in reason
    assert "Micrófono (Realtek)" in reason
    assert "Webcam C920" in reason


def test_no_devices_the_reason_states_it() -> None:
    assert microphone_reason("", []) == NO_MICROPHONE
    assert "Yeti" in microphone_reason("Yeti", [])


def test_with_requested_microphone_present_no_reason() -> None:
    assert microphone_reason("Yeti", ["Yeti", "Webcam C920"]) == ""
    assert microphone_reason("", ["Yeti"]) == ""


BIDI = "\u202e"
ZERO_WIDTH = "\u200b"


def test_the_device_name_arrives_neutralized_to_the_reason() -> None:
    marking = f"Micr\u00f3fono{BIDI} (Real{ZERO_WIDTH}tek)"

    reason = microphone_reason("Yeti", [marking])

    assert BIDI not in reason
    assert ZERO_WIDTH not in reason
    assert "Micr\u00f3fono (Realtek)" in reason


def test_the_configured_name_also_gets_neutralized() -> None:
    reason = microphone_reason(f"Ye{ZERO_WIDTH}ti{BIDI}", ["Webcam C920"])

    assert BIDI not in reason
    assert ZERO_WIDTH not in reason
    assert "Yeti" in reason


def test_neutralize_does_not_change_decision_on_has_reason() -> None:
    assert microphone_reason(f"Yeti{ZERO_WIDTH}", ["Yeti"]) != ""
    assert microphone_reason("Yeti", ["Yeti"]) == ""


def _has_egress(factory: FakeEgressFactory) -> bool:
    return bool(factory.egresses)


def test_first_chunk_opens_single_egress_to_its_frequency(qtbot: QtBot) -> None:
    factory = FakeEgressFactory()
    player = Player(factory)
    pcm = b"\x01\x02" * 500

    player.enqueue(1, AudioChunk(pcm, 22050))
    qtbot.waitUntil(lambda: _has_egress(factory) and factory.egresses[0].written == pcm, timeout=2000)

    assert len(factory.egresses) == 1
    assert factory.egresses[0].frequency == 22050
    player.silence()


def test_another_frequency_opens_another_egress_without_cutting_previous(qtbot: QtBot) -> None:
    factory = FakeEgressFactory()
    player = Player(factory)
    first = b"\xaa" * 1000
    second = b"\xbb" * 1000

    player.enqueue(1, AudioChunk(first, 22050))
    player.enqueue(1, AudioChunk(second, 24000))
    qtbot.waitUntil(lambda: _has_egress(factory) and factory.egresses[0].written == first, timeout=2000)
    qtbot.wait(100)
    assert len(factory.egresses) == 1
    assert not factory.egresses[0].silent

    factory.egresses[0].play_all()
    qtbot.waitUntil(lambda: len(factory.egresses) == 2, timeout=2000)
    assert factory.egresses[0].silent
    assert factory.egresses[1].frequency == 24000
    qtbot.waitUntil(lambda: factory.egresses[1].written == second, timeout=2000)
    player.silence()


def test_two_equal_chunks_output_in_order_respecting_free_bytes(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=1000)
    player = Player(factory)
    first = b"\x01" * 1500
    second = b"\x02" * 1500

    player.enqueue(1, AudioChunk(first, 22050))
    player.enqueue(1, AudioChunk(second, 22050))
    qtbot.waitUntil(lambda: _has_egress(factory) and len(factory.egresses[0].written) == 3000, timeout=2000)

    output = factory.egresses[0]
    assert output.written == first + second
    assert output.writings == [1000, 500, 500, 1000]
    assert len(factory.egresses) == 1
    player.silence()


def test_silence_clears_queue_and_previously_enqueued_items_dont_sound_before_or_after(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=1000)
    player = Player(factory)

    player.enqueue(1, AudioChunk(b"\x01" * 2500, 22050))
    player.enqueue(1, AudioChunk(b"\x02" * 1000, 22050))
    qtbot.waitUntil(lambda: _has_egress(factory) and len(factory.egresses[0].written) >= 1000, timeout=2000)
    player.silence()

    assert factory.egresses[0].silent
    assert not player.speaking()
    player.enqueue(1, AudioChunk(b"\x03" * 1000, 22050))
    qtbot.waitUntil(lambda: len(factory.egresses) == 2 and len(factory.egresses[1].written) == 1000, timeout=2000)
    assert factory.egresses[1].written == b"\x03" * 1000
    player.silence()


def test_each_mark_exits_when_it_reaches_the_egress(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=4000)
    player = Player(factory)
    seen_items: list[str] = []
    player.word.connect(lambda mark: seen_items.append(mark.text))
    marks = (WordMark("hola", 0.0, 0.2), WordMark("mundo", 0.5, 0.8))

    player.enqueue(1, AudioChunk(b"\x00" * 32000, 16000, marks))
    qtbot.waitUntil(lambda: seen_items == ["hola"], timeout=2000)

    factory.egresses[0].advance_us(400_000)
    qtbot.wait(60)
    assert seen_items == ["hola"]

    factory.egresses[0].advance_us(200_000)
    qtbot.waitUntil(lambda: seen_items == ["hola", "mundo"], timeout=2000)
    player.silence()


def test_a_marking_does_not_expire_during_the_round_where_it_is_written(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=64000)
    player = Player(factory)
    seen_items: list[str] = []
    player.word.connect(lambda mark: seen_items.append(mark.text))

    player.enqueue(1, AudioChunk(b"\x00" * 32000, 16000, (WordMark("ya", 0.0, 0.1),)))
    qtbot.waitUntil(lambda: _has_egress(factory) and len(factory.egresses[0].written) == 32000, timeout=2000)
    assert seen_items == []

    qtbot.waitUntil(lambda: seen_items == ["ya"], timeout=2000)
    player.silence()


def test_marks_of_the_second_chunk_scroll_with_already_written(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=32000)
    player = Player(factory)
    seen_items: list[str] = []
    player.word.connect(lambda mark: seen_items.append(mark.text))

    player.enqueue(1, AudioChunk(b"\x00" * 32000, 16000))
    player.enqueue(1, AudioChunk(b"\x00" * 32000, 16000, (WordMark("dos", 0.1, 0.3),)))
    qtbot.waitUntil(lambda: _has_egress(factory) and len(factory.egresses[0].written) == 64000, timeout=2000)

    factory.egresses[0].advance_us(900_000)
    qtbot.wait(60)
    assert seen_items == []

    factory.egresses[0].advance_us(300_000)
    qtbot.waitUntil(lambda: seen_items == ["dos"], timeout=2000)
    player.silence()


def test_marks_survive_output_change(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=64000)
    player = Player(factory)
    seen_items: list[str] = []
    player.word.connect(lambda mark: seen_items.append(mark.text))
    first = AudioChunk(b"\x00" * 44100, 22050, (WordMark("uno", 0.9, 1.0),))
    second = AudioChunk(b"\x00" * 48000, 24000, (WordMark("dos", 0.05, 0.2),))

    player.enqueue(1, first)
    player.enqueue(1, second)
    qtbot.waitUntil(lambda: _has_egress(factory) and len(factory.egresses[0].written) == 44100, timeout=2000)
    assert seen_items == []

    factory.egresses[0].play_all()
    qtbot.waitUntil(lambda: len(factory.egresses) == 2, timeout=2000)
    assert seen_items == ["uno"]

    qtbot.waitUntil(lambda: len(factory.egresses[1].written) == 48000, timeout=2000)
    factory.egresses[1].advance_us(60_000)
    qtbot.waitUntil(lambda: seen_items == ["uno", "dos"], timeout=2000)
    player.silence()


def test_marking_that_exceeds_its_chunk_egresses_on_close(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=64000)
    player = Player(factory)
    seen_items: list[str] = []
    player.word.connect(lambda mark: seen_items.append(mark.text))
    length = AudioChunk(b"\x00" * 32000, 16000, (WordMark("larga", 1.5, 1.6),))
    following = AudioChunk(b"\x00" * 48000, 24000, (WordMark("dos", 0.0, 0.1),))

    player.enqueue(1, length)
    player.enqueue(1, following)
    qtbot.waitUntil(lambda: _has_egress(factory) and len(factory.egresses[0].written) == 32000, timeout=2000)
    factory.egresses[0].play_all()

    qtbot.waitUntil(lambda: seen_items == ["larga", "dos"], timeout=2000)
    player.silence()


def test_empty_emitted_after_last_byte(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=4000)
    player = Player(factory)
    emptied: list[int] = []
    player.empty.connect(lambda: emptied.append(1))

    player.enqueue(1, AudioChunk(b"\x00" * 4000, 16000))
    qtbot.waitUntil(lambda: _has_egress(factory) and len(factory.egresses[0].written) == 4000, timeout=2000)
    assert emptied == []
    assert player.speaking()

    factory.egresses[0].play_all()
    qtbot.waitUntil(lambda: emptied == [1], timeout=2000)
    assert not player.speaking()


def test_a_chunk_without_audio_opens_nothing_and_considers_it_finished(qtbot: QtBot) -> None:
    factory = FakeEgressFactory()
    player = Player(factory)

    with qtbot.waitSignal(player.empty, timeout=1000):
        player.enqueue(1, AudioChunk(b"", 22050))

    assert factory.egresses == []
    assert not player.speaking()


def test_if_egress_does_not_open_it_is_notified_and_does_not_remain_spinning(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(error=NO_LOUDSPEAKER)
    player = Player(factory)

    with qtbot.waitSignal(player.failure, timeout=2000) as wait_time:
        player.enqueue(1, AudioChunk(b"\x01" * 100, 22050))

    assert wait_time.args == [NO_LOUDSPEAKER]
    assert not player.speaking()
    assert factory.egresses == []


def test_loudspeaker_that_doesnt_open_only_notified_once_per_episode(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(error=NO_LOUDSPEAKER)
    player = Player(factory)
    notices: list[str] = []
    player.failure.connect(notices.append)

    for _ in range(5):
        player.enqueue(1, AudioChunk(b"\x01" * 100, 22050))
        qtbot.wait(60)
    assert notices == [NO_LOUDSPEAKER]

    factory.error = ""
    player.enqueue(1, AudioChunk(b"\x01" * 100, 22050))
    qtbot.waitUntil(lambda: _has_egress(factory), timeout=2000)
    factory.error = NO_LOUDSPEAKER
    factory.egresses[0].play_all()
    player.enqueue(1, AudioChunk(b"\x02" * 100, 24000))

    qtbot.waitUntil(lambda: notices == [NO_LOUDSPEAKER, NO_LOUDSPEAKER], timeout=2000)


def test_an_chunk_of_another_conversation_silences_the_previous(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=1000)
    player = Player(factory)

    player.enqueue(1, AudioChunk(b"\x01" * 4000, 22050))
    qtbot.waitUntil(lambda: _has_egress(factory), timeout=2000)
    player.enqueue(2, AudioChunk(b"\x02" * 1000, 22050))
    qtbot.waitUntil(lambda: len(factory.egresses) == 2, timeout=2000)

    assert factory.egresses[0].silent
    assert b"\x02" not in factory.egresses[0].written
    qtbot.waitUntil(lambda: factory.egresses[1].written == b"\x02" * 1000, timeout=2000)
    player.silence()


def test_an_empty_chunk_from_another_conversation_also_silences_the_previous(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=1000)
    player = Player(factory)
    emptied: list[int] = []
    player.empty.connect(lambda: emptied.append(1))

    player.enqueue(1, AudioChunk(b"\x01" * 4000, 22050))
    qtbot.waitUntil(lambda: _has_egress(factory), timeout=2000)
    player.enqueue(2, AudioChunk(b"", 22050))

    assert factory.egresses[0].silent
    assert len(factory.egresses) == 1
    assert not player.speaking()
    assert emptied == [1]


def _note(player: Player) -> list[object]:
    events: list[object] = []
    player.speaking_changed.connect(events.append)
    player.empty.connect(lambda: events.append("vacio"))
    player.failure.connect(lambda reason: events.append(f"fallo: {reason}"))
    return events


def _notices(events: list[object]) -> list[object]:
    return [event for event in events if isinstance(event, bool)]


def test_first_audio_chunk_notifies_that_sound_starts(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=1000)
    player = Player(factory)
    events = _note(player)
    player.word.connect(lambda mark: events.append(f"palabra: {mark.text}"))
    written_on_notify: list[int] = []
    player.speaking_changed.connect(lambda _value: written_on_notify.append(len(factory.egresses[0].written)))

    player.enqueue(1, AudioChunk(b"\x01" * 4000, 22050, (WordMark("hola", 0.0, 0.1),)))
    assert events == []
    assert player.speaking()

    qtbot.waitUntil(lambda: "palabra: hola" in events, timeout=2000)
    assert events == [True, "palabra: hola"]
    assert written_on_notify == [1000]

    qtbot.waitUntil(lambda: len(factory.egresses[0].written) == 4000, timeout=2000)
    assert events == [True, "palabra: hola"]
    player.silence()


def test_a_second_chunk_while_playing_does_not_notify_again(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=1000)
    player = Player(factory)
    events = _note(player)

    player.enqueue(1, AudioChunk(b"\x01" * 4000, 22050))
    qtbot.waitUntil(lambda: _has_egress(factory), timeout=2000)
    player.enqueue(1, AudioChunk(b"\x02" * 1000, 22050))
    qtbot.waitUntil(lambda: len(factory.egresses[0].written) == 5000, timeout=2000)

    assert events == [True]
    player.silence()


def test_the_natural_end_notifies_false_and_then_exits_empty_as_usual(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=4000)
    player = Player(factory)
    events = _note(player)

    player.enqueue(1, AudioChunk(b"\x00" * 4000, 16000))
    qtbot.waitUntil(lambda: _has_egress(factory) and len(factory.egresses[0].written) == 4000, timeout=2000)
    assert events == [True]

    factory.egresses[0].play_all()
    qtbot.waitUntil(lambda: "vacio" in events, timeout=2000)
    assert events == [True, False, "vacio"]
    assert not player.speaking()


def test_the_false_end_exits_before_lagged_words(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=64000)
    player = Player(factory)
    events = _note(player)
    player.word.connect(lambda mark: events.append(f"palabra: {mark.text}"))
    player.enqueue(1, AudioChunk(b"\x00" * 32000, 16000, (WordMark("larga", 1.5, 1.6),)))
    qtbot.waitUntil(lambda: _has_egress(factory) and len(factory.egresses[0].written) == 32000, timeout=2000)

    factory.egresses[0].play_all()
    qtbot.waitUntil(lambda: "vacio" in events, timeout=2000)
    assert events == [True, False, "palabra: larga", "vacio"]


def test_a_lagged_word_reenqueues_does_not_see_a_notice_contradicting_speaking(
    qtbot: QtBot,
) -> None:
    factory = FakeEgressFactory(free_ones=64000)
    player = Player(factory)
    pairs: list[tuple[bool, bool]] = []
    player.speaking_changed.connect(lambda value: pairs.append((value, player.speaking())))
    another = AudioChunk(b"\x01" * 4000, 16000)
    player.word.connect(lambda _mark: player.enqueue(1, another) if len(pairs) < 3 else None)
    player.enqueue(1, AudioChunk(b"\x00" * 32000, 16000, (WordMark("larga", 1.5, 1.6),)))
    qtbot.waitUntil(lambda: _has_egress(factory) and len(factory.egresses[0].written) == 32000, timeout=2000)

    factory.egresses[0].play_all()
    qtbot.waitUntil(lambda: len(pairs) == 3, timeout=2000)
    assert [value for value, _ in pairs] == [True, False, True]
    assert all(value == now for value, now in pairs)
    player.silence()


def test_empty_slot_that_requeues_leaves_the_last_notice_true(
    qtbot: QtBot,
) -> None:
    factory = FakeEgressFactory(free_ones=4000)
    player = Player(factory)
    events = _note(player)
    another = AudioChunk(b"\x01" * 4000, 16000)
    player.empty.connect(lambda: player.enqueue(1, another) if len(events) < 4 else None)

    player.enqueue(1, AudioChunk(b"\x00" * 4000, 16000))
    qtbot.waitUntil(lambda: _has_egress(factory) and len(factory.egresses[0].written) == 4000, timeout=2000)
    factory.egresses[0].play_all()
    qtbot.waitUntil(lambda: "vacio" in events, timeout=2000)
    qtbot.waitUntil(lambda: len(events) == 4, timeout=2000)

    assert events == [True, False, "vacio", True]
    assert player.speaking()
    player.silence()
    assert events[-1] is False


def test_an_expired_word_at_end_re_enqueues_leaves_last_notice_as_true(
    qtbot: QtBot,
) -> None:
    factory = FakeEgressFactory(free_ones=64000)
    player = Player(factory)
    events = _note(player)
    another = AudioChunk(b"\x01" * 4000, 16000)
    player.word.connect(lambda _mark: player.enqueue(1, another) if len(_notices(events)) < 3 else None)
    player.enqueue(1, AudioChunk(b"\x00" * 32000, 16000, (WordMark("larga", 1.5, 1.6),)))
    qtbot.waitUntil(lambda: _has_egress(factory) and len(factory.egresses[0].written) == 32000, timeout=2000)

    factory.egresses[0].play_all()
    qtbot.waitUntil(lambda: len(_notices(events)) == 3, timeout=2000)

    assert _notices(events) == [True, False, True]
    assert player.speaking()
    player.silence()


def test_switching_egress_to_another_frequency_does_not_notify_anything(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=64000)
    player = Player(factory)
    events = _note(player)

    player.enqueue(1, AudioChunk(b"\x01" * 4000, 22050))
    player.enqueue(1, AudioChunk(b"\x02" * 4000, 24000))
    qtbot.waitUntil(lambda: _has_egress(factory) and len(factory.egresses[0].written) == 4000, timeout=2000)
    factory.egresses[0].play_all()
    qtbot.waitUntil(
        lambda: len(factory.egresses) == 2 and len(factory.egresses[1].written) == 4000,
        timeout=2000,
    )
    assert factory.egresses[0].silent
    assert events == [True]
    assert player.speaking()

    factory.egresses[1].play_all()
    qtbot.waitUntil(lambda: "vacio" in events, timeout=2000)
    assert events == [True, False, "vacio"]


def test_silence_playing_notifies_false_and_stopped_silence_doesnt_notify(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=1000)
    player = Player(factory)
    events = _note(player)

    player.silence()
    assert events == []

    player.enqueue(1, AudioChunk(b"\x01" * 4000, 22050))
    qtbot.waitUntil(lambda: _has_egress(factory), timeout=2000)
    player.silence()
    assert events == [True, False]

    player.silence()
    assert events == [True, False]


def test_broken_loudspeaker_doesnt_notify_anything_and_failure_appears_once(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(error=NO_LOUDSPEAKER)
    player = Player(factory)
    events = _note(player)

    player.enqueue(1, AudioChunk(b"\x01" * 100, 22050))
    qtbot.waitUntil(lambda: len(events) == 1, timeout=2000)
    qtbot.wait(60)
    assert events == [f"fallo: {NO_LOUDSPEAKER}"]
    assert not player.speaking()

    player.enqueue(1, AudioChunk(b"\x02" * 100, 22050))
    qtbot.wait(60)
    assert events == [f"fallo: {NO_LOUDSPEAKER}"]
    assert not player.speaking()


def test_a_chunk_without_audio_does_not_notify_when_stopped_or_playing(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=1000)
    player = Player(factory)
    events = _note(player)

    player.enqueue(1, AudioChunk(b"", 22050))
    assert events == ["vacio"]

    player.enqueue(1, AudioChunk(b"\x01" * 4000, 22050))
    player.enqueue(1, AudioChunk(b"", 22050))
    assert events == ["vacio"]
    assert player.speaking()

    player.enqueue(2, AudioChunk(b"", 22050))
    assert events == ["vacio", "vacio"]
    assert not player.speaking()


def test_a_notice_never_contradicts_speaking(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=4000)
    player = Player(factory)
    pairs: list[tuple[bool, bool]] = []
    player.speaking_changed.connect(lambda value: pairs.append((value, player.speaking())))

    player.enqueue(1, AudioChunk(b"\x01" * 4000, 16000))
    player.enqueue(1, AudioChunk(b"\x02" * 4000, 16000))
    qtbot.waitUntil(lambda: _has_egress(factory) and len(factory.egresses[0].written) == 8000, timeout=2000)
    player.enqueue(2, AudioChunk(b"\x03" * 4000, 16000))
    qtbot.waitUntil(
        lambda: len(factory.egresses) == 2 and len(factory.egresses[1].written) == 4000,
        timeout=2000,
    )
    factory.egresses[1].play_all()
    qtbot.waitUntil(lambda: not player.speaking(), timeout=2000)
    player.enqueue(2, AudioChunk(b"\x04" * 4000, 16000))
    assert player.speaking()
    player.silence()
    factory.error = NO_LOUDSPEAKER
    with qtbot.waitSignal(player.failure, timeout=2000):
        player.enqueue(2, AudioChunk(b"\x05" * 4000, 16000))
    qtbot.wait(60)

    values = [value for value, _ in pairs]
    assert values == [True, False, True, False]
    assert all(value == now for value, now in pairs)
    assert all(before != after for before, after in itertools.pairwise(values))
    assert player.speaking() is values[-1]


def test_true_is_not_returned_while_the_sink_is_full(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=0)
    player = Player(factory)
    events = _note(player)

    player.enqueue(1, AudioChunk(b"\x01" * 4000, 22050))
    qtbot.waitUntil(lambda: _has_egress(factory), timeout=2000)
    qtbot.waitUntil(lambda: factory.egresses[0].consultations >= 2, timeout=2000)
    assert events == []
    assert factory.egresses[0].written == b""

    factory.egresses[0].free_ones = 1000
    qtbot.waitUntil(lambda: events == [True], timeout=2000)
    assert len(factory.egresses[0].written) >= 1000
    player.silence()


def test_sink_that_rejects_the_write_does_not_notify(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=0)
    player = Player(factory)
    events = _note(player)

    player.enqueue(1, AudioChunk(b"\x01" * 4000, 22050))
    qtbot.waitUntil(lambda: _has_egress(factory), timeout=2000)
    output = factory.egresses[0]
    output.accepts = False
    output.free_ones = 1000
    qtbot.waitUntil(lambda: output.attempts >= 2, timeout=2000)
    assert events == []
    assert output.written == b""

    output.accepts = True
    qtbot.waitUntil(lambda: events == [True], timeout=2000)
    player.silence()


def test_after_loudspeaker_broken_a_new_chunk_notifies_on_write(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(error=NO_LOUDSPEAKER)
    player = Player(factory)
    events = _note(player)

    player.enqueue(1, AudioChunk(b"\x01" * 100, 22050))
    qtbot.waitUntil(lambda: len(events) == 1, timeout=2000)

    factory.error = ""
    player.silence()
    player.enqueue(1, AudioChunk(b"\x02" * 4000, 22050))
    assert events == [f"fallo: {NO_LOUDSPEAKER}"]
    qtbot.waitUntil(lambda: len(events) == 2, timeout=2000)
    assert events == [f"fallo: {NO_LOUDSPEAKER}", True]
    assert len(factory.egresses[0].written) > 0
    player.silence()


def test_loudspeaker_failure_after_sounding_notifies_true_false_and_failure(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=64000)
    player = Player(factory)
    events = _note(player)

    player.enqueue(1, AudioChunk(b"\x01" * 4000, 22050))
    player.enqueue(1, AudioChunk(b"\x02" * 4000, 24000))
    qtbot.waitUntil(lambda: _has_egress(factory) and len(factory.egresses[0].written) == 4000, timeout=2000)
    assert events == [True]

    factory.error = NO_LOUDSPEAKER
    factory.egresses[0].play_all()
    qtbot.waitUntil(lambda: len(events) == 3, timeout=2000)
    qtbot.wait(60)
    assert events == [True, False, f"fallo: {NO_LOUDSPEAKER}"]
    assert not player.speaking()


def test_true_is_returned_with_the_player_up_to_date(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=1000)
    player = Player(factory)
    seen_items: list[tuple[bool, int, int, int, int]] = []

    def on_notify(value: bool) -> None:
        if value:
            seen_items.append(
                (
                    player.speaking(),
                    len(player._queue),
                    player._written_ones,
                    len(player._pending),
                    len(factory.egresses[0].written),
                )
            )

    player.speaking_changed.connect(on_notify)
    player.enqueue(1, AudioChunk(b"\x01" * 4000, 22050))
    qtbot.waitUntil(lambda: bool(seen_items), timeout=2000)

    assert seen_items == [(True, 0, 1000, 3000, 1000)]
    player.silence()


def test_new_turn_rearms_the_failure_of_the_broken_loudspeaker(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(error=NO_LOUDSPEAKER)
    player = Player(factory)
    events = _note(player)

    player.enqueue(1, AudioChunk(b"\x01" * 100, 22050))
    qtbot.waitUntil(lambda: len(events) == 1, timeout=2000)

    player.new_turn()
    player.enqueue(1, AudioChunk(b"\x02" * 100, 22050))
    qtbot.waitUntil(lambda: len(events) == 2, timeout=2000)

    player.enqueue(1, AudioChunk(b"\x03" * 100, 22050))
    qtbot.wait(60)
    assert events == [f"fallo: {NO_LOUDSPEAKER}", f"fallo: {NO_LOUDSPEAKER}"]


def test_new_sounding_turn_does_not_silence_nor_empty_nor_notify(qtbot: QtBot) -> None:
    factory = FakeEgressFactory(free_ones=1000)
    player = Player(factory)
    events = _note(player)

    player.enqueue(1, AudioChunk(b"\x01" * 4000, 16000))
    player.enqueue(1, AudioChunk(b"\x02" * 4000, 16000))
    qtbot.waitUntil(lambda: events == [True], timeout=2000)

    player.new_turn()
    assert events == [True]
    assert player.speaking()
    output = factory.egresses[0]
    assert not output.silent

    qtbot.waitUntil(lambda: len(output.written) == 8000, timeout=2000)
    assert output.written == b"\x01" * 4000 + b"\x02" * 4000
    output.play_all()
    qtbot.waitUntil(lambda: "vacio" in events, timeout=2000)
    assert events == [True, False, "vacio"]
    assert len(factory.egresses) == 1


def test_new_stalled_turn_emits_nothing(qtbot: QtBot) -> None:
    factory = FakeEgressFactory()
    player = Player(factory)
    events = _note(player)

    player.new_turn()
    qtbot.wait(60)
    assert events == []
    assert not player.speaking()
    assert factory.egresses == []


IRREGULAR_CHUNKS = (960, 700, 1300, 1, 2, 4097, 333)


def _by_chunks(pcm: bytes, sizes: Iterable[int], bytes_per_frame: int) -> list[bytes]:
    chunks = []
    rest = pcm
    for how_many in itertools.cycle(sizes):
        if not rest:
            break
        cut = how_many * bytes_per_frame
        chunks.append(rest[:cut])
        rest = rest[cut:]
    return chunks


def _convert_by_chunks(chunks: Iterable[bytes], frequency: int, channels: int, fmt: str):
    converter = _Converter(frequency, channels, fmt)
    parts = [converter.feed(chunk) for chunk in chunks]
    parts.append(converter.finish())
    return b"".join(parts)


def test_a_48k_chunked_conversion_is_byte_by_byte_like_whole_buffer() -> None:
    values = _seno(440, 48000, 3.0)
    stereo = [v * 0.5 for v in values for _ in range(2)]
    pcm = _float32(stereo)
    chunks = _by_chunks(pcm, IRREGULAR_CHUNKS, 4 * 2)

    assert sum(len(t) for t in chunks) == len(pcm)
    assert len(chunks) > 20
    assert _convert_by_chunks(chunks, 48000, 2, "float32") == a_16k_mono(pcm, 48000, 2, "float32")


def test_a_44100_chunked_conversion_also_yields_identical_result() -> None:
    values = _seno(440, 44100, 3.0)
    stereo = [v * 0.5 for v in values for _ in range(2)]
    pcm = _float32(stereo)
    chunks = _by_chunks(pcm, IRREGULAR_CHUNKS, 4 * 2)
    whole = a_16k_mono(pcm, 44100, 2, "float32")

    by_chunks = _convert_by_chunks(chunks, 44100, 2, "float32")

    assert len(by_chunks) == len(whole)
    assert by_chunks == whole


def test_a_chunk_that_cuts_a_sample_in_half_does_not_lose_bytes() -> None:
    values = _seno(440, 48000, 0.5)
    stereo = [v * 0.5 for v in values for _ in range(2)]
    pcm = _float32(stereo)
    chunks = [pcm[i : i + 101] for i in range(0, len(pcm), 101)]

    assert _convert_by_chunks(chunks, 48000, 2, "float32") == a_16k_mono(pcm, 48000, 2, "float32")


@pytest.mark.parametrize(
    ("frequency", "channels", "fmt", "width"),
    [
        (16000, 1, "int16", 2),
        (16000, 2, "int16", 4),
        (32000, 1, "int32", 4),
        (22050, 1, "uint8", 1),
        (44100, 2, "int16", 4),
    ],
)
def test_the_other_capture_formats_also_output_identically(frequency: int, channels: int, fmt: str, width: int) -> None:
    raw_value = bytes((i * 37 + 11) % 256 for i in range(frequency * width // 4))
    chunks = [raw_value[i : i + 97] for i in range(0, len(raw_value), 97)]

    assert _convert_by_chunks(chunks, frequency, channels, fmt) == a_16k_mono(raw_value, frequency, channels, fmt)


def test_the_converter_handles_any_chunk_distribution_and_any_format() -> None:
    chance = random.Random(7)
    cases = (
        (48000, 2, "float32"),
        (44100, 2, "float32"),
        (44100, 1, "int16"),
        (22050, 2, "uint8"),
        (32000, 1, "int32"),
        (16000, 2, "int16"),
        (16000, 1, "int16"),
        (96000, 2, "int16"),
        (11025, 1, "float32"),
        (8000, 1, "int16"),
    )
    for frequency, channels, fmt in cases:
        for _ in range(25):
            raw_value = bytes(chance.randrange(256) for _ in range(chance.randint(0, 6000)))
            chunks, rest = [], raw_value
            while rest:
                cut = chance.randint(1, 97)
                chunks.append(rest[:cut])
                rest = rest[cut:]

            assert _convert_by_chunks(chunks, frequency, channels, fmt) == a_16k_mono(
                raw_value, frequency, channels, fmt
            ), f"{frequency} Hz x{channels} {fmt}, {len(raw_value)} bytes"


def test_a_format_the_converter_doesn_t_know_is_denied_when_building_it() -> None:
    with pytest.raises(ValueError, match="no soportado"):
        _Converter(48000, 2, "float64")


def test_the_read_out_concatenated_into_a_16k_mono_audio(qtbot: QtBot) -> None:
    chunks = [b"\x01\x02" * 800, b"\x03\x04" * 800]
    entry = FalseEntry(chunks)
    recorder = Recorder(FakeInputFactory(entry))

    recorder.begin()
    qtbot.waitUntil(lambda: entry.read_items == 2, timeout=2000)
    audio = recorder.halt()

    assert entry.started == 1
    assert entry.stops == 1
    assert audio == Audio(b"".join(chunks), 16000, 1)


def test_stop_collects_what_remained_in_the_buffer(qtbot: QtBot) -> None:
    entry = FalseEntry([b"\x01" * 100, b"\x02" * 100])
    recorder = Recorder(FakeInputFactory(entry))

    recorder.begin()
    qtbot.waitUntil(lambda: entry.read_items == 1, timeout=2000)
    audio = recorder.halt()

    assert audio.pcm == b"\x01" * 100 + b"\x02" * 100


def test_starting_twice_does_not_reopen_the_font(qtbot: QtBot) -> None:
    entry = FalseEntry(filler=b"\x00\x00")
    recorder = Recorder(FakeInputFactory(entry))

    recorder.begin()
    recorder.begin()

    assert entry.started == 1
    recorder.halt()


def test_stop_twice_returns_same_without_touching_source(qtbot: QtBot) -> None:
    chunk = b"\x01\x02" * 100
    entry = FalseEntry([chunk])
    recorder = Recorder(FakeInputFactory(entry))

    recorder.begin()
    qtbot.waitUntil(lambda: entry.read_items == 1, timeout=2000)
    first = recorder.halt()

    assert first == Audio(chunk, 16000, 1)
    assert recorder.halt() == first
    assert entry.stops == 1


def test_the_level_is_the_rms_of_the_last_chunk(qtbot: QtBot) -> None:
    entry = FalseEntry(filler=_int16([1000] * 320))
    recorder = Recorder(FakeInputFactory(entry))
    levels: list[float] = []
    recorder.level.connect(levels.append)

    recorder.begin()
    qtbot.waitUntil(lambda: any(n > 0 for n in levels), timeout=2000)
    recorder.halt()

    assert max(levels) == pytest.approx(1000 / 32767, rel=0.01)


def test_the_level_looks_only_at_the_last_chunk_and_falls_with_silence(qtbot: QtBot) -> None:
    entry = FalseEntry([_int16([8000] * 800)] * 5, filler=_int16([0] * 800))
    recorder = Recorder(FakeInputFactory(entry))
    levels: list[float] = []
    recorder.level.connect(levels.append)

    recorder.begin()
    qtbot.waitUntil(lambda: len(levels) >= 5, timeout=2000)
    recorder.halt()

    assert max(levels) == pytest.approx(8000 / 32767, rel=0.01)
    assert levels[-1] == 0.0


def test_without_readings_level_also_falls_to_zero(qtbot: QtBot) -> None:
    entry = FalseEntry([_int16([8000] * 800)] * 5)
    recorder = Recorder(FakeInputFactory(entry))
    levels: list[float] = []
    recorder.level.connect(levels.append)

    recorder.begin()
    qtbot.waitUntil(lambda: len(levels) >= 5, timeout=2000)
    recorder.halt()

    assert max(levels) == pytest.approx(8000 / 32767, rel=0.01)
    assert levels[-1] == 0.0


def test_the_limit_truncates_alone_and_stop_returns_recorded_content(qtbot: QtBot) -> None:
    chunk = b"\x01\x02" * 800
    entry = FalseEntry([chunk])
    recorder = Recorder(FakeInputFactory(entry), limit_s=0.1)

    with qtbot.waitSignal(recorder.limit, timeout=2000):
        recorder.begin()

    assert entry.stops == 1
    assert recorder.halt() == Audio(chunk, 16000, 1)
    assert entry.stops == 1


def test_limit_cuts_at_the_given_seconds(qtbot: QtBot) -> None:
    entry = FalseEntry(filler=b"\x00\x00")
    recorder = Recorder(FakeInputFactory(entry), limit_s=0.3)
    firings: list[int] = []
    recorder.limit.connect(lambda: firings.append(1))

    assert recorder._limit_clock.interval() == 300

    begun = time.perf_counter()
    recorder.begin()
    qtbot.wait(150)
    assert firings == []

    with qtbot.waitSignal(recorder.limit, timeout=2000):
        pass
    delayed = time.perf_counter() - begun
    recorder.halt()

    assert 0.285 <= delayed < 0.55


def test_no_microphone_is_not_available(qtbot: QtBot) -> None:
    recorder = Recorder(FakeInputFactory(names=[]))

    assert not recorder.available()
    assert recorder.unavailable_reason() == NO_MICROPHONE


def test_the_configured_microphone_that_does_not_exist_does_not_fall_to_default(qtbot: QtBot) -> None:
    factory = FakeInputFactory(names=["Micrófono (Realtek)", "Webcam C920"])
    recorder = Recorder(factory, microphone="Yeti")

    assert not recorder.available()
    reason = recorder.unavailable_reason()
    assert "Yeti" in reason
    assert "Micrófono (Realtek)" in reason
    assert factory.requested_items == []


def test_the_configured_microphone_that_exists_is_the_requested_one(qtbot: QtBot) -> None:
    factory = FakeInputFactory(names=["Micrófono (Realtek)", "Yeti"])
    recorder = Recorder(factory, microphone="Yeti")

    assert recorder.available()
    assert recorder.unavailable_reason() == ""
    assert factory.requested_items == ["Yeti"]


def test_device_that_does_not_open_is_also_unavailable(qtbot: QtBot) -> None:
    recorder = Recorder(FakeInputFactory(names=["Yeti"], creates=False))

    assert not recorder.available()
    assert recorder.unavailable_reason() != ""


def test_the_microphone_that_disappears_stops_being_available(qtbot: QtBot) -> None:
    factory = FakeInputFactory()
    recorder = Recorder(factory)
    assert recorder.available()

    factory.set_names([])

    assert not recorder.available()
    assert recorder.unavailable_reason() == NO_MICROPHONE


def test_starting_without_microphone_notifies_by_failure(qtbot: QtBot) -> None:
    recorder = Recorder(FakeInputFactory(names=[]))

    with qtbot.waitSignal(recorder.failure, timeout=2000) as wait_time:
        recorder.begin()

    assert wait_time.args == [NO_MICROPHONE]
    assert recorder.halt() == Audio(b"", 16000, 1)


def test_a_failed_startup_does_not_return_the_previous_clip(qtbot: QtBot) -> None:
    chunk = b"\x01\x02" * 800
    entry = FalseEntry([chunk])
    factory = FakeInputFactory(entry)
    recorder = Recorder(factory)

    recorder.begin()
    qtbot.waitUntil(lambda: entry.read_items == 1, timeout=2000)
    assert recorder.halt() == Audio(chunk, 16000, 1)

    factory.set_names([])
    with qtbot.waitSignal(recorder.failure, timeout=2000):
        recorder.begin()

    assert recorder.halt() == Audio(b"", 16000, 1)


def test_the_source_failure_is_notified_and_cut(qtbot: QtBot) -> None:
    entry = FalseEntry([b"\x00\x00" * 10])
    entry.error = "Se perdió la señal del micrófono."
    recorder = Recorder(FakeInputFactory(entry))

    with qtbot.waitSignal(recorder.failure, timeout=2000) as wait_time:
        recorder.begin()

    assert wait_time.args == ["Se perdió la señal del micrófono."]
    assert entry.stops == 1


def test_after_failure_broken_source_is_not_reused(qtbot: QtBot) -> None:
    entry = FalseEntry(filler=b"\x00\x00")
    entry.error = "El micrófono dejó de responder."
    factory = FakeInputFactory(entry)
    recorder = Recorder(factory)

    with qtbot.waitSignal(recorder.failure, timeout=2000):
        recorder.begin()
    entry.error = ""

    assert recorder.available()
    assert factory.requested_items == ["", ""]


def test_an_input_to_48k_stereo_is_converted_when_stopped(qtbot: QtBot) -> None:
    values = _seno(440, 48000, 0.25)
    stereo = [v * 0.5 for v in values for _ in range(2)]
    entry = FalseEntry([_float32(stereo)], fmt=(48000, 2, "float32"))
    recorder = Recorder(FakeInputFactory(entry))

    recorder.begin()
    qtbot.waitUntil(lambda: entry.read_items == 1, timeout=2000)
    audio = recorder.halt()

    assert audio.frequency == 16000
    assert audio.channels == 1
    assert audio.duration_s == pytest.approx(0.25, rel=0.01)
    assert _hz_per_crosses(audio.pcm, 16000) == pytest.approx(440, rel=0.02)


def test_stop_does_not_convert_anything_and_returns_to_instant(qtbot: QtBot) -> None:
    entry = FalseEntry(fmt=(48000, 2, "float32"))
    recorder = Recorder(FakeInputFactory(entry))
    recorder.begin()
    chunk = _float32([0.25] * (960 * 2))
    converter = recorder._converter
    assert converter is not None
    for _ in range(3000):
        recorder._chunks.append(converter.feed(chunk))

    begun = time.perf_counter()
    audio = recorder.halt()
    delayed = time.perf_counter() - begun

    assert audio.duration_s == pytest.approx(60.0, rel=0.01)
    assert delayed < 0.05


def test_an_unknown_capture_format_that_cannot_be_converted_notifies_at_start(
    qtbot: QtBot,
) -> None:
    entry = FalseEntry(filler=b"\x00" * 8, fmt=(48000, 2, "float64"))
    recorder = Recorder(FakeInputFactory(entry))
    reasons: list[str] = []
    recorder.failure.connect(reasons.append)

    recorder.begin()

    assert len(reasons) == 1
    assert "float64" in reasons[0]
    assert recorder.halt() == Audio(b"", 16000, 1)
    assert entry.started == 0


def test_stop_without_having_started_returns_empty_audio(qtbot: QtBot) -> None:
    recorder = Recorder(FakeInputFactory())
    assert recorder.halt() == Audio(b"", 16000, 1)


def test_close_releases_the_microphone_and_stops_the_clocks(qtbot: QtBot) -> None:
    entry = FalseEntry(filler=b"\x01\x02" * 50)
    recorder = Recorder(FakeInputFactory(entry))
    levels: list[float] = []
    recorder.level.connect(levels.append)

    recorder.begin()
    qtbot.waitUntil(lambda: entry.read_items >= 2, timeout=2000)
    recorder.close()

    assert entry.stops == 1
    read_items = entry.read_items
    levels.clear()
    qtbot.wait(120)
    assert entry.read_items == read_items
    assert levels == []
