"""Graba del micrófono y reproduce la voz."""

from __future__ import annotations

import array
from collections import deque
from collections.abc import Sequence
from typing import Protocol

from PySide6.QtCore import QIODevice, QObject, QTimer, Signal
from PySide6.QtMultimedia import (
    QAudioDevice,
    QAudioFormat,
    QAudioSink,
    QAudioSource,
    QMediaDevices,
    QtAudio,
)

from proyecto_y.events.text import neutralize
from proyecto_y.voice.engines import (
    STT_FREQUENCY,
    Audio,
    AudioChunk,
    VoiceError,
    WordMark,
)

FREQUENCY = STT_FREQUENCY

BYTES_PER_SAMPLE = 2
MAX_INT_16 = 32767
US_PER_SECOND = 1_000_000

UINT_8_FORMAT = "uint8"
INT_16_FORMAT = "int16"
INT_32_FORMAT = "int32"
FLOAT_32_FORMAT = "float32"

WRITE_INTERVAL_MS = 20

READ_INTERVAL_MS = 20
LEVEL_INTERVAL_MS = 50
SECONDS_LIMIT = 60.0

INPUT_BUFFER_US = 100_000

DEVICE_NAME_LIMIT = 200

NO_MICROPHONE = "No hay ningún micrófono disponible."
NO_LOUDSPEAKER = "No hay ningún altavoz disponible."


def a_16k_mono(pcm: bytes, frequency: int, channels: int, fmt: str) -> bytes:
    if not pcm or frequency <= 0 or channels <= 0:
        return b""
    if frequency == FREQUENCY and channels == 1 and fmt == INT_16_FORMAT:
        return pcm[: len(pcm) - len(pcm) % BYTES_PER_SAMPLE]
    samples = _mix(_a_int16(pcm, fmt), channels)
    return array.array("h", _resample(samples, frequency)).tobytes()


def _a_int16(pcm: bytes, fmt: str) -> list[int]:
    if fmt == FLOAT_32_FORMAT:
        raw_value = array.array("f")
        raw_value.frombytes(pcm[: len(pcm) - len(pcm) % raw_value.itemsize])
        return [int(max(-1.0, min(1.0, v)) * MAX_INT_16) for v in raw_value]
    if fmt == INT_16_FORMAT:
        whole_ones = array.array("h")
        whole_ones.frombytes(pcm[: len(pcm) - len(pcm) % whole_ones.itemsize])
        return list(whole_ones)
    if fmt == INT_32_FORMAT:
        lengths = array.array("i")
        lengths.frombytes(pcm[: len(pcm) - len(pcm) % lengths.itemsize])
        return [v >> 16 for v in lengths]
    if fmt == UINT_8_FORMAT:
        return [(v - 128) * 256 for v in pcm]
    raise ValueError(f"formato de captura no soportado: {fmt}")


def _mix(samples: list[int], channels: int) -> list[int]:
    if channels == 1:
        return samples
    n = len(samples) // channels
    return [sum(samples[i * channels : (i + 1) * channels]) // channels for i in range(n)]


def _resample(samples: list[int], frequency: int) -> list[int]:
    if frequency == FREQUENCY or not samples:
        return samples
    if frequency % FREQUENCY == 0:
        factor = frequency // FREQUENCY
        n = len(samples) // factor
        return [sum(samples[i * factor : (i + 1) * factor]) // factor for i in range(n)]
    last = len(samples) - 1
    output: list[int] = []
    for i in range(int(len(samples) * FREQUENCY / frequency)):
        position = i * frequency / FREQUENCY
        left_side = int(position)
        if left_side >= last:
            output.append(samples[last])
            continue
        weight = position - left_side
        output.append(int(samples[left_side] + (samples[left_side + 1] - samples[left_side]) * weight))
    return output


_SAMPLE_BYTES = {
    UINT_8_FORMAT: 1,
    INT_16_FORMAT: 2,
    INT_32_FORMAT: 4,
    FLOAT_32_FORMAT: 4,
}


class _Converter:
    def __init__(self, frequency: int, channels: int, fmt: str) -> None:
        if fmt not in _SAMPLE_BYTES:
            raise ValueError(f"formato de captura no soportado: {fmt}")
        if frequency <= 0 or channels <= 0:
            raise ValueError(f"formato de captura sin sentido: {frequency} Hz x {channels}")
        self._frequency = frequency
        self._channels = channels
        self._fmt = fmt
        self._width = _SAMPLE_BYTES[fmt]
        self._direct = frequency == FREQUENCY and channels == 1 and fmt == INT_16_FORMAT
        self._spare_bytes = b""
        self._spare_channel: list[int] = []
        self._spare_window: list[int] = []
        self._pending_ones: list[int] = []
        self._base = 0
        self._emitted = 0
        self._mono = 0
        self._last = 0

    def feed(self, pcm: bytes) -> bytes:
        data = self._spare_bytes + pcm
        cut = len(data) - len(data) % self._width
        self._spare_bytes = data[cut:]
        if self._direct:
            return data[:cut]
        raw_items = self._spare_channel + _a_int16(data[:cut], self._fmt)
        mono = _mix(raw_items, self._channels)
        left_over = len(raw_items) - len(mono) * self._channels
        self._spare_channel = raw_items[len(raw_items) - left_over :] if left_over else []
        return array.array("h", self._resample(mono)).tobytes()

    def finish(self) -> bytes:
        if self._direct or self._frequency == FREQUENCY:
            return b""
        if self._frequency % FREQUENCY == 0:
            return b""
        target = int(self._mono * FREQUENCY / self._frequency)
        if self._emitted >= target:
            return b""
        queue = [self._last] * (target - self._emitted)
        self._emitted = target
        return array.array("h", queue).tobytes()

    def _resample(self, mono: list[int]) -> list[int]:
        if self._frequency == FREQUENCY:
            self._emitted += len(mono)
            return mono
        if self._frequency % FREQUENCY == 0:
            factor = self._frequency // FREQUENCY
            window = self._spare_window + mono
            n = len(window) // factor
            self._spare_window = window[n * factor :]
            self._emitted += n
            return [sum(window[i * factor : (i + 1) * factor]) // factor for i in range(n)]
        return self._interpolate(mono)

    def _interpolate(self, mono: list[int]) -> list[int]:
        if mono:
            self._last = mono[-1]
        self._pending_ones.extend(mono)
        self._mono += len(mono)
        limit = int(self._mono * FREQUENCY / self._frequency)
        output: list[int] = []
        while self._emitted < limit:
            position = self._emitted * self._frequency / FREQUENCY
            left_side = int(position) - self._base
            if left_side + 1 >= len(self._pending_ones):
                break
            weight = position - int(position)
            current = self._pending_ones[left_side]
            following = self._pending_ones[left_side + 1]
            output.append(int(current + (following - current) * weight))
            self._emitted += 1
        extra = min(int(self._emitted * self._frequency / FREQUENCY) - self._base, len(self._pending_ones))
        if extra > 0:
            del self._pending_ones[:extra]
            self._base += extra
        return output


def microphone_reason(name: str, names: Sequence[str]) -> str:
    if name and name not in names:
        visible = neutralize(name, DEVICE_NAME_LIMIT)
        if not names:
            return f"Micrófono «{visible}» no encontrado; no hay ninguno conectado."
        items = ", ".join(neutralize(one, DEVICE_NAME_LIMIT) for one in names)
        return f"Micrófono «{visible}» no encontrado; hay: {items}"
    if not names:
        return NO_MICROPHONE
    return ""


def buffer_bytes(fmt: QAudioFormat) -> int:
    return int(fmt.bytesForDuration(INPUT_BUFFER_US))


class Output(Protocol):
    def write(self, pcm: bytes) -> int: ...

    def free_bytes(self) -> int: ...

    def played_us(self) -> int: ...

    def silence(self) -> None: ...

    @property
    def is_finished(self) -> bool: ...


class OutputFactory(Protocol):
    def create(self, frequency: int) -> Output: ...


class _QtOutput:
    def __init__(self, device: QAudioDevice, frequency: int) -> None:
        if device.isNull():
            raise VoiceError(NO_LOUDSPEAKER)
        self._frequency = frequency
        self._sink = QAudioSink(device, _fmt(frequency, 1))
        self._destination: QIODevice | None = self._sink.start()
        self._written_ones = 0

    def write(self, pcm: bytes) -> int:
        if self._destination is None:
            return 0
        written_ones = int(self._destination.write(pcm))
        if written_ones <= 0:
            return 0
        self._written_ones += written_ones
        return written_ones

    def free_bytes(self) -> int:
        return int(self._sink.bytesFree())

    def played_us(self) -> int:
        return int(self._sink.processedUSecs())

    def silence(self) -> None:
        self._sink.stop()
        self._destination = None

    @property
    def is_finished(self) -> bool:
        if self._written_ones == 0:
            return False
        if self._sink.state() is QtAudio.State.StoppedState:
            return True
        return self._sink.processedUSecs() >= self._written_us

    @property
    def _written_us(self) -> int:
        return self._written_ones * US_PER_SECOND // (BYTES_PER_SAMPLE * self._frequency)


class _QtOutputFactory:
    def create(self, frequency: int) -> Output:
        return _QtOutput(QMediaDevices.defaultAudioOutput(), frequency)


class Player(QObject):
    word = Signal(object)

    empty = Signal()
    failure = Signal(str)

    speaking_changed = Signal(bool)

    def __init__(self, factory: OutputFactory | None = None, *, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._factory: OutputFactory = _QtOutputFactory() if factory is None else factory
        self._queue: deque[AudioChunk] = deque()
        self._marks: deque[tuple[int, WordMark]] = deque()
        self._output: Output | None = None
        self._frequency = 0
        self._pending = b""
        self._written_ones = 0
        self._conv: int | None = None
        self._notified_failure = False
        self._speaking_notified = False
        self._clock = QTimer(self)
        self._clock.setInterval(WRITE_INTERVAL_MS)
        self._clock.timeout.connect(self._round)

    def enqueue(self, conv_id: int, chunk: AudioChunk) -> None:
        if self._conv is not None and conv_id != self._conv:
            self.silence()
        self._conv = conv_id
        if not chunk.pcm:
            if not self.speaking():
                self.empty.emit()
            return
        self._queue.append(chunk)
        if not self._clock.isActive():
            self._clock.start()

    def new_turn(self) -> None:
        self._notified_failure = False

    def silence(self) -> None:
        self._clock.stop()
        self._queue.clear()
        self._marks.clear()
        self._pending = b""
        self._written_ones = 0
        self._frequency = 0
        self._notified_failure = False
        output, self._output = self._output, None
        if output is not None:
            output.silence()
        self._notify_speaking(False)

    def speaking(self) -> bool:
        return self._clock.isActive()

    def _round(self) -> None:
        self._check_marks()
        self._write()
        self._check_end()

    def _write(self) -> None:
        output = self._output_for_next()
        if output is None:
            return
        free_ones = output.free_bytes()
        while free_ones > 0:
            if not self._pending:
                if not self._queue or self._queue[0].frequency != self._frequency:
                    return
                self._take_from_queue()
            written_ones = output.write(self._pending[: min(free_ones, len(self._pending))])
            if written_ones <= 0:
                return
            self._pending = self._pending[written_ones:]
            self._written_ones += written_ones
            free_ones -= written_ones
            self._notify_speaking(True)

    def _output_for_next(self) -> Output | None:
        if self._pending:
            return self._output
        if not self._queue:
            return None
        frequency = self._queue[0].frequency
        previous = self._output
        if previous is not None and frequency == self._frequency:
            return previous
        if previous is not None:
            if not previous.is_finished:
                return None
            self._drain_marks()
            previous.silence()
        try:
            self._output = self._factory.create(frequency)
        except VoiceError as error:
            self._on_fail(error.reason)
            return None
        self._frequency = frequency
        self._written_ones = 0
        self._notified_failure = False
        return self._output

    def _take_from_queue(self) -> None:
        chunk = self._queue.popleft()
        self._pending = chunk.pcm
        base = self._written_ones * US_PER_SECOND // (BYTES_PER_SAMPLE * self._frequency)
        for mark in chunk.marks:
            self._marks.append((base + int(mark.start_s * US_PER_SECOND), mark))

    def _check_marks(self) -> None:
        output = self._output
        if output is None:
            return
        sounded = output.played_us()
        while self._marks and self._marks[0][0] <= sounded:
            self.word.emit(self._marks.popleft()[1])

    def _check_end(self) -> None:
        output = self._output
        if output is None or self._queue or self._pending or not output.is_finished:
            return
        self._clock.stop()
        self._notify_speaking(False)
        self._drain_marks()
        self.empty.emit()

    def _drain_marks(self) -> None:
        while self._marks:
            self.word.emit(self._marks.popleft()[1])

    def _notify_speaking(self, value: bool) -> None:
        if value == self._speaking_notified:
            return
        self._speaking_notified = value
        self.speaking_changed.emit(value)

    def _on_fail(self, reason: str) -> None:
        was_notified = self._notified_failure
        self.silence()
        self._notified_failure = True
        if not was_notified:
            self.failure.emit(reason)


class Entry(Protocol):
    def begin(self) -> None: ...

    def read(self) -> bytes: ...

    def halt(self) -> None: ...

    def fmt(self) -> tuple[int, int, str]: ...

    def error_state(self) -> str: ...


class InputFactory(Protocol):
    def create(self, name: str) -> Entry | None: ...

    def names(self) -> list[str]: ...


def _fmt(frequency: int, channels: int) -> QAudioFormat:
    fmt = QAudioFormat()
    fmt.setSampleRate(frequency)
    fmt.setChannelCount(channels)
    fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
    return fmt


_FORMAT_NAMES = {
    QAudioFormat.SampleFormat.UInt8: UINT_8_FORMAT,
    QAudioFormat.SampleFormat.Int16: INT_16_FORMAT,
    QAudioFormat.SampleFormat.Int32: INT_32_FORMAT,
    QAudioFormat.SampleFormat.Float: FLOAT_32_FORMAT,
}

_INPUT_ERRORS: dict[QtAudio.Error, str] = {
    QtAudio.Error.OpenError: "No se pudo abrir el micrófono.",
    QtAudio.Error.IOError: "Se perdió la señal del micrófono.",
    QtAudio.Error.FatalError: "El micrófono dejó de responder.",
}


def _capture_format(device: QAudioDevice) -> QAudioFormat:
    requested = _fmt(FREQUENCY, 1)
    if device.isFormatSupported(requested):
        return requested
    preferred = device.preferredFormat()
    if preferred.sampleFormat() in _FORMAT_NAMES:
        return preferred
    in_int_16 = QAudioFormat(preferred)
    in_int_16.setSampleFormat(QAudioFormat.SampleFormat.Int16)
    return in_int_16


class _QtInput:
    def __init__(self, device: QAudioDevice) -> None:
        fmt = _capture_format(device)
        self._source = QAudioSource(device, fmt)
        self._source.setBufferSize(buffer_bytes(fmt))
        self._fmt = (
            fmt.sampleRate(),
            fmt.channelCount(),
            _FORMAT_NAMES.get(fmt.sampleFormat(), INT_16_FORMAT),
        )
        self._origin: QIODevice | None = None

    def begin(self) -> None:
        self._origin = self._source.start()

    def read(self) -> bytes:
        if self._origin is None:
            return b""
        return bytes(self._origin.readAll().data())

    def halt(self) -> None:
        self._source.stop()
        self._origin = None

    def fmt(self) -> tuple[int, int, str]:
        return self._fmt

    def error_state(self) -> str:
        return _INPUT_ERRORS.get(self._source.error(), "")


class _QtInputFactory:
    def names(self) -> list[str]:
        return [d.description() for d in QMediaDevices.audioInputs()]

    def create(self, name: str) -> Entry | None:
        if name:
            chosen = next((d for d in QMediaDevices.audioInputs() if d.description() == name), None)
            if chosen is None:
                return None
        else:
            chosen = QMediaDevices.defaultAudioInput()
        if chosen is None or chosen.isNull():
            return None
        return _QtInput(chosen)


class Recorder(QObject):
    level = Signal(float)

    failure = Signal(str)
    limit = Signal()

    def __init__(
        self,
        factory: InputFactory | None = None,
        *,
        microphone: str = "",
        limit_s: float = SECONDS_LIMIT,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._factory: InputFactory = _QtInputFactory() if factory is None else factory
        self._microphone = microphone
        self._entry: Entry | None = None
        self._names: list[str] = []
        self._reason = ""
        self._chunks: list[bytes] = []
        self._converter: _Converter | None = None
        self._last = b""
        self._recording = False
        self._audio = Audio(b"")
        self._clock = QTimer(self)
        self._clock.setInterval(READ_INTERVAL_MS)
        self._clock.timeout.connect(self._read)
        self._level_clock = QTimer(self)
        self._level_clock.setInterval(LEVEL_INTERVAL_MS)
        self._level_clock.timeout.connect(self._emit_level)
        self._limit_clock = QTimer(self)
        self._limit_clock.setSingleShot(True)
        self._limit_clock.setInterval(int(limit_s * 1000))
        self._limit_clock.timeout.connect(self._on_limit)

    def available(self) -> bool:
        return self._resolve() is not None

    def unavailable_reason(self) -> str:
        self._resolve()
        return self._reason

    def begin(self) -> None:
        if self._recording:
            return
        self._chunks.clear()
        self._last = b""
        self._audio = Audio(b"")
        entry = self._resolve()
        if entry is None:
            self.failure.emit(self._reason)
            return
        try:
            self._converter = _Converter(*entry.fmt())
        except ValueError as error:
            self._reason = str(error)
            self.failure.emit(self._reason)
            return
        self._recording = True
        entry.begin()
        self._clock.start()
        self._level_clock.start()
        self._limit_clock.start()

    def halt(self) -> Audio:
        if not self._recording:
            return self._audio
        self._recording = False
        self._clock.stop()
        self._level_clock.stop()
        self._limit_clock.stop()
        entry = self._entry
        if entry is not None:
            self._read_once(entry)
            entry.halt()
        converter, self._converter = self._converter, None
        if converter is not None:
            self._chunks.append(converter.finish())
        self._audio = Audio(b"".join(self._chunks))
        self._chunks.clear()
        return self._audio

    def close(self) -> None:
        self.halt()
        self._clock.stop()
        self._level_clock.stop()
        self._limit_clock.stop()
        self._converter = None
        self._entry = None
        self._names = []

    def _resolve(self) -> Entry | None:
        names = self._factory.names()
        if self._entry is not None:
            if names == self._names:
                return self._entry
            self._entry = None
        self._names = names
        self._reason = microphone_reason(self._microphone, names)
        if self._reason:
            return None
        entry = self._factory.create(self._microphone)
        if entry is None:
            self._reason = (
                f"No se pudo abrir el micrófono «{self._microphone}»."
                if self._microphone
                else "No se pudo abrir el micrófono por defecto."
            )
            return None
        self._entry = entry
        return entry

    def _read(self) -> None:
        entry = self._entry
        if entry is None:
            return
        self._read_once(entry)
        error = entry.error_state()
        if error:
            self.halt()
            self._entry = None
            self._names = []
            self.failure.emit(error)

    def _read_once(self, entry: Entry) -> None:
        data = entry.read()
        self._last = data
        if data and self._converter is not None:
            self._chunks.append(self._converter.feed(data))

    def _emit_level(self) -> None:
        entry = self._entry
        if not self._last or entry is None:
            self.level.emit(0.0)
            return
        frequency, channels, fmt = entry.fmt()
        chunk = Audio(a_16k_mono(self._last, frequency, channels, fmt))
        self.level.emit(chunk.rms() / MAX_INT_16)

    def _on_limit(self) -> None:
        self.halt()
        self.limit.emit()
