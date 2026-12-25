"""Lo que debe cumplir un motor de voz."""

import array
import importlib
import math
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

STT_FREQUENCY = 16000


@dataclass(frozen=True, slots=True)
class Audio:
    pcm: bytes
    frequency: int = STT_FREQUENCY
    channels: int = 1

    @property
    def duration_s(self) -> float:
        return len(self.pcm) / (2 * self.channels * self.frequency)

    def rms(self) -> float:
        if len(self.pcm) < 2:
            return 0.0
        samples = array.array("h")
        samples.frombytes(self.pcm[: len(self.pcm) - len(self.pcm) % 2])
        return math.sqrt(sum(m * m for m in samples) / len(samples))


SILENCE_THRESHOLD = 100.0


@dataclass(frozen=True, slots=True)
class Transcription:
    text: str
    duration_s: float
    usd_cost: float | None = None


@dataclass(frozen=True, slots=True)
class WordMark:
    text: str
    start_s: float
    end_s: float


@dataclass(frozen=True, slots=True)
class AudioChunk:
    pcm: bytes
    frequency: int
    marks: tuple[WordMark, ...] = ()
    usd_cost: float | None = None


@dataclass(frozen=True, slots=True)
class ModelFile:
    engine: str
    relative_path: str
    url: str
    sha256: str
    bytes: int


class VoiceError(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class EngineUnavailable(VoiceError):
    def __init__(self, reason: str, *, missing: tuple[ModelFile, ...] = ()) -> None:
        super().__init__(reason)
        self.missing = missing


def load(module_name: str) -> Any:
    try:
        return importlib.import_module(module_name)
    except ImportError as error:
        raise EngineUnavailable(f"instala proyecto_y[voz]: falta {module_name}") from error


@runtime_checkable
class SttEngine(Protocol):
    id: str
    is_remote: bool

    def transcribe(self, audio: Audio) -> Transcription: ...

    def close(self) -> None: ...


@runtime_checkable
class TtsEngine(Protocol):
    id: str
    is_remote: bool

    def speak(self, sentence: str) -> AudioChunk: ...

    def close(self) -> None: ...
