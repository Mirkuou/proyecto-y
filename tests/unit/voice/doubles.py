import threading
from pathlib import Path

from proyecto_y.voice.config import VoiceConfig
from proyecto_y.voice.engines import (
    Audio,
    AudioChunk,
    SttEngine,
    Transcription,
    TtsEngine,
    VoiceError,
    WordMark,
)

FAKE_FREQUENCY = 22050
FAKE_DURATION_S = 0.1


class FakeTtsEngine:
    def __init__(
        self,
        *,
        is_remote: bool = False,
        cost: float | None = None,
        slow: threading.Event | None = None,
        fail_at: str | None = None,
        frequency: int = FAKE_FREQUENCY,
        marks: tuple[WordMark, ...] | None = None,
        identifier: str = "falso-tts",
    ) -> None:
        self.id = identifier
        self.is_remote = is_remote
        self.cost = cost
        self.slow = slow
        self.fail_at = fail_at
        self.frequency = frequency
        self.marks = marks
        self.sentences: list[str] = []
        self.closings = 0

    def speak(self, sentence: str) -> AudioChunk:
        self.sentences.append(sentence)
        if self.slow is not None:
            self.slow.wait()
        if self.fail_at is not None and self.fail_at in sentence:
            raise VoiceError(f"fallo en {sentence}")
        if self.marks is None:
            words = sentence.split()
            marks = (WordMark(words[0] if words else sentence, 0.0, 0.05),)
        else:
            marks = self.marks
        return AudioChunk(
            pcm=b"\x00\x00" * int(FAKE_DURATION_S * self.frequency),
            frequency=self.frequency,
            marks=marks,
            usd_cost=self.cost,
        )

    def close(self) -> None:
        self.closings += 1


class FakeSttEngine:
    def __init__(
        self,
        *,
        text: str = "hola",
        is_remote: bool = False,
        cost: float | None = None,
        error: str | None = None,
        slow: threading.Event | None = None,
        identifier: str = "falso-stt",
    ) -> None:
        self.id = identifier
        self.is_remote = is_remote
        self.text = text
        self.cost = cost
        self.error = error
        self.slow = slow
        self.audios: list[Audio] = []
        self.closings = 0

    def transcribe(self, audio: Audio) -> Transcription:
        self.audios.append(audio)
        if self.slow is not None:
            self.slow.wait()
        if self.error is not None:
            raise VoiceError(self.error)
        return Transcription(self.text, audio.duration_s, self.cost)

    def close(self) -> None:
        self.closings += 1


class FakeFactory:
    def __init__(
        self,
        *,
        stt: FakeSttEngine | None = None,
        tts: FakeTtsEngine | None = None,
        stt_failure: Exception | None = None,
        tts_failure: Exception | None = None,
        stt_slow: threading.Event | None = None,
        slow_tts: threading.Event | None = None,
    ) -> None:
        self.stt_fake = stt
        self.fake_tts = tts
        self.stt_failure = stt_failure
        self.tts_failure = tts_failure
        self.stt_slow = stt_slow
        self.slow_tts = slow_tts
        self.calls: list[tuple[str, VoiceConfig, Path, Path]] = []
        self.threads: dict[str, str] = {}

    def stt(self, config: VoiceConfig, config_path: Path, root: Path) -> SttEngine | None:
        self.calls.append(("stt", config, config_path, root))
        self.threads["stt"] = threading.current_thread().name
        if self.stt_slow is not None:
            self.stt_slow.wait()
        if self.stt_failure is not None:
            raise self.stt_failure
        return self.stt_fake

    def tts(self, config: VoiceConfig, config_path: Path, root: Path) -> TtsEngine | None:
        self.calls.append(("tts", config, config_path, root))
        self.threads["tts"] = threading.current_thread().name
        if self.slow_tts is not None:
            self.slow_tts.wait()
        if self.tts_failure is not None:
            raise self.tts_failure
        return self.fake_tts


ONLY_LOCAL = """
[[proveedor]]
id            = "local"
tipo          = "ollama"
modelo        = "qwen3.5:9b"
context_limit = 32768
"""

WITH_VOICE = (
    ONLY_LOCAL
    + """
[voz]
"""
)

WITH_VOICE_WITHOUT_MEMORY = WITH_VOICE + "\n[memoria]\nactiva = false\n"

WITH_VOICE_IN_DICTATION = (
    ONLY_LOCAL
    + """
[voz]
modo = "dictado"
"""
)

WITH_REMOTE_VOICE = (
    ONLY_LOCAL
    + """
[voz]
tts = "openai"
"""
)

BROKEN_VOICE = (
    ONLY_LOCAL
    + """
[voz]
stt = "grabadora"
"""
)


def pcm(seconds: float, *, level: int = 4096) -> bytes:
    return level.to_bytes(2, "little", signed=True) * int(seconds * 16000)


def audio(seconds: float = 1.0, *, level: int = 4096) -> Audio:
    return Audio(pcm=pcm(seconds, level=level))
