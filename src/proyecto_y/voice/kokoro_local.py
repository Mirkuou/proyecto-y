from pathlib import Path
from typing import Any

from proyecto_y.voice.config import KOKORO_VOICES
from proyecto_y.voice.engines import AudioChunk, EngineUnavailable, VoiceError, load
from proyecto_y.voice.models import kokoro_files, missing_between


class KokoroLocal:
    id = "kokoro"
    is_remote = False

    def __init__(self, voice: str, root: Path) -> None:
        if voice not in KOKORO_VOICES:
            raise VoiceError(f"voz de Kokoro desconocida: {voice!r}; las que hay son {', '.join(KOKORO_VOICES)}")
        self.id = f"kokoro:{voice}"
        self._voice = voice
        missing = missing_between(kokoro_files(), root)
        if missing:
            raise EngineUnavailable(
                f"falta el modelo de Kokoro en disco para la voz {voice} ({len(missing)} ficheros)",
                missing=missing,
            )
        onnxruntime = load("onnxruntime")
        kokoro_onnx = load("kokoro_onnx")
        self._numpy = load("numpy")
        try:
            session = onnxruntime.InferenceSession(
                str(root / "kokoro" / "kokoro-v1.0.onnx"),
                providers=["CPUExecutionProvider"],
            )
            self._kokoro: Any = kokoro_onnx.Kokoro.from_session(session, str(root / "kokoro" / "voices-v1.0.bin"))
        except Exception as error:
            raise VoiceError(f"Kokoro: {error}") from error

    def speak(self, sentence: str) -> AudioChunk:
        try:
            samples, frequency = self._kokoro.create(sentence, voice=self._voice, speed=1.0, lang="es")
            trimmed = self._numpy.clip(samples, -1.0, 1.0)
            pcm = (trimmed * 32767).astype(self._numpy.int16).tobytes()
        except Exception as error:
            raise VoiceError(f"Kokoro: {error}") from error
        return AudioChunk(pcm=pcm, frequency=int(frequency), marks=())

    def close(self) -> None:
        self._kokoro = None
