from pathlib import Path
from typing import Any

from proyecto_y.voice.config import PIPER_VOICES
from proyecto_y.voice.engines import AudioChunk, EngineUnavailable, VoiceError, load
from proyecto_y.voice.models import missing_between, piper_files


class PiperLocal:
    id = "piper"
    is_remote = False

    def __init__(self, voice: str, root: Path) -> None:
        if voice not in PIPER_VOICES:
            raise VoiceError(f"voz de Piper desconocida: {voice!r}; las que hay son {', '.join(PIPER_VOICES)}")
        self.id = f"piper:{voice}"
        missing = missing_between(piper_files(voice), root)
        if missing:
            raise EngineUnavailable(
                f"falta la voz de Piper {voice} en disco ({len(missing)} ficheros)", missing=missing
            )
        piper = load("piper")
        try:
            self._loaded_voice: Any = piper.PiperVoice.load(str(root / "piper" / f"{voice}.onnx"))
            self._frequency = int(self._loaded_voice.config.sample_rate)
        except Exception as error:
            raise VoiceError(f"Piper: {error}") from error

    def speak(self, sentence: str) -> AudioChunk:
        pcm = bytearray()
        frequencies: set[int] = set()
        try:
            for chunk in self._loaded_voice.synthesize(sentence):
                pcm += chunk.audio_int_16_bytes
                frequencies.add(int(chunk.sample_rate))
        except Exception as error:
            raise VoiceError(f"Piper: {error}") from error
        if len(frequencies) > 1:
            raise VoiceError("Piper: trozos con frecuencias distintas")
        frequency = frequencies.pop() if frequencies else self._frequency
        return AudioChunk(pcm=bytes(pcm), frequency=frequency, marks=())

    def close(self) -> None:
        self._loaded_voice = None
