"""Dictado local con Whisper."""

import os
import re
import unicodedata
from pathlib import Path
from typing import Any

from proyecto_y.voice.config import WHISPER_MODELS
from proyecto_y.voice.engines import (
    SILENCE_THRESHOLD,
    STT_FREQUENCY,
    Audio,
    EngineUnavailable,
    Transcription,
    VoiceError,
    load,
)
from proyecto_y.voice.models import missing_between, whisper_files

EXPECTED_FREQUENCY = STT_FREQUENCY

HALLUCINATIONS = (
    "subtitulos realizados por la comunidad de amara org",
    "subtitulos por la comunidad de amara org",
    "gracias por ver el video",
    "gracias por ver",
    "suscribete al canal",
    "no olvides suscribirte",
    "musica",
    "aplausos",
)

_NOTES = "♪♫♬"


def _normalize(text: str) -> str:
    flat = unicodedata.normalize("NFKD", text.lower())
    flat = "".join(letter for letter in flat if not unicodedata.combining(letter))
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", flat)).strip()


def is_hallucination(text: str) -> bool:
    clean_text = text.strip()
    if not clean_text:
        return False
    if all(character in _NOTES or character.isspace() for character in clean_text):
        return True
    return _normalize(clean_text) in HALLUCINATIONS


class WhisperLocal:
    id = "whisper"
    is_remote = False

    def __init__(self, model: str, root: Path) -> None:
        if model not in WHISPER_MODELS:
            raise VoiceError(f"modelo de Whisper desconocido: {model!r}; los que hay son {', '.join(WHISPER_MODELS)}")
        self.id = f"whisper:{model}"
        missing = missing_between(whisper_files(model), root)
        if missing:
            raise EngineUnavailable(
                f"falta el modelo whisper {model} en disco ({len(missing)} ficheros)",
                missing=missing,
            )
        # Antes de importar la librería, para que no use la red.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        whisper = load("faster_whisper")
        self._numpy = load("numpy")
        try:
            self._model: Any = whisper.WhisperModel(
                str(root / f"whisper-{model}"),
                device="cpu",
                compute_type="int8",
                cpu_threads=os.cpu_count() or 4,
            )
        except Exception as error:
            raise VoiceError(f"Whisper: {error}") from error

    def transcribe(self, audio: Audio) -> Transcription:
        if audio.frequency != EXPECTED_FREQUENCY or audio.channels != 1:
            raise VoiceError(
                f"Whisper: espera {EXPECTED_FREQUENCY // 1000} kHz mono; llegó {audio.frequency} Hz x {audio.channels}"
            )
        duration = audio.duration_s
        if audio.rms() < SILENCE_THRESHOLD:
            return Transcription("", duration)
        try:
            segments, _info = self._model.transcribe(
                self._samples(audio),
                language="es",
                beam_size=5,
                condition_on_previous_text=False,
                vad_filter=True,
            )
            text = " ".join(segment.text.strip() for segment in segments)
        except Exception as error:
            raise VoiceError(f"Whisper: {error}") from error
        if is_hallucination(text):
            return Transcription("", duration)
        return Transcription(text, duration)

    def _samples(self, audio: Audio) -> Any:
        raw_value = audio.pcm[: len(audio.pcm) - len(audio.pcm) % 2]
        whole_ones = self._numpy.frombuffer(raw_value, dtype=self._numpy.int16)
        return whole_ones.astype(self._numpy.float32) / 32768

    def close(self) -> None:
        self._model = None
