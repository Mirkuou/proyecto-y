"""Lectura con las voces de Windows."""

import io
import wave
from typing import Any

from proyecto_y.voice.engines import (
    AudioChunk,
    EngineUnavailable,
    VoiceError,
    WordMark,
    load,
)


def _close_if_can(resource: Any) -> None:
    close = getattr(resource, "close", None)
    if close is not None:
        close()


class WindowsTts:
    id = "windows"
    is_remote = False

    def __init__(self, voice: str) -> None:
        self.id = f"windows:{voice}"
        synthesis = load("winrt.windows.media.speechsynthesis")
        self._streams = load("winrt.windows.storage.streams")
        self._core = load("winrt.windows.media.core")
        voices = list(synthesis.SpeechSynthesizer.all_voices)
        chosen = next((one for one in voices if one.display_name == voice), None)
        if chosen is None:
            names = ", ".join(one.display_name for one in voices) or "ninguna"
            raise EngineUnavailable(f"Windows no tiene la voz {voice!r}; las instaladas son: {names}")
        self._synthesizer: Any = synthesis.SpeechSynthesizer()
        self._synthesizer.voice = chosen

    def speak(self, sentence: str) -> AudioChunk:
        stream: Any = None
        entry: Any = None
        try:
            try:
                self._synthesizer.options.include_word_boundary_metadata = True
                stream = self._synthesizer.synthesize_text_to_stream_async(sentence).get()
                entry = stream.get_input_stream_at(0)
                full = entry.read_async(
                    self._streams.Buffer(stream.size),
                    stream.size,
                    self._streams.InputStreamOptions.NONE,
                ).get()
                complete = full.length == stream.size
                data = bytes(full)
                marks = self._marks(stream)
            finally:
                try:
                    _close_if_can(entry)
                finally:
                    _close_if_can(stream)
        except Exception as error:
            raise VoiceError(f"Windows: {error}") from error
        if not complete:
            raise VoiceError("Windows: lectura incompleta del audio")
        try:
            with wave.open(io.BytesIO(data)) as file:
                frequency = file.getframerate()
                pcm = file.readframes(file.getnframes())
        except wave.Error as error:
            raise VoiceError(f"Windows: el audio devuelto no es un WAV legible ({error})") from error
        return AudioChunk(pcm=pcm, frequency=frequency, marks=marks)

    def _marks(self, stream: Any) -> tuple[WordMark, ...]:
        return tuple(
            WordMark(
                cue.text,
                cue.start_time.total_seconds(),
                (cue.start_time + cue.duration).total_seconds(),
            )
            for hint in stream.timed_metadata_tracks
            for cue in (self._core.SpeechCue._from(raw) for raw in hint.cues)
        )

    def close(self) -> None:
        synthesizer = self._synthesizer
        self._synthesizer = None
        if synthesizer is not None and hasattr(synthesizer, "close"):
            synthesizer.close()
