import array
import dataclasses
import json
import math
import sys

import pytest

from proyecto_y.voice.engines import (
    Audio,
    AudioChunk,
    EngineUnavailable,
    ModelFile,
    SttEngine,
    Transcription,
    TtsEngine,
    VoiceError,
    WordMark,
    load,
)


def _seno_int_16(*, width: int, samples: int, frequency: int = 16000, tone_hz: float = 440.0) -> bytes:
    wave = array.array(
        "h",
        (int(width * math.sin(2 * math.pi * tone_hz * i / frequency)) for i in range(samples)),
    )
    return wave.tobytes()


def test_duration_s_of_one_second_of_silence_at_16khz_mono() -> None:
    audio = Audio(pcm=b"\x00\x00" * 16000)
    assert audio.duration_s == 1.0


def test_rms_of_empty_pcm_is_zero() -> None:
    assert Audio(b"", 16000).rms() == 0.0


def test_rms_of_single_loose_byte_is_zero() -> None:
    assert Audio(b"\x01", 16000).rms() == 0.0


def test_rms_truncates_loose_byte_at_end_without_blow_up() -> None:
    pcm = (500).to_bytes(2, "little", signed=True) + b"\xff"
    audio = Audio(pcm=pcm, frequency=16000)
    assert audio.rms() == 500.0


def test_rms_of_sine_gives_amplitude_between_root_of_two() -> None:
    pcm = _seno_int_16(width=1000, samples=16000)
    audio = Audio(pcm=pcm, frequency=16000)
    assert 700.0 < audio.rms() < 710.0


def test_duration_s_considers_frequency_and_channels() -> None:
    pcm = b"\x00\x00\x00\x00" * 48000
    audio = Audio(pcm=pcm, frequency=48000, channels=2)
    assert audio.duration_s == 1.0


_IMMUTABLE_CASES: list[tuple[type, dict[str, object]]] = [
    (Audio, {"pcm": b""}),
    (Transcription, {"text": "hola", "duration_s": 1.0}),
    (WordMark, {"text": "hola", "start_s": 0.0, "end_s": 0.5}),
    (AudioChunk, {"pcm": b"", "frequency": 16000}),
    (
        ModelFile,
        {
            "engine": "whisper",
            "relative_path": "modelo.bin",
            "url": "https://example.invalid/modelo.bin",
            "sha256": "abc123",
            "bytes": 10,
        },
    ),
]


@pytest.mark.parametrize("category, kwargs", _IMMUTABLE_CASES)
def test_data_types_are_frozen_with_slots(category: type, kwargs: dict[str, object]) -> None:
    field_names = tuple(field_name.name for field_name in dataclasses.fields(category))
    assert field_names
    assert category.__slots__ == field_names  # type: ignore[attr-defined]

    instance = category(**kwargs)
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(instance, field_names[0], getattr(instance, field_names[0]))


def test_voice_error_carrys_readable_reason() -> None:
    error = VoiceError("x")
    assert error.reason == "x"
    assert str(error) == "x"


def test_unavailable_engine_inherits_readable_reason() -> None:
    error = EngineUnavailable("falta el modelo")
    assert error.reason == "falta el modelo"


def test_unavailable_engine_carries_missing_files() -> None:
    file = ModelFile(
        engine="whisper",
        relative_path="modelo.bin",
        url="https://example.invalid/modelo.bin",
        sha256="abc123",
        bytes=10,
    )
    error = EngineUnavailable("falta el modelo", missing=(file,))
    assert error.missing == (file,)
    assert "falta el modelo" in str(error)


class _DoubleStt:
    id = "whisper-cpu"
    is_remote = False

    def transcribe(self, audio: Audio) -> Transcription:
        return Transcription(text="", duration_s=audio.duration_s)

    def close(self) -> None:
        pass


class _DoubleTts:
    id = "piper"
    is_remote = False

    def speak(self, sentence: str) -> AudioChunk:
        return AudioChunk(pcm=b"", frequency=16000)

    def close(self) -> None:
        pass


def test_stt_engine_is_runtime_checkable() -> None:
    assert isinstance(_DoubleStt(), SttEngine)


def test_engine_tts_is_runtime_checkable() -> None:
    assert isinstance(_DoubleTts(), TtsEngine)


class _DoubleSttWithoutIsRemote:
    id = "whisper-cpu"

    def transcribe(self, audio: Audio) -> Transcription:
        return Transcription(text="", duration_s=audio.duration_s)

    def close(self) -> None:
        pass


class _DoubleSttWithoutId:
    is_remote = False

    def transcribe(self, audio: Audio) -> Transcription:
        return Transcription(text="", duration_s=audio.duration_s)

    def close(self) -> None:
        pass


class _DoubleSttWithoutClose:
    id = "whisper-cpu"
    is_remote = False

    def transcribe(self, audio: Audio) -> Transcription:
        return Transcription(text="", duration_s=audio.duration_s)


def test_stt_engine_without_is_remote_does_not_follow_protocol() -> None:
    assert not isinstance(_DoubleSttWithoutIsRemote(), SttEngine)


def test_engine_stt_without_id_does_not_follow_protocol() -> None:
    assert not isinstance(_DoubleSttWithoutId(), SttEngine)


def test_stt_engine_without_close_does_not_follow_protocol() -> None:
    assert not isinstance(_DoubleSttWithoutClose(), SttEngine)


class _DoubleTtsWithoutIsRemote:
    id = "piper"

    def speak(self, sentence: str) -> AudioChunk:
        return AudioChunk(pcm=b"", frequency=16000)

    def close(self) -> None:
        pass


class _DoubleTtsWithoutId:
    is_remote = False

    def speak(self, sentence: str) -> AudioChunk:
        return AudioChunk(pcm=b"", frequency=16000)

    def close(self) -> None:
        pass


class _DoubleTtsWithoutClose:
    id = "piper"
    is_remote = False

    def speak(self, sentence: str) -> AudioChunk:
        return AudioChunk(pcm=b"", frequency=16000)


def test_engine_tts_without_be_remote_does_not_follow_protocol() -> None:
    assert not isinstance(_DoubleTtsWithoutIsRemote(), TtsEngine)


def test_engine_tts_without_id_does_not_follow_protocol() -> None:
    assert not isinstance(_DoubleTtsWithoutId(), TtsEngine)


def test_engine_tts_without_close_does_not_follow_protocol() -> None:
    assert not isinstance(_DoubleTtsWithoutClose(), TtsEngine)


def test_load_returns_requested_module() -> None:
    assert load("json") is json


def test_load_without_the_library_sends_to_install_the_group(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    with pytest.raises(EngineUnavailable) as error:
        load("faster_whisper")
    assert "instala proyecto_y[voz]" in error.value.reason
    assert "faster_whisper" in error.value.reason
    assert error.value.missing == ()


def test_loading_a_nonexistent_module_is_also_an_unavailable_engine() -> None:
    with pytest.raises(EngineUnavailable):
        load("libreria_de_voz_que_no_existe_2026")
