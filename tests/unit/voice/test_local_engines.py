import ast
import datetime
import io
import os
import subprocess
import sys
import types
import wave
from pathlib import Path
from typing import Any, ClassVar

import pytest

from proyecto_y.voice import kokoro_local, whisper_local
from proyecto_y.voice.engines import (
    Audio,
    EngineUnavailable,
    SttEngine,
    Transcription,
    TtsEngine,
    VoiceError,
    WordMark,
)
from proyecto_y.voice.kokoro_local import KokoroLocal
from proyecto_y.voice.models import kokoro_files, piper_files, whisper_files
from proyecto_y.voice.piper_local import PiperLocal
from proyecto_y.voice.whisper_local import (
    HALLUCINATIONS,
    SILENCE_THRESHOLD,
    WhisperLocal,
    is_hallucination,
)
from proyecto_y.voice.windows_tts import WindowsTts

_LIBRARIES = ("faster_whisper", "piper", "kokoro_onnx", "onnxruntime", "numpy", "winrt")

_MODULES_SCRIPT = (
    "import sys\n"
    "import proyecto_y.voice\n"
    "import proyecto_y.voice.whisper_local\n"
    "import proyecto_y.voice.piper_local\n"
    "import proyecto_y.voice.kokoro_local\n"
    "import proyecto_y.voice.windows_tts\n"
    f"print(*(name in sys.modules for name in {_LIBRARIES!r}))\n"
)


def test_importing_engines_does_not_load_any_of_their_libraries() -> None:
    result = subprocess.run(
        [sys.executable, "-c", _MODULES_SCRIPT],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.split() == ["False"] * len(_LIBRARIES)


def test_whisper_without_files_states_exactly_which_are_missing(tmp_path: Path) -> None:
    with pytest.raises(EngineUnavailable) as error:
        WhisperLocal("small", tmp_path)
    assert error.value.missing == whisper_files("small")
    assert "small" in error.value.reason


def test_piper_without_files_states_exactly_which_are_missing(tmp_path: Path) -> None:
    with pytest.raises(EngineUnavailable) as error:
        PiperLocal("es_ES-davefx-medium", tmp_path)
    assert error.value.missing == piper_files("es_ES-davefx-medium")
    assert "es_ES-davefx-medium" in error.value.reason


def test_kokoro_without_files_states_exactly_which_are_missing(tmp_path: Path) -> None:
    with pytest.raises(EngineUnavailable) as error:
        KokoroLocal("ef_dora", tmp_path)
    assert error.value.missing == kokoro_files()
    assert "ef_dora" in error.value.reason


def test_a_file_of_exact_size_is_not_missing_anymore_and_a_truncated_one_is(tmp_path: Path) -> None:
    files = whisper_files("small")
    config = next(f for f in files if f.relative_path.endswith("config.json"))
    destination = tmp_path / config.relative_path
    destination.parent.mkdir(parents=True)

    destination.write_bytes(b"x" * (config.bytes - 1))
    with pytest.raises(EngineUnavailable) as error:
        WhisperLocal("small", tmp_path)
    assert config in error.value.missing

    destination.write_bytes(b"x" * config.bytes)
    with pytest.raises(EngineUnavailable) as error:
        WhisperLocal("small", tmp_path)
    assert config not in error.value.missing
    assert len(error.value.missing) == len(files) - 1


class _SpyLoad:
    def __init__(self) -> None:
        self.seen_text: dict[str, str | None] = {}

    def __call__(self, name: str) -> Any:
        if name == "faster_whisper":
            self.seen_text = {
                "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
                "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
            }
            return types.SimpleNamespace(WhisperModel=lambda *args, **kwargs: None)
        return types.SimpleNamespace()


def test_whisper_leaves_hugging_face_without_network_before_importing_library(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    monkeypatch.setattr(whisper_local, "missing_between", lambda _files, _root: ())
    spy = _SpyLoad()
    monkeypatch.setattr(whisper_local, "load", spy)

    WhisperLocal("small", tmp_path)

    assert spy.seen_text == {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }


def test_windows_without_winrt_orders_install_group(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "winrt.windows.media.speechsynthesis", None)
    with pytest.raises(EngineUnavailable) as error:
        WindowsTts("Microsoft Laura")
    assert "instala proyecto_y[voz]" in error.value.reason


def test_whisper_with_a_fake_model_names_valid_ones(tmp_path: Path) -> None:
    with pytest.raises(VoiceError) as error:
        WhisperLocal("gigante", tmp_path)
    assert "small" in error.value.reason
    assert "large-v3-turbo" in error.value.reason


def test_piper_with_invented_voice_names_valid_ones(tmp_path: Path) -> None:
    with pytest.raises(VoiceError) as error:
        PiperLocal("es_ES-inventada", tmp_path)
    assert "es_ES-davefx-medium" in error.value.reason


def test_kokoro_with_a_fictional_voice_names_the_valid_ones(tmp_path: Path) -> None:
    with pytest.raises(VoiceError) as error:
        KokoroLocal("ef_inventada", tmp_path)
    assert "ef_dora" in error.value.reason


class _Segment:
    def __init__(self, text: str) -> None:
        self.text = text


class _BlowsUpModel:
    def transcribe(self, *args: object, **kwargs: object) -> object:
        raise AssertionError("el silencio no puede llegar al modelo")


class _DoubleModel:
    def __init__(self, *texts: str) -> None:
        self.texts = texts
        self.samples: object = None
        self.kwargs: dict[str, object] = {}

    def transcribe(self, samples: object, **kwargs: object) -> tuple[object, object]:
        self.samples = samples
        self.kwargs = kwargs
        return (_Segment(text) for text in self.texts), None


def _whisper_context(model: object, *, numpy: object = None) -> WhisperLocal:
    engine = WhisperLocal.__new__(WhisperLocal)
    engine._model = model
    engine._numpy = numpy
    return engine


def _whisper_context_numpy(model: object) -> WhisperLocal:
    return _whisper_context(model, numpy=pytest.importorskip("numpy"))


def _strong_audio() -> Audio:
    pcm = b"".join(m.to_bytes(2, "little", signed=True) for m in (16384, -16384) * 8000)
    audio = Audio(pcm=pcm)
    assert audio.rms() >= SILENCE_THRESHOLD
    return audio


@pytest.mark.parametrize(
    "audio, expected",
    [
        (Audio(pcm=b"\x00\x00" * 100, frequency=44100), "44100 Hz x 1"),
        (Audio(pcm=b"\x00\x00" * 100, frequency=16000, channels=2), "16000 Hz x 2"),
        (Audio(pcm=b"\x00\x00" * 100, frequency=48000, channels=2), "48000 Hz x 2"),
    ],
)
def test_whisper_rejects_non_16khz_mono(audio: Audio, expected: str) -> None:
    engine = _whisper_context(_BlowsUpModel())
    with pytest.raises(VoiceError) as error:
        engine.transcribe(audio)
    assert error.value.reason == f"Whisper: espera 16 kHz mono; llegó {expected}"


def test_silence_does_not_reach_the_model() -> None:
    silence = Audio(pcm=b"\x00\x00" * 16000)
    assert silence.rms() < SILENCE_THRESHOLD
    engine = _whisper_context(_BlowsUpModel())
    assert engine.transcribe(silence) == Transcription("", 1.0)


def test_what_sounds_if_the_converted_to_float_32_model_arrives() -> None:
    model = _DoubleModel(" hola ", "mundo ")
    engine = _whisper_context_numpy(model)
    pcm = b"".join(m.to_bytes(2, "little", signed=True) for m in (16384, -16384, 0))
    result = engine.transcribe(Audio(pcm=pcm))
    assert result.text == "hola mundo"
    assert model.samples.tolist() == [0.5, -0.5, 0.0]
    assert model.samples.dtype.name == "float32"
    assert model.kwargs == {
        "language": "es",
        "beam_size": 5,
        "condition_on_previous_text": False,
        "vad_filter": True,
    }


def test_the_frequency_message_exits_the_constant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(whisper_local, "EXPECTED_FREQUENCY", 8000)
    engine = _whisper_context(_BlowsUpModel())
    with pytest.raises(VoiceError) as error:
        engine.transcribe(Audio(pcm=b"\x00\x00" * 100, frequency=16000))
    assert error.value.reason == "Whisper: espera 8 kHz mono; llegó 16000 Hz x 1"


def test_a_loose_byte_at_the_end_does_not_blow_up_conversion() -> None:
    model = _DoubleModel("hola")
    engine = _whisper_context_numpy(model)
    whole = _strong_audio()
    audio = Audio(pcm=whole.pcm + b"\x7f")

    assert engine.transcribe(audio).text == "hola"
    assert len(model.samples) == len(whole.pcm) // 2  # type: ignore[arg-type]


class _FailingModel:
    def transcribe(self, *args: object, **kwargs: object) -> object:
        raise RuntimeError("ctranslate2 se quedo sin memoria")


def test_a_library_failure_appears_as_a_voice_error() -> None:
    engine = _whisper_context_numpy(_FailingModel())
    with pytest.raises(VoiceError) as error:
        engine.transcribe(_strong_audio())
    assert error.value.reason == "Whisper: ctranslate2 se quedo sin memoria"


def test_a_full_hallucination_is_replaced_by_empty_text() -> None:
    engine = _whisper_context_numpy(_DoubleModel("Subtítulos realizados por la comunidad de Amara.org"))
    audio = _strong_audio()
    assert engine.transcribe(audio) == Transcription("", audio.duration_s)


def test_whisper_close_releases_model_and_can_repeat() -> None:
    engine = _whisper_context(_DoubleModel())
    engine.close()
    engine.close()
    assert engine._model is None


_HALLUCINATES = [
    "Subtítulos realizados por la comunidad de Amara.org",
    "subtitulos realizados por la comunidad de amara org",
    "  Subtítulos por la comunidad de Amara.org.  ",
    "¡Gracias por ver el vídeo!",
    "Gracias por ver.",
    "Suscríbete al canal",
    "No olvides suscribirte",
    "[Música]",
    "[Aplausos]",
    "Música",
    "♪",
    "♪ ♪ ♪",
]

_NO_HALLUCINATES = [
    "",
    "   ",
    "Gracias por ver el vídeo que te mandé ayer, era justo eso",
    "Ponme música de los ochenta",
    "No olvides suscribirte a la revista y recuérdamelo mañana",
    "Recuérdame mañana a las nueve revisar la factura de la luz",
    "Aplausos para el equipo, lo han hecho muy bien",
]


@pytest.mark.parametrize("text", _HALLUCINATES)
def test_blocklist_recognizes_hallucinations(text: str) -> None:
    assert is_hallucination(text)


@pytest.mark.parametrize("text", _NO_HALLUCINATES)
def test_blocklist_does_not_censor_who_really_says_it(text: str) -> None:
    assert not is_hallucination(text)


def test_blacklist_is_not_empty() -> None:
    assert len(HALLUCINATIONS) >= 8


class _PiperChunk:
    def __init__(self, pcm: bytes, frequency: int) -> None:
        self.audio_int_16_bytes = pcm
        self.sample_rate = frequency


class _DoubleVoicePiper:
    def __init__(self, *chunks: _PiperChunk) -> None:
        self.chunks = chunks
        self.sentences: list[str] = []

    def synthesize(self, sentence: str) -> object:
        self.sentences.append(sentence)
        return iter(self.chunks)


def _piper_with(voice: object) -> PiperLocal:
    engine = PiperLocal.__new__(PiperLocal)
    engine._loaded_voice = voice
    engine._frequency = 22050
    return engine


def test_piper_joins_chunks_and_keeps_the_frequency_of_the_chunks() -> None:
    voice = _DoubleVoicePiper(_PiperChunk(b"\x01\x02", 16000), _PiperChunk(b"\x03\x04", 16000))
    engine = _piper_with(voice)
    chunk = engine.speak("hola")
    assert chunk.pcm == b"\x01\x02\x03\x04"
    assert chunk.frequency == 16000
    assert chunk.marks == ()
    assert chunk.usd_cost is None
    assert voice.sentences == ["hola"]


def test_piper_without_chunks_keeps_model_frequency() -> None:
    chunk = _piper_with(_DoubleVoicePiper()).speak("")
    assert chunk.pcm == b""
    assert chunk.frequency == 22050


def test_piper_with_different_frequency_chunks_is_voice_error() -> None:
    voice = _DoubleVoicePiper(_PiperChunk(b"\x01\x02", 16000), _PiperChunk(b"\x03\x04", 22050))
    with pytest.raises(VoiceError) as error:
        _piper_with(voice).speak("hola")
    assert error.value.reason == "Piper: trozos con frecuencias distintas"


def test_piper_closes_loose_voice_and_can_repeat() -> None:
    engine = _piper_with(_DoubleVoicePiper())
    engine.close()
    engine.close()
    assert engine._loaded_voice is None


class _FailingVoicePiper:
    def synthesize(self, sentence: str) -> object:
        raise RuntimeError("onnxruntime no pudo con el fonema")


def test_a_piper_failure_appears_as_a_voice_error() -> None:
    engine = _piper_with(_FailingVoicePiper())
    with pytest.raises(VoiceError) as error:
        engine.speak("hola")
    assert error.value.reason == "Piper: onnxruntime no pudo con el fonema"


def _called_name(func: ast.expr) -> str:
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def test_kokoro_creates_the_cpu_bound_onnx_session() -> None:
    tree = ast.parse(Path(kokoro_local.__file__).read_text(encoding="utf-8"))
    calls = [
        node for node in ast.walk(tree) if isinstance(node, ast.Call) and _called_name(node.func) == "InferenceSession"
    ]
    assert len(calls) == 1
    arguments = {key.arg: key.value for key in calls[0].keywords}
    assert "providers" in arguments
    assert ast.literal_eval(arguments["providers"]) == ["CPUExecutionProvider"]


class _KokoroDouble:
    def __init__(self, samples: object, frequency: int = 24000) -> None:
        self.samples = samples
        self.frequency = frequency
        self.kwargs: dict[str, object] = {}

    def create(self, sentence: str, **kwargs: object) -> tuple[object, int]:
        self.kwargs = {"frase": sentence, **kwargs}
        return self.samples, self.frequency


def _kokoro_with(kokoro: object, numpy: object) -> KokoroLocal:
    engine = KokoroLocal.__new__(KokoroLocal)
    engine._kokoro = kokoro
    engine._numpy = numpy
    engine._voice = "ef_dora"
    return engine


def test_kokoro_casts_float32_to_int16_truncating_to_one() -> None:
    numpy = pytest.importorskip("numpy")
    kokoro = _KokoroDouble(numpy.array([0.0, 1.0, -1.0, 1.5, -1.5], dtype=numpy.float32))
    chunk = _kokoro_with(kokoro, numpy).speak("hola")
    expected = numpy.array([0, 32767, -32767, 32767, -32767], dtype=numpy.int16)
    assert chunk.pcm == expected.tobytes()
    assert chunk.frequency == 24000
    assert chunk.marks == ()
    assert kokoro.kwargs == {"frase": "hola", "voice": "ef_dora", "speed": 1.0, "lang": "es"}


def test_kokoro_close_loosens_the_model_and_can_repeat() -> None:
    engine = _kokoro_with(_KokoroDouble(None), None)
    engine.close()
    engine.close()
    assert engine._kokoro is None


class _KokoroThatFails:
    def create(self, sentence: str, **kwargs: object) -> tuple[object, int]:
        raise RuntimeError("espeak-ng no encontro los datos")


def test_kokoro_failure_exits_as_voice_error() -> None:
    engine = _kokoro_with(_KokoroThatFails(), None)
    with pytest.raises(VoiceError) as error:
        engine.speak("hola")
    assert error.value.reason == "Kokoro: espeak-ng no encontro los datos"


_MARKS = (("hola", 0.0, 0.25), ("qué", 0.25, 0.4), ("tal", 0.4, 0.7))
_FAKE_FREQUENCY = 16000


def _fake_wav() -> bytes:
    memory = io.BytesIO()
    with wave.open(memory, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(_FAKE_FREQUENCY)
        file.writeframes(b"\x00\x00" * (_FAKE_FREQUENCY // 10))
    return memory.getvalue()


def _wav_body(wav: bytes) -> bytes:
    with wave.open(io.BytesIO(wav)) as file:
        return file.readframes(file.getnframes())


class _CueFake:
    def __init__(self, text: str, beginning: float, end: float) -> None:
        self.text = text
        self.start_time = datetime.timedelta(seconds=beginning)
        self.duration = datetime.timedelta(seconds=end - beginning)


class _FalseClue:
    def __init__(self, cues: list[_CueFake]) -> None:
        self.cues = cues


class _FakeOperation:
    def __init__(self, value: object) -> None:
        self._value = value

    def get(self) -> object:
        return self._value


class _FakeBuffer:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity


class _FullFakeBuffer:
    def __init__(self, data: bytes, *, length: int | None = None) -> None:
        self._data = data
        self.length = len(data) if length is None else length

    def __bytes__(self) -> bytes:
        return self._data


class _FalseInputOptions:
    NONE = 0


class _FalseEntry:
    def __init__(
        self,
        data: bytes,
        *,
        lost_ones: int = 0,
        bursts: bool = False,
        guardian_blows_up_on_close: bool = False,
    ) -> None:
        self.data = data
        self.lost_ones = lost_ones
        self.bursts = bursts
        self.guardian_blows_up_on_close = guardian_blows_up_on_close
        self.closed = 0

    def read_async(self, buffer: _FakeBuffer, how_many: int, options: int) -> _FakeOperation:
        assert buffer.capacity == how_many
        if self.bursts:
            raise OSError("el flujo de WinRT se cerro por su cuenta")
        read_items = how_many - self.lost_ones
        return _FakeOperation(_FullFakeBuffer(self.data[:read_items], length=read_items))

    def close(self) -> None:
        self.closed += 1
        if self.guardian_blows_up_on_close:
            raise OSError("el IClosable de la entrada se quejo al soltarse")


class _FakeFlow:
    def __init__(
        self,
        data: bytes,
        hints: list[_FalseClue],
        *,
        lost_ones: int = 0,
        guardian_blows_up_on_read: bool = False,
        guardian_blows_up_on_open: bool = False,
        blows_up_on_close_entry: bool = False,
    ) -> None:
        self._data = data
        self._lost_ones = lost_ones
        self._guardian_blows_up_on_read = guardian_blows_up_on_read
        self._guardian_blows_up_on_open = guardian_blows_up_on_open
        self._blows_up_on_close_entry = blows_up_on_close_entry
        self.size = len(data)
        self.timed_metadata_tracks = hints
        self.entries: list[_FalseEntry] = []
        self.closed = 0

    def get_input_stream_at(self, position: int) -> _FalseEntry:
        if self._guardian_blows_up_on_open:
            raise OSError("WinRT no pudo abrir el flujo de entrada")
        entry = _FalseEntry(
            self._data[position:],
            lost_ones=self._lost_ones,
            bursts=self._guardian_blows_up_on_read,
            guardian_blows_up_on_close=self._blows_up_on_close_entry,
        )
        self.entries.append(entry)
        return entry

    def close(self) -> None:
        self.closed += 1


class _SpeechCueFake:
    @staticmethod
    def _from(cue: object) -> object:
        return cue


class _FakeVoice:
    def __init__(self, name: str) -> None:
        self.display_name = name
        self.language = "es-ES"


class _FalseOptions:
    def __init__(self) -> None:
        self.include_word_boundary_metadata = False


class _FakeSynthesizer:
    all_voices: ClassVar[list[_FakeVoice]] = [
        _FakeVoice("Microsoft Laura"),
        _FakeVoice("Microsoft Pablo"),
    ]
    lost_ones = 0
    guardian_blows_up_on_read = False
    guardian_blows_up_on_open = False
    blows_up_on_close_entry = False

    def __init__(self) -> None:
        self.voice: _FakeVoice | None = None
        self.options = _FalseOptions()
        self.sentences: list[str] = []
        self.streams: list[_FakeFlow] = []
        self.closed = 0

    def synthesize_text_to_stream_async(self, sentence: str) -> _FakeOperation:
        self.sentences.append(sentence)
        hint = _FalseClue([_CueFake(*mark) for mark in _MARKS])
        stream = _FakeFlow(
            _fake_wav(),
            [hint],
            lost_ones=self.lost_ones,
            guardian_blows_up_on_read=self.guardian_blows_up_on_read,
            guardian_blows_up_on_open=self.guardian_blows_up_on_open,
            blows_up_on_close_entry=self.blows_up_on_close_entry,
        )
        self.streams.append(stream)
        return _FakeOperation(stream)

    def close(self) -> None:
        self.closed += 1


class _SynthesizerThatReadsHalfway(_FakeSynthesizer):
    lost_ones = 100


class _SynthesizerThatBlowsUpOnReading(_FakeSynthesizer):
    guardian_blows_up_on_read = True


class _SynthesizerThatBlowsUpOnOpen(_FakeSynthesizer):
    guardian_blows_up_on_open = True


class _SynthesizerThatBlowsUpOnClose(_FakeSynthesizer):
    blows_up_on_close_entry = True


_WINRT_MODULES = (
    "winrt",
    "winrt.windows",
    "winrt.windows.media",
    "winrt.windows.media.core",
    "winrt.windows.media.speechsynthesis",
    "winrt.windows.storage",
    "winrt.windows.storage.streams",
)


def _install_winrt(monkeypatch: pytest.MonkeyPatch, synthesizer: type[_FakeSynthesizer]) -> None:
    modules: dict[str, Any] = {name: types.ModuleType(name) for name in _WINRT_MODULES}
    modules["winrt.windows.media.speechsynthesis"].SpeechSynthesizer = synthesizer
    modules["winrt.windows.media.core"].SpeechCue = _SpeechCueFake
    modules["winrt.windows.storage.streams"].Buffer = _FakeBuffer
    modules["winrt.windows.storage.streams"].InputStreamOptions = _FalseInputOptions
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture
def fake_winrt(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_winrt(monkeypatch, _FakeSynthesizer)


@pytest.mark.usefixtures("fake_winrt")
def test_windows_with_nonexistent_voice_names_available_ones() -> None:
    with pytest.raises(EngineUnavailable) as error:
        WindowsTts("No Existe")
    assert "No Existe" in error.value.reason
    assert "Microsoft Laura" in error.value.reason
    assert "Microsoft Pablo" in error.value.reason


@pytest.mark.usefixtures("fake_winrt")
def test_windows_speaks_with_pcm_of_wav_and_word_marks() -> None:
    chunk = WindowsTts("Microsoft Laura").speak("hola qué tal")
    assert chunk.pcm == _wav_body(_fake_wav())
    assert chunk.frequency == _FAKE_FREQUENCY
    assert chunk.marks == (
        WordMark("hola", 0.0, 0.25),
        WordMark("qué", 0.25, 0.4),
        WordMark("tal", 0.4, 0.7),
    )
    assert chunk.usd_cost is None


@pytest.mark.usefixtures("fake_winrt")
def test_windows_requests_marks_before_synthesizing() -> None:
    engine = WindowsTts("Microsoft Laura")
    engine.speak("hola")
    synthesizer = engine._synthesizer
    assert synthesizer.options.include_word_boundary_metadata is True
    assert synthesizer.sentences == ["hola"]
    assert synthesizer.voice.display_name == "Microsoft Laura"


@pytest.mark.usefixtures("fake_winrt")
def test_windows_closes_flows_it_has_read() -> None:
    engine = WindowsTts("Microsoft Laura")
    engine.speak("hola")
    (stream,) = engine._synthesizer.streams
    assert stream.closed == 1
    assert [entry.closed for entry in stream.entries] == [1]


def test_windows_with_half_read_is_voice_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_winrt(monkeypatch, _SynthesizerThatReadsHalfway)
    with pytest.raises(VoiceError) as error:
        WindowsTts("Microsoft Laura").speak("hola")
    assert error.value.reason == "Windows: lectura incompleta del audio"


def test_windows_closes_flows_even_when_reading_blows_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_winrt(monkeypatch, _SynthesizerThatBlowsUpOnReading)
    engine = WindowsTts("Microsoft Laura")

    with pytest.raises(VoiceError) as error:
        engine.speak("hola")

    assert error.value.reason == "Windows: el flujo de WinRT se cerro por su cuenta"
    (stream,) = engine._synthesizer.streams
    assert stream.closed == 1
    assert [entry.closed for entry in stream.entries] == [1]


def test_windows_closes_stream_even_if_no_input_arrives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_winrt(monkeypatch, _SynthesizerThatBlowsUpOnOpen)
    engine = WindowsTts("Microsoft Laura")

    with pytest.raises(VoiceError) as error:
        engine.speak("hola")

    assert error.value.reason == "Windows: WinRT no pudo abrir el flujo de entrada"
    (stream,) = engine._synthesizer.streams
    assert stream.entries == [], "no llego a abrirse ninguna entrada"
    assert stream.closed == 1


def test_windows_closes_stream_even_if_input_close_overflows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_winrt(monkeypatch, _SynthesizerThatBlowsUpOnClose)
    engine = WindowsTts("Microsoft Laura")

    with pytest.raises(VoiceError) as error:
        engine.speak("hola")

    assert error.value.reason == "Windows: el IClosable de la entrada se quejo al soltarse"
    (stream,) = engine._synthesizer.streams
    assert [entry.closed for entry in stream.entries] == [1]
    assert stream.closed == 1, "el flujo se cierra aunque la entrada se queje"


@pytest.mark.usefixtures("fake_winrt")
def test_windows_close_looses_synthesizer_and_can_repeat() -> None:
    engine = WindowsTts("Microsoft Laura")
    synthesizer = engine._synthesizer
    engine.close()
    engine.close()
    assert synthesizer.closed == 1
    assert engine._synthesizer is None


@pytest.mark.usefixtures("fake_winrt")
def test_a_windows_failure_appears_as_a_voice_error(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = WindowsTts("Microsoft Laura")

    def bursts(sentence: str) -> object:
        raise RuntimeError("el motor SAPI no respondio")

    monkeypatch.setattr(engine._synthesizer, "synthesize_text_to_stream_async", bursts)
    with pytest.raises(VoiceError) as error:
        engine.speak("hola")
    assert error.value.reason == "Windows: el motor SAPI no respondio"


def test_whisper_follows_stt_protocol() -> None:
    engine = WhisperLocal.__new__(WhisperLocal)
    static: SttEngine = engine
    assert isinstance(static, SttEngine)


@pytest.mark.parametrize("category", [PiperLocal, KokoroLocal, WindowsTts])
def test_the_three_tts_follow_the_protocol(category: type) -> None:
    engine = category.__new__(category)
    static: TtsEngine = engine
    assert isinstance(static, TtsEngine)


@pytest.mark.usefixtures("fake_winrt")
def test_identifier_carrys_engine_and_chosen_voice() -> None:
    engine: TtsEngine = WindowsTts("Microsoft Laura")
    assert engine.id == "windows:Microsoft Laura"
    assert engine.is_remote is False
