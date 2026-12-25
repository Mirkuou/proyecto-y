import os
import re
import unicodedata
import wave
from pathlib import Path

import pytest

from proyecto_y.voice.engines import Audio, AudioChunk, EngineUnavailable
from proyecto_y.voice.kokoro_local import KokoroLocal
from proyecto_y.voice.models import MODELS_VARIABLE, root
from proyecto_y.voice.piper_local import PiperLocal
from proyecto_y.voice.whisper_local import WhisperLocal
from proyecto_y.voice.windows_tts import WindowsTts

pytestmark = pytest.mark.integration

WINDOWS_VOICE = "Microsoft Laura"
MIN_S = 2.5
MAX_S = 4.5


def _root_of_models() -> Path:
    if not os.environ.get(MODELS_VARIABLE):
        pytest.skip(f"sin {MODELS_VARIABLE}: no hay modelos de voz que probar")
    tree = root()
    if not tree.is_dir():
        pytest.skip(f"{MODELS_VARIABLE} apunta a {tree}, que no existe")
    return tree


def _clips() -> Path:
    folder = _root_of_models().parent / "clips"
    if not (folder / "textos.txt").is_file():
        pytest.skip(f"sin clips de voz en {folder}")
    return folder


def _text_of(name: str) -> str:
    for line in (_clips() / "textos.txt").read_text(encoding="utf-8").splitlines():
        label, _, text = line.partition("|")
        if label == name:
            return text
    raise AssertionError(f"textos.txt no trae ningun clip llamado {name}")


def _audio_of(name: str) -> Audio:
    path = _clips() / f"sapi_{name}.wav"
    if not path.is_file():
        pytest.skip(f"falta el clip {path}")
    with wave.open(str(path)) as file:
        assert file.getnchannels() == 1
        assert file.getsampwidth() == 2
        return Audio(
            pcm=file.readframes(file.getnframes()),
            frequency=file.getframerate(),
        )


_NUMBERS = {
    "0": "cero",
    "1": "uno",
    "2": "dos",
    "3": "tres",
    "4": "cuatro",
    "5": "cinco",
    "6": "seis",
    "7": "siete",
    "8": "ocho",
    "9": "nueve",
    "10": "diez",
}


def _words(text: str) -> list[str]:
    flat = unicodedata.normalize("NFKD", text.lower())
    flat = "".join(letter for letter in flat if not unicodedata.combining(letter))
    return [_NUMBERS.get(word, word) for word in re.sub(r"[^\w\s]", " ", flat).split()]


def _wer(reference: str, hypothesis: str) -> float:
    expected_items = _words(reference)
    said_things = _words(hypothesis)
    assert expected_items, "la referencia no puede estar vacia"
    row = list(range(len(said_things) + 1))
    for i, expected in enumerate(expected_items, start=1):
        following = [i]
        for j, said in enumerate(said_things, start=1):
            following.append(min(row[j] + 1, following[j - 1] + 1, row[j - 1] + (expected != said)))
        row = following
    return row[-1] / len(expected_items)


def _duration_s(chunk: AudioChunk) -> float:
    return len(chunk.pcm) / (2 * chunk.frequency)


def test_wer_calculation_does_what_it_says() -> None:
    assert _wer("hola que tal", "hola que tal") == 0.0
    assert _wer("hola que tal", "hola qué tal.") == 0.0
    assert _wer("hola que tal", "hola tal") == pytest.approx(1 / 3)
    assert _wer("hola que tal", "") == 1.0
    assert _wer("a las nueve", "a las 9") == 0.0
    assert _wer("a las nueve", "a las diez") == pytest.approx(1 / 3)


def test_whisper_small_transcribes_short_clip_with_little_error() -> None:
    audio = _audio_of("corto")
    engine = WhisperLocal("small", _root_of_models())
    try:
        transcription = engine.transcribe(audio)
    finally:
        engine.close()
    error = _wer(_text_of("corto"), transcription.text)
    print(f"\nwhisper small: WER {error:.3f} -- {transcription.text!r}")
    assert transcription.duration_s == pytest.approx(audio.duration_s)
    assert error <= 0.10


def test_whisper_small_does_not_hallucinate_on_one_second_of_silence() -> None:
    engine = WhisperLocal("small", _root_of_models())
    try:
        transcription = engine.transcribe(Audio(pcm=b"\x00\x00" * 16000))
    finally:
        engine.close()
    assert transcription.text == ""


def test_piper_davefx_speaks_short_full_sentence() -> None:
    engine = PiperLocal("es_ES-davefx-medium", _root_of_models())
    try:
        chunk = engine.speak(_text_of("corto"))
    finally:
        engine.close()
    print(f"\npiper davefx: {_duration_s(chunk):.2f} s a {chunk.frequency} Hz")
    assert chunk.frequency == 22050
    assert MIN_S <= _duration_s(chunk) <= MAX_S
    assert chunk.marks == ()


def test_kokoro_ef_dora_speaks_the_full_short_sentence() -> None:
    engine = KokoroLocal("ef_dora", _root_of_models())
    try:
        chunk = engine.speak(_text_of("corto"))
    finally:
        engine.close()
    print(f"\nkokoro ef_dora: {_duration_s(chunk):.2f} s a {chunk.frequency} Hz")
    assert chunk.frequency == 24000
    assert MIN_S <= _duration_s(chunk) <= MAX_S
    assert chunk.marks == ()


def test_windows_voice_brings_word_marks() -> None:
    try:
        engine = WindowsTts(WINDOWS_VOICE)
    except EngineUnavailable as error:
        pytest.skip(error.reason)
    try:
        chunk = engine.speak(_text_of("corto"))
    finally:
        engine.close()
    print(f"\nwindows {WINDOWS_VOICE}: {_duration_s(chunk):.2f} s a {chunk.frequency} Hz, {len(chunk.marks)} marcas")
    assert chunk.frequency == 16000
    assert MIN_S <= _duration_s(chunk) <= MAX_S
    assert len(chunk.marks) >= 10
    beginnings = [mark.start_s for mark in chunk.marks]
    assert beginnings == sorted(beginnings)
    assert len(set(beginnings)) == len(beginnings)
    assert all(mark.text for mark in chunk.marks)
