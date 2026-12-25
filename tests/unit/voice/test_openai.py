import email.policy
import io
import json
import wave
from email.message import Message
from email.parser import BytesParser

import httpx
import pytest

from proyecto_y.voice.engines import (
    Audio,
    AudioChunk,
    SttEngine,
    Transcription,
    TtsEngine,
    VoiceError,
)
from proyecto_y.voice.openai_stt import OpenAiStt
from proyecto_y.voice.openai_tts import OpenAiTts


def _part_multipart(http_request: httpx.Request, name: str) -> Message:
    content_type = http_request.headers["content-type"].encode()
    message = BytesParser(policy=email.policy.HTTP).parsebytes(
        b"Content-Type: " + content_type + b"\r\n\r\n" + http_request.content
    )
    for part in message.iter_parts():
        if part.get_param("name", header="content-disposition") == name:
            return part
    raise AssertionError(f"no se encontro la parte {name!r} en el multipart")


def _part_text(http_request: httpx.Request, name: str) -> str:
    payload = _part_multipart(http_request, name).get_payload(decode=True)
    assert isinstance(payload, bytes)
    return payload.decode()


def _audio(seconds: float, *, frequency: int = 16000) -> Audio:
    samples = int(seconds * frequency)
    return Audio(pcm=b"\x00\x01" * samples, frequency=frequency, channels=1)


def test_stt_posts_to_audio_transcriptions_with_bearer() -> None:
    captured: dict[str, httpx.Request] = {}

    def handler(http_request: httpx.Request) -> httpx.Response:
        captured["peticion"] = http_request
        return httpx.Response(200, json={"text": "hola"})

    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    engine.transcribe(_audio(0.5))

    http_request = captured["peticion"]
    assert http_request.method == "POST"
    assert str(http_request.url) == "https://api.ejemplo/v1/audio/transcriptions"
    assert http_request.headers["authorization"] == "Bearer k"


def test_stt_sends_multipart_with_model_language_and_response_format() -> None:
    captured: dict[str, httpx.Request] = {}

    def handler(http_request: httpx.Request) -> httpx.Response:
        captured["peticion"] = http_request
        return httpx.Response(200, json={"text": "hola"})

    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    engine.transcribe(_audio(0.5))

    http_request = captured["peticion"]
    assert _part_text(http_request, "model") == "gpt-4o-mini-transcribe"
    assert _part_text(http_request, "language") == "es"
    assert _part_text(http_request, "response_format") == "json"


def test_stt_sends_input_pcm_as_16khz_mono_wav() -> None:
    captured: dict[str, httpx.Request] = {}
    audio = _audio(0.3)

    def handler(http_request: httpx.Request) -> httpx.Response:
        captured["peticion"] = http_request
        return httpx.Response(200, json={"text": "hola"})

    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    engine.transcribe(audio)

    part = _part_multipart(captured["peticion"], "file")
    assert part.get_filename() == "voz.wav"
    assert part.get_content_type() == "audio/wav"

    body_wav = part.get_payload(decode=True)
    assert isinstance(body_wav, bytes)
    with wave.open(io.BytesIO(body_wav)) as wav:
        assert wav.getframerate() == 16000
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.readframes(wav.getnframes()) == audio.pcm


def test_stt_wav_respects_frequency_and_channels_of_input_audio() -> None:
    captured: dict[str, httpx.Request] = {}
    audio = Audio(pcm=b"\x00\x01\x02\x03" * 200, frequency=48000, channels=2)

    def handler(http_request: httpx.Request) -> httpx.Response:
        captured["peticion"] = http_request
        return httpx.Response(200, json={"text": "hola"})

    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    engine.transcribe(audio)

    part = _part_multipart(captured["peticion"], "file")
    body_wav = part.get_payload(decode=True)
    assert isinstance(body_wav, bytes)
    with wave.open(io.BytesIO(body_wav)) as wav:
        assert wav.getframerate() == 48000
        assert wav.getnchannels() == 2
        assert wav.getsampwidth() == 2
        assert wav.readframes(wav.getnframes()) == audio.pcm


def test_stt_transcribe_calculates_cost_per_minute() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"text": "hola"})

    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        min_usd_rate=0.003,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    transcription = engine.transcribe(_audio(4.0))

    assert transcription == Transcription("hola", 4.0, 0.0002)


def test_stt_rounding_of_cost_is_observable() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"text": "hola"})

    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        min_usd_rate=0.003,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    transcription = engine.transcribe(_audio(3.0))

    assert transcription.usd_cost == 0.00015


def test_stt_empty_audio_makes_no_request_and_cost_is_zero_with_tier() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("no deberia llamarse con audio vacio")

    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        min_usd_rate=0.003,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    transcription = engine.transcribe(Audio(pcm=b"", frequency=16000, channels=1))

    assert transcription == Transcription("", 0.0, 0.0)


def test_stt_empty_audio_without_tier_cost_is_unknown() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("no deberia llamarse con audio vacio")

    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    transcription = engine.transcribe(Audio(pcm=b"", frequency=16000, channels=1))

    assert transcription == Transcription("", 0.0, None)


def test_stt_without_tier_cost_is_unknown() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"text": "hola"})

    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    transcription = engine.transcribe(_audio(4.0))

    assert transcription.usd_cost is None


def test_stt_response_without_text_is_voice_error() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"algo": "raro"})

    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(VoiceError) as excinfo:
        engine.transcribe(_audio(0.5))
    assert "transcripcion" in excinfo.value.reason or "transcripción" in excinfo.value.reason


def test_stt_invalid_json_response_is_voice_error() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"no es json")

    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(VoiceError):
        engine.transcribe(_audio(0.5))


def test_stt_non_text_string_is_voice_error() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"text": 123})

    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(VoiceError) as excinfo:
        engine.transcribe(_audio(0.5))
    assert "transcripcion" in excinfo.value.reason or "transcripción" in excinfo.value.reason


def test_stt_401_is_voice_error_with_key() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="no autorizado")

    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        destination="openai",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(VoiceError) as excinfo:
        engine.transcribe(_audio(0.5))
    assert "clave" in excinfo.value.reason
    assert "openai" in excinfo.value.reason


def test_stt_403_is_voice_error_with_key() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text="prohibido")

    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(VoiceError) as excinfo:
        engine.transcribe(_audio(0.5))
    assert "clave" in excinfo.value.reason


def test_stt_429_is_voice_error_with_pace() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="calma")

    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        destination="openai",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(VoiceError) as excinfo:
        engine.transcribe(_audio(0.5))
    assert "ritmo" in excinfo.value.reason
    assert "openai" in excinfo.value.reason


def test_stt_400_is_voice_error_not_transcription() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="peticion invalida")

    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(VoiceError) as excinfo:
        engine.transcribe(_audio(0.5))
    assert "400" in excinfo.value.reason


def test_stt_connection_error_is_voice_error_with_connection() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no hay ruta")

    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        destination="openai",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(VoiceError) as excinfo:
        engine.transcribe(_audio(0.5))
    assert "conexion" in excinfo.value.reason or "conexión" in excinfo.value.reason


def test_stt_key_never_appears_in_reason() -> None:
    key = "gw-token-0123456789abcdef-sin-prefijo"

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=f"fallo interno, valor de configuracion recibido: {key}")

    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key=key,
        model="gpt-4o-mini-transcribe",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(VoiceError) as excinfo:
        engine.transcribe(_audio(0.5))
    assert key not in excinfo.value.reason
    assert "<oculto>" in excinfo.value.reason


def test_stt_generic_error_truncates_body_to_200_characters() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="x" * 500)

    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(VoiceError) as excinfo:
        engine.transcribe(_audio(0.5))
    assert excinfo.value.reason.count("x") <= 200


def test_stt_id_and_is_remote() -> None:
    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        client=httpx.Client(),
    )
    assert engine.id == "openai-stt:gpt-4o-mini-transcribe"
    assert engine.is_remote is True
    engine.close()


def test_openai_stt_follows_motorstt_protocol() -> None:
    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        client=httpx.Client(),
    )
    assert isinstance(engine, SttEngine)
    static: SttEngine = engine
    assert static is engine
    engine.close()


def test_openai_stt_close_is_idempotent() -> None:
    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        client=httpx.Client(),
    )
    engine.close()
    engine.close()


def test_openai_stt_close_actually_closes_the_client() -> None:
    client = httpx.Client()
    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        client=client,
    )
    assert client.is_closed is False
    engine.close()
    assert client.is_closed is True


def test_stt_base_url_without_schema_is_voice_error_in_construction() -> None:
    with pytest.raises(VoiceError) as excinfo:
        OpenAiStt(
            base_url="api.ejemplo/v1",
            api_key="k",
            model="gpt-4o-mini-transcribe",
        )
    assert "http://" in excinfo.value.reason
    assert "https://" in excinfo.value.reason


def _tts_capturing(captured: dict[str, httpx.Request], instructions: str | None = None) -> OpenAiTts:
    def handler(http_request: httpx.Request) -> httpx.Response:
        captured["peticion"] = http_request
        return httpx.Response(200, content=b"\x01\x02\x03\x04")

    extra = {} if instructions is None else {"instructions": instructions}
    return OpenAiTts(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-tts",
        voice="alloy",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        **extra,
    )


def test_tts_sends_json_with_voice_input_model_response_format_and_nothing_else() -> None:
    captured: dict[str, httpx.Request] = {}
    _tts_capturing(captured).speak("hola")

    http_request = captured["peticion"]
    assert http_request.method == "POST"
    assert str(http_request.url) == "https://api.ejemplo/v1/audio/speech"
    assert http_request.headers["authorization"] == "Bearer k"
    assert json.loads(http_request.content) == {
        "model": "gpt-4o-mini-tts",
        "voice": "alloy",
        "input": "hola",
        "response_format": "pcm",
    }


def test_tts_empty_handwritten_instruction_also_does_not_add_field() -> None:
    captured: dict[str, httpx.Request] = {}
    _tts_capturing(captured, instructions="").speak("hola")

    assert "instructions" not in json.loads(captured["peticion"].content)


def test_tts_instruction_travels_in_full_body() -> None:
    instruction = "  Habla con tono cálido y pausado,\nsin prisa.  "
    captured: dict[str, httpx.Request] = {}
    _tts_capturing(captured, instructions=instruction).speak("hola")

    assert json.loads(captured["peticion"].content) == {
        "model": "gpt-4o-mini-tts",
        "voice": "alloy",
        "input": "hola",
        "response_format": "pcm",
        "instructions": instruction,
    }


def test_tts_instruction_of_only_spaces_also_travels() -> None:
    captured: dict[str, httpx.Request] = {}
    _tts_capturing(captured, instructions="   ").speak("hola")

    assert json.loads(captured["peticion"].content)["instructions"] == "   "


def test_tts_speak_returns_24khz_pcm_and_calculates_cost() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"\x01\x02\x03\x04")

    engine = OpenAiTts(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-tts",
        voice="alloy",
        mchar_usd_rate=0.6,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    chunk = engine.speak("adios")

    assert chunk == AudioChunk(pcm=b"\x01\x02\x03\x04", frequency=24000, marks=(), usd_cost=0.000003)


def test_tts_cost_not_rounded() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"\x01\x02\x03\x04")

    engine = OpenAiTts(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-tts",
        voice="alloy",
        mchar_usd_rate=0.6,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    sentence = "abcdefg"
    chunk = engine.speak(sentence)

    assert chunk.usd_cost == len(sentence) * 0.6 / 1_000_000


def test_tts_without_tariff_cost_is_unknown() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"\x01\x02\x03\x04")

    engine = OpenAiTts(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-tts",
        voice="alloy",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    chunk = engine.speak("hola")
    assert chunk.usd_cost is None


def test_tts_empty_body_is_voice_error() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"")

    engine = OpenAiTts(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-tts",
        voice="alloy",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(VoiceError) as excinfo:
        engine.speak("hola")
    assert "vacio" in excinfo.value.reason or "vacío" in excinfo.value.reason


def test_tts_403_is_voice_error_with_key() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text="prohibido")

    engine = OpenAiTts(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-tts",
        voice="alloy",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(VoiceError) as excinfo:
        engine.speak("hola")
    assert "clave" in excinfo.value.reason


def test_tts_429_is_voice_error_with_rate() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="calma")

    engine = OpenAiTts(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-tts",
        voice="alloy",
        destination="openai",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(VoiceError) as excinfo:
        engine.speak("hola")
    assert "ritmo" in excinfo.value.reason
    assert "openai" in excinfo.value.reason


def test_tts_400_does_not_treat_body_as_pcm() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "voice no reconocida"})

    engine = OpenAiTts(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-tts",
        voice="alloy",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(VoiceError) as excinfo:
        engine.speak("hola")
    assert "400" in excinfo.value.reason


def test_tts_generic_error_truncates_body_to_200_characters() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="y" * 500)

    engine = OpenAiTts(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-tts",
        voice="alloy",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(VoiceError) as excinfo:
        engine.speak("hola")
    assert excinfo.value.reason.count("y") <= 200


def test_tts_connection_error_is_voice_connection_error() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no hay ruta")

    engine = OpenAiTts(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-tts",
        voice="alloy",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(VoiceError) as excinfo:
        engine.speak("hola")
    assert "conexion" in excinfo.value.reason or "conexión" in excinfo.value.reason


def test_tts_key_never_appears_in_reason() -> None:
    key = "gw-token-0123456789abcdef-sin-prefijo"

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=f"fallo interno, valor de configuracion recibido: {key}")

    engine = OpenAiTts(
        base_url="https://api.ejemplo/v1",
        api_key=key,
        model="gpt-4o-mini-tts",
        voice="alloy",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(VoiceError) as excinfo:
        engine.speak("hola")
    assert key not in excinfo.value.reason
    assert "<oculto>" in excinfo.value.reason


def test_tts_id_and_remote() -> None:
    engine = OpenAiTts(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-tts",
        voice="alloy",
        client=httpx.Client(),
    )
    assert engine.id == "openai-tts:gpt-4o-mini-tts"
    assert engine.is_remote is True
    engine.close()


def test_openai_tts_follows_motortts_protocol() -> None:
    engine = OpenAiTts(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-tts",
        voice="alloy",
        client=httpx.Client(),
    )
    assert isinstance(engine, TtsEngine)
    static: TtsEngine = engine
    assert static is engine
    engine.close()


def test_openai_tts_close_is_idempotent() -> None:
    engine = OpenAiTts(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-tts",
        voice="alloy",
        client=httpx.Client(),
    )
    engine.close()
    engine.close()


def test_openai_tts_close_actually_closes_the_client() -> None:
    client = httpx.Client()
    engine = OpenAiTts(
        base_url="https://api.ejemplo/v1",
        api_key="k",
        model="gpt-4o-mini-tts",
        voice="alloy",
        client=client,
    )
    assert client.is_closed is False
    engine.close()
    assert client.is_closed is True


def test_tts_base_url_without_schema_is_voice_error_in_construction() -> None:
    with pytest.raises(VoiceError) as excinfo:
        OpenAiTts(
            base_url="api.ejemplo/v1",
            api_key="k",
            model="gpt-4o-mini-tts",
            voice="alloy",
        )
    assert "http://" in excinfo.value.reason
    assert "https://" in excinfo.value.reason


def test_stt_removes_trailing_slash_from_base_url() -> None:
    captured: dict[str, httpx.Request] = {}

    def handler(http_request: httpx.Request) -> httpx.Response:
        captured["peticion"] = http_request
        return httpx.Response(200, json={"text": "hola"})

    engine = OpenAiStt(
        base_url="https://api.ejemplo/v1/",
        api_key="k",
        model="gpt-4o-mini-transcribe",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    engine.transcribe(_audio(0.5))
    assert str(captured["peticion"].url) == "https://api.ejemplo/v1/audio/transcriptions"


def test_tts_removes_final_bar_from_base_url() -> None:
    captured: dict[str, httpx.Request] = {}

    def handler(http_request: httpx.Request) -> httpx.Response:
        captured["peticion"] = http_request
        return httpx.Response(200, content=b"\x01\x02")

    engine = OpenAiTts(
        base_url="https://api.ejemplo/v1/",
        api_key="k",
        model="gpt-4o-mini-tts",
        voice="alloy",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    engine.speak("hola")
    assert str(captured["peticion"].url) == "https://api.ejemplo/v1/audio/speech"
