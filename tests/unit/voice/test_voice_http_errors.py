import httpx
import pytest

import proyecto_y.providers.http_errors as http_provider_errors
import proyecto_y.voice.voice_http_errors as http_voice_errors
from proyecto_y.voice.engines import VoiceError
from proyecto_y.voice.voice_http_errors import compose, connection_error, error_http, validate_base_url


def test_redact_replaces_key_of_eight_or_more_chars() -> None:
    result = compose("la clave es miclave1", "miclave1")
    assert "miclave1" not in result
    assert "<oculto>" in result


def test_redact_does_not_touch_single_char_key() -> None:
    body = "k" * 20
    assert compose(body, "k") == body


def test_redact_without_secret_does_not_blow_up() -> None:
    assert compose("texto normal", None) == "texto normal"


def test_redact_catches_pattern_sk_even_if_not_known_key() -> None:
    text = "cabecera recibida: Bearer sk-otraclave0123456789xyz"
    result = compose(text, "una-clave-completamente-distinta")
    assert "sk-otraclave0123456789xyz" not in result
    assert "<oculto>" in result


def test_http_401_error_is_invalid_key() -> None:
    error = error_http(httpx.Response(401, text="no autorizado"), "openai", "k")
    assert "clave" in error.reason
    assert "openai" in error.reason


def test_http_403_error_is_invalid_key() -> None:
    error = error_http(httpx.Response(403, text="prohibido"), "openai", "k")
    assert "clave" in error.reason


def test_http_429_error_is_rate() -> None:
    error = error_http(httpx.Response(429, text="calma"), "openai", "k")
    assert "ritmo" in error.reason


def test_generic_http_error_redacts_and_truncates_to_200() -> None:
    error = error_http(httpx.Response(500, text="x" * 500), "openai", "k")
    assert error.reason.count("x") <= 200


def test_http_error_redact_before_truncating_not_in_reverse() -> None:
    key = "z" * 30
    raw_body = "x" * 180 + key
    error = error_http(httpx.Response(500, text=raw_body), "openai", key)
    assert key[:12] not in error.reason
    assert "<oculto>" in error.reason


def test_connection_error_names_type_and_destination() -> None:
    error = connection_error(httpx.ConnectError("no hay ruta"), "openai")
    assert "conexión" in error.reason or "conexion" in error.reason
    assert "openai" in error.reason
    assert "ConnectError" in error.reason


def test_validate_base_url_removes_trailing_slash() -> None:
    assert validate_base_url("https://api.ejemplo/v1/") == "https://api.ejemplo/v1"


def test_validate_base_url_accepts_http_without_trailing_slash() -> None:
    assert validate_base_url("http://localhost:8080") == "http://localhost:8080"


def test_validate_base_url_without_scheme_is_voice_error() -> None:
    with pytest.raises(VoiceError) as excinfo:
        validate_base_url("api.ejemplo/v1")
    assert "http://" in excinfo.value.reason
    assert "https://" in excinfo.value.reason


def test_voice_and_provider_redaction_cover_exactly_the_same() -> None:
    assert http_voice_errors._CREDENTIAL.pattern == http_provider_errors._CREDENTIAL.pattern

    key = "sk-la-clave-que-el-llamante-conoce"
    short = "clav"
    justa = "clave123"
    bodies = (
        "cabecera recibida: Bearer sk-otraclave0123456789xyz",
        "authorization: Bearer AIzaSyA0123456789_-abcdefghij",
        f"tu clave {key} no vale",
        "sin nada que tapar",
        "sk-corta",
        f"el proxy ecoa {justa} y tambien {short}",
    )
    for body in bodies:
        for secret in (None, key, short, justa):
            assert http_voice_errors.compose(body, secret) == http_provider_errors.compose(body, secret)

    assert http_voice_errors.compose("Bearer sk-0123456789abcdef") == "Bearer <oculto>"
