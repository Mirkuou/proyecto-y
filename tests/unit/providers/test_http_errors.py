import json

import pytest

from proyecto_y.providers.http_errors import CONTEXT_CODES, compose, looks_like_context


@pytest.mark.parametrize(
    "body",
    [
        '{"error": {"code": "context_length_exceeded", "message": "x"}}',
        "This model's maximum context length is 8192 tokens",
        "prompt is too long: 250000 tokens > 200000 maximum",
        "the prompt (including the system prompt) is too long",
        "input too large for model",
        "el contexto excede el limite permitido",
    ],
)
def test_recognizes_drafts_of_each_provider(body: str) -> None:
    assert looks_like_context(body)


@pytest.mark.parametrize("body", ["malformed request", "rate limit exceeded", ""])
def test_does_not_confuse_other_errors_with_overflow(body: str) -> None:
    assert not looks_like_context(body)


def test_a_body_that_is_not_json_does_not_blow_up() -> None:
    assert not looks_like_context("<html><body>502 Bad Gateway</body></html>")


@pytest.mark.parametrize("code", sorted(CONTEXT_CODES))
def test_each_declared_code_is_recognized_via_json(code: str) -> None:
    body = json.dumps({"error": {"code": code, "message": "sin pistas en el texto"}})
    assert looks_like_context(body)


@pytest.mark.parametrize(
    ("entry", "forbidden"),
    [
        ("rejected: Bearer sk-abcdef0123456789", "sk-abcdef0123456789"),
        ("key sk-proj-ABCdef123456789 invalida", "sk-proj-ABCdef123456789"),
    ],
)
def test_covers_what_looks_like_a_credential(entry: str, forbidden: str) -> None:
    assert forbidden not in compose(entry)
    assert "<oculto>" in compose(entry)


def test_does_not_touch_normal_text() -> None:
    assert compose("el modelo no existe") == "el modelo no existe"


def test_covers_own_key_even_if_unknown_format() -> None:
    secret = "9f3a1c7e5b2d8a604f1e"
    assert secret not in compose(f"token rechazado: {secret}", secret)


def test_a_google_key_is_also_masked() -> None:
    assert "AIzaSyD1234567890abcdef" not in compose("key AIzaSyD1234567890abcdef invalida")
