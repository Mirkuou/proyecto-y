import pytest

from proyecto_y.domain.errors import (
    INTERNAL_DETAIL_LIMIT,
    AuthFailed,
    ContextTooLong,
    InternalFailure,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
    ReasoningNotSupported,
)


@pytest.mark.parametrize(
    "error",
    [
        ProviderUnavailable("ollama", "conexion rechazada"),
        AuthFailed("anthropic"),
        RateLimited("openai", retry_after=30.0),
        ContextTooLong("ollama", limit=8192, current=9000),
        ReasoningNotSupported("ollama", '"m" does not support thinking'),
        InternalFailure("OperationalError: no such table: vec_trozos"),
    ],
)
def test_all_derive_from_provider_error(error: ProviderError) -> None:
    assert isinstance(error, ProviderError)
    assert error.provider


@pytest.mark.parametrize(
    "error",
    [
        ProviderUnavailable("ollama", "conexion rechazada"),
        AuthFailed("anthropic"),
        RateLimited("openai", retry_after=30.0),
        ContextTooLong("ollama", limit=8192, current=9000),
        ReasoningNotSupported("ollama", '"m" does not support thinking'),
        InternalFailure("OperationalError: no such table: vec_trozos"),
    ],
)
def test_all_offer_message_and_suggestion_to_user(error: ProviderError) -> None:
    assert len(error.user_message()) > 10
    assert len(error.suggested_action()) > 10


def test_context_too_long_exposes_numbers_to_trim() -> None:
    error = ContextTooLong("ollama", limit=8192, current=9000)
    assert error.limit == 8192
    assert error.current == 9000


def test_rate_limited_admits_not_knowing_when_to_retry() -> None:
    assert RateLimited("openai").retry_after is None


def test_no_subclass_remains_without_overwriting_messages() -> None:
    subclasses = ProviderError.__subclasses__()
    assert subclasses, "se esperaba al menos una subclase"
    for category in subclasses:
        assert "user_message" in vars(category), f"{category.__name__} no sobrescribe user_message"
        assert "suggested_action" in vars(category), f"{category.__name__} no sobrescribe suggested_action"


def test_reasoning_not_allowed_says_what_to_do_with_the_button() -> None:
    error = ReasoningNotSupported("ollama", '"m" does not support thinking')
    assert error.user_message() == "Este modelo no sabe pensar."
    assert error.suggested_action() == "Apaga «Pensar» o pulsa «Recargar» en Ajustes."


def test_internal_failure_says_it_failed_inside_and_shows_the_detail() -> None:
    error = InternalFailure("OperationalError: no such table: vec_trozos")

    assert error.user_message() == ("Algo falló dentro de la aplicación: OperationalError: no such table: vec_trozos")
    assert "registro" in error.suggested_action()
    assert "conexi" not in error.user_message() + error.suggested_action(), (
        "un fallo interno no es un problema de conexion: no puede mandar a mirar la red"
    )


def test_internal_failure_from_an_exception_carries_its_type_in_front() -> None:
    import sqlite3

    error = InternalFailure.since(sqlite3.OperationalError("no such table: vec_trozos"))

    assert error.detail == "OperationalError: no such table: vec_trozos"


def test_internal_failure_of_an_exception_without_message_doesnt_leave_two_dots_hanging() -> None:
    assert InternalFailure.since(RuntimeError()).detail == "RuntimeError"


def test_internal_failure_merges_line_breaks_and_trims_the_detail() -> None:
    error = InternalFailure("primera\n\n    segunda\t\tlinea " + "x" * 500)

    assert "\n" not in error.detail and "\t" not in error.detail
    assert error.detail.startswith("primera segunda linea x")
    assert len(error.detail) == INTERNAL_DETAIL_LIMIT
    assert error.detail.endswith("…")


def test_internal_failure_with_a_short_detail_doesnt_touch_it() -> None:
    detail = "x" * INTERNAL_DETAIL_LIMIT

    assert InternalFailure(detail).detail == detail
