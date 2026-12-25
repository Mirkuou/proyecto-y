import pytest

from proyecto_y.domain.errors import ProviderError
from proyecto_y.orchestration.router import NoProviderAvailable, Router
from proyecto_y.providers.catalog import ProviderCatalog
from proyecto_y.providers.fake import FakeProvider


def _catalog(**providers: FakeProvider) -> ProviderCatalog:
    return ProviderCatalog(dict(providers))  # type: ignore[arg-type]


def test_respects_what_the_user_requests() -> None:
    router = Router(
        _catalog(local=FakeProvider(name="local"), remoto=FakeProvider(name="remoto")),
        default="local",
    )
    assert router.choose("remoto").name == "remoto"


def test_without_request_uses_the_default_provider() -> None:
    router = Router(
        _catalog(local=FakeProvider(name="local"), remoto=FakeProvider(name="remoto")),
        default="local",
    )
    assert router.choose(None).name == "local"


def test_requesting_nonexistent_is_clear_error() -> None:
    router = Router(_catalog(local=FakeProvider(name="local")), default="local")
    with pytest.raises(NoProviderAvailable, match="fantasma"):
        router.choose("fantasma")


def test_an_empty_catalog_fails_to_build_the_router() -> None:
    with pytest.raises(NoProviderAvailable):
        Router(_catalog(), default="local")


def test_a_nonexistent_default_is_an_error_and_not_a_substitution() -> None:
    with pytest.raises(NoProviderAvailable, match="no esta declarado"):
        Router(_catalog(otro=FakeProvider(name="otro")), default="inexistente")


def test_if_default_is_declared_without_key_it_is_said_how_to_fix_it() -> None:
    catalog = ProviderCatalog({"local": FakeProvider(name="local")}, omitted=["openai"])  # type: ignore[dict-item]
    with pytest.raises(NoProviderAvailable, match=r"keys\.py poner openai"):
        Router(catalog, default="openai")


def test_no_provider_available_is_a_provider_error() -> None:
    error = NoProviderAvailable("router", "vacio")
    assert isinstance(error, ProviderError)
    assert error.user_message()
    assert error.suggested_action()


def test_available_exposes_eligible() -> None:
    router = Router(_catalog(a=FakeProvider(name="a"), b=FakeProvider(name="b")), default="a")
    assert set(router.available()) == {"a", "b"}


def test_local_returns_first_non_remote() -> None:
    remote = FakeProvider(name="nube", is_remote=True)
    local = FakeProvider(name="casa", is_remote=False)
    router = Router(_catalog(nube=remote, casa=local), default="nube")
    assert router.local() is local


def test_local_without_any_returns_none() -> None:
    remote = FakeProvider(name="nube", is_remote=True)
    router = Router(_catalog(nube=remote), default="nube")
    assert router.local() is None
