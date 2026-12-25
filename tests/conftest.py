"""Aísla las pruebas de los datos y las claves reales."""

import os
from collections.abc import Callable
from pathlib import Path

import httpx
import keyring
import keyring.backends.null
import pytest

from proyecto_y.config import paths

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PYTHON_KEYRING_BACKEND", "keyring.backends.null.Keyring")

pytest_plugins = ["unit.app.app_fixtures"]


@pytest.fixture(autouse=True, scope="session")
def _sample_data_directory(tmp_path_factory: pytest.TempPathFactory) -> None:
    os.environ[paths.ENV_VARIABLE] = str(tmp_path_factory.mktemp("datos"))


@pytest.fixture(autouse=True, scope="session")
def _without_real_credential_manager() -> None:
    keyring.set_keyring(keyring.backends.null.Keyring())


@pytest.fixture(autouse=True)
def _no_real_audio_devices(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("integration") is not None:
        return
    from proyecto_y.app import audio

    def _bursts(*_args: object, **_kwargs: object) -> object:
        raise AssertionError(
            "una prueba de unidad ha intentado abrir el audio REAL de esta "
            "máquina: pásale a Grabadora/Reproductor las fábricas falsas de "
            "unit/app/dobles_audio.py, o marca la prueba con "
            "@pytest.mark.integration si de verdad necesita hardware"
        )

    monkeypatch.setattr(audio._QtInputFactory, "names", _bursts)
    monkeypatch.setattr(audio._QtInputFactory, "create", _bursts)
    monkeypatch.setattr(audio._QtOutputFactory, "create", _bursts)


@pytest.fixture(autouse=True)
def _ollama_shutdown(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("integration") is not None:
        return
    async_ = httpx.AsyncHTTPTransport.handle_async_request
    synced = httpx.HTTPTransport.handle_request

    def _check(http_request: httpx.Request) -> None:
        if http_request.url.port == 11434 and http_request.url.host in {"127.0.0.1", "localhost", "::1"}:
            raise httpx.ConnectError("Ollama está apagado para las pruebas", request=http_request)

    async def _async(transport: httpx.AsyncHTTPTransport, http_request: httpx.Request) -> httpx.Response:
        _check(http_request)
        return await async_(transport, http_request)

    def _synced(transport: httpx.HTTPTransport, http_request: httpx.Request) -> httpx.Response:
        _check(http_request)
        return synced(transport, http_request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", _async)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _synced)


@pytest.fixture
def join(request: pytest.FixtureRequest) -> Callable[[Path, Path], Path]:
    winapi = pytest.importorskip("_winapi")
    created_items: list[Path] = []

    def create(destination: Path, union: Path) -> Path:
        winapi.CreateJunction(str(destination), str(union))
        created_items.append(union)
        return union

    def remove() -> None:
        for union in reversed(created_items):
            os.rmdir(union)

    request.addfinalizer(remove)
    return create
