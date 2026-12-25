import hashlib
import re
from itertools import pairwise
from pathlib import Path

import httpx
import pytest

from proyecto_y.domain.streaming import CancelToken
from proyecto_y.voice.config import PIPER_VOICES, WHISPER_MODELS, VoiceConfig
from proyecto_y.voice.engines import ModelFile, VoiceError
from proyecto_y.voice.models import (
    MODELS_VARIABLE,
    _own_client,
    download,
    files_of,
    kokoro_files,
    missing,
    missing_between,
    piper_files,
    root,
    whisper_files,
)


def _file(relative_path: str, payload: bytes, *, url: str = "https://modelos.invalid/f") -> ModelFile:
    return ModelFile(
        engine="prueba",
        relative_path=relative_path,
        url=url,
        sha256=hashlib.sha256(payload).hexdigest(),
        bytes=len(payload),
    )


def _client(handler: object) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))  # type: ignore[arg-type]


def test_default_root_hangs_under_data_directory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(MODELS_VARIABLE, raising=False)
    monkeypatch.setenv("PROYECTO_Y_DATOS", str(tmp_path))
    assert root() == tmp_path / "modelos" / "voz"


def test_root_honors_its_own_variable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    other = tmp_path / "otro sitio" / "modelos-voz"
    monkeypatch.setenv(MODELS_VARIABLE, str(other))
    assert root() == other


def test_root_relative_variable_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MODELS_VARIABLE, "modelos-voz")
    with pytest.raises(ValueError, match="absoluta"):
        root()


def test_root_relative_variable_tolerates_quotes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(MODELS_VARIABLE, f'"{tmp_path}"')
    assert root() == tmp_path


@pytest.mark.parametrize("model", WHISPER_MODELS)
def test_well_formed_whisper_files_for_each_model(model: str) -> None:
    files = whisper_files(model)
    assert files
    for file in files:
        assert file.relative_path.startswith(f"whisper-{model}/")
        assert file.engine == f"whisper:{model}"
        assert len(file.sha256) == 64
        assert all(c in "0123456789abcdef" for c in file.sha256)
        assert file.bytes > 0
        assert file.url.startswith("https://huggingface.co/")


def test_whisper_large_v3_turbo_has_five_files() -> None:
    assert len(whisper_files("large-v3-turbo")) == 5


@pytest.mark.parametrize("model", ["tiny", "base", "small", "medium"])
def test_whisper_files_share_tokenizer_and_vocabulary(model: str) -> None:
    assert len(whisper_files(model)) == 4


@pytest.mark.parametrize("voice", PIPER_VOICES)
def test_piper_well_formed_files_for_each_voice(voice: str) -> None:
    files = piper_files(voice)
    assert len(files) == 2
    for file in files:
        assert file.relative_path.startswith("piper/")
        assert file.engine == f"piper:{voice}"
        assert len(file.sha256) == 64
        assert all(c in "0123456789abcdef" for c in file.sha256)
        assert file.bytes > 0
        assert file.url.startswith("https://huggingface.co/rhasspy/piper-voices/")


def test_kokoro_well_formed_files() -> None:
    files = kokoro_files()
    assert len(files) == 2
    for file in files:
        assert file.relative_path.startswith("kokoro/")
        assert file.engine == "kokoro"
        assert len(file.sha256) == 64
        assert file.bytes > 0


def test_whisper_piper_files_provide_six_files() -> None:
    config = VoiceConfig(
        active=True,
        stt="whisper",
        whisper_model="small",
        tts="piper",
        piper_voice="es_ES-davefx-medium",
    )
    files = files_of(config)
    assert len(files) == 6
    assert files == whisper_files("small") + piper_files("es_ES-davefx-medium")


def test_windows_tts_files_only_whisper() -> None:
    config = VoiceConfig(active=True, stt="whisper", whisper_model="tiny", tts="windows")
    assert files_of(config) == whisper_files("tiny")


def test_kokoro_tts_files_include_kokoro() -> None:
    config = VoiceConfig(active=True, stt="whisper", whisper_model="tiny", tts="kokoro")
    assert files_of(config) == whisper_files("tiny") + kokoro_files()


def test_stt_tts_openai_files_are_empty() -> None:
    config = VoiceConfig(active=True, stt="openai", tts="openai")
    assert files_of(config) == ()


def test_no_tts_files_add_anything() -> None:
    config = VoiceConfig(active=True, stt="openai", tts="ninguna")
    assert files_of(config) == ()


def _config_tiny_without_tts() -> VoiceConfig:
    return VoiceConfig(active=True, stt="whisper", whisper_model="tiny", tts="windows")


def test_missing_with_empty_directory_returns_everything(tmp_path: Path) -> None:
    config = _config_tiny_without_tts()
    assert missing(config, tmp_path) == files_of(config)


def test_missing_doesnt_return_a_file_of_exact_size(tmp_path: Path) -> None:
    config = _config_tiny_without_tts()
    expected_ones = files_of(config)
    complete = next(f for f in expected_ones if f.relative_path.endswith("config.json"))
    destination = tmp_path / complete.relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(b"x" * complete.bytes)

    result = missing(config, tmp_path)

    assert complete not in result
    assert set(result) == set(expected_ones) - {complete}


def test_missing_returns_a_truncated_file_even_if_it_exists(tmp_path: Path) -> None:
    config = _config_tiny_without_tts()
    expected_ones = files_of(config)
    truncado = next(f for f in expected_ones if f.relative_path.endswith("config.json"))
    destination = tmp_path / truncado.relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(b"x" * (truncado.bytes - 1))

    result = missing(config, tmp_path)

    assert truncado in result


def test_missing_with_everything_present_and_correct_size_returns_empty(tmp_path: Path) -> None:
    config = VoiceConfig(active=True, stt="openai", tts="piper", piper_voice="es_ES-carlfm-x_low")
    for file in files_of(config):
        destination = tmp_path / file.relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"x" * file.bytes)
    assert missing(config, tmp_path) == ()


def test_missing_returns_whats_not_there_or_doesnt_measure_whats_required(tmp_path: Path) -> None:
    present = _file("uno/presente.bin", b"12345")
    truncado = _file("dos/truncado.bin", b"1234567890")
    absent = _file("tres/ausente.bin", b"xyz")
    for file, written in ((present, b"12345"), (truncado, b"123")):
        destination = tmp_path / file.relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(written)

    assert missing_between((present, truncado, absent), tmp_path) == (truncado, absent)


def test_missing_between_with_an_empty_list_does_not_miss_anything(tmp_path: Path) -> None:
    assert missing_between((), tmp_path) == ()


def test_missing_are_missing_from_the_config_files_between(tmp_path: Path) -> None:
    config = _config_tiny_without_tts()
    assert missing(config, tmp_path) == missing_between(files_of(config), tmp_path)


async def test_download_with_good_sha_writes_file_to_its_location(tmp_path: Path) -> None:
    payload = b"contenido del modelo de prueba"
    file = _file("motor/fichero.bin", payload)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=payload)

    calls: list[tuple[int, int]] = []
    async with _client(handler) as client:
        await download(
            (file,),
            tmp_path,
            progress=lambda done_items, total: calls.append((done_items, total)),
            cancel=CancelToken(),
            client=client,
        )

    destination = tmp_path / file.relative_path
    assert destination.read_bytes() == payload
    assert not destination.with_name(destination.name + ".parte").exists()
    assert calls
    assert calls[-1] == (len(payload), len(payload))


async def test_download_progress_increasing_across_multiple_files(tmp_path: Path) -> None:
    payload_a = b"a" * 100
    payload_b = b"b" * 300
    file_a = _file("a.bin", payload_a, url="https://modelos.invalid/a.bin")
    file_b = _file("b.bin", payload_b, url="https://modelos.invalid/b.bin")
    bodies = {file_a.url: payload_a, file_b.url: payload_b}

    def handler(http_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=bodies[str(http_request.url)])

    calls: list[tuple[int, int]] = []
    async with _client(handler) as client:
        await download(
            (file_a, file_b),
            tmp_path,
            progress=lambda done_items, total: calls.append((done_items, total)),
            cancel=CancelToken(),
            client=client,
        )

    total = len(payload_a) + len(payload_b)
    assert len(calls) >= 2
    assert all(a[0] <= b[0] for a, b in pairwise(calls))
    assert all(t == total for _, t in calls)
    assert calls[-1] == (total, total)
    assert (tmp_path / "a.bin").read_bytes() == payload_a
    assert (tmp_path / "b.bin").read_bytes() == payload_b


async def test_download_incremental_progress_within_a_single_file(tmp_path: Path) -> None:
    chunk = b"m" * (512 * 1024)
    payload = chunk * 3
    file = _file("grande.bin", payload)

    async def body() -> object:
        for _ in range(3):
            yield chunk

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body())

    calls: list[tuple[int, int]] = []
    async with _client(handler) as client:
        await download(
            (file,),
            tmp_path,
            progress=lambda done_items, total: calls.append((done_items, total)),
            cancel=CancelToken(),
            client=client,
        )

    total = len(payload)
    assert len(calls) >= 2
    assert all(a[0] <= b[0] for a, b in pairwise(calls))
    assert calls[-1] == (total, total)
    assert any(0 < done_items < total for done_items, _ in calls)
    assert (tmp_path / "grande.bin").read_bytes() == payload


async def test_progress_calls_with_zero_at_start_even_with_a_small_tuple(
    tmp_path: Path,
) -> None:
    payload = b"x"
    file = _file("a.bin", payload)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=payload)

    calls: list[tuple[int, int]] = []
    async with _client(handler) as client:
        await download(
            (file,),
            tmp_path,
            progress=lambda done_items, total: calls.append((done_items, total)),
            cancel=CancelToken(),
            client=client,
        )

    assert calls[0] == (0, len(payload))


async def test_download_with_bad_sha_fails_and_leaves_nothing(tmp_path: Path) -> None:
    payload = b"esto no es lo que la tabla espera"
    file = ModelFile(
        engine="prueba",
        relative_path="motor/fichero.bin",
        url="https://modelos.invalid/f",
        sha256="0" * 64,
        bytes=len(payload),
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=payload)

    async with _client(handler) as client:
        with pytest.raises(VoiceError, match="sha256"):
            await download(
                (file,),
                tmp_path,
                progress=lambda done_items, total: None,
                cancel=CancelToken(),
                client=client,
            )

    destination = tmp_path / file.relative_path
    assert not destination.exists()
    assert not destination.with_name(destination.name + ".parte").exists()


async def test_download_with_different_final_size_fails_and_leaves_nothing(tmp_path: Path) -> None:
    served = b"x" * 50
    file = ModelFile(
        engine="prueba",
        relative_path="motor/fichero.bin",
        url="https://modelos.invalid/f",
        sha256=hashlib.sha256(served).hexdigest(),
        bytes=10,
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=served)

    async with _client(handler) as client:
        with pytest.raises(VoiceError, match="llegaron 50"):
            await download(
                (file,),
                tmp_path,
                progress=lambda done_items, total: None,
                cancel=CancelToken(),
                client=client,
            )

    destination = tmp_path / file.relative_path
    assert not destination.exists()
    assert not destination.with_name(destination.name + ".parte").exists()


async def test_download_cancelled_halfway_does_not_launch_and_deletes_temporary(tmp_path: Path) -> None:
    cancel = CancelToken()
    first_chunk = b"p" * (1 << 16)
    second_chunk = b"nunca deberia escribirse"
    full_payload = first_chunk + second_chunk
    file = _file("motor/fichero.bin", full_payload)
    destination = tmp_path / file.relative_path
    temporary_path = destination.with_name(destination.name + ".parte")
    seen_sizes: list[int] = []

    async def body() -> object:
        yield first_chunk
        seen_sizes.append(temporary_path.stat().st_size)
        cancel.cancel()
        yield second_chunk

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body())

    async with _client(handler) as client:
        result = await download(
            (file,),
            tmp_path,
            progress=lambda done_items, total: None,
            cancel=cancel,
            client=client,
        )

    assert result is None
    assert seen_sizes == [1 << 16]
    assert not destination.exists()
    assert not temporary_path.exists()


async def test_already_cancelled_token_makes_no_request(tmp_path: Path) -> None:
    cancel = CancelToken()
    cancel.cancel()
    file = _file("a.bin", b"x")

    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("no deberia llamarse: el token ya estaba cancelado")

    async with _client(handler) as client:
        result = await download(
            (file,),
            tmp_path,
            progress=lambda done_items, total: None,
            cancel=cancel,
            client=client,
        )

    assert result is None
    assert not (tmp_path / "a.bin").exists()


async def test_download_404_failure_naming_the_url(tmp_path: Path) -> None:
    file = _file("motor/fichero.bin", b"x", url="https://modelos.invalid/no-existe.bin")

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    async with _client(handler) as client:
        with pytest.raises(VoiceError, match=re.escape("https://modelos.invalid/no-existe.bin")):
            await download(
                (file,),
                tmp_path,
                progress=lambda done_items, total: None,
                cancel=CancelToken(),
                client=client,
            )

    assert not (tmp_path / file.relative_path).exists()


async def test_redirect_302_follow_reaches_final_file(tmp_path: Path) -> None:
    payload = b"contenido final"
    file = _file("a.bin", payload, url="https://modelos.invalid/redirige")

    def handler(http_request: httpx.Request) -> httpx.Response:
        if str(http_request.url) == file.url:
            return httpx.Response(302, headers={"location": "https://modelos.invalid/final"})
        return httpx.Response(200, content=payload)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True)
    async with client:
        await download(
            (file,),
            tmp_path,
            progress=lambda done_items, total: None,
            cancel=CancelToken(),
            client=client,
        )

    assert (tmp_path / "a.bin").read_bytes() == payload


async def test_redirect_without_follow_fails_naming_http_302(tmp_path: Path) -> None:
    file = _file("a.bin", b"contenido", url="https://modelos.invalid/redirige")

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "https://modelos.invalid/final"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False)
    async with client:
        with pytest.raises(VoiceError, match="HTTP 302"):
            await download(
                (file,),
                tmp_path,
                progress=lambda done_items, total: None,
                cancel=CancelToken(),
                client=client,
            )

    assert not (tmp_path / "a.bin").exists()


async def test_transport_error_in_second_file_preserves_first(
    tmp_path: Path,
) -> None:
    payload1 = b"contenido del primero"
    file_1 = _file("a.bin", payload1, url="https://modelos.invalid/a")
    file_2 = _file("b.bin", b"nunca llega", url="https://modelos.invalid/b")

    def handler(http_request: httpx.Request) -> httpx.Response:
        if str(http_request.url) == file_1.url:
            return httpx.Response(200, content=payload1)
        raise httpx.ConnectError("", request=http_request)

    async with _client(handler) as client:
        with pytest.raises(VoiceError, match="sin conexión") as exc:
            await download(
                (file_1, file_2),
                tmp_path,
                progress=lambda done_items, total: None,
                cancel=CancelToken(),
                client=client,
            )

    message = str(exc.value)
    assert "modelos.invalid" in message
    assert file_2.url not in message

    assert (tmp_path / "a.bin").read_bytes() == payload1
    assert not (tmp_path / "b.bin").exists()
    assert not (tmp_path / "b.bin.parte").exists()


async def test_replaces_existing_destination_with_different_content(tmp_path: Path) -> None:
    payload = b"contenido nuevo y correcto"
    file = _file("a.bin", payload)
    destination = tmp_path / "a.bin"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(b"contenido viejo, de otro tamano y otro contenido")

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=payload)

    async with _client(handler) as client:
        await download(
            (file,),
            tmp_path,
            progress=lambda done_items, total: None,
            cancel=CancelToken(),
            client=client,
        )

    assert destination.read_bytes() == payload


async def test_own_client_follows_redirects_and_has_long_timeout() -> None:
    client = _own_client()
    try:
        assert client.follow_redirects is True
        assert client.timeout.connect == 10.0
        assert client.timeout.read == 600.0
    finally:
        await client.aclose()


async def test_the_temporal_is_called_relative_and_part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"contenido"
    file = _file("sub/dir/modelo.bin", payload)
    captured: dict[str, str] = {}
    original_replace = Path.replace

    def _replace_capturing(self: Path, destination: object) -> Path:
        captured["temporal"] = str(self)
        return original_replace(self, destination)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "replace", _replace_capturing)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=payload)

    async with _client(handler) as client:
        await download(
            (file,),
            tmp_path,
            progress=lambda done_items, total: None,
            cancel=CancelToken(),
            client=client,
        )

    expected = tmp_path / "sub" / "dir" / "modelo.bin.parte"
    assert captured["temporal"] == str(expected)


async def test_with_client_injected_never_creates_one_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"contenido"
    file = _file("motor/fichero.bin", payload)

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=payload)

    client = _client(handler)

    def _should_not_be_named(*args: object, **kwargs: object) -> None:
        raise AssertionError("descargar() no debe crear un httpx.AsyncClient por defecto")

    monkeypatch.setattr(httpx, "AsyncClient", _should_not_be_named)

    await download(
        (file,),
        tmp_path,
        progress=lambda done_items, total: None,
        cancel=CancelToken(),
        client=client,
    )

    assert not client.is_closed
    monkeypatch.undo()
    await client.aclose()


@pytest.mark.integration
def test_tabla_whisper_small_matches_real_spike_file() -> None:
    real = root() / "whisper" / "small" / "model.bin"
    if not real.is_file():
        pytest.skip("el modelo de Whisper no esta descargado en esta maquina")
    expected = next(f for f in whisper_files("small") if f.relative_path.endswith("model.bin"))
    assert real.stat().st_size == expected.bytes
