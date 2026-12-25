"""Descarga y comprueba los modelos de voz."""

import hashlib
from collections.abc import Callable
from pathlib import Path

import httpx

from proyecto_y.config.paths import data_dir, variable_path
from proyecto_y.domain.streaming import CancelToken
from proyecto_y.voice.config import VoiceConfig
from proyecto_y.voice.engines import ModelFile, VoiceError

MEGABYTE = 1024 * 1024


def megabytes(quantity: int) -> int:
    return round(quantity / MEGABYTE)


MODELS_VARIABLE = "PROYECTO_Y_MODELOS_VOZ"

_HF = "https://huggingface.co"
_WHISPER_REPO = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}
_TOKENIZER = (
    "tokenizer.json",
    2203239,
    "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab",
)
_VOCABULARY = (
    "vocabulary.txt",
    459861,
    "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913",
)
# Nombre, tamaño y SHA-256 de cada archivo.
_WHISPER: dict[str, tuple[tuple[str, int, str], ...]] = {
    "tiny": (
        ("config.json", 2249, "a73a28cdfe1c43ccc7202fa333d1f89c202477271407ae9a7f19afa52039cac8"),
        ("model.bin", 75538270, "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1"),
        _TOKENIZER,
        _VOCABULARY,
    ),
    "base": (
        ("config.json", 2309, "56a6d8110d311f19c8f0471e562832c7527f146b567275bfca59fcf7c184da9a"),
        (
            "model.bin",
            145217532,
            "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9",
        ),
        _TOKENIZER,
        _VOCABULARY,
    ),
    "small": (
        ("config.json", 2370, "b55496ac7940a7ae47d2c01eab40edfd8701feec1229d9cce3b40014383fb828"),
        (
            "model.bin",
            483546902,
            "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671",
        ),
        _TOKENIZER,
        _VOCABULARY,
    ),
    "medium": (
        ("config.json", 2257, "3622a2ddc41ec0e0fd4e68c13c6830f03b90c38d89aaad184de02c8c642cf807"),
        (
            "model.bin",
            1527906378,
            "9b45e1009dcc4ab601eff815b61d80e60ce3fd8c74c1a14f4a282258286b51ae",
        ),
        _TOKENIZER,
        _VOCABULARY,
    ),
    "large-v3-turbo": (
        ("config.json", 2263, "b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e"),
        (
            "model.bin",
            1617884929,
            "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da",
        ),
        (
            "preprocessor_config.json",
            340,
            "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
        ),
        (
            "tokenizer.json",
            2710337,
            "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd",
        ),
        (
            "vocabulary.json",
            1068114,
            "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1",
        ),
    ),
}
_PIPER: dict[str, tuple[tuple[str, int, str], ...]] = {
    "es_ES-davefx-medium": (
        (
            "es/es_ES/davefx/medium/es_ES-davefx-medium.onnx",
            63201294,
            "6658b03b1a6c316ee4c265a9896abc1393353c2d9e1bca7d66c2c442e222a917",
        ),
        (
            "es/es_ES/davefx/medium/es_ES-davefx-medium.onnx.json",
            4817,
            "0e0dda87c732f6f38771ff274a6380d9252f327dca77aa2963d5fbdf9ec54842",
        ),
    ),
    "es_MX-claude-high": (
        (
            "es/es_MX/claude/high/es_MX-claude-high.onnx",
            63122309,
            "3ef40a71ea63852cd8ab7e6fa7d2ecdcfa67a0b47c9c48e3f10e02ee02083ea0",
        ),
        (
            "es/es_MX/claude/high/es_MX-claude-high.onnx.json",
            4963,
            "1afc81f703c0e4cb3b4d7c0dca096b8b54a98806807f0170cf5eb5557723c12d",
        ),
    ),
    "es_ES-carlfm-x_low": (
        (
            "es/es_ES/carlfm/x_low/es_ES-carlfm-x_low.onnx",
            28130791,
            "d69677323a907cd4963f42b29c20a98b5d6bfa7f3e64df339915e4650c00d125",
        ),
        (
            "es/es_ES/carlfm/x_low/es_ES-carlfm-x_low.onnx.json",
            4159,
            "d9bdfa9ff01eb2bc9e62e7d2593939d1e4c4d8eb7cf75f972731539d12399966",
        ),
    ),
}
_KOKORO_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
_KOKORO = (
    (
        "kokoro-v1.0.onnx",
        325532387,
        "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
    ),
    (
        "voices-v1.0.bin",
        28214398,
        "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
    ),
)


def root() -> Path:
    own = variable_path(MODELS_VARIABLE)
    if own is not None:
        return own
    return data_dir() / "modelos" / "voz"


def whisper_files(model: str) -> tuple[ModelFile, ...]:
    repo = _WHISPER_REPO[model]
    return tuple(
        ModelFile(
            f"whisper:{model}",
            f"whisper-{model}/{name}",
            f"{_HF}/{repo}/resolve/main/{name}",
            sha,
            size,
        )
        for name, size, sha in _WHISPER[model]
    )


def piper_files(voice: str) -> tuple[ModelFile, ...]:
    return tuple(
        ModelFile(
            f"piper:{voice}",
            f"piper/{Path(path).name}",
            f"{_HF}/rhasspy/piper-voices/resolve/main/{path}",
            sha,
            size,
        )
        for path, size, sha in _PIPER[voice]
    )


def kokoro_files() -> tuple[ModelFile, ...]:
    return tuple(
        ModelFile("kokoro", f"kokoro/{name}", f"{_KOKORO_URL}/{name}", sha, size) for name, size, sha in _KOKORO
    )


def files_of(config: VoiceConfig) -> tuple[ModelFile, ...]:
    files: list[ModelFile] = []
    if config.stt == "whisper":
        files.extend(whisper_files(config.whisper_model))
    if config.tts == "piper":
        files.extend(piper_files(config.piper_voice))
    elif config.tts == "kokoro":
        files.extend(kokoro_files())
    return tuple(files)


def missing_between(files: tuple[ModelFile, ...], base: Path) -> tuple[ModelFile, ...]:
    return tuple(
        file
        for file in files
        if not (base / file.relative_path).is_file() or (base / file.relative_path).stat().st_size != file.bytes
    )


def missing(config: VoiceConfig, base: Path) -> tuple[ModelFile, ...]:
    return missing_between(files_of(config), base)


_PROGRESS_THRESHOLD = 1 << 20


def _own_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(follow_redirects=True, timeout=httpx.Timeout(600.0, connect=10.0))


async def download(
    files: tuple[ModelFile, ...],
    base: Path,
    *,
    progress: Callable[[int, int], None],
    cancel: CancelToken,
    client: httpx.AsyncClient | None = None,
) -> None:
    total = sum(file.bytes for file in files)
    done_items = 0
    last_reported = 0
    progress(0, total)
    own_one = client is None
    active = client or _own_client()
    try:
        for file in files:
            cancelled_before_request = cancel.cancelled
            if cancelled_before_request:
                return
            destination = base / file.relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = destination.with_name(destination.name + ".parte")
            summary = hashlib.sha256()
            written_ones = 0
            try:
                async with active.stream("GET", file.url) as response:
                    if response.status_code != 200:
                        raise VoiceError(f"no se pudo descargar {file.url}: HTTP {response.status_code}")
                    with temporary_path.open("wb") as output:
                        async for chunk in response.aiter_bytes(1 << 16):
                            cancelled_halfway = cancel.cancelled
                            if cancelled_halfway:
                                return
                            output.write(chunk)
                            summary.update(chunk)
                            written_ones += len(chunk)
                            done_items += len(chunk)
                            if done_items - last_reported >= _PROGRESS_THRESHOLD:
                                progress(done_items, total)
                                last_reported = done_items
                    if done_items != last_reported:
                        progress(done_items, total)
                        last_reported = done_items
                if summary.hexdigest() != file.sha256:
                    raise VoiceError(f"{file.relative_path}: el sha256 no coincide; descarga descartada")
                if written_ones != file.bytes:
                    raise VoiceError(
                        f"{file.relative_path}: llegaron {written_ones} bytes y la tabla dice "
                        f"{file.bytes}; descarga descartada"
                    )
                temporary_path.replace(destination)
            except httpx.HTTPError as error:
                raise VoiceError(f"sin conexión con {httpx.URL(file.url).host}: {type(error).__name__}") from error
            finally:
                temporary_path.unlink(missing_ok=True)
    finally:
        if own_one:
            await active.aclose()
