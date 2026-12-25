"""Crea los motores de voz elegidos."""

from pathlib import Path
from typing import Protocol

from proyecto_y.config.secrets import get_api_key
from proyecto_y.config.toml_io import UnreadableToml, read_toml
from proyecto_y.voice.config import VoiceConfig
from proyecto_y.voice.engines import EngineUnavailable, SttEngine, TtsEngine
from proyecto_y.voice.kokoro_local import KokoroLocal
from proyecto_y.voice.openai_stt import OpenAiStt
from proyecto_y.voice.openai_tts import OpenAiTts
from proyecto_y.voice.piper_local import PiperLocal
from proyecto_y.voice.whisper_local import WhisperLocal
from proyecto_y.voice.windows_tts import WindowsTts


class EngineFactory(Protocol):
    def stt(self, config: VoiceConfig, config_path: Path, root: Path) -> SttEngine | None: ...

    def tts(self, config: VoiceConfig, config_path: Path, root: Path) -> TtsEngine | None: ...


def build_stt(config: VoiceConfig, config_path: Path, root: Path) -> SttEngine | None:
    if config.stt == "openai":
        base_url, key = _remote(config.remote, config_path)
        return OpenAiStt(
            base_url,
            key,
            config.openai_stt_model,
            destination=config.remote,
            min_usd_rate=config.stt_cost_min_usd,
        )
    return WhisperLocal(config.whisper_model, root)


def build_tts(config: VoiceConfig, config_path: Path, root: Path) -> TtsEngine | None:
    if config.tts == "ninguna":
        return None
    if config.tts == "piper":
        return PiperLocal(config.piper_voice, root)
    if config.tts == "kokoro":
        return KokoroLocal(config.kokoro_voice, root)
    if config.tts == "windows":
        return WindowsTts(config.windows_voice)
    if config.tts == "openai":
        base_url, key = _remote(config.remote, config_path)
        return OpenAiTts(
            base_url,
            key,
            config.openai_tts_model,
            config.openai_voice,
            destination=config.remote,
            mchar_usd_rate=config.tts_cost_mchar_usd,
            instructions=config.openai_tts_instructions,
        )
    raise EngineUnavailable(f"[voz] tts = {config.tts!r} no es un motor conocido")


class Factory:
    def stt(self, config: VoiceConfig, config_path: Path, root: Path) -> SttEngine | None:
        return build_stt(config, config_path, root)

    def tts(self, config: VoiceConfig, config_path: Path, root: Path) -> TtsEngine | None:
        return build_tts(config, config_path, root)


def _remote(remote: str, config_path: Path) -> tuple[str, str]:
    try:
        data = read_toml(config_path)
    except UnreadableToml as error:
        raise EngineUnavailable(f"[voz] remoto = {remote}: no se pudo leer {config_path}: {error}") from error
    blocks = data.get("proveedor")
    block = None
    if isinstance(blocks, list):
        block = next((b for b in blocks if isinstance(b, dict) and b.get("id") == remote), None)
    if block is None or block.get("tipo") != "openai_compatible":
        raise EngineUnavailable(f"[voz] remoto = {remote} no es un proveedor openai_compatible del catálogo")
    base_url = block.get("base_url")
    if not isinstance(base_url, str) or not base_url:
        raise EngineUnavailable(f"[voz] remoto = {remote}: el proveedor no declara base_url")
    key = get_api_key(remote)
    if not key:
        raise EngineUnavailable(f"[voz] remoto = {remote}: sin clave de API; añádela en Ajustes")
    return base_url, key
