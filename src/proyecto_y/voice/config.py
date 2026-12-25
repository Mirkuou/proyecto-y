"""La sección [voz] de proveedores.toml."""

import math
from dataclasses import dataclass
from typing import Any

MODES = ("conversacion", "dictado")
STT_ENGINES = ("whisper", "openai")
WHISPER_MODELS = ("tiny", "base", "small", "medium", "large-v3-turbo")
TTS_ENGINES = ("piper", "kokoro", "windows", "openai", "ninguna")
PIPER_VOICES = ("es_ES-davefx-medium", "es_MX-claude-high", "es_ES-carlfm-x_low")
KOKORO_VOICES = ("ef_dora", "em_alex", "em_santa")
FIELD_NAMES = frozenset(
    {
        "modo",
        "stt",
        "whisper_modelo",
        "tts",
        "voz_piper",
        "voz_kokoro",
        "voz_windows",
        "voz_openai",
        "remoto",
        "microfono",
        "tecla",
        "openai_stt_modelo",
        "openai_tts_modelo",
        "openai_tts_instrucciones",
        "coste_stt_min_usd",
        "coste_tts_mchar_usd",
    }
)


class InvalidVoiceConfig(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class VoiceConfig:
    active: bool = False
    mode: str = "conversacion"
    stt: str = "whisper"
    whisper_model: str = "small"
    tts: str = "piper"
    piper_voice: str = "es_ES-davefx-medium"
    kokoro_voice: str = "ef_dora"
    windows_voice: str = "Microsoft Laura"
    openai_voice: str = "alloy"
    remote: str = "openai"
    microphone: str = ""
    key: str = "Ctrl+Space"
    openai_stt_model: str = "gpt-4o-mini-transcribe"
    openai_tts_model: str = "gpt-4o-mini-tts"
    openai_tts_instructions: str = ""
    stt_cost_min_usd: float | None = None
    tts_cost_mchar_usd: float | None = None


def voice_config(data: dict[str, Any]) -> VoiceConfig:
    if "voz" not in data:
        return VoiceConfig()
    section = data["voz"]
    if not isinstance(section, dict):
        raise InvalidVoiceConfig("[voz] debe ser una tabla, con UN par de corchetes")
    unknown = set(section) - FIELD_NAMES
    if unknown:
        raise InvalidVoiceConfig(
            f"[voz] no entiende: {', '.join(sorted(unknown))}. Para apagar la voz, quita la seccion entera"
        )
    defaults = VoiceConfig()
    return VoiceConfig(
        active=True,
        mode=_one_of(section, "modo", MODES, defaults.mode),
        stt=_one_of(section, "stt", STT_ENGINES, defaults.stt),
        whisper_model=_one_of(section, "whisper_modelo", WHISPER_MODELS, defaults.whisper_model),
        tts=_one_of(section, "tts", TTS_ENGINES, defaults.tts),
        piper_voice=_one_of(section, "voz_piper", PIPER_VOICES, defaults.piper_voice),
        kokoro_voice=_one_of(section, "voz_kokoro", KOKORO_VOICES, defaults.kokoro_voice),
        windows_voice=_text(section, "voz_windows", defaults.windows_voice),
        openai_voice=_text(section, "voz_openai", defaults.openai_voice),
        remote=_text(section, "remoto", defaults.remote),
        microphone=_text(section, "microfono", defaults.microphone, empty_is_valid=True),
        key=_text(section, "tecla", defaults.key),
        openai_stt_model=_text(section, "openai_stt_modelo", defaults.openai_stt_model),
        openai_tts_model=_text(section, "openai_tts_modelo", defaults.openai_tts_model),
        openai_tts_instructions=_text(
            section,
            "openai_tts_instrucciones",
            defaults.openai_tts_instructions,
            empty_is_valid=True,
        ),
        stt_cost_min_usd=_rate(section, "coste_stt_min_usd"),
        tts_cost_mchar_usd=_rate(section, "coste_tts_mchar_usd"),
    )


def _one_of(section: dict[str, Any], field_name: str, valid_items: tuple[str, ...], default: str) -> str:
    value = section.get(field_name, default)
    if not isinstance(value, str) or value not in valid_items:
        raise InvalidVoiceConfig(f"[voz] {field_name} debe ser uno de {', '.join(valid_items)}; era {value!r}")
    return value


def _text(section: dict[str, Any], field_name: str, default: str, *, empty_is_valid: bool = False) -> str:
    value = section.get(field_name, default)
    if not isinstance(value, str) or (not value.strip() and not empty_is_valid):
        raise InvalidVoiceConfig(f"[voz] {field_name} debe ser texto no vacio; era {value!r}")
    return value


def _rate(section: dict[str, Any], field_name: str) -> float | None:
    value = section.get(field_name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
        raise InvalidVoiceConfig(f"[voz] {field_name} debe ser un numero finito no negativo; era {value!r}")
    return float(value)
