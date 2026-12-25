from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from proyecto_y.voice import factory
from proyecto_y.voice.config import VoiceConfig
from proyecto_y.voice.engines import EngineUnavailable
from proyecto_y.voice.factory import (
    EngineFactory,
    Factory,
    build_stt,
    build_tts,
)

KEY = "sk-de-mentira"

WITH_OPENAI = """
[[proveedor]]
id            = "local"
tipo          = "ollama"
modelo        = "qwen3.5:9b"
context_limit = 32768

[[proveedor]]
id       = "nube"
tipo     = "openai_compatible"
modelo   = "gpt-4o-mini"
base_url = "https://api.openai.com/v1"
"""

WITH_ANTHROPIC = """
[[proveedor]]
id     = "nube"
tipo   = "anthropic"
modelo = "claude-sonnet-4-5"
"""


@dataclass
class _Constructed:
    category: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]


@dataclass
class _Registry:
    constructed: list[_Constructed] = field(default_factory=list)

    def category(self, name: str) -> type:
        registry = self

        class _FalseOne:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self.category = name
                registry.constructed.append(_Constructed(name, args, kwargs))

        _FalseOne.__name__ = name
        return _FalseOne

    def unique(self) -> _Constructed:
        assert len(self.constructed) == 1, self.constructed
        return self.constructed[0]


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> _Registry:
    reg = _Registry()
    for name in (
        "WhisperLocal",
        "PiperLocal",
        "KokoroLocal",
        "WindowsTts",
        "OpenAiStt",
        "OpenAiTts",
    ):
        monkeypatch.setattr(factory, name, reg.category(name))
    return reg


def _toml(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "proveedores.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _with_key(monkeypatch: pytest.MonkeyPatch, key: str | None) -> None:
    monkeypatch.setattr(factory, "get_api_key", lambda _provider: key)


def test_whisper_default_with_model_and_root(registry: _Registry, tmp_path: Path) -> None:
    engine = build_stt(VoiceConfig(active=True), tmp_path / "p.toml", tmp_path)

    assert getattr(engine, "category", None) == "WhisperLocal"
    assert registry.unique().args == ("small", tmp_path)


def test_the_whisper_model_from_toml_reaches_the_builder(registry: _Registry, tmp_path: Path) -> None:
    build_stt(VoiceConfig(active=True, whisper_model="tiny"), tmp_path / "p.toml", tmp_path)

    assert registry.unique().args == ("tiny", tmp_path)


@pytest.mark.parametrize(
    ("tts", "category", "args"),
    [
        ("piper", "PiperLocal", ("es_ES-davefx-medium",)),
        ("kokoro", "KokoroLocal", ("ef_dora",)),
        ("windows", "WindowsTts", ("Microsoft Laura",)),
    ],
)
def test_each_local_tts_comes_from_its_class_with_its_voice(
    registry: _Registry, tmp_path: Path, tts: str, category: str, args: tuple[str, ...]
) -> None:
    engine = build_tts(VoiceConfig(active=True, tts=tts), tmp_path / "p.toml", tmp_path)

    assert getattr(engine, "category", None) == category
    constructed = registry.unique()
    expected_ones = args + ((tmp_path,) if tts != "windows" else ())
    assert constructed.args == expected_ones


def test_chosen_voice_of_each_local_engine_reaches_builder(registry: _Registry, tmp_path: Path) -> None:
    config = VoiceConfig(
        active=True,
        tts="kokoro",
        piper_voice="es_MX-claude-high",
        kokoro_voice="em_alex",
        windows_voice="Microsoft Pablo",
    )
    build_tts(config, tmp_path / "p.toml", tmp_path)
    assert registry.unique().args == ("em_alex", tmp_path)

    registry.constructed.clear()
    build_tts(
        VoiceConfig(active=True, tts="piper", piper_voice="es_MX-claude-high"),
        tmp_path / "p.toml",
        tmp_path,
    )
    assert registry.unique().args == ("es_MX-claude-high", tmp_path)

    registry.constructed.clear()
    build_tts(
        VoiceConfig(active=True, tts="windows", windows_voice="Microsoft Pablo"),
        tmp_path / "p.toml",
        tmp_path,
    )
    assert registry.unique().args == ("Microsoft Pablo",)


def test_tts_none_is_none_and_builds_nothing(registry: _Registry, tmp_path: Path) -> None:
    assert build_tts(VoiceConfig(active=True, tts="ninguna"), tmp_path / "p.toml", tmp_path) is None
    assert registry.constructed == []


def test_stt_openai_reads_remote_provider_base_url_and_keyring_key(
    registry: _Registry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _with_key(monkeypatch, KEY)
    config = VoiceConfig(active=True, stt="openai", remote="nube", stt_cost_min_usd=0.006)

    engine = build_stt(config, _toml(tmp_path, WITH_OPENAI), tmp_path)

    assert getattr(engine, "category", None) == "OpenAiStt"
    constructed = registry.unique()
    assert constructed.args == ("https://api.openai.com/v1", KEY, "gpt-4o-mini-transcribe")
    assert constructed.kwargs == {"destination": "nube", "min_usd_rate": 0.006}


def test_tts_openai_takes_dest_voice_model_tariff_instructions(
    registry: _Registry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _with_key(monkeypatch, KEY)
    config = VoiceConfig(
        active=True,
        tts="openai",
        remote="nube",
        openai_voice="nova",
        openai_tts_model="tts-1",
        openai_tts_instructions="Con tono cálido y pausado.",
        tts_cost_mchar_usd=15.0,
    )

    engine = build_tts(config, _toml(tmp_path, WITH_OPENAI), tmp_path)

    assert getattr(engine, "category", None) == "OpenAiTts"
    constructed = registry.unique()
    assert constructed.args == ("https://api.openai.com/v1", KEY, "tts-1", "nova")
    assert constructed.kwargs == {
        "destination": "nube",
        "mchar_usd_rate": 15.0,
        "instructions": "Con tono cálido y pausado.",
    }


def test_without_instructions_the_remote_tts_receives_empty_text(
    registry: _Registry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _with_key(monkeypatch, KEY)
    config = VoiceConfig(active=True, tts="openai", remote="nube")

    build_tts(config, _toml(tmp_path, WITH_OPENAI), tmp_path)

    assert registry.unique().kwargs["instructions"] == ""


def test_the_stt_model_from_toml_reaches_the_remote_engine(
    registry: _Registry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _with_key(monkeypatch, KEY)
    config = VoiceConfig(active=True, stt="openai", remote="nube", openai_stt_model="whisper-1")

    build_stt(config, _toml(tmp_path, WITH_OPENAI), tmp_path)

    assert registry.unique().args[2] == "whisper-1"


def test_no_tariff_remotes_receive_none(registry: _Registry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _with_key(monkeypatch, KEY)
    path = _toml(tmp_path, WITH_OPENAI)

    build_stt(VoiceConfig(active=True, stt="openai", remote="nube"), path, tmp_path)
    build_tts(VoiceConfig(active=True, tts="openai", remote="nube"), path, tmp_path)

    assert [c.kwargs for c in registry.constructed] == [
        {"destination": "nube", "min_usd_rate": None},
        {"destination": "nube", "mchar_usd_rate": None, "instructions": ""},
    ]


def test_a_remote_that_is_not_in_the_catalog_is_not_available(
    registry: _Registry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _with_key(monkeypatch, KEY)
    config = VoiceConfig(active=True, stt="openai", remote="fantasma")

    with pytest.raises(EngineUnavailable) as captured:
        build_stt(config, _toml(tmp_path, WITH_OPENAI), tmp_path)

    assert "remoto = fantasma" in captured.value.reason
    assert "openai_compatible" in captured.value.reason
    assert registry.constructed == []


def test_a_remote_that_is_not_openai_compatible_is_not_available(
    registry: _Registry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _with_key(monkeypatch, KEY)
    config = VoiceConfig(active=True, tts="openai", remote="nube")

    with pytest.raises(EngineUnavailable) as captured:
        build_tts(config, _toml(tmp_path, WITH_ANTHROPIC), tmp_path)

    assert "remoto = nube" in captured.value.reason
    assert "openai_compatible" in captured.value.reason
    assert registry.constructed == []


def test_a_remote_without_a_key_is_not_available(
    registry: _Registry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _with_key(monkeypatch, None)
    config = VoiceConfig(active=True, stt="openai", remote="nube")

    with pytest.raises(EngineUnavailable) as captured:
        build_stt(config, _toml(tmp_path, WITH_OPENAI), tmp_path)

    assert "sin clave" in captured.value.reason
    assert registry.constructed == []


def test_a_toml_that_is_already_unreadable_does_not_blow_up_the_factory(
    registry: _Registry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _with_key(monkeypatch, KEY)
    config = VoiceConfig(active=True, stt="openai", remote="nube")

    with pytest.raises(EngineUnavailable) as captured:
        build_stt(config, _toml(tmp_path, "[[proveedor]\nroto"), tmp_path)

    assert "remoto = nube" in captured.value.reason
    assert registry.constructed == []


def test_local_instances_do_not_read_toml_or_keyring(
    registry: _Registry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _bursts(_provider: str) -> str | None:
        raise AssertionError("el keyring no se toca con motores locales")

    monkeypatch.setattr(factory, "get_api_key", _bursts)

    config = VoiceConfig(active=True)
    build_stt(config, tmp_path / "no-existe.toml", tmp_path)
    build_tts(config, tmp_path / "no-existe.toml", tmp_path)

    assert [c.category for c in registry.constructed] == ["WhisperLocal", "PiperLocal"]


def test_the_production_factory_complies_protocol_and_dispatches(registry: _Registry, tmp_path: Path) -> None:
    for_real: EngineFactory = Factory()

    stt = for_real.stt(VoiceConfig(active=True), tmp_path / "p.toml", tmp_path)
    tts = for_real.tts(VoiceConfig(active=True, tts="windows"), tmp_path / "p.toml", tmp_path)

    assert getattr(stt, "category", None) == "WhisperLocal"
    assert getattr(tts, "category", None) == "WindowsTts"
