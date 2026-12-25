import dataclasses
import re

import pytest

from proyecto_y.voice.config import (
    FIELD_NAMES,
    KOKORO_VOICES,
    MODES,
    PIPER_VOICES,
    STT_ENGINES,
    TTS_ENGINES,
    WHISPER_MODELS,
    InvalidVoiceConfig,
    VoiceConfig,
    voice_config,
)


def test_inactive_section_da_with_all_defaults() -> None:
    config = voice_config({})
    assert config == VoiceConfig(active=False)


def test_full_section_reads_field_by_field() -> None:
    data = {
        "voz": {
            "modo": "dictado",
            "stt": "openai",
            "whisper_modelo": "medium",
            "tts": "kokoro",
            "voz_piper": "es_MX-claude-high",
            "voz_kokoro": "em_alex",
            "voz_windows": "Microsoft Helena",
            "voz_openai": "nova",
            "remoto": "azure",
            "microfono": "Microfono USB",
            "tecla": "Ctrl+Alt+Space",
            "openai_stt_modelo": "whisper-1",
            "openai_tts_modelo": "tts-1-hd",
            "openai_tts_instrucciones": "Con tono cálido y pausado.",
            "coste_stt_min_usd": 0.006,
            "coste_tts_mchar_usd": 15.0,
        }
    }
    config = voice_config(data)
    assert config == VoiceConfig(
        active=True,
        mode="dictado",
        stt="openai",
        whisper_model="medium",
        tts="kokoro",
        piper_voice="es_MX-claude-high",
        kokoro_voice="em_alex",
        windows_voice="Microsoft Helena",
        openai_voice="nova",
        remote="azure",
        microphone="Microfono USB",
        key="Ctrl+Alt+Space",
        openai_stt_model="whisper-1",
        openai_tts_model="tts-1-hd",
        openai_tts_instructions="Con tono cálido y pausado.",
        stt_cost_min_usd=0.006,
        tts_cost_mchar_usd=15.0,
    )


def test_empty_section_activates_all_defaults() -> None:
    config = voice_config({"voz": {}})
    assert config == VoiceConfig(active=True)


def test_section_as_list_notifies_of_brackets() -> None:
    with pytest.raises(InvalidVoiceConfig, match="tabla"):
        voice_config({"voz": [{"modo": "dictado"}]})


def test_mode_outside_valid_fails() -> None:
    with pytest.raises(
        InvalidVoiceConfig,
        match=re.escape("modo debe ser uno de conversacion, dictado; era 'telepatia'"),
    ):
        voice_config({"voz": {"modo": "telepatia"}})


def test_stt_outside_valid_fails() -> None:
    with pytest.raises(
        InvalidVoiceConfig,
        match=re.escape("stt debe ser uno de whisper, openai; era 'vosk'"),
    ):
        voice_config({"voz": {"stt": "vosk"}})


def test_whisper_model_outside_valid_fails() -> None:
    with pytest.raises(
        InvalidVoiceConfig,
        match=re.escape("whisper_modelo debe ser uno de tiny, base, small, medium, large-v3-turbo; era 'xxl'"),
    ):
        voice_config({"voz": {"whisper_modelo": "xxl"}})


def test_tts_outside_the_valid_ones_fails() -> None:
    with pytest.raises(
        InvalidVoiceConfig,
        match=re.escape("tts debe ser uno de piper, kokoro, windows, openai, ninguna; era 'festival'"),
    ):
        voice_config({"voz": {"tts": "festival"}})


def test_piper_voice_outside_piper_voice_fails() -> None:
    with pytest.raises(
        InvalidVoiceConfig,
        match=re.escape(
            "voz_piper debe ser uno de es_ES-davefx-medium, es_MX-claude-high, "
            "es_ES-carlfm-x_low; era 'es_ES-inventada-alta'"
        ),
    ):
        voice_config({"voz": {"voz_piper": "es_ES-inventada-alta"}})


def test_kokoro_voice_outside_kokoro_voice_fails() -> None:
    with pytest.raises(
        InvalidVoiceConfig,
        match=re.escape("voz_kokoro debe ser uno de ef_dora, em_alex, em_santa; era 'ef_inventada'"),
    ):
        voice_config({"voz": {"voz_kokoro": "ef_inventada"}})


def test_empty_key_fails() -> None:
    with pytest.raises(
        InvalidVoiceConfig,
        match=re.escape("tecla debe ser texto no vacio; era ''"),
    ):
        voice_config({"voz": {"tecla": ""}})


def test_spaces_only_key_fails() -> None:
    with pytest.raises(
        InvalidVoiceConfig,
        match=re.escape("tecla debe ser texto no vacio; era '   '"),
    ):
        voice_config({"voz": {"tecla": "   "}})


def test_remote_non_textual_fails() -> None:
    with pytest.raises(
        InvalidVoiceConfig,
        match=re.escape("remoto debe ser texto no vacio; era 5"),
    ):
        voice_config({"voz": {"remoto": 5}})


def test_negative_stt_min_usd_fails() -> None:
    with pytest.raises(
        InvalidVoiceConfig,
        match=re.escape("coste_stt_min_usd debe ser un numero finito no negativo; era -0.1"),
    ):
        voice_config({"voz": {"coste_stt_min_usd": -0.1}})


def test_non_numeric_stt_min_usd_fails() -> None:
    with pytest.raises(
        InvalidVoiceConfig,
        match=re.escape("coste_stt_min_usd debe ser un numero finito no negativo; era 'barato'"),
    ):
        voice_config({"voz": {"coste_stt_min_usd": "barato"}})


def test_negative_tts_per_char_usd_fails() -> None:
    with pytest.raises(
        InvalidVoiceConfig,
        match=re.escape("coste_tts_mchar_usd debe ser un numero finito no negativo; era -1"),
    ):
        voice_config({"voz": {"coste_tts_mchar_usd": -1}})


def test_non_numeric_tts_per_char_usd_fails() -> None:
    with pytest.raises(
        InvalidVoiceConfig,
        match=re.escape("coste_tts_mchar_usd debe ser un numero finito no negativo; era 'caro'"),
    ):
        voice_config({"voz": {"coste_tts_mchar_usd": "caro"}})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_infinite_cost_fails(value: float) -> None:
    with pytest.raises(InvalidVoiceConfig, match="finito"):
        voice_config({"voz": {"coste_stt_min_usd": value}})


def test_unknown_key_failure_not_mentioning_it() -> None:
    with pytest.raises(
        InvalidVoiceConfig,
        match=re.escape("no entiende: idioma_secreto. Para apagar la voz, quita la seccion entera"),
    ):
        voice_config({"voz": {"idioma_secreto": "es"}})


def test_list_multiple_unknown_keys_in_alphabetical_order() -> None:
    with pytest.raises(InvalidVoiceConfig) as exc:
        voice_config({"voz": {"zorro": 1, "yunque": 2, "xilofono": 3, "eee": 4, "bbb": 5, "aaa": 6}})
    assert "no entiende: aaa, bbb, eee, xilofono, yunque, zorro" in str(exc.value)


def test_microphone_empty_acts_as_default() -> None:
    config = voice_config({"voz": {"microfono": ""}})
    assert config.microphone == ""


def test_cost_as_integer_accepted_and_saved_as_float() -> None:
    config = voice_config({"voz": {"coste_stt_min_usd": 1}})
    assert config.stt_cost_min_usd == 1.0
    assert isinstance(config.stt_cost_min_usd, float)


def test_boolean_cost_fails_even_if_bool_is_subtype_of_int() -> None:
    with pytest.raises(InvalidVoiceConfig, match="coste_stt_min_usd"):
        voice_config({"voz": {"coste_stt_min_usd": True}})


def test_missing_cost_is_none() -> None:
    config = voice_config({"voz": {}})
    assert config.stt_cost_min_usd is None
    assert config.tts_cost_mchar_usd is None


def test_zero_cost_is_valid_and_not_none() -> None:
    config = voice_config({"voz": {"coste_stt_min_usd": 0, "coste_tts_mchar_usd": 0.0}})
    assert config.stt_cost_min_usd == 0.0
    assert config.tts_cost_mchar_usd == 0.0


def test_without_instructions_the_default_is_empty_text() -> None:
    assert VoiceConfig().openai_tts_instructions == ""
    assert voice_config({"voz": {}}).openai_tts_instructions == ""


def test_instructions_are_read_from_toml_as_is() -> None:
    text = "  Serio, casi seco, y sin alargar las vocales.  "
    config = voice_config({"voz": {"openai_tts_instrucciones": text}})
    assert config.openai_tts_instructions == text


def test_empty_instructions_in_toml_are_valid_and_are_not_an_error() -> None:
    assert voice_config({"voz": {"openai_tts_instrucciones": ""}}).openai_tts_instructions == ""


def test_instructions_that_are_not_text_fail() -> None:
    with pytest.raises(InvalidVoiceConfig, match="openai_tts_instrucciones"):
        voice_config({"voz": {"openai_tts_instrucciones": 7}})


def test_a_similar_key_to_the_new_one_remains_unknown() -> None:
    with pytest.raises(InvalidVoiceConfig) as exc:
        voice_config({"voz": {"openai_tts_instruccion": "seria", "instrucciones": "raro"}})
    assert "no entiende: instrucciones, openai_tts_instruccion" in str(exc.value)


def test_exposed_constants() -> None:
    assert MODES == ("conversacion", "dictado")
    assert STT_ENGINES == ("whisper", "openai")
    assert WHISPER_MODELS == ("tiny", "base", "small", "medium", "large-v3-turbo")
    assert TTS_ENGINES == ("piper", "kokoro", "windows", "openai", "ninguna")
    assert PIPER_VOICES == (
        "es_ES-davefx-medium",
        "es_MX-claude-high",
        "es_ES-carlfm-x_low",
    )
    assert KOKORO_VOICES == ("ef_dora", "em_alex", "em_santa")


def test_fields_covers_all_configvoz_configurable_fields() -> None:
    names = {field_name.name for field_name in dataclasses.fields(VoiceConfig)} - {"active"}
    assert len(names) == len(FIELD_NAMES)
