import pytest

from proyecto_y.config.assistant import (
    FIELD_LIMIT,
    AssistantConfig,
    InvalidAssistantConfig,
    assistant_config,
)


def test_section_da_returns_defaults() -> None:
    config = assistant_config({})
    assert config == AssistantConfig(name="el asistente", tone="")


def test_name_and_tone_are_read() -> None:
    data = {"asistente": {"nombre": "Nova", "tono": "directo y con humor seco"}}
    assert assistant_config(data) == AssistantConfig(name="Nova", tone="directo y con humor seco")


def test_section_as_list_notifies_of_brackets() -> None:
    with pytest.raises(InvalidAssistantConfig, match="tabla"):
        assistant_config({"asistente": [{"nombre": "x"}]})


def test_name_not_textual_fails() -> None:
    with pytest.raises(InvalidAssistantConfig, match="nombre"):
        assistant_config({"asistente": {"nombre": 5}})


def test_field_too_long_fails() -> None:
    with pytest.raises(InvalidAssistantConfig, match=str(FIELD_LIMIT)):
        assistant_config({"asistente": {"tono": "x" * (FIELD_LIMIT + 1)}})


def test_explicit_empty_counts_as_absent() -> None:
    assert assistant_config({"asistente": {}}).name == "el asistente"
    assert assistant_config({"asistente": {"nombre": "   "}}).name == "el asistente"


def test_name_at_exact_limit_is_accepted() -> None:
    name = "x" * FIELD_LIMIT
    assert assistant_config({"asistente": {"nombre": name}}).name == name
