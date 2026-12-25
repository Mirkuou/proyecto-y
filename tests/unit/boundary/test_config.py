import codecs
import tomllib
from pathlib import Path

import pytest

from proyecto_y.boundary.config import (
    add_marked,
    boundary_config,
    boundary_config_of,
    builtin_actions,
    regex_marked,
)
from proyecto_y.providers.catalog import ProviderConfigError


def test_no_sections_is_valid_and_returns_defaults() -> None:
    config = boundary_config({})
    assert config.mode == "observar"
    assert config.rules == ()
    assert config.marked == ()


def test_builtin_integrals_active_by_default_ask_question() -> None:
    conversation_actions = builtin_actions(boundary_config({}))
    assert conversation_actions == {
        "dni": "preguntar",
        "nie": "preguntar",
        "iban": "preguntar",
        "tarjeta": "preguntar",
    }


def test_a_marked_with_type_adjusts_action_but_does_not_activate() -> None:
    data = {"marcado": [{"tipo": "dni", "accion": "denegar"}]}
    conversation_actions = builtin_actions(boundary_config(data))
    assert conversation_actions["dni"] == "denegar"
    assert conversation_actions["iban"] == "preguntar"


def test_two_markers_of_same_type_last_one_wins() -> None:
    data = {
        "marcado": [
            {"tipo": "dni", "accion": "preguntar"},
            {"tipo": "dni", "accion": "denegar"},
        ]
    }
    conversation_actions = builtin_actions(boundary_config(data))
    assert conversation_actions["dni"] == "denegar"


def test_a_complete_rule_is_read() -> None:
    data = {
        "delegacion": {"modo": "activo"},
        "regla": [
            {
                "nombre": "revisiones largas",
                "si_contiene": ["revisa este codigo", "code review"],
                "proveedor": "anthropic",
            }
        ],
    }
    config = boundary_config(data)
    assert config.mode == "activo"
    assert config.rules[0].name == "revisiones largas"
    assert config.rules[0].if_contains == ("revisa este codigo", "code review")
    assert config.rules[0].provider == "anthropic"


def test_a_marked_regex_compiles_and_takes_name() -> None:
    data = {
        "marcado": [
            {
                "nombre": "cosas del trabajo",
                "regex": "NominaEmpresa|ProyectoSecreto",
                "accion": "denegar",
            }
        ]
    }
    regexes = regex_marked(boundary_config(data))
    assert len(regexes) == 1
    name, pattern, action = regexes[0]
    assert name == "cosas del trabajo"
    assert pattern.search("la nominaempresa de marzo")
    assert action == "denegar"


def test_unknown_mode_fails() -> None:
    with pytest.raises(ProviderConfigError, match="observar"):
        boundary_config({"delegacion": {"modo": "yolo"}})


def test_consultation_fields_have_defaults() -> None:
    config = boundary_config({})
    assert config.consultant is None
    assert config.consultation_context == "pregunta"
    assert config.consultation_messages == 6
    assert config.consultation_tool == "no"


def test_consultation_fields_are_read() -> None:
    data = {
        "delegacion": {
            "consultor": "anthropic",
            "consulta_contexto": "reciente",
            "consulta_mensajes": 3,
            "consulta_herramienta": "si",
        }
    }
    config = boundary_config(data)
    assert (
        config.consultant,
        config.consultation_context,
        config.consultation_messages,
        config.consultation_tool,
    ) == ("anthropic", "reciente", 3, "si")


def test_unknown_context_consultation_fails() -> None:
    with pytest.raises(ProviderConfigError, match="consulta_contexto"):
        boundary_config({"delegacion": {"consulta_contexto": "resumen"}})


def test_unknown_tool_consultation_fails() -> None:
    with pytest.raises(ProviderConfigError, match="consulta_herramienta"):
        boundary_config({"delegacion": {"consulta_herramienta": "auto"}})


def test_non_positive_messages_consultation_fails() -> None:
    with pytest.raises(ProviderConfigError, match="consulta_mensajes"):
        boundary_config({"delegacion": {"consulta_mensajes": 0}})


def test_boolean_message_consultation_fails() -> None:
    with pytest.raises(ProviderConfigError, match="consulta_mensajes"):
        boundary_config({"delegacion": {"consulta_mensajes": True}})


def test_number_as_text_message_consultation_fails() -> None:
    with pytest.raises(ProviderConfigError, match="consulta_mensajes"):
        boundary_config({"delegacion": {"consulta_mensajes": "6"}})


def test_consultor_not_textual_fails() -> None:
    with pytest.raises(ProviderConfigError, match="consultor"):
        boundary_config({"delegacion": {"consultor": 7}})


def test_empty_consultant_fails() -> None:
    with pytest.raises(ProviderConfigError, match="consultor"):
        boundary_config({"delegacion": {"consultor": ""}})


def test_rule_without_name_fails() -> None:
    with pytest.raises(ProviderConfigError, match="nombre"):
        boundary_config({"regla": [{"si_contiene": ["a"], "proveedor": "p"}]})


def test_rule_with_empty_name_fails() -> None:
    with pytest.raises(ProviderConfigError, match="nombre"):
        boundary_config({"regla": [{"nombre": "", "si_contiene": ["a"], "proveedor": "p"}]})


def test_rule_without_provider_fails() -> None:
    with pytest.raises(ProviderConfigError, match="proveedor"):
        boundary_config({"regla": [{"nombre": "x", "si_contiene": ["a"]}]})


def test_rule_with_contains_empty_fails() -> None:
    with pytest.raises(ProviderConfigError, match="si_contiene"):
        boundary_config({"regla": [{"nombre": "x", "si_contiene": [], "proveedor": "p"}]})


def test_duplicate_rule_names_fail() -> None:
    rule = {"nombre": "x", "si_contiene": ["a"], "proveedor": "p"}
    with pytest.raises(ProviderConfigError, match="duplicado"):
        boundary_config({"regla": [rule, dict(rule)]})


def test_marking_with_type_and_regex_at_once_fails() -> None:
    with pytest.raises(ProviderConfigError, match=r"tipo.*regex|regex.*tipo"):
        boundary_config({"marcado": [{"tipo": "dni", "regex": "x"}]})


def test_marking_regex_without_name_fails() -> None:
    with pytest.raises(ProviderConfigError, match="nombre"):
        boundary_config({"marcado": [{"regex": "x"}]})


def test_marking_with_unknown_type_fails() -> None:
    with pytest.raises(ProviderConfigError, match="tipo"):
        boundary_config({"marcado": [{"tipo": "pasaporte"}]})


def test_marked_with_invalid_regex_fails_on_loading_not_on_evaluating() -> None:
    with pytest.raises(ProviderConfigError, match="regex"):
        boundary_config({"marcado": [{"nombre": "x", "regex": "["}]})


def test_marked_with_regex_as_list_fails() -> None:
    with pytest.raises(ProviderConfigError, match="regex"):
        boundary_config({"marcado": [{"nombre": "x", "regex": ["NominaEmpresa", "ProyectoSecreto"]}]})


def test_marked_with_empty_regex_fails() -> None:
    with pytest.raises(ProviderConfigError, match="regex"):
        boundary_config({"marcado": [{"nombre": "x", "regex": ""}]})


def test_marked_with_numeric_regex_fails() -> None:
    with pytest.raises(ProviderConfigError, match="regex"):
        boundary_config({"marcado": [{"nombre": "x", "regex": 7}]})


def test_marked_with_unknown_action_fails() -> None:
    with pytest.raises(ProviderConfigError, match="accion"):
        boundary_config({"marcado": [{"tipo": "dni", "accion": "avisar"}]})


def test_rule_as_simple_table_instead_of_list_notifies_brackets() -> None:
    with pytest.raises(ProviderConfigError, match="DOBLES"):
        boundary_config({"regla": {"nombre": "x"}})


def test_add_marking_writes_a_readable_block_without_bom(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[[proveedor]]\nid = "local"\ntipo = "ollama"\nmodelo = "m"\n')
    add_marked(path, "dni")
    raw_value = path.read_bytes()
    assert not raw_value.startswith(b"\xef\xbb\xbf")
    data = tomllib.loads(raw_value.decode("utf-8"))
    assert data["marcado"] == [{"tipo": "dni", "accion": "denegar"}]
    assert builtin_actions(boundary_config(data))["dni"] == "denegar"


def test_add_marking_in_crlf_file_without_final_line_break_is_parsed(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[[proveedor]]\r\nid = "local"\r\ntipo = "ollama"\r\nmodelo = "m"')
    add_marked(path, "dni")
    raw_value = path.read_bytes()
    index = raw_value.index(b"# Anadido")
    assert raw_value[index - 1 : index] == b"\n"
    config = boundary_config_of(path)
    assert builtin_actions(config)["dni"] == "denegar"


def test_add_marking_with_non_integrated_type_fails() -> None:
    with pytest.raises(ValueError):
        add_marked(Path("da igual"), "regex:x")


def test_config_boundary_of_broken_toml_fails(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_text("esto no es TOML valido [[[", encoding="utf-8")
    with pytest.raises(ProviderConfigError):
        boundary_config_of(path)


def test_config_tolerance_for_utf_8_bom(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(codecs.BOM_UTF8 + b'[delegacion]\nmodo = "activo"\n')
    config = boundary_config_of(path)
    assert config.mode == "activo"
