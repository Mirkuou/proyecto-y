import codecs
from pathlib import Path

import pytest
from keyring.errors import KeyringLocked

from proyecto_y.providers.catalog import ProviderCatalog, ProviderConfigError

TOML_BASE = """
[[proveedor]]
id            = "local"
tipo          = "ollama"
modelo        = "qwen3.5:9b"
context_limit = 32768

[[proveedor]]
id            = "openrouter"
tipo          = "openai_compatible"
base_url      = "https://openrouter.ai/api/v1"
modelo        = "anthropic/claude-sonnet-4.5"
context_limit = 200000
"""


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "proveedores.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_a_toml_with_utf_8_bom_reads_the_same(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(codecs.BOM_UTF8 + TOML_BASE.encode("utf-8"))
    catalog = ProviderCatalog.from_toml(path)
    assert "local" in catalog.available()


def test_instantiate_declared_providers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("proyecto_y.providers.catalog.get_api_key", lambda _: "k")
    catalog = ProviderCatalog.from_toml(_write(tmp_path, TOML_BASE))
    assert set(catalog.available()) == {"local", "openrouter"}
    assert catalog.get("local").model == "qwen3.5:9b"


def test_add_new_destination_does_not_require_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("proyecto_y.providers.catalog.get_api_key", lambda _: "k")
    extended = (
        TOML_BASE
        + """
[[proveedor]]
id       = "groq"
tipo     = "openai_compatible"
base_url = "https://api.groq.com/openai/v1"
modelo   = "llama-3.3-70b"
"""
    )
    catalog = ProviderCatalog.from_toml(_write(tmp_path, extended))
    assert "groq" in catalog.available()


def test_a_remote_provider_without_a_key_does_not_appear(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("proyecto_y.providers.catalog.get_api_key", lambda _: None)
    catalog = ProviderCatalog.from_toml(_write(tmp_path, TOML_BASE))
    assert catalog.available() == ["local"]


def test_an_unknown_type_fails_to_start(tmp_path: Path) -> None:
    bad = """
[[proveedor]]
id     = "raro"
tipo   = "inventado"
modelo = "x"
"""
    with pytest.raises(ProviderConfigError, match="inventado"):
        ProviderCatalog.from_toml(_write(tmp_path, bad))


def test_missing_a_required_field(tmp_path: Path) -> None:
    incomplete = """
[[proveedor]]
id   = "sin_modelo"
tipo = "ollama"
"""
    with pytest.raises(ProviderConfigError, match="modelo"):
        ProviderCatalog.from_toml(_write(tmp_path, incomplete))


def test_openai_compatible_requires_base_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("proyecto_y.providers.catalog.get_api_key", lambda _: "k")
    no_url = """
[[proveedor]]
id     = "x"
tipo   = "openai_compatible"
modelo = "m"
"""
    with pytest.raises(ProviderConfigError, match="base_url"):
        ProviderCatalog.from_toml(_write(tmp_path, no_url))


def test_repeated_identifiers_are_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("proyecto_y.providers.catalog.get_api_key", lambda _: "k")
    duplicate = (
        TOML_BASE
        + """
[[proveedor]]
id     = "local"
tipo   = "ollama"
modelo = "otro"
"""
    )
    with pytest.raises(ProviderConfigError, match="duplicado"):
        ProviderCatalog.from_toml(_write(tmp_path, duplicate))


def test_auto_id_is_reserved(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_text('[[proveedor]]\nid = "auto"\ntipo = "ollama"\nmodelo = "m"\n', encoding="utf-8")
    with pytest.raises(ProviderConfigError, match="reservado"):
        ProviderCatalog.from_toml(path)


def test_consult_id_is_reserved(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_text('[[proveedor]]\nid = "consultar"\ntipo = "ollama"\nmodelo = "m"\n', encoding="utf-8")
    with pytest.raises(ProviderConfigError, match="reservado"):
        ProviderCatalog.from_toml(path)


def test_request_nonexistent_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("proyecto_y.providers.catalog.get_api_key", lambda _: "k")
    catalog = ProviderCatalog.from_toml(_write(tmp_path, TOML_BASE))
    with pytest.raises(KeyError):
        catalog.get("fantasma")


def test_a_single_pair_of_brackets_gives_an_understandable_error(tmp_path: Path) -> None:
    bad = """
[proveedor]
id     = "local"
tipo   = "ollama"
modelo = "qwen3.5:9b"
"""
    with pytest.raises(ProviderConfigError, match="DOBLES corchetes"):
        ProviderCatalog.from_toml(_write(tmp_path, bad))


def test_the_misspelled_word_does_not_pass_as_an_empty_catalog(tmp_path: Path) -> None:
    with pytest.raises(ProviderConfigError, match="ningun proveedor"):
        ProviderCatalog.from_toml(_write(tmp_path, '[[proveedores]]\nid = "x"\n'))


def test_an_invalid_toml_is_reported_as_such(tmp_path: Path) -> None:
    with pytest.raises(ProviderConfigError, match="no es TOML valido"):
        ProviderCatalog.from_toml(_write(tmp_path, "[[proveedor\nid = "))


def test_an_utf_16_toml_is_reported_as_invalid_and_not_as_a_traceback(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_text(
        '[[proveedor]]\nid = "local"\ntipo = "ollama"\nmodelo = "qwen3.5:9b"\n',
        encoding="utf-16",
    )
    with pytest.raises(ProviderConfigError, match="UTF-8"):
        ProviderCatalog.from_toml(path)


def test_a_nonexistent_file_is_reported_with_its_path(tmp_path: Path) -> None:
    with pytest.raises(ProviderConfigError, match="No existe"):
        ProviderCatalog.from_toml(tmp_path / "no_esta.toml")


def test_a_path_that_is_a_directory_is_reported_as_such(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.mkdir()
    with pytest.raises(ProviderConfigError, match="No se puede leer"):
        ProviderCatalog.from_toml(path)


def test_two_blocks_with_the_same_id_are_detected_even_if_the_first_is_discarded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys = {"dup": None}
    monkeypatch.setattr("proyecto_y.providers.catalog.get_api_key", lambda pid: keys.get(pid))
    duplicate = """
[[proveedor]]
id       = "dup"
tipo     = "openai_compatible"
base_url = "https://uno.ejemplo/v1"
modelo   = "a"

[[proveedor]]
id       = "dup"
tipo     = "openai_compatible"
base_url = "https://dos.ejemplo/v1"
modelo   = "b"
"""
    with pytest.raises(ProviderConfigError, match="duplicado"):
        ProviderCatalog.from_toml(_write(tmp_path, duplicate))


def test_a_provider_without_a_key_is_listed_as_omitted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("proyecto_y.providers.catalog.get_api_key", lambda _: None)
    catalog = ProviderCatalog.from_toml(_write(tmp_path, TOML_BASE))
    assert "openrouter" not in catalog.available()
    assert "openrouter" in catalog.omitted()


def test_a_context_limit_that_is_not_a_number_is_reported_with_its_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("proyecto_y.providers.catalog.get_api_key", lambda _: "k")
    bad = """
[[proveedor]]
id            = "local"
tipo          = "ollama"
modelo        = "qwen3.5:9b"
context_limit = "muchos"
"""
    with pytest.raises(ProviderConfigError, match="context_limit"):
        ProviderCatalog.from_toml(_write(tmp_path, bad))


def test_two_ollamas_or_two_anthropics_with_different_ids_report_different_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("proyecto_y.providers.catalog.get_api_key", lambda _: "k")
    two_blocks = """
[[proveedor]]
id     = "casa"
tipo   = "ollama"
modelo = "qwen3.5:9b"

[[proveedor]]
id     = "trabajo"
tipo   = "ollama"
modelo = "qwen3.5:9b"

[[proveedor]]
id     = "claude-principal"
tipo   = "anthropic"
modelo = "claude-sonnet-4-5"

[[proveedor]]
id     = "claude-secundaria"
tipo   = "anthropic"
modelo = "claude-sonnet-4-5"
"""
    catalog = ProviderCatalog.from_toml(_write(tmp_path, two_blocks))
    assert catalog.get("casa").name == "casa"
    assert catalog.get("trabajo").name == "trabajo"
    assert catalog.get("casa").name != catalog.get("trabajo").name
    assert catalog.get("claude-principal").name == "claude-principal"
    assert catalog.get("claude-secundaria").name == "claude-secundaria"
    assert catalog.get("claude-principal").name != catalog.get("claude-secundaria").name


def test_credential_store_failure_reported_as_config_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _is_blocked(_identifier: str) -> str | None:
        raise KeyringLocked("almacen bloqueado")

    monkeypatch.setattr("proyecto_y.providers.catalog.get_api_key", _is_blocked)
    with pytest.raises(ProviderConfigError, match="almacen de credenciales"):
        ProviderCatalog.from_toml(_write(tmp_path, TOML_BASE))


def test_non_textual_base_url_in_ollama_does_not_blow_up_when_building(tmp_path: Path) -> None:
    bad = """
[[proveedor]]
id            = "local"
tipo          = "ollama"
modelo        = "qwen3.5:9b"
base_url      = 8080
"""
    catalog = ProviderCatalog.from_toml(_write(tmp_path, bad))
    assert catalog.available() == ["local"]


def test_an_ollama_pointing_to_another_machine_is_remote(tmp_path: Path) -> None:
    outside = """
[[proveedor]]
id       = "vecino"
tipo     = "ollama"
modelo   = "qwen3.5:9b"
base_url = "http://192.168.1.50:11434"
"""
    catalog = ProviderCatalog.from_toml(_write(tmp_path, outside))
    assert catalog.get("vecino").is_remote is True


def test_an_ollama_on_this_machine_remains_local(tmp_path: Path) -> None:
    inside = """
[[proveedor]]
id     = "por_defecto"
tipo   = "ollama"
modelo = "qwen3.5:9b"

[[proveedor]]
id       = "por_nombre"
tipo     = "ollama"
modelo   = "qwen3.5:9b"
base_url = "http://localhost:11434"
"""
    catalog = ProviderCatalog.from_toml(_write(tmp_path, inside))
    assert catalog.get("por_defecto").is_remote is False
    assert catalog.get("por_nombre").is_remote is False


def test_an_ollama_base_url_that_hides_host_is_considered_remote(
    tmp_path: Path,
) -> None:
    rare = """
[[proveedor]]
id       = "sin_host"
tipo     = "ollama"
modelo   = "m"
base_url = "http://"

[[proveedor]]
id       = "numerico"
tipo     = "ollama"
modelo   = "m"
base_url = 8080
"""
    catalog = ProviderCatalog.from_toml(_write(tmp_path, rare))
    assert catalog.get("sin_host").is_remote is True
    assert catalog.get("numerico").is_remote is True


def test_a_base_url_without_schema_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("proyecto_y.providers.catalog.get_api_key", lambda _: "k")
    bad = """
[[proveedor]]
id       = "raro"
tipo     = "openai_compatible"
base_url = "htp://localhost:1234/v1"
modelo   = "m"
"""
    with pytest.raises(ProviderConfigError, match="base_url"):
        ProviderCatalog.from_toml(_write(tmp_path, bad))
