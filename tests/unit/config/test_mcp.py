import math
from pathlib import Path

import pytest

from proyecto_y.config.mcp import (
    ConfigMcp,
    InvalidMcpConfig,
    McpGrant,
    McpServer,
    add_mcp_denial,
    add_mcp_grant,
    config_mcp,
    retire_mcp_grant,
)
from proyecto_y.config.toml_io import read_toml


def test_empty_section_da_config_and_no_notices() -> None:
    config, notices = config_mcp({})
    assert config == ConfigMcp(servers=(), granted_items=(), denied_items=())
    assert notices == ()


def test_full_server_is_read() -> None:
    data = {
        "mcp": [
            {
                "id": "busqueda",
                "command": "npx",
                "args": ["-y", "@ejemplo/servidor"],
                "cwd": r"C:\donde\corre",
                "sale": False,
                "timeout_arranque": 15,
                "timeout_llamada": 45,
                "desactivado": True,
                "env": {"MODO": "prod"},
            }
        ]
    }
    config, notices = config_mcp(data)
    assert config.servers == (
        McpServer(
            id="busqueda",
            command="npx",
            args=("-y", "@ejemplo/servidor"),
            cwd=r"C:\donde\corre",
            leaves=False,
            startup_timeout=15.0,
            call_timeout=45.0,
            disabled=True,
            env={"MODO": "prod"},
        ),
    )
    assert notices == ()


def test_server_defaults() -> None:
    config, _ = config_mcp({"mcp": [{"id": "x", "command": "npx"}]})
    server = config.servers[0]
    assert server.args == ()
    assert server.cwd is None
    assert server.leaves is True
    assert server.startup_timeout == 30.0
    assert server.call_timeout == 60.0
    assert server.disabled is False
    assert server.env == {}


def test_mcp_as_table_notifies_of_brackets() -> None:
    with pytest.raises(InvalidMcpConfig, match=r"\[\[mcp\]\]"):
        config_mcp({"mcp": {"id": "x", "command": "npx"}})


def test_empty_id_fails() -> None:
    with pytest.raises(InvalidMcpConfig, match="id"):
        config_mcp({"mcp": [{"id": "", "command": "npx"}]})


def test_id_missing_failure() -> None:
    with pytest.raises(InvalidMcpConfig, match="id"):
        config_mcp({"mcp": [{"command": "npx"}]})


def test_id_duplicate_failure() -> None:
    with pytest.raises(InvalidMcpConfig, match="duplicado"):
        config_mcp(
            {
                "mcp": [
                    {"id": "x", "command": "npx"},
                    {"id": "x", "command": "otro"},
                ]
            }
        )


@pytest.mark.parametrize("id_invalid", ["no-vale", "1x", "con espacio"])
def test_id_not_identifier_failure(id_invalid: str) -> None:
    with pytest.raises(InvalidMcpConfig, match="id"):
        config_mcp({"mcp": [{"id": id_invalid, "command": "npx"}]})


def test_id_valid_identifier_passes() -> None:
    config, _ = config_mcp({"mcp": [{"id": "servidor_1", "command": "npx"}]})
    assert config.servers[0].id == "servidor_1"


@pytest.mark.parametrize("id_invalid", ["ñ", "café", "Ω"])
def test_id_non_ascii_failure(id_invalid: str) -> None:
    with pytest.raises(InvalidMcpConfig, match="id"):
        config_mcp({"mcp": [{"id": id_invalid, "command": "npx"}]})


def test_id_with_initial_underscore_still_valid() -> None:
    config, _ = config_mcp({"mcp": [{"id": "_x", "command": "npx"}]})
    assert config.servers[0].id == "_x"


@pytest.mark.parametrize("id_invalid", ["uno__sub", "__x", "x__"])
def test_id_with_double_underscore_failure(id_invalid: str) -> None:
    with pytest.raises(InvalidMcpConfig, match="id"):
        config_mcp({"mcp": [{"id": id_invalid, "command": "npx"}]})


def test_a_loose_script_below_still_holds() -> None:
    config, _ = config_mcp({"mcp": [{"id": "mi_servidor", "command": "npx"}]})
    assert config.servers[0].id == "mi_servidor"


def test_empty_command_fails() -> None:
    with pytest.raises(InvalidMcpConfig, match="command"):
        config_mcp({"mcp": [{"id": "x", "command": ""}]})


def test_missing_command_fails() -> None:
    with pytest.raises(InvalidMcpConfig, match="command"):
        config_mcp({"mcp": [{"id": "x"}]})


def test_relative_cwd_fails_with_absolute_in_message() -> None:
    with pytest.raises(InvalidMcpConfig, match="absoluta"):
        config_mcp({"mcp": [{"id": "x", "command": "npx", "cwd": r"donde\corre"}]})


def test_single_slash_cwd_is_not_absolute() -> None:
    with pytest.raises(InvalidMcpConfig, match="absoluta"):
        config_mcp({"mcp": [{"id": "x", "command": "npx", "cwd": r"\x"}]})


def test_absolute_cwd_with_normal_slash_is_valid() -> None:
    config, _ = config_mcp({"mcp": [{"id": "x", "command": "npx", "cwd": "C:/donde"}]})
    assert config.servers[0].cwd == "C:/donde"


@pytest.mark.parametrize("field_name", ["timeout_arranque", "timeout_llamada"])
@pytest.mark.parametrize("value", [0, -1, -0.5])
def test_non_positive_timeout_fails(field_name: str, value: float) -> None:
    with pytest.raises(InvalidMcpConfig, match=field_name):
        config_mcp({"mcp": [{"id": "x", "command": "npx", field_name: value}]})


@pytest.mark.parametrize("field_name", ["timeout_arranque", "timeout_llamada"])
@pytest.mark.parametrize("value", [math.inf, math.nan, 1e400])
def test_infinite_timeout_fails(field_name: str, value: float) -> None:
    with pytest.raises(InvalidMcpConfig, match=field_name):
        config_mcp({"mcp": [{"id": "x", "command": "npx", field_name: value}]})


def test_env_with_non_str_value_fails() -> None:
    with pytest.raises(InvalidMcpConfig, match="env"):
        config_mcp({"mcp": [{"id": "x", "command": "npx", "env": {"A": 5}}]})


def test_env_is_not_table_fails() -> None:
    with pytest.raises(InvalidMcpConfig, match="env"):
        config_mcp({"mcp": [{"id": "x", "command": "npx", "env": ["A=1"]}]})


def test_args_is_not_text_list_fails() -> None:
    with pytest.raises(InvalidMcpConfig, match="args"):
        config_mcp({"mcp": [{"id": "x", "command": "npx", "args": [1, 2]}]})


def test_mcp_granted_is_read() -> None:
    data = {"mcp_concedido": [{"id": "busqueda", "fingerprint": "sha256:abc"}]}
    config, _ = config_mcp(data)
    assert config.granted_items == (McpGrant(id="busqueda", fingerprint="sha256:abc"),)


def test_mcp_denied_is_read() -> None:
    data = {"mcp_denegado": [{"id": "otro"}]}
    config, _ = config_mcp(data)
    assert config.denied_items == ("otro",)


def test_mcp_granted_without_fingerprint_fails() -> None:
    with pytest.raises(InvalidMcpConfig, match="fingerprint"):
        config_mcp({"mcp_concedido": [{"id": "x"}]})


def test_mcp_denied_without_id_failure() -> None:
    with pytest.raises(InvalidMcpConfig, match="id"):
        config_mcp({"mcp_denegado": [{}]})


@pytest.mark.parametrize(
    "name_var",
    ["API_KEY", "api_key", "TOKEN", "my_secret", "DB_PASSWORD", "AuthHeader"],
)
def test_env_with_credential_name_notifies(name_var: str) -> None:
    data = {"mcp": [{"id": "x", "command": "npx", "env": {name_var: "valor"}}]}
    config, notices = config_mcp(data)
    assert config.servers[0].env == {name_var: "valor"}
    assert len(notices) == 1
    assert name_var in notices[0]


def test_env_with_normal_name_does_not_notify() -> None:
    data = {"mcp": [{"id": "x", "command": "npx", "env": {"MODO": "prod"}}]}
    _, notices = config_mcp(data)
    assert notices == ()


def test_multiple_servers_accumulate_notices_from_multiple() -> None:
    data = {
        "mcp": [
            {"id": "a", "command": "npx", "env": {"A_TOKEN": "1"}},
            {"id": "b", "command": "npx", "env": {"B_SECRET": "2"}},
        ]
    }
    _, notices = config_mcp(data)
    assert len(notices) == 2


def test_add_grant_creates_section_if_missing(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[[mcp]]\nid = "x"\ncommand = "npx"\n')
    add_mcp_grant(path, "x", "sha256:abc")
    raw_value = path.read_bytes()
    assert not raw_value.startswith(b"\xef\xbb\xbf")
    data = read_toml(path)
    assert data["mcp_concedido"] == [{"id": "x", "fingerprint": "sha256:abc"}]
    config, _ = config_mcp(data)
    assert config.granted_items == (McpGrant(id="x", fingerprint="sha256:abc"),)


def test_adding_grant_replaces_existing_fingerprint(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[[mcp_concedido]]\nid = "x"\nfingerprint = "sha256:viejo"\n')
    add_mcp_grant(path, "x", "sha256:nuevo")
    data = read_toml(path)
    assert data["mcp_concedido"] == [{"id": "x", "fingerprint": "sha256:nuevo"}]


def test_adding_grant_does_not_touch_others_ids(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[[mcp_concedido]]\nid = "otro"\nfingerprint = "sha256:x"\n')
    add_mcp_grant(path, "x", "sha256:nuevo")
    data = read_toml(path)
    assert {"id": "otro", "fingerprint": "sha256:x"} in data["mcp_concedido"]
    assert {"id": "x", "fingerprint": "sha256:nuevo"} in data["mcp_concedido"]
    assert len(data["mcp_concedido"]) == 2


def test_adding_grant_is_idempotent_byte_by_byte_with_same_fingerprint(
    tmp_path: Path,
) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[[mcp_concedido]]\nid = "x"\nfingerprint = "sha256:abc"\n')
    before = path.read_bytes()
    add_mcp_grant(path, "x", "sha256:abc")
    assert path.read_bytes() == before


def test_adding_grant_preserves_the_rest_of_the_file_byte_by_byte(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    content = (
        b'[[proveedor]]\r\nid = "local"\r\ntipo = "ollama"\r\nmodelo = "m"\r\n'
        b"\r\n"
        b'[[mcp]]\r\nid = "x"\r\ncommand = "npx"\r\n'
        b"\r\n"
        b"[permisos]\r\n"
        b'carpetas = ["C:\\\\a"]\r\n'
    )
    path.write_bytes(content)
    add_mcp_grant(path, "x", "sha256:abc")
    raw_value = path.read_bytes()
    permission_index = content.index(b"[permisos]")
    assert raw_value.startswith(content[:permission_index])
    data = read_toml(path)
    assert data["mcp_concedido"] == [{"id": "x", "fingerprint": "sha256:abc"}]
    assert data["proveedor"][0]["id"] == "local"
    assert data["permisos"]["carpetas"] == [r"C:\a"]


def test_adding_grant_tolerates_header_with_comment(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    content = (
        "[asistente]\n"
        'nombre = "Nova"\n'
        "\n"
        "[[mcp_concedido]]  # concedido a mano\n"
        'id = "viejo"\n'
        'fingerprint = "sha256:v"\n'
        "\n"
        "[delegacion]  # frontera\n"
        'modo = "activo"\n'
    )
    path.write_text(content, encoding="utf-8")
    add_mcp_grant(path, "x", "sha256:abc")
    data = read_toml(path)
    assert {"id": "viejo", "fingerprint": "sha256:v"} in data["mcp_concedido"]
    assert {"id": "x", "fingerprint": "sha256:abc"} in data["mcp_concedido"]
    assert data["asistente"] == {"nombre": "Nova"}
    assert data["delegacion"] == {"modo": "activo"}


def test_add_grant_header_cited_activates_guard_instead_of_corrupting(
    tmp_path: Path,
) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[["mcp_concedido"]]\nid = "x"\nfingerprint = "sha256:v"\n')
    before = path.read_bytes()
    with pytest.raises(InvalidMcpConfig):
        add_mcp_grant(path, "x", "sha256:nuevo")
    assert path.read_bytes() == before


def test_add_grant_header_inside_multiline_string_activates_guard(
    tmp_path: Path,
) -> None:
    path = tmp_path / "proveedores.toml"
    content = '[otra]\ntexto = """\n[[mcp_concedido]]\n"""\n'
    path.write_text(content, encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(InvalidMcpConfig, match="otra seccion"):
        add_mcp_grant(path, "x", "sha256:v")
    assert path.read_bytes() == before


def test_adding_denial_creates_section_if_missing(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[[mcp]]\nid = "x"\ncommand = "npx"\n')
    add_mcp_denial(path, "x")
    data = read_toml(path)
    assert data["mcp_denegado"] == [{"id": "x"}]
    config, _ = config_mcp(data)
    assert config.denied_items == ("x",)


def test_add_denial_is_idempotent_byte_by_byte(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[[mcp_denegado]]\nid = "x"\n')
    before = path.read_bytes()
    add_mcp_denial(path, "x")
    assert path.read_bytes() == before


def test_adding_denial_adds_along_with_others(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[[mcp_denegado]]\nid = "otro"\n')
    add_mcp_denial(path, "x")
    data = read_toml(path)
    assert {"id": "otro"} in data["mcp_denegado"]
    assert {"id": "x"} in data["mcp_denegado"]
    assert len(data["mcp_denegado"]) == 2


def test_retire_grant_removes_block(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[[mcp_concedido]]\nid = "x"\nfingerprint = "sha256:v"\n')
    retire_mcp_grant(path, "x")
    data = read_toml(path)
    assert data.get("mcp_concedido", []) == []


def test_retire_grant_leaves_others_ids(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(
        b'[[mcp_concedido]]\nid = "x"\nfingerprint = "sha256:x"\n'
        b"\n"
        b'[[mcp_concedido]]\nid = "y"\nfingerprint = "sha256:y"\n'
    )
    retire_mcp_grant(path, "x")
    data = read_toml(path)
    assert data["mcp_concedido"] == [{"id": "y", "fingerprint": "sha256:y"}]


def test_retire_grant_is_byte_by_byte_idempotent_if_not_already(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[[mcp_concedido]]\nid = "y"\nfingerprint = "sha256:y"\n')
    before = path.read_bytes()
    retire_mcp_grant(path, "x")
    assert path.read_bytes() == before


def test_retire_grant_on_file_without_section_touches_nothing(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[[mcp]]\nid = "x"\ncommand = "npx"\n')
    before = path.read_bytes()
    retire_mcp_grant(path, "x")
    assert path.read_bytes() == before
