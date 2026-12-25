import codecs
from pathlib import Path

import pytest

from proyecto_y.config.permissions import (
    InvalidPermissionsConfig,
    PermissionsConfig,
    add_denied,
    add_folder,
    permissions_config,
)
from proyecto_y.config.toml_io import read_toml


def test_section_da_returns_three_empty_tuples() -> None:
    config = permissions_config({})
    assert config == PermissionsConfig(folders=(), denied_folders=(), override_protected=())


def test_three_lists_read_as_str_tuples() -> None:
    data = {
        "permisos": {
            "carpetas": [r"C:\Users\ana\Documentos", r"D:\proyectos"],
            "denegadas": [r"C:\Users\ana\privado"],
            "anular_protegidos": [r"C:\Users\ana\.aws"],
        }
    }
    config = permissions_config(data)
    assert config.folders == (r"C:\Users\ana\Documentos", r"D:\proyectos")
    assert config.denied_folders == (r"C:\Users\ana\privado",)
    assert config.override_protected == (r"C:\Users\ana\.aws",)


def test_section_as_list_notifies_of_brackets() -> None:
    with pytest.raises(InvalidPermissionsConfig, match="tabla"):
        permissions_config({"permisos": [{"carpetas": [r"C:\x"]}]})


@pytest.mark.parametrize("field_name", ["carpetas", "denegadas", "anular_protegidos"])
def test_non_textual_input_fails_by_naming_the_field(field_name: str) -> None:
    with pytest.raises(InvalidPermissionsConfig, match=field_name):
        permissions_config({"permisos": {field_name: [5]}})


@pytest.mark.parametrize("field_name", ["carpetas", "denegadas", "anular_protegidos"])
def test_empty_input_fails(field_name: str) -> None:
    with pytest.raises(InvalidPermissionsConfig, match="vacia"):
        permissions_config({"permisos": {field_name: [""]}})


@pytest.mark.parametrize("field_name", ["carpetas", "denegadas", "anular_protegidos"])
def test_relative_path_failure(field_name: str) -> None:
    with pytest.raises(InvalidPermissionsConfig, match="absoluta"):
        permissions_config({"permisos": {field_name: [r"docs\notas"]}})


def test_list_is_not_list_fails() -> None:
    with pytest.raises(InvalidPermissionsConfig, match="carpetas"):
        permissions_config({"permisos": {"carpetas": r"C:\x"}})


def test_windows_only_bar_is_not_absolute_for_pure_windows_path() -> None:
    with pytest.raises(InvalidPermissionsConfig, match="absoluta"):
        permissions_config({"permisos": {"carpetas": [r"\x"]}})


def test_path_with_unit_and_bar_is_normal() -> None:
    config = permissions_config({"permisos": {"carpetas": ["C:/x"]}})
    assert config.folders == ("C:/x",)


def test_add_folder_creates_section_if_missing(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[[proveedor]]\nid = "local"\ntipo = "ollama"\nmodelo = "m"\n')
    add_folder(path, r"C:\x")
    raw_value = path.read_bytes()
    assert not raw_value.startswith(b"\xef\xbb\xbf")
    data = read_toml(path)
    assert data["permisos"]["carpetas"] == [r"C:\x"]
    assert permissions_config(data).folders == (r"C:\x",)


def test_add_folder_adds_to_existing_list(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[permisos]\ncarpetas = ["C:\\\\a"]\n')
    add_folder(path, r"C:\b")
    data = read_toml(path)
    assert data["permisos"]["carpetas"] == [r"C:\a", r"C:\b"]


def test_add_folder_is_idempotent_byte_by_byte(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[permisos]\ncarpetas = ["C:\\\\a"]\n')
    before = path.read_bytes()
    add_folder(path, r"C:\a")
    assert path.read_bytes() == before


def test_add_folder_is_idempotent_ignores_case(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[permisos]\ncarpetas = ["C:\\\\X"]\n')
    add_folder(path, r"c:\x")
    data = read_toml(path)
    assert data["permisos"]["carpetas"] == [r"C:\X"]


def test_add_denial_creates_section_if_missing(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[[proveedor]]\nid = "local"\ntipo = "ollama"\nmodelo = "m"\n')
    add_denied(path, r"C:\secreto")
    data = read_toml(path)
    assert data["permisos"]["denegadas"] == [r"C:\secreto"]
    assert permissions_config(data).denied_folders == (r"C:\secreto",)


def test_add_denied_appends_to_existing_list(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[permisos]\ndenegadas = ["C:\\\\a"]\n')
    add_denied(path, r"C:\b")
    data = read_toml(path)
    assert data["permisos"]["denegadas"] == [r"C:\a", r"C:\b"]


def test_add_denial_is_idempotent_byte_by_byte(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[permisos]\ndenegadas = ["C:\\\\a"]\n')
    before = path.read_bytes()
    add_denied(path, r"C:\a")
    assert path.read_bytes() == before


def test_add_folder_preserves_the_rest_of_the_file_byte_by_byte(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    content = (
        b'[[proveedor]]\r\nid = "local"\r\ntipo = "ollama"\r\nmodelo = "m"\r\n'
        b"\r\n"
        b"[permisos]\r\n"
        b'carpetas = ["C:\\\\a"]\r\n'
        b"\r\n"
        b"[[marcado]]\r\n"
        b'tipo   = "dni"\r\n'
        b'accion = "denegar"\r\n'
    )
    path.write_bytes(content)
    add_folder(path, r"C:\b")
    raw_value = path.read_bytes()
    permission_index = content.index(b"[permisos]")
    marked_index = content.index(b"[[marcado]]")
    assert raw_value.startswith(content[:permission_index])
    assert raw_value.endswith(content[marked_index:])
    data = read_toml(path)
    assert data["permisos"]["carpetas"] == [r"C:\a", r"C:\b"]
    assert data["marcado"] == [{"tipo": "dni", "accion": "denegar"}]
    assert data["proveedor"][0]["id"] == "local"


def test_add_folder_does_not_overwrite_existing_denied(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[permisos]\ncarpetas = ["C:\\\\a"]\ndenegadas = ["C:\\\\secreto"]\n')
    add_folder(path, r"C:\b")
    data = read_toml(path)
    assert data["permisos"]["carpetas"] == [r"C:\a", r"C:\b"]
    assert data["permisos"]["denegadas"] == [r"C:\secreto"]


def test_header_with_comment_does_not_duplicate_or_lose_sections(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    content = (
        "[asistente]\n"
        'nombre = "Nova"\n'
        'tono = "directo"\n'
        "\n"
        "[permisos]  # el toque personal\n"
        'carpetas = ["C:\\\\a"]\n'
        "\n"
        "[delegacion]  # frontera\n"
        'modo = "activo"\n'
    )
    path.write_text(content, encoding="utf-8")
    add_folder(path, r"C:\b")
    data = read_toml(path)
    assert data["permisos"]["carpetas"] == [r"C:\a", r"C:\b"]
    assert data["asistente"] == {"nombre": "Nova", "tono": "directo"}
    assert data["delegacion"] == {"modo": "activo"}


def test_indented_header_is_recognized(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    content = (
        "[[proveedor]]\n"
        'id = "local"\n'
        "\n"
        "  [permisos]\n"
        'carpetas = ["C:\\\\a"]\n'
        "\n"
        "  [[marcado]]\n"
        'tipo   = "dni"\n'
        'accion = "denegar"\n'
    )
    path.write_text(content, encoding="utf-8")
    add_folder(path, r"C:\b")
    data = read_toml(path)
    assert data["permisos"]["carpetas"] == [r"C:\a", r"C:\b"]
    assert data["marcado"] == [{"tipo": "dni", "accion": "denegar"}]


def test_comment_inside_permissions_survives(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    content = '[permisos]\n# ojo: esta carpeta tiene fotos del viaje\ncarpetas = ["C:\\\\a"]\n'
    path.write_text(content, encoding="utf-8")
    add_folder(path, r"C:\b")
    raw_value = path.read_text(encoding="utf-8")
    assert "# ojo: esta carpeta tiene fotos del viaje" in raw_value
    data = read_toml(path)
    assert data["permisos"]["carpetas"] == [r"C:\a", r"C:\b"]


def test_unknown_key_within_permissions_survives(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    content = '[permisos]\ncarpetas = ["C:\\\\a"]\nfuturo = "algo que este modulo no conoce"\n'
    path.write_text(content, encoding="utf-8")
    add_folder(path, r"C:\b")
    data = read_toml(path)
    assert data["permisos"]["carpetas"] == [r"C:\a", r"C:\b"]
    assert data["permisos"]["futuro"] == "algo que este modulo no conoce"


def test_malformed_folders_fail_and_do_not_touch_the_file(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[permisos]\ncarpetas = "C:\\\\a"\n')
    before = path.read_bytes()
    with pytest.raises(InvalidPermissionsConfig):
        add_folder(path, r"C:\b")
    assert path.read_bytes() == before


def test_add_folder_tolerates_input_bom(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(codecs.BOM_UTF8 + b'[[proveedor]]\nid = "local"\ntipo = "ollama"\nmodelo = "m"\n')
    add_folder(path, r"C:\x")
    raw_value = path.read_bytes()
    assert not raw_value.startswith(codecs.BOM_UTF8)
    data = read_toml(path)
    assert data["permisos"]["carpetas"] == [r"C:\x"]
    assert data["proveedor"][0]["id"] == "local"


def test_unrecognized_cited_header_triggers_guard_instead_of_corruption(
    tmp_path: Path,
) -> None:
    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'["permisos"]\ncarpetas = ["C:\\\\a"]\n')
    before = path.read_bytes()
    with pytest.raises(InvalidPermissionsConfig):
        add_folder(path, r"C:\b")
    assert path.read_bytes() == before


def test_existing_multiline_array_survives_halfway_through_file(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    content = (
        "[permisos]\n"
        "carpetas = [\n"
        '    "C:\\\\a",\n'
        '    "C:\\\\b",\n'
        "]\n"
        "\n"
        "[[marcado]]\n"
        'tipo   = "dni"\n'
        'accion = "denegar"\n'
    )
    path.write_text(content, encoding="utf-8")
    add_folder(path, r"C:\c")
    data = read_toml(path)
    assert data["permisos"]["carpetas"] == [r"C:\a", r"C:\b", r"C:\c"]
    assert data["marcado"] == [{"tipo": "dni", "accion": "denegar"}]


def test_existing_multiline_array_survives_to_end_of_file(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    content = '[[proveedor]]\nid = "local"\n\n[permisos]\ncarpetas = [\n    "C:\\\\a",\n]\n'
    path.write_text(content, encoding="utf-8")
    add_folder(path, r"C:\b")
    data = read_toml(path)
    assert data["permisos"]["carpetas"] == [r"C:\a", r"C:\b"]
    assert data["proveedor"][0]["id"] == "local"


def test_permissions_inside_active_multiline_string_triggers_guard_for_other_sections(
    tmp_path: Path,
) -> None:
    path = tmp_path / "proveedores.toml"
    content = '[otra]\ntexto = """\n[permisos]\n"""\n'
    path.write_text(content, encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(InvalidPermissionsConfig, match="otra seccion"):
        add_folder(path, r"C:\x")
    assert path.read_bytes() == before


def test_guarding_catch_body_that_does_not_save_intended(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import proyecto_y.config.permissions as mod_permissions

    path = tmp_path / "proveedores.toml"
    path.write_bytes(b"")
    before = path.read_bytes()
    monkeypatch.setattr(
        mod_permissions,
        "_permissions_body",
        lambda current_ones, preserved: 'carpetas = ["C:\\\\OTRA-COSA"]\n',
    )
    with pytest.raises(InvalidPermissionsConfig, match="no guardo"):
        add_folder(path, r"C:\x")
    assert path.read_bytes() == before


def test_guard_catches_loss_of_foreign_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import proyecto_y.config.permissions as mod_permissions

    path = tmp_path / "proveedores.toml"
    path.write_bytes(b'[permisos]\ncarpetas = ["C:\\\\a"]\nfuturo = "dato importante"\n')
    before = path.read_bytes()
    monkeypatch.setattr(
        mod_permissions,
        "_permissions_body",
        lambda current_ones, preserved: 'carpetas = ["C:\\\\a", "C:\\\\b"]\n',
    )
    with pytest.raises(InvalidPermissionsConfig, match="perdio"):
        add_folder(path, r"C:\b")
    assert path.read_bytes() == before


def test_the_next_header_remains_in_place_along_with_its_data(tmp_path: Path) -> None:
    path = tmp_path / "proveedores.toml"
    content = '[permisos]\ncarpetas = ["C:\\\\a"]\n[delegacion]  # frontera\nmodo = "activo"\n\nextra_dato = "algo"\n'
    path.write_text(content, encoding="utf-8")
    add_folder(path, r"C:\b")
    raw_value = path.read_text(encoding="utf-8")
    assert raw_value == (
        "[permisos]\n"
        'carpetas = ["C:\\\\a", "C:\\\\b"]\n'
        "[delegacion]  # frontera\n"
        'modo = "activo"\n'
        "\n"
        'extra_dato = "algo"\n'
    )
