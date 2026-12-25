import tomllib
from pathlib import Path

import pytest

from proyecto_y.config import paths


def test_uses_localappdata_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(paths.ENV_VARIABLE, raising=False)
    monkeypatch.setenv("LOCALAPPDATA", r"C:\datos")
    assert paths.data_dir() == Path(r"C:\datos") / "proyecto_y"


def test_the_environment_variable_sends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCALAPPDATA", r"C:\datos")
    monkeypatch.setenv(paths.ENV_VARIABLE, r"D:\otro sitio")
    assert paths.data_dir() == Path(r"D:\otro sitio")


def test_without_localappdata_falls_to_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(paths.ENV_VARIABLE, raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert paths.data_dir() == tmp_path / ".proyecto_y"


def test_the_base_and_config_hang_from_the_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(paths.ENV_VARIABLE, r"D:\sitio")
    assert paths.db_path() == Path(r"D:\sitio") / "proyecto_y.db"
    assert paths.config_path() == Path(r"D:\sitio") / "proveedores.toml"


def test_the_appearance_preference_hangs_on_the_directory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(paths.ENV_VARIABLE, str(tmp_path))
    assert paths.interface_path() == paths.data_dir() / "interfaz.toml"
    assert paths.interface_path() == tmp_path / "interfaz.toml"


def test_user_theme_folder_hangs_on_directory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(paths.ENV_VARIABLE, str(tmp_path))
    assert paths.themes_folder() == paths.data_dir() / "temas"
    assert paths.themes_folder() == tmp_path / "temas"


def test_the_environment_variable_must_be_absolute(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(paths.ENV_VARIABLE, "datos")
    with pytest.raises(ValueError, match="desde donde arranques"):
        paths.data_dir()


def test_the_environment_variable_tolerates_quotes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(paths.ENV_VARIABLE, r'"C:\otro"')
    assert paths.data_dir() == Path(r"C:\otro")


def test_the_environment_variable_expands_the_comma(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv(paths.ENV_VARIABLE, r"~\datos")
    assert paths.data_dir() == tmp_path / "datos"


def test_localappdata_non_absolute_falls_to_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(paths.ENV_VARIABLE, raising=False)
    monkeypatch.setenv("LOCALAPPDATA", "relativo")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert paths.data_dir() == tmp_path / ".proyecto_y"


def test_template_travels_inside_package_and_is_usable() -> None:
    data = tomllib.loads(paths.providers_template())
    blocks = data["proveedor"]
    assert isinstance(blocks, list)
    assert any(b["tipo"] == "ollama" for b in blocks)


def test_template_lives_inside_package_directory() -> None:
    import proyecto_y.config

    path = Path(proyecto_y.config.__file__).parent / paths.TEMPLATE_NAME
    assert path.is_file()


def test_create_config_writes_the_template(tmp_path: Path) -> None:
    destination = tmp_path / "subdirectorio" / paths.CONFIG_NAME
    paths.create_config(destination)
    assert destination.read_text(encoding="utf-8") == paths.providers_template()


def test_create_config_never_overwrites(tmp_path: Path) -> None:
    destination = tmp_path / paths.CONFIG_NAME
    destination.write_text("contenido del usuario, no tocar", encoding="utf-8")
    with pytest.raises(FileExistsError):
        paths.create_config(destination)
    assert destination.read_text(encoding="utf-8") == "contenido del usuario, no tocar"


@pytest.mark.parametrize(
    ("prefix", "is_from_the_store"),
    [
        (
            r"C:\Program Files\WindowsApps"
            r"\PythonSoftwareFoundation.Python.3.12_3.12.2800.0_x64__qbz5n2kfra8p0",
            True,
        ),
        (
            r"C:\Users\x\AppData\Local\Microsoft\WindowsApps"
            r"\PythonSoftwareFoundation.Python.3.12_qbz5n2kfra8p0",
            True,
        ),
        (r"C:\Users\x\AppData\Local\Programs\Python\Python312", False),
        (r"C:\Program Files\WindowsApps\OtraCosa_1.0_x64__abc", False),
    ],
)
def test_recognizes_python_from_microsoft_store(
    monkeypatch: pytest.MonkeyPatch, prefix: str, is_from_the_store: bool
) -> None:
    monkeypatch.setattr(paths.sys, "base_prefix", prefix)
    assert paths.under_store_python() is is_from_the_store


def test_create_config_on_blocked_parent_directory_does_not_raise_file_exists_error(
    tmp_path: Path,
) -> None:
    file = tmp_path / "soy_un_fichero"
    file.write_text("no soy un directorio", encoding="utf-8")
    destination = file / "datos" / paths.CONFIG_NAME
    with pytest.raises(NotADirectoryError):
        paths.create_config(destination)
    assert not destination.exists()


def test_path_undefined_variable_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PROYECTO_Y_UNA_VARIABLE_DE_PRUEBA", raising=False)
    assert paths.variable_path("PROYECTO_Y_UNA_VARIABLE_DE_PRUEBA") is None


def test_path_whitespace_only_variable_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROYECTO_Y_UNA_VARIABLE_DE_PRUEBA", "   ")
    assert paths.variable_path("PROYECTO_Y_UNA_VARIABLE_DE_PRUEBA") is None


def test_absolute_variable_path_is_returned(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROYECTO_Y_UNA_VARIABLE_DE_PRUEBA", r"D:\otro sitio")
    assert paths.variable_path("PROYECTO_Y_UNA_VARIABLE_DE_PRUEBA") == Path(r"D:\otro sitio")


def test_path_relative_variable_failure_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROYECTO_Y_UNA_VARIABLE_DE_PRUEBA", "relativo")
    with pytest.raises(ValueError, match=r"PROYECTO_Y_UNA_VARIABLE_DE_PRUEBA.*absoluta"):
        paths.variable_path("PROYECTO_Y_UNA_VARIABLE_DE_PRUEBA")


def test_path_quotes_are_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROYECTO_Y_UNA_VARIABLE_DE_PRUEBA", r'"C:\otro"')
    assert paths.variable_path("PROYECTO_Y_UNA_VARIABLE_DE_PRUEBA") == Path(r"C:\otro")


def test_path_variable_expands_tilde(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("PROYECTO_Y_UNA_VARIABLE_DE_PRUEBA", r"~\datos")
    assert paths.variable_path("PROYECTO_Y_UNA_VARIABLE_DE_PRUEBA") == tmp_path / "datos"


def test_data_directory_uses_variable_path_for_its_own_variable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(paths.ENV_VARIABLE, str(tmp_path))
    assert paths.data_dir() == paths.variable_path(paths.ENV_VARIABLE)
