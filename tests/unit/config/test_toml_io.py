import codecs
from pathlib import Path

import pytest

from proyecto_y.config.toml_io import UnreadableToml, read_toml


def test_read_normal_toml(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_bytes(b'clave = "valor"\n')
    assert read_toml(path) == {"clave": "valor"}


def test_tolerates_utf_8_bom(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_bytes(codecs.BOM_UTF8 + b'clave = "valor"\n')
    assert read_toml(path) == {"clave": "valor"}


def test_an_utf_16_file_fails_with_a_readable_message(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_bytes('clave = "valor"\n'.encode("utf-16"))
    with pytest.raises(UnreadableToml, match="UTF-8"):
        read_toml(path)


def test_invalid_syntax_fails_with_path_in_message(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_bytes(b"esto no es toml [")
    with pytest.raises(UnreadableToml, match=r"c\.toml.*no es TOML valido"):
        read_toml(path)


def test_a_path_that_is_a_directory_fails_as_unreadable(tmp_path: Path) -> None:
    with pytest.raises(UnreadableToml, match="No se puede leer"):
        read_toml(tmp_path)
