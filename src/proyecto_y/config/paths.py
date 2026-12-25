"""Dónde se guardan la base de datos y la configuración."""

import os
import sys
from importlib import resources
from pathlib import Path

ENV_VARIABLE = "PROYECTO_Y_DATOS"

DB_NAME = "proyecto_y.db"
CONFIG_NAME = "proveedores.toml"
TEMPLATE_NAME = "proveedores.ejemplo.toml"
INTERFACE_NAME = "interfaz.toml"
THEMES_FOLDER = "temas"

STORE_MARKS = ("windowsapps", "pythonsoftwarefoundation.python")


def under_store_python() -> bool:
    prefix = sys.base_prefix.lower()
    return all(mark in prefix for mark in STORE_MARKS)


def variable_path(name: str) -> Path | None:
    value = os.environ.get(name, "").strip().strip('"')
    if not value:
        return None
    path = Path(os.path.expandvars(value)).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{name} debe ser una ruta absoluta, y era {value!r}")
    return path


def data_dir() -> Path:
    try:
        custom = variable_path(ENV_VARIABLE)
    except ValueError as error:
        raise ValueError(
            f"{error}. Con una relativa el historial dependeria de desde donde arranques, "
            "que es justo lo que este modulo existe para evitar."
        ) from error
    if custom is not None:
        return custom
    base = os.environ.get("LOCALAPPDATA", "").strip().strip('"')
    if base and Path(base).is_absolute():
        return Path(base) / "proyecto_y"
    return Path.home() / ".proyecto_y"


def db_path() -> Path:
    return data_dir() / DB_NAME


def config_path() -> Path:
    return data_dir() / CONFIG_NAME


def interface_path() -> Path:
    return data_dir() / INTERFACE_NAME


def themes_folder() -> Path:
    return data_dir() / THEMES_FOLDER


def providers_template() -> str:
    file = resources.files("proyecto_y.config") / TEMPLATE_NAME
    return file.read_text(encoding="utf-8")


def create_config(destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(destination)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
    except FileExistsError as error:
        raise NotADirectoryError(
            f"No se puede crear {destination.parent}: alguno de sus componentes ya existe y no es un directorio."
        ) from error
    destination.write_text(providers_template(), encoding="utf-8")
