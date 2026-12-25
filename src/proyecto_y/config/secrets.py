"""Las claves de API, en el Administrador de credenciales de Windows."""

import contextlib

import keyring
from keyring.errors import PasswordDeleteError

SERVICE = "proyecto_y"


def get_api_key(provider: str) -> str | None:
    return keyring.get_password(SERVICE, provider)


def set_api_key(provider: str, key: str) -> None:
    keyring.set_password(SERVICE, provider, key)


def has_api_key(provider: str) -> bool:
    return bool(get_api_key(provider))


def delete_api_key(provider: str) -> None:
    with contextlib.suppress(PasswordDeleteError):
        keyring.delete_password(SERVICE, provider)
