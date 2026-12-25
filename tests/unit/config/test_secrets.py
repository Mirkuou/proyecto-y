import keyring.errors
import pytest

from proyecto_y.config import secrets


class KeyringFake:
    def __init__(self, data: dict[tuple[str, str], str] | None = None) -> None:
        self.data = data or {}

    def get_password(self, service: str, user: str) -> str | None:
        return self.data.get((service, user))

    def set_password(self, service: str, user: str, key: str) -> None:
        self.data[(service, user)] = key

    def delete_password(self, service: str, user: str) -> None:
        try:
            del self.data[(service, user)]
        except KeyError as error:
            raise keyring.errors.PasswordDeleteError("no existe") from error


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> KeyringFake:
    double = KeyringFake()
    monkeypatch.setattr(secrets, "keyring", double)
    return double


def test_save_and_restore(fake: KeyringFake) -> None:
    secrets.set_api_key("openai", "sk-123")
    assert secrets.get_api_key("openai") == "sk-123"


def test_an_absent_key_returns_none(fake: KeyringFake) -> None:
    assert secrets.get_api_key("inexistente") is None


def test_has_api_key_distinguishes_present_from_absent(fake: KeyringFake) -> None:
    secrets.set_api_key("anthropic", "sk-x")
    assert secrets.has_api_key("anthropic") is True
    assert secrets.has_api_key("openai") is False


def test_an_empty_string_does_not_count_as_a_key(fake: KeyringFake) -> None:
    secrets.set_api_key("openai", "")
    assert secrets.has_api_key("openai") is False


def test_deleting_a_key(fake: KeyringFake) -> None:
    secrets.set_api_key("openai", "sk-x")
    secrets.delete_api_key("openai")
    assert secrets.has_api_key("openai") is False


def test_deleting_nonexistent_item_does_not_blow_up(fake: KeyringFake) -> None:
    secrets.delete_api_key("fantasma")


def test_a_real_storage_failure_is_not_swallowed(fake: KeyringFake, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    def explodes(*_args: object) -> None:
        raise keyring.errors.KeyringLocked("almacen bloqueado")

    monkeypatch.setattr(fake, "delete_password", explodes)
    with pytest.raises(keyring.errors.KeyringLocked):
        secrets.delete_api_key("openai")


def test_the_keys_are_saved_under_a_own_service(fake: KeyringFake) -> None:
    secrets.set_api_key("openai", "sk-x")
    assert ("proyecto_y", "openai") in fake.data
