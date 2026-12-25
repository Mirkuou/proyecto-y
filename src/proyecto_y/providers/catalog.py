"""Lee los proveedores de proveedores.toml."""

from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from keyring.errors import KeyringError

from proyecto_y.config.secrets import get_api_key
from proyecto_y.config.toml_io import UnreadableToml, read_toml
from proyecto_y.providers.anthropic_provider import AnthropicProvider
from proyecto_y.providers.base import ModelProvider
from proyecto_y.providers.ollama import OllamaProvider
from proyecto_y.providers.openai_compatible import OpenAiCompatibleProvider


class ProviderConfigError(Exception):
    pass


LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

RESERVED_IDS = {
    "auto": "es la opcion del selector que delega el destino en las reglas de proveedores.toml.",
    "consultar": (
        "es la entrada del selector que fuerza responder en local consultando a un "
        "remoto, y el nombre de la herramienta que ve el modelo "
        "(orchestration/agente.py, NOMBRE_CONSULTAR)."
    ),
}


class ProviderCatalog:
    def __init__(self, providers: dict[str, ModelProvider], omitted: list[str] | None = None) -> None:
        self._providers = providers
        self._omitted = list(omitted or [])

    @classmethod
    def from_toml(cls, path: Path) -> "ProviderCatalog":
        if not path.exists():
            raise ProviderConfigError(f"No existe el fichero de proveedores: {path}.")
        try:
            data = read_toml(path)
        except UnreadableToml as error:
            raise ProviderConfigError(str(error)) from error

        blocks = data.get("proveedor")
        if blocks is None:
            raise ProviderConfigError(
                f"{path} no declara ningun proveedor. Cada uno se escribe con "
                "[[proveedor]]: dobles corchetes, y la palabra en singular."
            )
        if not isinstance(blocks, list) or not all(isinstance(b, dict) for b in blocks):
            raise ProviderConfigError(
                "Cada proveedor se declara con [[proveedor]], entre DOBLES corchetes. "
                "Con un solo par, TOML crea una tabla en lugar de una lista y la "
                "configuracion no se puede leer."
            )

        declared_ones: set[str] = set()
        providers: dict[str, ModelProvider] = {}
        omitted: list[str] = []
        for block in blocks:
            identifier = cls._require(block, "id")
            if identifier in RESERVED_IDS:
                raise ProviderConfigError(f'El id "{identifier}" esta reservado: {RESERVED_IDS[identifier]}')
            if identifier in declared_ones:
                raise ProviderConfigError(f"Identificador duplicado: {identifier!r}")
            declared_ones.add(identifier)
            constructed = cls._construct(identifier, block)
            if constructed is None:
                omitted.append(identifier)
            else:
                providers[identifier] = constructed
        return cls(providers, omitted)

    def get(self, identifier: str) -> ModelProvider:
        return self._providers[identifier]

    def available(self) -> list[str]:
        return list(self._providers)

    def omitted(self) -> list[str]:
        return list(self._omitted)

    @staticmethod
    def _require(block: dict[str, Any], field_name: str) -> str:
        value = block.get(field_name)
        if not value:
            raise ProviderConfigError(
                f"Falta el campo obligatorio {field_name!r} en el proveedor {block.get('id', '?')!r}"
            )
        return str(value)

    @staticmethod
    def _whole(block: dict[str, Any], field_name: str, default: int) -> int:
        value = block.get(field_name, default)
        try:
            whole = int(value)
        except (TypeError, ValueError) as error:
            raise ProviderConfigError(
                f"{field_name} debe ser un numero entero en el proveedor {block.get('id', '?')!r}, y era {value!r}"
            ) from error
        if whole <= 0:
            raise ProviderConfigError(f"{field_name} debe ser positivo en el proveedor {block.get('id', '?')!r}")
        return whole

    @staticmethod
    def _key(identifier: str) -> str | None:
        try:
            return get_api_key(identifier)
        except KeyringError as error:
            raise ProviderConfigError(
                f"No se pudo leer el almacen de credenciales para {identifier!r}: {error}"
            ) from error

    @classmethod
    def _url(cls, block: dict[str, Any], field_name: str) -> str:
        value = cls._require(block, field_name)
        if not value.startswith(("http://", "https://")):
            raise ProviderConfigError(
                f"{field_name} debe empezar por http:// o https:// en el proveedor "
                f"{block.get('id', '?')!r}, y era {value!r}"
            )
        return value

    @staticmethod
    def _is_this_machine(base_url: str) -> bool:
        return urlsplit(base_url).hostname in LOCAL_HOSTS

    @classmethod
    def _construct(cls, identifier: str, block: dict[str, Any]) -> ModelProvider | None:
        kind = cls._require(block, "tipo")
        model = cls._require(block, "modelo")

        match kind:
            case "ollama":
                base_url = str(block.get("base_url", "http://127.0.0.1:11434"))
                is_local = cls._is_this_machine(base_url)
                return OllamaProvider(
                    model=model,
                    base_url=base_url,
                    context_limit=cls._whole(block, "context_limit", 32768),
                    name=identifier,
                    is_remote=not is_local,
                )
            case "openai_compatible":
                base_url = cls._url(block, "base_url")
                key = cls._key(identifier)
                if not key:
                    return None
                return OpenAiCompatibleProvider(
                    name=identifier,
                    model=model,
                    base_url=base_url,
                    api_key=key,
                    context_limit=cls._whole(block, "context_limit", 128_000),
                    supports_images=bool(block.get("supports_images", True)),
                    supports_tools=bool(block.get("supports_tools", True)),
                    cost_per_mtok_in=block.get("cost_per_mtok_in"),
                    cost_per_mtok_out=block.get("cost_per_mtok_out"),
                    reasoning_effort=block.get("reasoning_effort"),
                )
            case "anthropic":
                key = cls._key(identifier)
                if not key:
                    return None
                return AnthropicProvider(
                    model=model,
                    api_key=key,
                    context_limit=cls._whole(block, "context_limit", 200_000),
                    max_tokens=cls._whole(block, "max_tokens", 4096),
                    cost_per_mtok_in=block.get("cost_per_mtok_in"),
                    cost_per_mtok_out=block.get("cost_per_mtok_out"),
                    name=identifier,
                )
            case _:
                raise ProviderConfigError(
                    f"Tipo de proveedor desconocido: {kind!r} en {identifier!r}. "
                    "Tipos validos: ollama, openai_compatible, anthropic."
                )
