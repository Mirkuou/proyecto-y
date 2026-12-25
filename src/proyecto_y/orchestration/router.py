"""Elige proveedor para un turno."""

from proyecto_y.domain.errors import ProviderError
from proyecto_y.providers.base import ModelProvider
from proyecto_y.providers.catalog import ProviderCatalog


class NoProviderAvailable(ProviderError):
    def user_message(self) -> str:
        return "No hay ningun proveedor disponible para responder."

    def suggested_action(self) -> str:
        return "Revisa proveedores.toml y las claves guardadas con scripts/keys.py listar."


class NoLocalProvider(NoProviderAvailable):
    def user_message(self) -> str:
        return "No hay ningún proveedor local declarado, y este turno se responde en local."

    def suggested_action(self) -> str:
        return "Añade un [[proveedor]] de tipo ollama en proveedores.toml, o cambia la decisión."


class Router:
    def __init__(self, catalog: ProviderCatalog, default: str) -> None:
        available_ones = catalog.available()
        if not available_ones:
            raise NoProviderAvailable(
                "router",
                "No hay ningun proveedor utilizable. Comprueba proveedores.toml "
                "y las claves guardadas en el Credential Manager.",
            )
        if default not in available_ones:
            reason = (
                f"{default!r} esta declarado en el TOML pero no tiene clave guardada; "
                f"anadela con: python scripts/keys.py poner {default}"
                if default in catalog.omitted()
                else f"{default!r} no esta declarado en el TOML"
            )
            raise NoProviderAvailable(
                "router",
                f"El proveedor por defecto no se puede usar: {reason}. Disponibles: {', '.join(available_ones)}",
            )
        self._catalog = catalog
        self._default = default

    def choose(self, requested: str | None = None) -> ModelProvider:
        identifier = requested or self._default
        try:
            return self._catalog.get(identifier)
        except KeyError as error:
            raise NoProviderAvailable(
                "router",
                f"{identifier!r} no esta disponible. Disponibles: {', '.join(self.available())}",
            ) from error

    def local(self) -> ModelProvider | None:
        for identifier in self._catalog.available():
            provider = self._catalog.get(identifier)
            if not provider.is_remote:
                return provider
        return None

    def available(self) -> list[str]:
        return self._catalog.available()
