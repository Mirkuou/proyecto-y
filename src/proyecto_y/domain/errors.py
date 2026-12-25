"""Errores comunes a todos los proveedores."""

INTERNAL_DETAIL_LIMIT = 200


class ProviderError(Exception):
    def __init__(self, provider: str, detail: str = "") -> None:
        self.provider = provider
        self.detail = detail
        super().__init__(f"{provider}: {detail}" if detail else provider)

    def user_message(self) -> str:
        raise NotImplementedError

    def suggested_action(self) -> str:
        raise NotImplementedError


class ProviderUnavailable(ProviderError):
    def user_message(self) -> str:
        return f"No se puede contactar con {self.provider}."

    def suggested_action(self) -> str:
        return "Comprueba que el servicio este arrancado y que haya conexion."


class AuthFailed(ProviderError):
    def user_message(self) -> str:
        return f"La clave de {self.provider} no es valida o falta."

    def suggested_action(self) -> str:
        return "Revisa la clave guardada en el Credential Manager de Windows."


class RateLimited(ProviderError):
    def __init__(self, provider: str, retry_after: float | None = None, detail: str = "") -> None:
        super().__init__(provider, detail)
        self.retry_after = retry_after

    def user_message(self) -> str:
        return f"{self.provider} ha limitado el ritmo de peticiones."

    def suggested_action(self) -> str:
        if self.retry_after is None:
            return "Espera un momento antes de volver a intentarlo."
        return f"Vuelve a intentarlo en {self.retry_after:.0f} segundos."


class ContextTooLong(ProviderError):
    def __init__(self, provider: str, limit: int, current: int, detail: str = "") -> None:
        super().__init__(provider, detail)
        self.limit = limit
        self.current = current

    def user_message(self) -> str:
        return f"La conversacion excede el limite de {self.provider}."

    def suggested_action(self) -> str:
        return "Se recortara el historial automaticamente, o empieza una conversacion nueva."


class ReasoningNotSupported(ProviderError):
    def user_message(self) -> str:
        return "Este modelo no sabe pensar."

    def suggested_action(self) -> str:
        return "Apaga «Pensar» o pulsa «Recargar» en Ajustes."


class InternalFailure(ProviderError):
    def __init__(self, detail: str) -> None:
        flat = " ".join(detail.split())
        if len(flat) > INTERNAL_DETAIL_LIMIT:
            flat = flat[: INTERNAL_DETAIL_LIMIT - 1] + "…"
        super().__init__("aplicacion", flat)

    @classmethod
    def since(cls, error: BaseException) -> "InternalFailure":
        message = str(error)
        name = type(error).__name__
        return cls(f"{name}: {message}" if message else name)

    def user_message(self) -> str:
        return f"Algo falló dentro de la aplicación: {self.detail}"

    def suggested_action(self) -> str:
        return (
            "Vuelve a intentarlo. Si se repite, la traza completa está en el registro"
            " (la consola desde la que se lanzó la aplicación)."
        )
