import re

import httpx

from proyecto_y.voice.engines import VoiceError

_CREDENTIAL = re.compile(r"(sk-|Bearer\s+|AIza)[A-Za-z0-9_\-]{8,}")


def compose(text: str, secret: str | None = None) -> str:
    if secret and len(secret) >= 8:
        text = text.replace(secret, "<oculto>")
    return _CREDENTIAL.sub(r"\1<oculto>", text)


def error_http(response: httpx.Response, destination: str, secret: str) -> VoiceError:
    if response.status_code in (401, 403):
        return VoiceError(f"la clave de {destination} no es válida o falta")
    if response.status_code == 429:
        return VoiceError(f"{destination} ha limitado el ritmo")
    body = compose(response.text, secret)[:200]
    return VoiceError(f"{destination} respondió {response.status_code}: {body}")


def connection_error(error: Exception, destination: str) -> VoiceError:
    return VoiceError(f"sin conexión con {destination}: {type(error).__name__}")


def validate_base_url(base_url: str) -> str:
    if not (base_url.startswith("http://") or base_url.startswith("https://")):
        raise VoiceError("base_url debe empezar por http:// o https://")
    return base_url.rstrip("/")
