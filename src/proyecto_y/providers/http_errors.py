import json
import re

import httpx

from proyecto_y.domain.errors import (
    AuthFailed,
    ContextTooLong,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
)

CONTEXT_CODES = frozenset(
    {
        "context_length_exceeded",
        "prompt_too_long",
        "input_too_large",
        "string_above_max_length",
    }
)

CONTEXT_MARKS = (
    "context length",
    "context_length",
    "context window",
    "maximum context",
    "too many tokens",
    "reduce the length",
    "prompt is too long",
    "is too long",
    "too large for model",
    "exceeds the maximum",
    "excede",
    "demasiado larg",
)

_CREDENTIAL = re.compile(r"(sk-|Bearer\s+|AIza)[A-Za-z0-9_\-]{8,}")


def looks_like_context(body: str) -> bool:
    try:
        data = json.loads(body)
        code = str((data.get("error") or {}).get("code") or "")
        if code in CONTEXT_CODES:
            return True
    except (ValueError, AttributeError):
        pass

    lowercase = body.lower()
    return any(mark in lowercase for mark in CONTEXT_MARKS)


def compose(text: str, secret: str | None = None) -> str:
    if secret and len(secret) >= 8:
        text = text.replace(secret, "<oculto>")
    return _CREDENTIAL.sub(r"\1<oculto>", text)


def calculate_cost(entry: int, output: int, per_mtok_in: float | None, per_mtok_out: float | None) -> float | None:
    if per_mtok_in is None or per_mtok_out is None:
        return None
    return entry / 1e6 * per_mtok_in + output / 1e6 * per_mtok_out


def translate_error(
    response: httpx.Response, name: str, context_limit: int, secret: str | None = None
) -> ProviderError:
    body = compose(response.text, secret)[:200]
    if response.status_code in (401, 403):
        return AuthFailed(name, body)
    if response.status_code == 429:
        header = response.headers.get("retry-after")
        return RateLimited(name, retry_after=float(header) if header else None, detail=body)
    if response.status_code == 400 and looks_like_context(response.text):
        return ContextTooLong(name, limit=context_limit, current=context_limit + 1, detail=body)
    return ProviderUnavailable(name, f"HTTP {response.status_code}: {body}")
