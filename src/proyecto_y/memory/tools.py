"""Recordar y olvidar, solo para el modelo local."""

from collections.abc import Awaitable, Callable
from typing import Protocol, Self

from proyecto_y.domain.streaming import CancelToken, MemoryActionDone, ToolSpec

REMEMBER_NAME = "recordar"
FORGET_NAME = "olvidar"

MEMORY_TOOLS: frozenset[str] = frozenset({REMEMBER_NAME, FORGET_NAME})

REMEMBER_DESCRIPTION = (
    "Guarda un hecho o preferencia que el usuario te ha dicho en este mensaje y que convenga "
    "recordar en conversaciones futuras. Solo lo que ha dicho el usuario, en una frase."
)
FORGET_DESCRIPTION = "Desactiva un recuerdo guardado, por su número (#N en la lista de recuerdos)."

NO_TEXT_REASON = "necesita un texto"
NO_NUMBER_REASON = "necesita un número"
UNEXPECTED_FAILURE_REASON = "fallo inesperado, no se guardó nada"

_ERROR_TEXT_LIMIT = 200

_ID_LIMIT = 2**63 - 1

_MAX_ID_DIGITS = len(str(_ID_LIMIT))


class MemoryWriter(Protocol):
    def remember(self, text: str, conv_id: int | None) -> Awaitable[MemoryActionDone]: ...
    def forget(self, number: int, conv_id: int | None) -> Awaitable[MemoryActionDone]: ...


def echo(done_item: MemoryActionDone) -> str:
    if done_item.operation == REMEMBER_NAME:
        verb, negated = "Recordado", "No recordado"
    elif done_item.operation == FORGET_NAME:
        verb, negated = "Olvidado", "No olvidado"
    else:
        verb, negated = "Hecho", "No hecho"
    if done_item.reason:
        return f"{negated}: {done_item.reason}"
    return f"{verb} (#{done_item.number}): «{done_item.text}»"


async def _ask_for(operation: str, call_made: Callable[[], Awaitable[MemoryActionDone]]) -> MemoryActionDone:
    try:
        return await call_made()
    except Exception as error:
        reason = f"{UNEXPECTED_FAILURE_REASON}: {error!s:.{_ERROR_TEXT_LIMIT}}"
        return MemoryActionDone(operation, 0, "", reason)


class _MemoryTool:
    def __init__(self, writer: MemoryWriter, conv_id: int | None = None) -> None:
        self._writer = writer
        self._conv_id = conv_id
        self.last: MemoryActionDone | None = None

    def for_(self, conv_id: int) -> Self:
        return type(self)(self._writer, conv_id)


class Remember(_MemoryTool):
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=REMEMBER_NAME,
            description=REMEMBER_DESCRIPTION,
            input_schema={
                "type": "object",
                "properties": {"texto": {"type": "string"}},
                "required": ["texto"],
            },
        )

    async def run(self, arguments: dict[str, object], cancel: CancelToken) -> str:
        text = arguments.get("texto")
        if not isinstance(text, str) or not text.strip():
            self.last = MemoryActionDone(REMEMBER_NAME, 0, "", NO_TEXT_REASON)
            return echo(self.last)
        clean_text = text.strip()
        self.last = await _ask_for(REMEMBER_NAME, lambda: self._writer.remember(clean_text, self._conv_id))
        return echo(self.last)


class Forget(_MemoryTool):
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=FORGET_NAME,
            description=FORGET_DESCRIPTION,
            input_schema={
                "type": "object",
                "properties": {"numero": {"type": "integer"}},
                "required": ["numero"],
            },
        )

    async def run(self, arguments: dict[str, object], cancel: CancelToken) -> str:
        number = arguments.get("numero")
        if isinstance(number, str):
            raw_value = number.strip().lstrip("#")
            if raw_value.isdecimal() and len(raw_value) <= _MAX_ID_DIGITS:
                number = int(raw_value)
        # En Python `True` vale 1: borraría el recuerdo número 1.
        if isinstance(number, bool) or not isinstance(number, int) or abs(number) > _ID_LIMIT:
            self.last = MemoryActionDone(FORGET_NAME, 0, "", NO_NUMBER_REASON)
            return echo(self.last)
        requested = number
        self.last = await _ask_for(FORGET_NAME, lambda: self._writer.forget(requested, self._conv_id))
        return echo(self.last)
