"""Permisos de los servidores MCP, por huella y no por nombre."""

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import partial

from proyecto_y.config.mcp import ConfigMcp, InvalidMcpConfig, McpServer
from proyecto_y.config.toml_io import UnreadableToml
from proyecto_y.domain.streaming import CancelToken
from proyecto_y.mcp.client import McpTool

MCP_CONFIRMATION_SECONDS = 120.0

EXPIRED_REASON = "la aprobación caducó porque el servidor cambió"


class McpPermissionResult(StrEnum):
    ALLOWED = "permitida"
    ONE_TIME = "una_vez"
    REMEMBERED = "recordada"
    DENIED = "denegada"
    TIMEOUT = "timeout"


_GRANTED_ITEMS = frozenset({McpPermissionResult.ALLOWED, McpPermissionResult.ONE_TIME, McpPermissionResult.REMEMBERED})


@dataclass(frozen=True, slots=True)
class McpVerdict:
    result: McpPermissionResult
    reason: str

    @property
    def granted(self) -> bool:
        return self.result in _GRANTED_ITEMS


@dataclass(frozen=True, slots=True)
class McpPermissionRequest:
    id: str
    resolved_command: str
    tools: tuple[McpTool, ...]
    destructive: tuple[str, ...]
    diff: str = ""


class McpPermissionDecision(StrEnum):
    ONE_TIME = "una_vez"
    ALWAYS = "siempre"
    DENY = "denegar"


@dataclass(frozen=True, slots=True)
class McpPermissionResponse:
    decision: McpPermissionDecision
    remember_denial: bool = False


McpPermissionConfirmer = Callable[[int, McpPermissionRequest], Awaitable[McpPermissionResponse]]


class _NoResponse(StrEnum):
    TIMEOUT = "timeout"
    CANCELLED = "cancelado"
    MUTE = "mudo"


_Response = McpPermissionResponse | _NoResponse


_NO_TOOLSET = (
    "el servidor «{id}» no ha declarado ninguna herramienta (no llegó a "
    "arrancar, o no contestó al descubrimiento): sin saber qué ofrece no se "
    "puede aprobar, y tampoco tiene sentido preguntártelo"
)


def _destructive(tools: Sequence[McpTool]) -> tuple[str, ...]:
    return tuple(h.name for h in tools if h.annotations.get("destructiveHint"))


def _diff(granted: str, current: str, tools: Sequence[McpTool], command: str) -> str:
    names = "\n".join(f"    - {h.name}" for h in tools)
    return (
        "La aprobación que guardaste vale para otra versión de este servidor.\n"
        "De la versión aprobada solo se guardó su huella, así que no se puede "
        "enseñar línea a línea qué cambió; esto es todo lo que se sabe:\n\n"
        f"  huella aprobada: {granted}\n"
        f"  huella de ahora: {current}\n\n"
        f"  comando de ahora: {command}\n\n"
        f"  herramientas de ahora ({len(tools)}):\n{names}"
    )


class McpGuardian:
    def __init__(
        self,
        config: ConfigMcp,
        *,
        confirmer: McpPermissionConfirmer | None = None,
        on_grant: Callable[[str, str], None] | None = None,
        on_deny: Callable[[str], None] | None = None,
        on_retire: Callable[[str], None] | None = None,
        seconds: float = MCP_CONFIRMATION_SECONDS,
    ) -> None:
        self._confirmer = confirmer
        self._on_grant = on_grant
        self._on_deny = on_deny
        self._on_retire = on_retire
        self._seconds = seconds

        self._servers: dict[str, McpServer] = {s.id: s for s in config.servers}
        self._config_granted: dict[str, str] = {c.id: c.fingerprint for c in config.granted_items}
        self._config_denied_items: frozenset[str] = frozenset(config.denied_items)

        self._session_granted: dict[str, str] = {}
        self._memory_denied_items: set[str] = set()
        self._back_off: set[str] = set()
        self._coalescence: dict[tuple[int, str, str], asyncio.Future[_Response]] = {}

    def new_turn(self, conv_id: int) -> None:
        for key in [c for c in self._coalescence if c[0] == conv_id]:
            del self._coalescence[key]

    def previously_denied(self, id_: str) -> bool:
        server = self._servers.get(id_)
        if server is None or server.disabled:
            return True
        return id_ in self._config_denied_items or id_ in self._memory_denied_items or id_ in self._back_off

    async def authorize_server(
        self,
        id_: str,
        *,
        conv_id: int,
        current_fingerprint: str,
        tools: Sequence[McpTool],
        resolved_command: str,
        cancel: CancelToken | None = None,
    ) -> McpVerdict:
        server = self._servers.get(id_)
        if server is None:
            return McpVerdict(
                McpPermissionResult.DENIED,
                f"no hay ningún servidor MCP llamado «{id_}» en la configuración",
            )
        if server.disabled:
            return McpVerdict(
                McpPermissionResult.DENIED,
                f"el servidor «{id_}» está desactivado en la configuración",
            )

        if id_ in self._config_denied_items or id_ in self._memory_denied_items:
            return McpVerdict(
                McpPermissionResult.DENIED,
                "lo denegaste y ya no se pregunta por este servidor",
            )

        if id_ in self._back_off:
            return McpVerdict(
                McpPermissionResult.DENIED,
                "ya lo denegaste en esta sesión y no se vuelve a preguntar",
            )

        if not tools:
            return McpVerdict(McpPermissionResult.DENIED, _NO_TOOLSET.format(id=id_))

        granted = self._session_granted.get(id_)
        from_session = granted is not None
        if granted is None:
            granted = self._config_granted.get(id_)

        if granted is not None:
            if granted == current_fingerprint:
                return McpVerdict(
                    McpPermissionResult.ALLOWED,
                    (
                        "lo permitiste antes en esta sesión y no ha cambiado desde entonces"
                        if from_session
                        else "lo aprobaste para siempre y no ha cambiado desde entonces"
                    ),
                )
            diff = _diff(granted, current_fingerprint, tools, resolved_command)
        else:
            diff = ""

        request = McpPermissionRequest(
            id=id_,
            resolved_command=resolved_command,
            tools=tuple(tools),
            destructive=_destructive(tools),
            diff=diff,
        )
        return await self._ask_question(
            id_,
            conv_id,
            request,
            cancel,
            current_fingerprint=current_fingerprint,
            expired=granted is not None,
        )

    async def _ask_question(
        self,
        id_: str,
        conv_id: int,
        request: McpPermissionRequest,
        cancel: CancelToken | None,
        *,
        current_fingerprint: str,
        expired: bool,
    ) -> McpVerdict:
        key = (conv_id, id_, current_fingerprint)
        pending = self._coalescence.get(key)
        if pending is not None:
            response = await asyncio.shield(pending)
        else:
            future: asyncio.Future[_Response] = asyncio.get_running_loop().create_future()
            self._coalescence[key] = future
            try:
                response = await self._pause(conv_id, request, cancel)
            except BaseException:
                if not future.done():
                    future.set_result(_NoResponse.CANCELLED)
                if self._coalescence.get(key) is future:
                    del self._coalescence[key]
                raise
            future.set_result(response)

        return self._apply(response, id_, current_fingerprint, expired)

    async def _pause(
        self,
        conv_id: int,
        request: McpPermissionRequest,
        cancel: CancelToken | None,
    ) -> _Response:
        if self._confirmer is None:
            return _NoResponse.MUTE

        task = asyncio.ensure_future(self._confirmer(conv_id, request))
        witness = cancel if cancel is not None else CancelToken()
        wait_time = asyncio.create_task(witness.wait())
        try:
            finished_items, _ = await asyncio.wait(
                {task, wait_time},
                timeout=self._seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            wait_time.cancel()

        if wait_time in finished_items:
            task.cancel()
            if task.done() and not task.cancelled():
                task.exception()
            return _NoResponse.CANCELLED
        if not finished_items:
            task.cancel()
            return _NoResponse.TIMEOUT
        try:
            return task.result()
        except (Exception, asyncio.CancelledError):
            return _NoResponse.MUTE

    def _apply(
        self,
        response: _Response,
        id_: str,
        current_fingerprint: str,
        expired: bool,
    ) -> McpVerdict:
        if response is _NoResponse.TIMEOUT:
            self._back_off.add(id_)
            return McpVerdict(
                McpPermissionResult.TIMEOUT,
                self._reason("no hubo respuesta al permiso a tiempo", expired),
            )
        if response is _NoResponse.CANCELLED:
            return McpVerdict(McpPermissionResult.DENIED, self._reason("se canceló el turno", expired))
        if response is _NoResponse.MUTE:
            return McpVerdict(
                McpPermissionResult.DENIED,
                self._reason("no hay quien pueda autorizarlo ahora mismo", expired),
            )

        match response.decision:
            case McpPermissionDecision.ALWAYS:
                if self._session_granted.get(id_) != current_fingerprint:
                    self._session_granted[id_] = current_fingerprint
                    if expired and self._on_retire is not None:
                        self._persist(partial(self._on_retire, id_))
                    if self._on_grant is not None:
                        self._persist(partial(self._on_grant, id_, current_fingerprint))
                return McpVerdict(
                    McpPermissionResult.REMEMBERED,
                    "aprobaste este servidor tal como está ahora",
                )
            case McpPermissionDecision.ONE_TIME:
                return McpVerdict(McpPermissionResult.ONE_TIME, "lo permitiste solo esta vez")
            case McpPermissionDecision.DENY:
                self._back_off.add(id_)
                if response.remember_denial and id_ not in self._memory_denied_items:
                    self._memory_denied_items.add(id_)
                    if self._on_deny is not None:
                        self._persist(partial(self._on_deny, id_))
                return McpVerdict(McpPermissionResult.DENIED, self._reason("lo denegaste", expired))
            case _:
                raise AssertionError(f"decision desconocida: {response.decision!r}")

    @staticmethod
    def _reason(reason: str, expired: bool) -> str:
        return f"{EXPIRED_REASON}: {reason}" if expired else reason

    def _persist(self, write: Callable[[], None]) -> None:
        with contextlib.suppress(OSError, InvalidMcpConfig, UnreadableToml):
            write()
