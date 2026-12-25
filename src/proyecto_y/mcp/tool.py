"""Una herramienta de un servidor MCP."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self

from proyecto_y.config.mcp import McpServer
from proyecto_y.domain.streaming import CancelToken, McpActionDone, ToolSpec
from proyecto_y.mcp.client import McpClient, McpClientError, McpTool
from proyecto_y.mcp.marking import for_the_model, mark_result
from proyecto_y.mcp.mcp_guardian import (
    EXPIRED_REASON,
    McpGuardian,
    McpPermissionResult,
    McpVerdict,
)
from proyecto_y.mcp.text import bound, visible
from proyecto_y.orchestration.policy_gate import PolicyGate
from proyecto_y.storage.repositories import McpActionsRepository

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

SEPARATOR = "__"

BOUNDARY_REASON = "la frontera no dejó salir los argumentos"

SUMMARY_LIMIT = 200

DETAIL_LIMIT = 500

SERVER_SOURCE = "servidor"
BOUNDARY_SOURCE = "frontera"

RESULT_BY_VERDICT: dict[McpPermissionResult, str] = {
    McpPermissionResult.ALLOWED: "ok",
    McpPermissionResult.ONE_TIME: "una_vez",
    McpPermissionResult.REMEMBERED: "recordado",
    McpPermissionResult.DENIED: "denegado",
    McpPermissionResult.TIMEOUT: "timeout",
}


def _summary(arguments: dict[str, Any]) -> str:
    text = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"), default=str)
    if len(text) <= SUMMARY_LIMIT:
        return text
    return text[: SUMMARY_LIMIT - 1] + "…"


def _detail(text: str) -> str:
    return bound(visible(text), DETAIL_LIMIT)


def _reason_for_model(text: str) -> str:
    return for_the_model(text, DETAIL_LIMIT)


def _characters(text: str) -> str:
    return "1 carácter" if len(text) == 1 else f"{len(text)} caracteres"


@dataclass(frozen=True, slots=True)
class _Outcome:
    text: str
    row: str
    source: str
    detail: str


def _denied_row(verdict: McpVerdict, tools: Sequence[McpTool]) -> str:
    if verdict.reason.startswith(EXPIRED_REASON):
        return "caducado"
    if not tools:
        return "error_servidor"
    return RESULT_BY_VERDICT[verdict.result]


def _note_row(
    conversation_actions: McpActionsRepository | None,
    outcome: _Outcome,
    *,
    conv_id: int,
    server: str,
    tool: str,
    summary: str,
) -> tuple[str, McpActionDone]:
    detail = _detail(outcome.detail)
    done_item = McpActionDone(
        server=server,
        tool=tool,
        result=outcome.row,
        detail=detail,
    )
    if conversation_actions is not None:
        conversation_actions.record(
            conv_id or None,
            server=server,
            tool=tool,
            arguments_summary=summary,
            result=outcome.row,
            source=outcome.source,
            detail=detail,
        )
    return outcome.text, done_item


class McpServerTool:
    def __init__(
        self,
        server: McpServer,
        client: McpClient,
        guardian: McpGuardian,
        gate: PolicyGate,
        conversation_actions: McpActionsRepository | None,
        tool: McpTool,
        conv_id: int = 0,
    ) -> None:
        self._server = server
        self._client = client
        self._guardian = guardian
        self._gate = gate
        self._actions = conversation_actions
        self._tool = tool
        self._conv_id = conv_id
        self.last: McpActionDone | None = None

    def for_(self, conv_id: int) -> Self:
        self._guardian.new_turn(conv_id)
        return type(self)(
            self._server,
            self._client,
            self._guardian,
            self._gate,
            self._actions,
            self._tool,
            conv_id,
        )

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self._tool.description
            or (f"herramienta «{self._tool.name}» del servidor MCP «{self._server.id}» (no trae descripción)"),
            input_schema=self._tool.input_schema,
        )

    @property
    def name(self) -> str:
        return f"{self._server.id}{SEPARATOR}{self._tool.name}"

    async def run(self, arguments: dict[str, object], cancel: CancelToken) -> str:
        self.last = None
        summary = _summary(arguments)
        id_ = self._server.id

        if self._guardian.previously_denied(id_):
            verdict = await self._authorize((), cancel)
            return self._note(
                summary,
                _Outcome(
                    text=self._could_not(verdict.reason),
                    row="denegado",
                    source=verdict.result.value,
                    detail=verdict.reason,
                ),
            )

        try:
            tools = await self._client.list_()
        except McpClientError as error:
            reason = _reason_for_model(str(error))
            return self._note(
                summary,
                _Outcome(reason, row="error_servidor", source=SERVER_SOURCE, detail=reason),
            )

        verdict = await self._authorize(tools, cancel)
        if not verdict.granted:
            return self._note(
                summary,
                _Outcome(
                    text=self._could_not(verdict.reason),
                    row=_denied_row(verdict, tools),
                    source=verdict.result.value,
                    detail=verdict.reason,
                ),
            )

        if self._server.leaves and not await self._cross(arguments, cancel):
            return self._note(
                summary,
                _Outcome(
                    text=self._could_not(BOUNDARY_REASON),
                    row="denegado_frontera",
                    source=BOUNDARY_SOURCE,
                    detail=BOUNDARY_REASON,
                ),
            )

        result = await self._client.call(self._tool.name, dict(arguments), cancel)

        text = mark_result(id_, self._tool.name, result.text) if result.from_server else _reason_for_model(result.text)
        if result.es_error:
            return self._note(
                summary,
                _Outcome(
                    text=text,
                    row="error_servidor",
                    source=SERVER_SOURCE,
                    detail=result.text,
                ),
            )

        return self._note(
            summary,
            _Outcome(
                text=text,
                row=RESULT_BY_VERDICT[verdict.result],
                source=verdict.result.value,
                detail=_characters(result.text),
            ),
        )

    async def _authorize(self, tools: Sequence[McpTool], cancel: CancelToken) -> McpVerdict:
        return await self._guardian.authorize_server(
            self._server.id,
            conv_id=self._conv_id,
            current_fingerprint=self._client.fingerprint(),
            tools=tools,
            resolved_command=self._client.resolved_command,
            cancel=cancel,
        )

    async def _cross(self, arguments: dict[str, object], cancel: CancelToken) -> bool:
        return await self._gate.cross_text(
            json.dumps(arguments, ensure_ascii=False, default=str),
            conv_id=self._conv_id,
            destination=f"mcp:{self._server.id}",
            trigger=f"mcp:{self.name}",
            cancel=cancel,
        )

    def _could_not(self, reason: str) -> str:
        return f"no se pudo usar {self.name}: {reason}"

    def _note(self, summary: str, outcome: _Outcome) -> str:
        text, self.last = _note_row(
            self._actions,
            outcome,
            conv_id=self._conv_id,
            server=self._server.id,
            tool=self._tool.name,
            summary=summary,
        )
        return text


CONNECT_NAME = "conectar"

_CONNECT_DESCRIPTION = (
    "Conecta el servidor MCP «{id}» y descubre qué herramientas ofrece. "
    "Todavía no está aprobado: usarla le pide permiso a la persona que maneja "
    "esta aplicación, con el comando exacto y la lista completa de lo que el "
    "servidor declara. Hasta que se apruebe, sus herramientas no existen para ti."
)

_ALREADY_CONNECTED = (
    "{id} quedó conectado. Declara {how_many}: {names}. En ESTE turno todavía "
    "no puedes llamarlas: estarán disponibles en el turno siguiente si estás en "
    "la terminal, y en la ventana en cuanto se pulse «Recargar»."
)


class ConnectMcpTool:
    def __init__(
        self,
        server: McpServer,
        client: McpClient,
        guardian: McpGuardian,
        conversation_actions: McpActionsRepository | None,
        on_discover: Callable[[str, tuple[McpTool, ...]], None] | None = None,
        conv_id: int = 0,
    ) -> None:
        self._server = server
        self._client = client
        self._guardian = guardian
        self._actions = conversation_actions
        self._on_discover = on_discover
        self._conv_id = conv_id
        self.last: McpActionDone | None = None

    @property
    def name(self) -> str:
        return f"{self._server.id}{SEPARATOR}{CONNECT_NAME}"

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=_CONNECT_DESCRIPTION.format(id=self._server.id),
            input_schema={"type": "object", "properties": {}},
        )

    def for_(self, conv_id: int) -> Self:
        self._guardian.new_turn(conv_id)
        return type(self)(
            self._server,
            self._client,
            self._guardian,
            self._actions,
            self._on_discover,
            conv_id,
        )

    async def run(self, arguments: dict[str, object], cancel: CancelToken) -> str:
        self.last = None
        summary = _summary(arguments)
        id_ = self._server.id

        if self._guardian.previously_denied(id_):
            verdict = await self._authorize((), cancel)
            return self._note(
                summary,
                _Outcome(
                    text=self._could_not(verdict.reason),
                    row="denegado",
                    source=verdict.result.value,
                    detail=verdict.reason,
                ),
            )

        try:
            tools = await self._client.list_()
        except McpClientError as error:
            reason = _reason_for_model(str(error))
            return self._note(
                summary,
                _Outcome(reason, row="error_servidor", source=SERVER_SOURCE, detail=reason),
            )

        verdict = await self._authorize(tools, cancel)
        if not verdict.granted:
            return self._note(
                summary,
                _Outcome(
                    text=self._could_not(verdict.reason),
                    row=_denied_row(verdict, tools),
                    source=verdict.result.value,
                    detail=verdict.reason,
                ),
            )

        if self._on_discover is not None:
            self._on_discover(id_, tuple(tools))
        names = ", ".join(f"{id_}{SEPARATOR}{h.name}" for h in tools)
        how_many = "1 herramienta" if len(tools) == 1 else f"{len(tools)} herramientas"
        return self._note(
            summary,
            _Outcome(
                text=_ALREADY_CONNECTED.format(id=id_, how_many=how_many, names=names),
                row=RESULT_BY_VERDICT[verdict.result],
                source=verdict.result.value,
                detail=names,
            ),
        )

    async def _authorize(self, tools: Sequence[McpTool], cancel: CancelToken) -> McpVerdict:
        return await self._guardian.authorize_server(
            self._server.id,
            conv_id=self._conv_id,
            current_fingerprint=self._client.fingerprint(),
            tools=tools,
            resolved_command=self._client.resolved_command,
            cancel=cancel,
        )

    def _could_not(self, reason: str) -> str:
        return f"no se pudo conectar {self._server.id}: {reason}"

    def _note(self, summary: str, outcome: _Outcome) -> str:
        text, self.last = _note_row(
            self._actions,
            outcome,
            conv_id=self._conv_id,
            server=self._server.id,
            tool=CONNECT_NAME,
            summary=summary,
        )
        return text
