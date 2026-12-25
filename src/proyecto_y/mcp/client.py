"""Única parte que usa el SDK de MCP."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import re
import shutil
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from proyecto_y.config.mcp import McpServer
from proyecto_y.domain.streaming import CancelToken
from proyecto_y.mcp.marking import for_the_model

if TYPE_CHECKING:  # pragma: no cover
    from mcp import Client
    from mcp.client.session import IncomingMessage

_COMMAND_SUFFIXES: tuple[str, ...] = (".cmd", ".bat", ".exe", ".ps1", "")


def _resolve_command(command: str) -> str:
    resolved_path = shutil.which(command)
    if resolved_path:
        return resolved_path
    for suffix in _COMMAND_SUFFIXES:
        resolved_path = shutil.which(f"{command}{suffix}", mode=os.F_OK)
        if resolved_path:
            return resolved_path
    return command


class McpClientError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class McpTool:
    name: str
    title: str | None
    description: str | None
    input_schema: dict[str, Any]
    annotations: dict[str, Any]


@dataclass(frozen=True, slots=True)
class McpResult:
    text: str
    es_error: bool
    from_server: bool


def _fingerprint_of(command: Sequence[str], tools: Iterable[McpTool]) -> str:
    sorted_items = sorted(tools, key=lambda h: h.name)
    payload = {
        "comando": list(command),
        "herramientas": [
            {
                "name": h.name,
                "title": h.title,
                "description": h.description,
                "input_schema": h.input_schema,
                "annotations": h.annotations,
            }
            for h in sorted_items
        ],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class _Failure(Exception):
    pass


_VALID_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")

_REJECTED_NAME = (
    "el servidor «{id}» declara una herramienta cuyo nombre no se puede usar ({name}): "
    "solo letras ASCII, dígitos, «_» y «-», y como mucho 64 caracteres. No se usa ninguna "
    "de sus herramientas mientras siga así"
)

NAME_LIMIT = 80


def _name_view(name: str) -> str:
    return for_the_model(repr(name), NAME_LIMIT)


def _validate_names(id_: str, tools: Sequence[McpTool]) -> None:
    for tool in tools:
        if not _VALID_NAME.fullmatch(tool.name):
            raise _Failure(_REJECTED_NAME.format(id=id_, name=_name_view(tool.name)))


_RECONNECTION_MESSAGE = "{id}: el servidor cambió sus herramientas al reconectar; hace falta reaprobar"


_STOPPING = object()

_RETIRED = "{id}: este cliente ya se cerró; no se arranca un proceso nuevo para atender esto"

_CLOSE_LIMIT = 5.0


@dataclass(slots=True)
class _Request:
    kind: str
    name: str
    arguments: dict[str, Any]
    future: asyncio.Future[Any] = field(repr=False)


def _reason(error: BaseException) -> str:
    return str(error) or type(error).__name__


def _text_of(blocks: Sequence[Any]) -> str:
    parts = []
    for block in blocks:
        text = getattr(block, "text", None)
        if text is not None:
            parts.append(text)
        else:
            parts.append(f"[contenido no textual: {getattr(block, 'type', 'desconocido')}]")
    return "\n".join(parts)


def _convert(tool: Any) -> McpTool:
    annotations: dict[str, Any] = {}
    if tool.annotations is not None:
        annotations = tool.annotations.model_dump(by_alias=True, exclude_none=True)
    return McpTool(
        name=tool.name,
        title=tool.title,
        description=tool.description,
        input_schema=tool.input_schema,
        annotations=annotations,
    )


class McpClient:
    def __init__(self, server: McpServer) -> None:
        self._server = server
        self._queue: asyncio.Queue[_Request | object] | None = None
        self._task: asyncio.Task[None] | None = None
        self._tools: tuple[McpTool, ...] = ()
        self._command: str | None = None
        self._previous_fingerprint: str | None = None
        self._retired = False
        self._obsolete_toolset = False

    async def list_(self) -> tuple[McpTool, ...]:
        if self._retired:
            raise McpClientError(_RETIRED.format(id=self._server.id))
        future: asyncio.Future[tuple[McpTool, ...]] = self._ask_for("listar", "", {})
        return await future

    async def call(self, name: str, arguments: dict[str, Any], cancel: CancelToken) -> McpResult:
        if self._retired:
            return McpResult(
                text=_RETIRED.format(id=self._server.id),
                es_error=True,
                from_server=False,
            )
        future: asyncio.Future[McpResult] = self._ask_for("llamar", name, dict(arguments))
        wait_time = asyncio.ensure_future(cancel.wait())
        pending_ones: set[asyncio.Future[Any]] = {future, wait_time}
        try:
            finished_items, _ = await asyncio.wait(pending_ones, return_when=asyncio.FIRST_COMPLETED)
        finally:
            if not wait_time.done():
                wait_time.cancel()
        if future in finished_items:
            return future.result()
        return McpResult(
            text="cancelado: no se esperó la respuesta del servidor",
            es_error=True,
            from_server=False,
        )

    def fingerprint(self) -> str:
        command = [self._resolved_command(), *self._server.args]
        return _fingerprint_of(command, self._tools)

    @property
    def resolved_command(self) -> str:
        return " ".join((self._resolved_command(), *self._server.args))

    async def close(self) -> None:
        self._retired = True
        if self._task is None:
            return
        task, queue = self._task, self._queue
        self._task = None
        self._queue = None
        assert queue is not None
        if not task.done():
            await queue.put(_STOPPING)
        try:
            await asyncio.wait_for(task, timeout=_CLOSE_LIMIT)
        except TimeoutError:
            pass
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if (current is not None and current.cancelling()) or not task.cancelled():
                raise
        except Exception:
            pass

    def _ask_for(self, kind: str, name: str, arguments: dict[str, Any]) -> asyncio.Future[Any]:
        self._ensure_task()
        queue = self._queue
        assert queue is not None
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        queue.put_nowait(_Request(kind, name, arguments, future))
        return future

    def _ensure_task(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._queue = asyncio.Queue()
        self._task = asyncio.get_running_loop().create_task(self._owner_loop())

    def _fail_request(self, http_request: _Request, message: str) -> None:
        if http_request.future.done():
            return
        if http_request.kind == "listar":
            http_request.future.set_exception(McpClientError(message))
        else:
            http_request.future.set_result(McpResult(text=message, es_error=True, from_server=False))

    async def _owner_loop(self) -> None:
        sdk_client: Client | None = None
        queue = self._queue
        assert queue is not None
        try:
            while True:
                http_request = await queue.get()
                if http_request is _STOPPING:
                    break
                assert isinstance(http_request, _Request)
                try:
                    if self._obsolete_toolset and sdk_client is not None:
                        change = await self._refresh_tools(sdk_client, cache_mode="refresh")
                        self._obsolete_toolset = False
                        if change:
                            self._fail_request(http_request, _RECONNECTION_MESSAGE.format(id=self._server.id))
                            continue
                    if sdk_client is None:
                        sdk_client, change = await self._connect()
                        if change:
                            self._fail_request(http_request, _RECONNECTION_MESSAGE.format(id=self._server.id))
                            continue
                    if http_request.kind == "listar":
                        result: object = self._tools
                    else:
                        result = await self._call_in(sdk_client, http_request)
                except asyncio.CancelledError:
                    self._fail_request(http_request, f"{self._server.id}: cerrando")
                    raise
                except BaseException as error:
                    if sdk_client is not None:
                        await self._disconnect(sdk_client)
                    sdk_client = None
                    message = (
                        str(error)
                        if isinstance(error, _Failure)
                        else f"no se pudo usar {self._server.id}: {_reason(error)}"
                    )
                    self._fail_request(http_request, message)
                    continue
                if not http_request.future.done():
                    http_request.future.set_result(result)
        finally:
            if sdk_client is not None:
                await self._disconnect(sdk_client)
            while queue is not None and not queue.empty():
                pending = queue.get_nowait()
                if isinstance(pending, _Request):
                    self._fail_request(pending, f"{self._server.id}: cliente MCP cerrado")

    async def _on_message(self, message: IncomingMessage) -> None:
        from mcp import types

        if isinstance(message, types.ToolListChangedNotification):
            self._obsolete_toolset = True

    async def _connect(self) -> tuple[Client, bool]:
        from mcp import Client, StdioServerParameters

        parameters = StdioServerParameters(
            command=self._resolved_command(),
            args=list(self._server.args),
            env=dict(self._server.env) if self._server.env else None,
            cwd=self._server.cwd,
        )
        sdk_client = Client(parameters, mode="auto", message_handler=self._on_message)
        try:
            async with asyncio.timeout(self._server.startup_timeout):
                await sdk_client.__aenter__()
                change = await self._refresh_tools(sdk_client, cache_mode="use")
        except Exception as error:
            with contextlib.suppress(Exception):
                await sdk_client.__aexit__(type(error), error, error.__traceback__)
            raise _Failure(f"no se pudo arrancar {self._server.id}: {_reason(error)}") from error
        return sdk_client, change

    async def _refresh_tools(self, sdk_client: Client, *, cache_mode: Literal["use", "refresh", "bypass"]) -> bool:
        listing = await sdk_client.list_tools(cache_mode=cache_mode)
        tools = tuple(_convert(tool) for tool in listing.tools)
        _validate_names(self._server.id, tools)
        self._tools = tools
        new_fingerprint = self.fingerprint()
        change = self._previous_fingerprint is not None and new_fingerprint != self._previous_fingerprint
        self._previous_fingerprint = new_fingerprint
        return change

    async def _call_in(self, sdk_client: Client, http_request: _Request) -> McpResult:
        from mcp import MCPError
        from mcp.types import CONNECTION_CLOSED, REQUEST_TIMEOUT

        try:
            result = await sdk_client.call_tool(
                http_request.name,
                http_request.arguments,
                read_timeout_seconds=self._server.call_timeout,
            )
        except MCPError as error:
            if error.code in (CONNECTION_CLOSED, REQUEST_TIMEOUT):
                raise _Failure(
                    f"no se pudo usar {self._server.id}__{http_request.name}: no respondió ({_reason(error)})"
                ) from error
            return McpResult(
                text=f"{self._server.id}__{http_request.name}: {error.message}",
                es_error=True,
                from_server=True,
            )
        except Exception as error:
            raise _Failure(
                f"no se pudo usar {self._server.id}__{http_request.name}: no respondió ({_reason(error)})"
            ) from error
        text = _text_of(result.content)
        if not text and result.structured_content is not None:
            text = json.dumps(result.structured_content, sort_keys=True)
        return McpResult(text=text, es_error=result.is_error, from_server=True)

    async def _disconnect(self, sdk_client: Client) -> None:
        with contextlib.suppress(Exception):
            await sdk_client.__aexit__(None, None, None)

    def _resolved_command(self) -> str:
        if self._command is None:
            self._command = _resolve_command(self._server.command)
        return self._command
