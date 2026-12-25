"""Chat por terminal con el mismo núcleo que la ventana."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import queue
import secrets
import signal
import sys
import threading
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from proyecto_y.app import render
from proyecto_y.app.mcp_text import (
    DIFF_TEXT,
    SERVER_NOTICE,
    command_text,
    destructive_text,
    diff_text,
    tools_text,
)
from proyecto_y.app.services import (
    CLOCK_NOTICE,
    DELIVERY_NOTICE,
    DID_NOT_START_IN_TIME,
    DOCUMENTS_OFF,
    FOLDER_NOT_ALLOWED,
    NO_PERMISSION,
    NOT_SWEPT,
    NOT_WATCHABLE_PREFIX,
    SILENCED_BY_HOUR,
    WATCH_NOTICE,
    build_guardian,
    build_mcp,
    change_detail,
    choose_consultant,
    visible_providers,
)
from proyecto_y.boundary.classifier import LocalClassifier
from proyecto_y.boundary.config import BoundaryConfig, boundary_config_of
from proyecto_y.boundary.policy import (
    BoundaryPolicy,
    ConfirmationRequest,
    ConfirmationResponse,
    UserDecision,
)
from proyecto_y.config.assistant import InvalidAssistantConfig, assistant_config
from proyecto_y.config.documents import InvalidDocumentsConfig, documents_config
from proyecto_y.config.mcp import InvalidMcpConfig, config_mcp
from proyecto_y.config.memory import InvalidMemoryConfig, MemoryConfig, memory_config
from proyecto_y.config.paths import config_path, create_config, db_path, under_store_python
from proyecto_y.config.permissions import InvalidPermissionsConfig, permissions_config
from proyecto_y.config.toml_io import read_toml
from proyecto_y.documents.documents import Documents, FolderView
from proyecto_y.documents.sweeper import Sweeper, SweepResult
from proyecto_y.documents.tools import (
    DOCUMENTS_TOOLS,
    FIRST_ROUND_TOOLS,
    ReadDocument,
    SearchDocuments,
)
from proyecto_y.domain.events import (
    DeliveredAs,
    Event,
    EventState,
    EventType,
    FolderTrigger,
)
from proyecto_y.domain.memory import USER_ORIGIN, IndexState
from proyecto_y.domain.streaming import (
    CancelToken,
    ConsultationDone,
    ConsultationStarted,
    DocumentAction,
    Done,
    Failed,
    FiredEvent,
    LocalActionDone,
    McpActionDone,
    MemoryActionDone,
    ReasoningDelta,
    ReasoningDone,
    Rerouted,
    ScheduledEvent,
    TextDelta,
    UsedMemory,
)
from proyecto_y.events.delivery import TEXT_LIMIT, Deliverer
from proyecto_y.events.folders import (
    GONE_REASON,
    SILENCED_REASON,
    FolderChange,
    FolderWatcher,
)
from proyecto_y.events.notices import MuteNotifier
from proyecto_y.events.scheduler import Scheduler
from proyecto_y.events.text import neutralize
from proyecto_y.mcp.text import visible
from proyecto_y.memory import blocks
from proyecto_y.memory.index import Index, SharedEmbedder, share_embedder
from proyecto_y.memory.memory import Memory
from proyecto_y.memory.tools import MEMORY_TOOLS, Forget, Remember
from proyecto_y.orchestration.agent import Agent, ConsultTool
from proyecto_y.orchestration.consultation import Consultation
from proyecto_y.orchestration.context_builder import ContextBuilder
from proyecto_y.orchestration.conversation import Conversation
from proyecto_y.orchestration.identity import Identity, remote_message
from proyecto_y.orchestration.policy_gate import PolicyGate
from proyecto_y.orchestration.router import NoProviderAvailable, Router
from proyecto_y.permissions.guardian import (
    Guardian,
    PermissionDecision,
    PermissionRequest,
    PermissionResponse,
)
from proyecto_y.providers.base import ModelProvider
from proyecto_y.providers.catalog import ProviderCatalog, ProviderConfigError
from proyecto_y.providers.embeddings import Embedder, OllamaEmbedder
from proyecto_y.providers.ollama import OllamaProvider
from proyecto_y.storage.db import SchemaTooNew, load_vectors, open_db
from proyecto_y.storage.repositories import (
    ActionsRepository,
    AuditRepository,
    BoundaryRepository,
    ChunksRepository,
    ConversationRepository,
    DocumentsRepository,
    EventsRepository,
    FragmentsRepository,
    McpActionsRepository,
    MemoriesRepository,
    MemoryMeta,
    MessageRepository,
    VectorsRepository,
)
from proyecto_y.tools.events import (
    WATCH_NAME,
    CancelEvent,
    ListEvents,
    ScheduleReminder,
    WatchRequest,
)
from proyecto_y.tools.files import LOCAL_ONLY_TOOLS, ListFolder, ReadFile
from proyecto_y.tools.registry import Registry, Tool

if TYPE_CHECKING:
    from proyecto_y.app.services import McpWiring
    from proyecto_y.mcp.mcp_guardian import (
        McpPermissionDecision,
        McpPermissionRequest,
        McpPermissionResponse,
    )


def _assemble_core(
    *,
    gate: PolicyGate,
    guardian: Guardian,
    conversation_actions: ActionsRepository | None,
    consultation: Consultation | None,
    delegation_config: BoundaryConfig,
    wired_mcp: McpWiring | None,
    mcp_actions: McpActionsRepository | None,
    router: Router,
    messages: MessageRepository,
    identity: Identity,
    policy: BoundaryPolicy,
    events_tools: list[Tool],
    memory: Memory | None,
    documents: Documents | None,
) -> tuple[Registry, Agent, Conversation]:
    from_mcp: list[Tool] = [] if wired_mcp is None else wired_mcp.tools(gate, mcp_actions)
    tools: list[Tool] = [
        ReadFile(guardian, conversation_actions=conversation_actions),
        ListFolder(guardian, conversation_actions=conversation_actions),
        *events_tools,
    ]
    if consultation is not None and delegation_config.consultation_tool == "si":
        tools.append(ConsultTool(consultation))
    if memory is not None and memory.active:
        tools.extend((Remember(memory), Forget(memory)))
    if documents is not None:
        tools.extend((SearchDocuments(documents), ReadDocument(documents, guardian, conversation_actions)))
    tools.extend(from_mcp)
    registry = Registry(
        tools,
        local_only_names=LOCAL_ONLY_TOOLS
        | MEMORY_TOOLS
        | DOCUMENTS_TOOLS
        | frozenset(tool.spec().name for tool in from_mcp),
        first_round_names=MEMORY_TOOLS | FIRST_ROUND_TOOLS,
    )
    agent = Agent(
        gate,
        registry,
        consultation,
        active_tool=True,
    )
    chat = Conversation(
        router=router,
        context=ContextBuilder(messages, identity=identity),
        gate=gate,
        messages=messages,
        policy=policy,
        agent=agent,
        memory=memory,
        documents=documents,
    )
    return registry, agent, chat


async def _with_mcp_rearm(
    wired_mcp: McpWiring | None,
    arm: Callable[[], tuple[Registry, Agent, Conversation]],
) -> tuple[Registry, Agent, Conversation] | None:
    if wired_mcp is None or not wired_mcp.pending_arming:
        return None
    notices, discovered = await wired_mcp.start_up()
    for notice in notices:
        print(f"[mcp] {notice}")
    if not discovered:
        return None
    return arm()


EVENTS_PREFIX = "[eventos]"

WATCH_PROMPT = "          S = permitir siempre (también permite leer esa carpeta y sus subcarpetas) · n = denegar > "


def _narrate_firing(firing: FiredEvent) -> None:
    print("\n" + render.fired_event_line(firing.kind, firing.text, firing.detail))


class _EventWiring:
    def __init__(
        self,
        events: EventsRepository,
        messages: MessageRepository,
        conversations: ConversationRepository,
        guardian: Guardian,
        *,
        now: Callable[[], datetime],
    ) -> None:
        self._events = events
        self._guardian = guardian
        self._now = now
        self._deliverer = Deliverer(
            events,
            messages,
            conversations,
            MuteNotifier(),
            notices_state=lambda: "acepta",
            active_window=lambda: True,
            on_fire=self._on_fire,
            now=now,
        )
        self._scheduler = Scheduler(
            events,
            now=now,
            deliver=self._deliverer.deliver,
            on_deliver_deferred=self._deliverer.deliver_deferred,
        )
        self._watchers: dict[int, FolderWatcher] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._tasks: set[asyncio.Task[None]] = set()
        self._lock = asyncio.Lock()
        self._closed = False
        self._last_failure = ""
        self._notified_items: set[str] = set()

    def tools(self) -> list[Tool]:
        return [
            ScheduleReminder(self._events, self._guardian, now=self._now, on_change=self._on_change),
            WatchRequest(self._events, self._guardian, now=self._now, on_change=self._on_change),
            ListEvents(self._events, self._guardian, now=self._now, on_change=self._on_change),
            CancelEvent(self._events, self._guardian, now=self._now, on_change=self._on_change),
        ]

    async def start_up(self) -> None:
        self._loop = asyncio.get_running_loop()
        await self._scheduler.reconcile()
        self._scheduler.start_up()
        async with self._lock:
            await self._equalize()

    async def close(self) -> None:
        self._closed = True
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=5.0)
        watchers, self._watchers = self._watchers, {}
        for watcher in watchers.values():
            with contextlib.suppress(Exception):
                await asyncio.to_thread(watcher.stop, 2.0)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self._scheduler.stop(), 5.0)
        self._loop = None

    def notices(self) -> tuple[str, ...]:
        notices: list[str] = []
        for label, error in (
            (CLOCK_NOTICE, self._scheduler.last_error),
            (DELIVERY_NOTICE, self._deliverer.last_error),
            (WATCH_NOTICE, self._last_failure),
        ):
            if error:
                notices.append(f"{label}: {error}")
        return tuple(notices)

    def count_notices(self) -> None:
        new_items = tuple(notice for notice in self.notices() if notice not in self._notified_items)
        self._notified_items.update(new_items)
        for notice in new_items:
            print(f"{EVENTS_PREFIX} {notice}")

    def _on_fire(self, firing: FiredEvent) -> None:
        _narrate_firing(firing)
        self.count_notices()

    def _on_change(self) -> None:
        self._scheduler.wake()
        self._synchronize()

    def _shutting_down(self) -> bool:
        return self._closed

    def _synchronize(self) -> None:
        loop = self._loop
        if loop is None or self._closed:
            return
        self._hold(loop.create_task(self._arm_watches()))

    def _hold(self, task: asyncio.Task[None]) -> None:
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _arm_watches(self) -> None:
        async with self._lock:
            await self._equalize()

    async def _equalize(self) -> None:
        if self._loop is None or self._closed:
            return
        armed_items: dict[int, Event] = {}
        for event in self._events.live_items():
            if event.kind is EventType.FOLDER and event.state is EventState.ARMED and event.id is not None:
                armed_items[event.id] = event
        for event_ident in [i for i in self._watchers if i not in armed_items]:
            await self._release(event_ident)
        for event_ident, event in armed_items.items():
            try:
                await self._arm_one(event_ident, event)
            except Exception as error:
                self._note(error)

    async def _arm_one(self, event_ident: int, event: Event) -> None:
        if self._shutting_down():
            return
        trigger = event.trigger
        if not isinstance(trigger, FolderTrigger):  # pragma: no cover
            return
        if not self._guardian.always_granted_folder(trigger.path):
            self._lose(event_ident, FOLDER_NOT_ALLOWED)
            await self._release(event_ident)
            return
        noted = self._watchers.get(event_ident)
        if noted is not None:
            if noted.alive:
                return
            await self._release(event_ident)
        watcher = FolderWatcher(trigger.path, on_event=partial(self._from_the_thread, event_ident))
        self._watchers[event_ident] = watcher
        try:
            await asyncio.to_thread(watcher.start_up)
        except (OSError, RuntimeError) as error:
            self._watchers.pop(event_ident, None)
            self._lose(event_ident, f"{NOT_WATCHABLE_PREFIX}{error}")
            return
        if self._shutting_down():
            self._watchers.pop(event_ident, None)
            with contextlib.suppress(Exception):
                await asyncio.to_thread(watcher.stop, 2.0)
            return
        if not watcher.ready:
            self._watchers.pop(event_ident, None)
            with contextlib.suppress(Exception):
                await asyncio.to_thread(watcher.stop, 2.0)
            self._lose(event_ident, DID_NOT_START_IN_TIME)

    async def _release(self, event_ident: int) -> None:
        watcher = self._watchers.pop(event_ident, None)
        if watcher is None:
            return
        with contextlib.suppress(Exception):
            await asyncio.to_thread(watcher.stop, 2.0)

    def _from_the_thread(self, event_ident: int, change: FolderChange) -> None:
        loop = self._loop
        if loop is None:
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(self._enqueue, event_ident, change)

    def _enqueue(self, event_ident: int, change: FolderChange) -> None:
        if self._closed:
            return
        self._hold(asyncio.ensure_future(self._treat(event_ident, change)))

    async def _treat(self, event_ident: int, change: FolderChange) -> None:
        try:
            event = self._events.get(event_ident)
            if event is None or event.state is not EventState.ARMED:
                return
            if change.reason == SILENCED_REASON:
                self._events.change_state(event_ident, EventState.MUTED)
                self._row(event_ident, SILENCED_BY_HOUR)
                self._synchronize()
                return
            if change.reason == GONE_REASON or change.reason.startswith(NOT_WATCHABLE_PREFIX):
                self._events.change_state(event_ident, EventState.LOST)
                await self._deliverer.deliver(event, False, 1, extra_detail=change.reason)
                self._synchronize()
                return
            await self._deliverer.deliver(event, False, 1, extra_detail=change_detail(change))
        except Exception as error:
            self._note(error)

    def _lose(self, event_ident: int, reason: str) -> None:
        self._events.change_state(event_ident, EventState.LOST)
        self._row(event_ident, reason)

    def _row(self, event_ident: int, detail: str) -> None:
        self._events.record_firing(
            event_ident,
            delivered_as=DeliveredAs.LOST,
            detail=detail,
            moment=self._now(),
        )

    def _note(self, error: Exception) -> None:
        self._last_failure = f"{type(error).__name__}: {error}"


EXIT_AFTER = "PROYECTO_Y_CHARLA_SALIR_TRAS"


Reader = Callable[[str], Awaitable[str]]


class _InputByThread:
    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._requests: queue.SimpleQueue[int] = queue.SimpleQueue()
        self._lines: asyncio.Queue[tuple[int, str | None]] = asyncio.Queue()
        self._end = False
        self._last_ticket = 0
        self._thread = threading.Thread(target=self._read_always, name="charla:entrada", daemon=True)
        self._thread.start()

    async def line(self, prompt: str) -> str:
        if self._end:
            raise EOFError
        self._last_ticket += 1
        ticket = self._last_ticket
        print(prompt, end="", flush=True)
        self._requests.put(ticket)
        while True:
            delivered, read_item = await self._lines.get()
            if read_item is None:
                self._end = True
                raise EOFError
            if delivered == ticket:
                return read_item.rstrip("\r\n")

    def _read_always(self) -> None:
        while True:
            ticket = self._requests.get()
            try:
                read_item = "" if sys.stdin is None else sys.stdin.readline()
            except Exception:
                read_item = ""
            self._deliver(ticket, read_item or None)
            if not read_item:
                return

    def _deliver(self, ticket: int, value: str | None) -> None:
        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(self._lines.put_nowait, (ticket, value))


async def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if under_store_python():
        print(
            "AVISO: estas usando el Python de la Microsoft Store, que redirige las\n"
            "escrituras a un sandbox propio sin decirlo. Tus conversaciones se\n"
            "guardaran dentro de ese paquete y desinstalarlo se las llevara.\n"
            "Instala Python 3.12 desde python.org y rehaz el entorno.\n",
            file=sys.stderr,
        )

    parser = argparse.ArgumentParser()
    parser.add_argument("--proveedor", dest="provider", default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument(
        "--crear-config",
        dest="create_config",
        action="store_true",
        help="escribe la plantilla de proveedores en --config y sale",
    )
    args = parser.parse_args()

    try:
        config = args.config if args.config is not None else config_path()
        base = args.db if args.db is not None else db_path()
    except ValueError as error:
        print(error, file=sys.stderr)
        raise SystemExit(2) from error

    if args.create_config:
        try:
            create_config(config)
        except FileExistsError:
            print(f"Ya existe, no se toca: {config}")
            return
        except OSError as error:
            print(f"No se pudo crear {config}: {error}", file=sys.stderr)
            raise SystemExit(1) from error
        print(f"Creado: {config}")
        return

    try:
        catalog = ProviderCatalog.from_toml(config)
        delegation_config = boundary_config_of(config)
        data = read_toml(config)
        assistant = assistant_config(data)
        permissions = permissions_config(data)
        mcp_servers_config, mcp_config_notices = config_mcp(data)
        config_of_memory = memory_config(data)
        config_of_documents = documents_config(data)
    except (
        ProviderConfigError,
        InvalidAssistantConfig,
        InvalidPermissionsConfig,
        InvalidMcpConfig,
        InvalidMemoryConfig,
        InvalidDocumentsConfig,
    ) as error:
        print(error, file=sys.stderr)
        if not config.exists():
            print(
                "\nPara crearlo con la plantilla de ejemplo:\n    python scripts/chat.py --crear-config",
                file=sys.stderr,
            )
        raise SystemExit(1) from error

    available_ones = catalog.available()
    if not available_ones:
        missing = catalog.omitted()
        if missing:
            print(
                f"Ningun proveedor de {config} se puede usar todavia: les falta la clave "
                f"de API ({', '.join(missing)}).\n"
                f"Guardala con: python scripts/keys.py poner {missing[0]}",
                file=sys.stderr,
            )
        else:
            print(f"{config} no declara ningun proveedor utilizable.", file=sys.stderr)
        raise SystemExit(1)

    try:
        router = Router(catalog, default=args.provider or available_ones[0])
    except NoProviderAvailable as error:
        print(error.detail, file=sys.stderr)
        raise SystemExit(1) from error

    try:
        conn = open_db(base)
    except OSError as error:
        print(f"No se pudo abrir la base de datos en {base}: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    except SchemaTooNew as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1) from error
    try:
        wired_mcp: McpWiring | None = None
        events: _EventWiring | None = None
        memory: Memory | None = None
        documents: Documents | None = None
        shared: SharedEmbedder | None = None
        exit_timer: asyncio.TimerHandle | None = None
        loop = asyncio.get_running_loop()
        entry = _InputByThread(loop)
        messages = MessageRepository(conn)
        audit = AuditRepository(conn)
        boundary = BoundaryRepository(conn)
        conversation_actions = ActionsRepository(conn)
        mcp_actions = McpActionsRepository(conn)
        events_repo = EventsRepository(conn)
        convs = ConversationRepository(conn)

        local = router.local()
        policy = BoundaryPolicy(delegation_config, None if local is None else LocalClassifier(local))

        gate = PolicyGate(
            audit,
            policy=policy,
            confirmer=partial(_terminal_confirmer, read=entry.line),
            boundary=boundary,
        )
        consultant = choose_consultant(delegation_config, catalog)
        consultation = (
            None
            if consultant is None
            else Consultation(
                gate,
                consultant,
                remote_message(assistant),
                delegation_config.consultation_context,
                delegation_config.consultation_messages,
            )
        )
        guardian = build_guardian(
            permissions,
            base,
            config,
            permission_confirmer=partial(_terminal_permission_confirmer, read=entry.line),
        )
        if guardian.discarded_items:
            n = len(guardian.discarded_items)
            plural = "carpeta" if n == 1 else "carpetas"
            print(
                f"[permisos] {n} {plural} de la allowlist no resuelven y se ignoran: "
                + ", ".join(guardian.discarded_items)
            )

        mcp_startup_notices: tuple[str, ...] = ()
        if mcp_servers_config.servers:
            wired_mcp = build_mcp(
                mcp_servers_config,
                config,
                mcp_confirmer=partial(_terminal_mcp_permission_confirmer, read=entry.line),
            )
            mcp_startup_notices, _ = await wired_mcp.start_up()
        for notice in (*mcp_config_notices, *mcp_startup_notices):
            print(f"[mcp] {notice}")

        identity = Identity(
            assistant,
            tuple(visible_providers(catalog)),
            has_consultation=consultation is not None,
        )

        if config_of_memory.active or config_of_documents.active:
            vectors_notice = _vectors_notice(load_vectors(conn))
            if vectors_notice is not None:
                print(vectors_notice)
            meta_of_memory = MemoryMeta(conn)
            vectors = VectorsRepository(conn, meta_of_memory)
            vectors.complete_tables()
            memory_embedder, documents_embedder, shared = share_embedder(
                _embedder_for(local, config_of_memory),
                memory=config_of_memory.active,
                documents=config_of_documents.active,
            )
            if config_of_memory.active:
                fragments_repo = FragmentsRepository(conn)
                memory = Memory(
                    config_of_memory,
                    convs,
                    messages,
                    MemoriesRepository(conn),
                    fragments_repo,
                    Index(
                        fragments_repo,
                        vectors.for_("fragmentos"),
                        meta_of_memory,
                        memory_embedder,
                    ),
                    meta_of_memory,
                )
            if config_of_documents.active:
                documents_repo = DocumentsRepository(conn)
                chunks_repo = ChunksRepository(conn)
                documents_index = Index(
                    chunks_repo,
                    vectors.for_("trozos"),
                    meta_of_memory,
                    documents_embedder,
                    excludes_conversation=False,
                )
                documents = Documents(
                    config_of_documents,
                    documents_repo,
                    documents_index,
                    Sweeper(
                        documents_repo,
                        chunks_repo,
                        vectors.for_("trozos"),
                        config_of_documents,
                        documents_index,
                        permission=guardian,
                    ),
                    permission=guardian,
                )

        events = _EventWiring(
            events_repo,
            messages,
            convs,
            guardian,
            now=lambda: datetime.now(UTC),
        )
        events_tools = events.tools()

        def _arm() -> tuple[Registry, Agent, Conversation]:
            return _assemble_core(
                gate=gate,
                guardian=guardian,
                conversation_actions=conversation_actions,
                consultation=consultation,
                delegation_config=delegation_config,
                wired_mcp=wired_mcp,
                mcp_actions=mcp_actions,
                router=router,
                messages=messages,
                identity=identity,
                policy=policy,
                events_tools=events_tools,
                memory=memory,
                documents=documents,
            )

        _registry, _agent, chat = _arm()

        existing = convs.list_all()
        if existing:
            conv, title = existing[0]
            print(f"Retomando la conversacion {conv} ({title}).")
        else:
            conv = convs.create("terminal")
            print(f"Conversacion nueva ({conv}).")

        current_provider = args.provider

        def session_spending() -> float:
            return audit.total_cost(conv_id=conv)

        await events.start_up()
        events.count_notices()

        print(f"Proveedores: {', '.join(catalog.available())}")
        print(f"Frontera: modo {policy.mode}.")
        print("Escribe tu mensaje. /proveedor cambia el destino sin perder el historial.")
        if consultant is not None:
            print(f"/consultar <texto> responde en local, consultando antes a {consultant.name}.")
        print("Ctrl+C cancela la respuesta (y sale, si no hay ninguna en marcha).")
        print("Linea vacia para salir.\n")

        if memory is not None:
            memory.start_up()
        if documents is not None:
            documents.start_up()

        seconds_until_exit = os.environ.get(EXIT_AFTER, "")
        if seconds_until_exit:
            principal = asyncio.current_task()
            with contextlib.suppress(ValueError):
                if principal is not None:
                    exit_timer = loop.call_later(float(seconds_until_exit), principal.cancel)
        while True:
            try:
                text = (await entry.line("> ")).strip()
            except EOFError:
                break
            except asyncio.CancelledError:
                print()
                break
            if not text:
                break

            command = _parse_memory(text)
            if command is not None:
                if memory is None or not memory.active:
                    print("  la memoria está apagada ([memoria] activa = false)")
                    continue
                action, rest = command
                if action == "listar":
                    for r in memory.list_():
                        mark = "x" if r.active else " "
                        who = "tú" if r.origin == USER_ORIGIN else "asistente"
                        print(f"  #{r.id} [{mark}] {who} {blocks.short_date(r.created)} {visible(r.text)}")
                    print(_index_footer(memory.state()))
                elif action == "anadir" and rest:
                    print("  guardando…", end="", flush=True)
                    print(f" #{await memory.add(rest)} guardado")
                elif action == "borrar" and (number := _positive_integer(rest)) is not None:
                    memory.delete(number)
                    print(f"  #{number} borrado")
                else:
                    print("uso: /memoria | /memoria añadir <texto> | /memoria borrar <id>")
                continue

            if _parse_private(text):
                if memory is None or not memory.active:
                    print("  la memoria está apagada")
                    continue
                new = not memory.is_private(conv)
                if new:
                    try:
                        response = await _read_if_not(
                            "¿Marcar esta conversación como privada? Sus rondas salen del índice [s/n] ",
                            read=entry.line,
                        )
                    except asyncio.CancelledError:
                        print()
                        break
                    if response is not True:
                        continue
                memory.mark_private(conv, new)
                print(f"  privada: {'sí' if new else 'no'}")
                continue

            command = _parse_documents(text)
            if command is not None:
                if documents is None:
                    print(f"  {DOCUMENTS_OFF} ([documentos] activa = false)")
                    continue
                action, _rest = command
                if action == "listar":
                    seen_items = documents.folders()
                    if not seen_items:
                        print("  no hay ninguna carpeta en [documentos] carpetas")
                    for view in seen_items:
                        print(
                            _folder_line(
                                view,
                                granted=not guardian.reason_not_to_sweep(str(view.folder)),
                            )
                        )
                    state = documents.state()
                    if seen_items and state.fragments and all(view.sweeper is None for view in seen_items):
                        print(NOT_SWEPT_NOTICE)
                    print(_index_footer(state, what="trozos"))
                elif action == "reindexar":
                    print("  barriendo…")
                    try:
                        for view in documents.folders():
                            if guardian.reason_not_to_sweep(str(view.folder)):
                                print(_folder_line(view, granted=False))
                                continue
                            print(_sweep_line(await documents.sweep(view.folder)))
                    except asyncio.CancelledError:
                        print()
                        break
                else:
                    print("uso: /documentos | /documentos reindexar")
                continue

            if text.startswith("/proveedor"):
                parts = text.split(maxsplit=1)
                if len(parts) == 1:
                    if current_provider is None:
                        print("  actual: auto (reglas, luego el local)")
                    else:
                        print(f"  actual: {current_provider}")
                    print(f"  disponibles: {', '.join(catalog.available())}")
                elif parts[1] in catalog.available():
                    current_provider = parts[1]
                    print(f"  cambiado a {current_provider}")
                else:
                    print(f"  no existe: {parts[1]}")
                continue

            if text.startswith("/consultar"):
                question = _parse_consult(text)
                if question is None:
                    print("uso: /consultar <tu pregunta>")
                    continue
                await _cancellable_turn(chat, conv, question, None, consult=True, session_spending=session_spending)
                rearmed = await _with_mcp_rearm(wired_mcp, _arm)
                if rearmed is not None:
                    _registry, _agent, chat = rearmed
                events.count_notices()
                continue

            await _cancellable_turn(chat, conv, text, current_provider, session_spending=session_spending)
            rearmed = await _with_mcp_rearm(wired_mcp, _arm)
            if rearmed is not None:
                _registry, _agent, chat = rearmed
            events.count_notices()

        print(f"\nGasto en esta conversacion: {audit.total_cost(conv_id=conv):.4f} USD")
        print(f"Gasto historico en todas:   {audit.total_cost():.4f} USD")
    finally:
        if exit_timer is not None:
            exit_timer.cancel()
        if events is not None:
            await events.close()
        if documents is not None:
            with contextlib.suppress(BaseException):
                await documents.close()
        if memory is not None:
            with contextlib.suppress(BaseException):
                await memory.close()
        if shared is not None:
            with contextlib.suppress(BaseException):
                await shared.close()
        if wired_mcp is not None:
            with contextlib.suppress(BaseException):
                await wired_mcp.close()
        conn.close()


def _parse_consult(line: str) -> str | None:
    parts = line.split(maxsplit=1)
    if not parts or parts[0] != "/consultar":
        return None
    if len(parts) == 1:
        return None
    question = parts[1].strip()
    return question or None


def _parse_memory(line: str) -> tuple[str, str] | None:
    parts = line.split(maxsplit=1)
    if not parts or parts[0] != "/memoria":
        return None
    rest = parts[1].strip() if len(parts) > 1 else ""
    if not rest:
        return ("listar", "")
    chunks = rest.split(maxsplit=1)
    action = chunks[0]
    argument = chunks[1].strip() if len(chunks) > 1 else ""
    return ("anadir" if action == "añadir" else action, argument)


_MEMORY_ID_LIMIT = 2**63 - 1

_MAX_ID_DIGITS = len(str(_MEMORY_ID_LIMIT))


def _positive_integer(text: str) -> int | None:
    if not text.isdecimal() or len(text) > _MAX_ID_DIGITS:
        return None
    number = int(text)
    return number if 0 < number <= _MEMORY_ID_LIMIT else None


def _index_footer(state: IndexState, *, what: str = "fragmentos") -> str:
    line = f"  índice: {state.model or 'sin modelo'} · {state.fragments} {what} · {state.pending_ones} pendientes"
    if state.error:
        line += f" · {state.error}"
    return visible(line)


NO_PERMISSION_NOTICE = (
    "      (sin permiso: lo indexado sigue en el índice y no se entrega;"
    " concédela para volver a usarlo, o quítala del TOML para borrarlo)"
)

NOT_SWEPT_NOTICE = (
    "  el índice no se ha barrido en esta sesión: lo que hay dentro es de antes y puede\n"
    "  estar desfasado — un fichero cambiado sigue indexado con el texto viejo, y uno\n"
    "  borrado sigue ocupando sitio. «/documentos reindexar» lo pone al día."
)


def _folder_line(view: FolderView, *, granted: bool) -> str:
    if not granted:
        state = NO_PERMISSION
    elif view.sweeper is None:
        state = NOT_SWEPT
    else:
        state = str(view.sweeper.state)
    when = "nunca en esta sesión" if view.moment is None else blocks.short_date(view.moment)
    reason = f" · {view.sweeper.reason}" if granted and view.sweeper is not None and view.sweeper.reason else ""
    line = visible(
        f"  {view.folder} · {state}"
        f" · {view.indexed_items} indexados · {view.pending_ones} pendientes"
        f" · {view.problems} problemas · último barrido: {when}{reason}"
    )
    return line if granted else f"{line}\n{NO_PERMISSION_NOTICE}"


def _sweep_line(result: SweepResult) -> str:
    return visible(
        f"  {result.folder} · {result.state}"
        f" · {result.seen} vistos · {result.indexed_items} indexados"
        f" · {result.failed_items} con problemas · {result.deleted_items} borrados"
        + (f" · {result.reason}" if result.reason else "")
    )


def _vectors_notice(failure: str | None) -> str | None:
    return None if failure is None else f"[memoria] {visible(failure)}"


def _embedder_for(local: ModelProvider | None, config: MemoryConfig) -> Embedder | None:
    if not isinstance(local, OllamaProvider):
        return None
    return OllamaEmbedder(config.embeddings, local.base_url)


def _parse_private(line: str) -> bool:
    return line.strip() == "/privada"


def _parse_documents(line: str) -> tuple[str, str] | None:
    parts = line.split(maxsplit=1)
    if not parts or parts[0] != "/documentos":
        return None
    rest = parts[1].strip() if len(parts) > 1 else ""
    if not rest:
        return ("listar", "")
    chunks = rest.split(maxsplit=1)
    return (chunks[0], chunks[1].strip() if len(chunks) > 1 else "")


async def _read_if_not(question: str, *, read: Reader) -> bool | None:
    try:
        text = await read(question)
    except EOFError:
        return None
    match text.strip().lower():
        case "s":
            return True
        case "n":
            return False
        case _:
            return None


async def _cancellable_turn(
    chat: Conversation,
    conv: int,
    text: str,
    provider: str | None,
    *,
    consult: bool = False,
    session_spending: Callable[[], float] | None = None,
) -> None:
    cancel = CancelToken()
    previous = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda *_, c=cancel: c.cancel())
    try:
        task = asyncio.create_task(
            _respond(
                chat,
                conv,
                text,
                provider,
                cancel,
                consult=consult,
                session_spending=session_spending,
            )
        )
        await task
    finally:
        signal.signal(signal.SIGINT, previous)
    if cancel.cancelled:
        print("\n[cancelado]")


async def _respond(
    chat: Conversation,
    conv: int,
    text: str,
    provider: str | None,
    cancel: CancelToken,
    *,
    consult: bool = False,
    session_spending: Callable[[], float] | None = None,
) -> None:
    async for event in chat.send(conv, text, provider_id=provider, cancel=cancel, consult=consult):
        match event:
            case TextDelta():
                print(event.text, end="", flush=True)
            case Done():
                use = event.usage
                cost = f", {use.cost_usd:.4f} USD" if use.cost_usd is not None else ""
                print(f"\n[{use.input_tokens} entrada, {use.output_tokens} salida{cost}]\n")
            case Rerouted():
                print(f"\n[frontera] {event.reason}")
            case ConsultationStarted():
                print(f"\n[consultando a {event.destination}...]")
            case ConsultationDone():
                spending = None if session_spending is None else session_spending()
                print("\n" + render.line_from_done(event, session_spending=spending))
            case LocalActionDone():
                print("\n" + render.action_line(event.tool, event.path, event.detail, event.reason))
            case ScheduledEvent():
                print("\n" + render.event_line(event.tool, event.description, event.detail, event.reason))
            case FiredEvent():
                _narrate_firing(event)
            case UsedMemory():
                p = event.part
                line = render.memory_line(
                    len(p.memories),
                    len(p.fragments),
                    render.distinct_documents(p),
                    no_vectors=p.no_vectors,
                    trimmed_items=p.trimmed_items,
                )
                if line:
                    print(line)
            case ReasoningDelta() | ReasoningDone():
                pass
            case MemoryActionDone():
                print(
                    "\n"
                    + render.memory_action_line(
                        event.operation,
                        event.number,
                        visible(event.text),
                        visible(event.reason),
                    )
                )
            case DocumentAction():
                print(
                    "\n"
                    + render.document_action_line(
                        event.operation,
                        visible(event.consultation),
                        visible(event.file),
                        visible(event.where),
                        event.how_many,
                        visible(event.reason),
                    )
                )
            case McpActionDone():
                print("\n" + _mcp_action_line(event))
            case Failed():
                print(f"\n[error] {event.error.user_message()}")
                print(f"        {event.error.suggested_action()}\n")


def _mcp_action_line(event: McpActionDone) -> str:
    detail = f" — {event.detail}" if event.detail else ""
    return f"🔌 {event.server}: {event.tool} · {event.result}{detail}"


def _interpret_response(text: str) -> UserDecision:
    match text.strip().lower():
        case "s":
            return UserDecision.SEND
        case "c":
            return UserDecision.CANCEL
        case _:
            return UserDecision.LOCAL


async def _terminal_confirmer(conv_id: int, request: ConfirmationRequest, *, read: Reader) -> ConfirmationResponse:
    detected = "; ".join(m.reason for m in request.marks)
    data = ", ".join(m.hidden_datum or m.kind for m in request.marks)
    print(f"\n[frontera] El contexto hacia {request.destination} contiene: {data}")
    for mark in request.marks:
        if mark.excerpt:
            print(f"           {mark.excerpt}")
    print(
        f"           Saldrian {request.n_messages} mensajes "
        f"(~{request.estimated_tokens} tokens). Detectado por: {detected}."
    )
    text = await read("           Enviar igualmente? s = enviar / n = local / c = cancelar > ")
    return ConfirmationResponse(_interpret_response(text))


def _parse_watch_permission(text: str) -> PermissionDecision:
    return PermissionDecision.ALWAYS if text.strip() == "S" else PermissionDecision.DENY


def _parse_permission(text: str) -> PermissionDecision:
    match text.strip():
        case "s":
            return PermissionDecision.ONE_TIME
        case "S":
            return PermissionDecision.ALWAYS
        case _:
            return PermissionDecision.DENY


async def _terminal_permission_confirmer(
    conv_id: int, request: PermissionRequest, *, read: Reader
) -> PermissionResponse:
    if request.tool == WATCH_NAME:
        print(f"\n[permiso] El asistente quiere vigilar: {neutralize(request.folder, TEXT_LIMIT)}")
        if not request.always_grantable:
            print(f"          (Siempre no disponible: {request.not_grantable_reason})")
            return PermissionResponse(PermissionDecision.DENY)
        text = await read(WATCH_PROMPT)
        return PermissionResponse(_parse_watch_permission(text))
    print(f"\n[permiso] {request.tool} quiere acceder a: {neutralize(request.folder, TEXT_LIMIT)}")
    if request.files:
        names = ", ".join(neutralize(f, TEXT_LIMIT) for f in request.files)
        print(f"          ficheros: {names}")
    if not request.always_grantable:
        print(f"          (Siempre no disponible: {request.not_grantable_reason})")
    text = await read("          [s]olo esta vez / [S]iempre / [n]o > ")
    return PermissionResponse(_parse_permission(text))


def _parse_mcp_permission(text: str) -> McpPermissionDecision:
    from proyecto_y.mcp.mcp_guardian import McpPermissionDecision

    return McpPermissionDecision(_parse_permission(text).value)


async def _terminal_mcp_permission_confirmer(
    conv_id: int, request: McpPermissionRequest, *, read: Reader
) -> McpPermissionResponse:
    from proyecto_y.mcp.mcp_guardian import McpPermissionResponse

    mark = secrets.token_hex(4)
    print(f"\n[mcp] «{request.id}» quiere usar el servidor MCP.")
    print(f"      comando: {command_text(request.resolved_command)}")
    print(f"      {SERVER_NOTICE}:")
    if request.destructive:
        print(f"      {destructive_text(request.destructive)}")
    for line in tools_text(request.tools, mark).splitlines():
        print(f"      {line}" if line else "")
    if request.diff:
        print(f"      {DIFF_TEXT}:")
        for line in diff_text(request.diff).splitlines():
            print(f"      {line}")
    text = await read("      [s]olo esta vez / [S]iempre este servidor / [n]o > ")
    return McpPermissionResponse(_parse_mcp_permission(text))


if __name__ == "__main__":
    asyncio.run(main())
