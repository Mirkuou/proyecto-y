"""Construye y conecta todas las partes del núcleo."""

from __future__ import annotations

import asyncio
import contextlib
import ntpath
import sqlite3
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path, PureWindowsPath
from types import TracebackType
from typing import TYPE_CHECKING

from proyecto_y.app.notifier import MuteNotifier, Notifier
from proyecto_y.boundary.classifier import LocalClassifier
from proyecto_y.boundary.config import BoundaryConfig, add_marked, boundary_config_of
from proyecto_y.boundary.patterns import BUILTIN_TYPES, Mark
from proyecto_y.boundary.policy import BoundaryPolicy, Confirmer
from proyecto_y.config.assistant import AssistantConfig, InvalidAssistantConfig, assistant_config
from proyecto_y.config.documents import (
    DocumentsConfig,
    InvalidDocumentsConfig,
    documents_config,
    write_folders,
)
from proyecto_y.config.mcp import (
    ConfigMcp,
    InvalidMcpConfig,
    add_mcp_denial,
    add_mcp_grant,
    config_mcp,
    retire_mcp_grant,
)
from proyecto_y.config.memory import InvalidMemoryConfig, MemoryConfig, memory_config
from proyecto_y.config.paths import create_config
from proyecto_y.config.permissions import (
    InvalidPermissionsConfig,
    PermissionsConfig,
    add_denied,
    add_folder,
    permissions_config,
)
from proyecto_y.config.secrets import delete_api_key, set_api_key
from proyecto_y.config.toml_io import read_toml
from proyecto_y.documents.documents import Documents, FolderView
from proyecto_y.documents.sweeper import FolderState, Sweeper
from proyecto_y.documents.tools import (
    DOCUMENTS_TOOLS,
    FIRST_ROUND_TOOLS,
    ReadDocument,
    SearchDocuments,
)
from proyecto_y.documents.watch import WHOLE_FOLDER, Watch
from proyecto_y.domain.documents import DocumentState
from proyecto_y.domain.events import (
    DeliveredAs,
    EnergyTrigger,
    EventState,
    EventType,
    FolderTrigger,
)
from proyecto_y.domain.memory import IndexState
from proyecto_y.domain.messages import Message
from proyecto_y.domain.streaming import TRANSCRIBE_ACTION, CancelToken, VoiceDone
from proyecto_y.events.delivery import SEPARATOR, Deliverer
from proyecto_y.events.folders import (
    GONE_REASON,
    NOT_WATCHABLE_REASON,
    RESWEEP_REASON,
    SILENCED_REASON,
    FolderChange,
    FolderWatcher,
)
from proyecto_y.events.scheduler import Scheduler
from proyecto_y.memory.index import Index, SharedEmbedder, share_embedder
from proyecto_y.memory.memory import Memory
from proyecto_y.memory.tools import MEMORY_TOOLS, Forget, Remember
from proyecto_y.orchestration.agent import Agent, ConsultTool
from proyecto_y.orchestration.consultation import Consultation
from proyecto_y.orchestration.context_builder import ContextBuilder
from proyecto_y.orchestration.conversation import Conversation
from proyecto_y.orchestration.identity import Identity, remote_message
from proyecto_y.orchestration.policy_gate import PolicyGate
from proyecto_y.orchestration.router import Router
from proyecto_y.permissions.guardian import (
    UNREADABLE_WITHOUT_GUARDIAN_REASON,
    Guardian,
    PermissionConfirmer,
)
from proyecto_y.permissions.paths import EvaluatedPath, evaluate_path
from proyecto_y.providers.base import KnowsIfItReasons, ModelProvider
from proyecto_y.providers.catalog import ProviderCatalog, ProviderConfigError
from proyecto_y.providers.embeddings import Embedder, OllamaEmbedder
from proyecto_y.providers.ollama import OllamaProvider
from proyecto_y.storage.db import load_vectors, open_db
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
    CancelEvent,
    ListEvents,
    ScheduleReminder,
    WatchRequest,
    neutralized_description,
)
from proyecto_y.tools.files import LOCAL_ONLY_TOOLS, ListFolder, ReadFile
from proyecto_y.tools.registry import Registry, Tool
from proyecto_y.voice import models
from proyecto_y.voice.config import InvalidVoiceConfig, VoiceConfig, voice_config
from proyecto_y.voice.engines import Audio, ModelFile, Transcription, VoiceError
from proyecto_y.voice.factory import EngineFactory, Factory
from proyecto_y.voice.wiring import (
    RMS_SILENCE_THRESHOLD,
    TRANSCRIBE_TRIGGER,
    Pending,
    TranscriptionFailed,
    VoiceWiring,
    audio_excerpt,
    build_voice,
    collect_orphans,
    reason_of,
    spoken_excerpt,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from proyecto_y.config.mcp import McpServer
    from proyecto_y.domain.events import Event
    from proyecto_y.domain.streaming import FiredEvent
    from proyecto_y.events.native import EnergyChange, NativeEvent, VolumeChange
    from proyecto_y.mcp.client import McpClient, McpTool
    from proyecto_y.mcp.mcp_guardian import McpGuardian, McpPermissionConfirmer


def visible_providers(catalog: ProviderCatalog) -> list[tuple[str, bool]]:
    return [(identifier, catalog.get(identifier).is_remote) for identifier in catalog.available()]


def build_guardian(
    permissions: PermissionsConfig,
    db_path: Path,
    config_path: Path,
    *,
    permission_confirmer: PermissionConfirmer | None = None,
) -> Guardian:
    return Guardian(
        permissions,
        own_paths=(db_path, config_path),
        confirmer=permission_confirmer,
        on_remember_folder=lambda folder: add_folder(config_path, folder),
        on_remember_denied=lambda folder: add_denied(config_path, folder),
    )


@dataclass(slots=True)
class McpWiring:
    guardian: McpGuardian
    servers: dict[str, McpServer]
    clients: dict[str, McpClient]
    granted_items: frozenset[str]
    toolsets: dict[str, tuple[McpTool, ...]] = field(default_factory=dict)
    pending_arming: bool = False

    def discover(self, id_: str, tools: tuple[McpTool, ...]) -> None:
        if id_ not in self.servers:
            return
        self.toolsets[id_] = tools
        self.pending_arming = True

    def tools(
        self,
        gate: PolicyGate,
        conversation_actions: McpActionsRepository | None,
    ) -> list[Tool]:
        from proyecto_y.mcp.tool import ConnectMcpTool, McpServerTool

        items: list[Tool] = []
        for id_, server in self.servers.items():
            client = self.clients[id_]
            toolset = self.toolsets.get(id_, ())
            if toolset:
                items.extend(
                    McpServerTool(server, client, self.guardian, gate, conversation_actions, tool) for tool in toolset
                )
            else:
                items.append(ConnectMcpTool(server, client, self.guardian, conversation_actions, self.discover))
        return items

    async def start_up(self) -> tuple[tuple[str, ...], bool]:
        from proyecto_y.mcp.client import McpClientError

        notices: list[str] = []
        discovered = self.pending_arming
        self.pending_arming = False
        for id_, client in self.clients.items():
            if id_ not in self.granted_items or id_ in self.toolsets:
                continue
            try:
                tools = await client.list_()
            except McpClientError as error:
                notices.append(f"El servidor MCP «{id_}» no arrancó: {error}")
                continue
            if not tools:
                notices.append(f"El servidor MCP «{id_}» arrancó pero no declara ninguna herramienta.")
                continue
            self.toolsets[id_] = tools
            discovered = True
        return tuple(notices), discovered

    async def close(self) -> None:
        for client in self.clients.values():
            with contextlib.suppress(Exception):
                await client.close()


def build_mcp(
    config: ConfigMcp,
    config_path: Path,
    *,
    mcp_confirmer: McpPermissionConfirmer | None = None,
    client_factory: Callable[[McpServer], McpClient] | None = None,
) -> McpWiring:
    from proyecto_y.mcp.client import McpClient
    from proyecto_y.mcp.mcp_guardian import McpGuardian

    factory = McpClient if client_factory is None else client_factory
    guardian = McpGuardian(
        config,
        confirmer=mcp_confirmer,
        on_grant=lambda id_, fingerprint: add_mcp_grant(config_path, id_, fingerprint),
        on_deny=lambda id_: add_mcp_denial(config_path, id_),
        on_retire=lambda id_: retire_mcp_grant(config_path, id_),
    )
    servers = {s.id: s for s in config.servers if not guardian.previously_denied(s.id)}
    return McpWiring(
        guardian=guardian,
        servers=servers,
        clients={id_: factory(server) for id_, server in servers.items()},
        granted_items=frozenset(c.id for c in config.granted_items),
    )


def choose_consultant(config: BoundaryConfig, catalog: ProviderCatalog) -> ModelProvider | None:
    available_ones = catalog.available()
    if config.consultant is not None:
        return catalog.get(config.consultant) if config.consultant in available_ones else None
    for identifier in available_ones:
        provider = catalog.get(identifier)
        if provider.is_remote:
            return provider
    return None


NATIVES_PER_HOUR_LIMIT = 30

NATIVES_WINDOW = timedelta(hours=1)

FOLDER_NOT_ALLOWED = "la carpeta ya no está permitida"

SILENCED_BY_HOUR = f"silenciada: más de {NATIVES_PER_HOUR_LIMIT} avisos por hora"

NOT_WATCHABLE_PREFIX = NOT_WATCHABLE_REASON.partition("{")[0]

DID_NOT_START_IN_TIME = f"{NOT_WATCHABLE_PREFIX}no arrancó a tiempo"

NOT_FINISHED = " (puede no estar terminado)"

NO_GUARDIAN_NOTICE = (
    "Las vigilancias de carpeta están paradas: no hay una configuración utilizable "
    "que diga qué carpetas están permitidas."
)

CLOSED_VOICE = "La voz está cerrada: la aplicación se está apagando."

STARTUP_AFTER_CLOSE_NOTICE = "Se pidió arrancar los eventos con la sesión ya cerrada: no se arrancó nada."

PLUGGED_IN = "enchufado"
UNPLUGGED = "desenchufado"
LOW_BATTERY = "batería baja"
RESUMED = "reanudado"

CONNECTED = "conectado"
RETIRED = "retirado"

CLOCK_NOTICE = "El reloj de recordatorios tuvo un fallo"
DELIVERY_NOTICE = "La entrega de un evento tuvo un fallo"
TOAST_NOTICE = "Un aviso de Windows no se pudo enseñar"
WATCH_NOTICE = "Una vigilancia tuvo un fallo"


def change_detail(change: FolderChange) -> str:
    plural = "cambio" if change.n_total == 1 else "cambios"
    detail = f"{change.n_total} {plural}: " + ", ".join(change.names)
    if not change.is_finished:
        detail += NOT_FINISHED
    if change.reason == RESWEEP_REASON:
        detail += f"{SEPARATOR}{RESWEEP_REASON}"
    return detail


NO_MEMORY = "La memoria no está disponible: revisa proveedores.toml"


NO_DOCUMENTS = "Los documentos no están disponibles: revisa proveedores.toml"

NO_PERMISSIONS = "no hay permisos que conceder: revisa proveedores.toml"

COULD_NOT_ADD = "No se puede añadir «{folder}»: {reason}"

COULD_NOT_GRANT = "No se pudo conceder «{folder}»: {reason}"

DOCUMENTS_OFF = "los documentos están apagados"
UNARMED_DOCUMENTS = "los documentos no están armados"

NOT_SWEPT = "sin barrer"

NO_PERMISSION = str(FolderState.NO_PERMISSION)

REASONING_CHECK_SECONDS = 5.0

REASON_ONLY_LOCAL = "Solo los modelos locales de Ollama enseñan su razonamiento"
REASON_UNKNOWN = "Este modelo no sabe pensar"
REASON_FAILED = "No se pudo preguntar a Ollama si este modelo sabe pensar"
REASON_CHECKING = "Comprobando si este modelo sabe pensar…"


class _GuardianPermission:
    def __init__(self, services: Services) -> None:
        self._services = services

    def reason_not_to_read(self, raw_text: str) -> str:
        guardian = self._services._guardian
        if guardian is None:
            return UNREADABLE_WITHOUT_GUARDIAN_REASON
        return guardian.reason_not_to_read(raw_text)

    def reason_not_to_sweep(self, raw_text: str) -> str:
        guardian = self._services._guardian
        if guardian is None:
            return UNREADABLE_WITHOUT_GUARDIAN_REASON
        return guardian.reason_not_to_sweep(raw_text)


class Services:
    def __init__(
        self,
        conn: sqlite3.Connection,
        db_path: Path,
        config_path: Path,
        *,
        confirmer: Confirmer | None = None,
        permission_confirmer: PermissionConfirmer | None = None,
        mcp_permission_confirmer: McpPermissionConfirmer | None = None,
        mcp_client_factory: Callable[[McpServer], McpClient] | None = None,
        engine_factory: EngineFactory | None = None,
        embedder_factory: Callable[[str, str], Embedder] | None = None,
        notifier: Notifier | None = None,
        notices_state: Callable[[], str] = lambda: "acepta",
        active_window: Callable[[], bool] = lambda: False,
        on_fire: Callable[[FiredEvent], None] | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._conn = conn
        self._db_path = db_path
        self._config_path = config_path
        self._confirmer = confirmer
        self._permission_confirmer = permission_confirmer
        self._mcp_permission_confirmer = mcp_permission_confirmer
        self._mcp_client_factory = mcp_client_factory
        self._engine_factory: EngineFactory = engine_factory or Factory()
        self._now = now
        self._conversations = ConversationRepository(conn)
        self._messages = MessageRepository(conn)
        self._audit = AuditRepository(conn)
        self._boundary = BoundaryRepository(conn)
        self._actions = ActionsRepository(conn)
        self._mcp_actions = McpActionsRepository(conn)
        self._events = EventsRepository(conn)
        self._notifier = MuteNotifier() if notifier is None else notifier
        self._deliverer = Deliverer(
            self._events,
            self._messages,
            self._conversations,
            self._notifier,
            notices_state=notices_state,
            active_window=active_window,
            on_fire=(lambda _firing: None) if on_fire is None else on_fire,
            now=now,
        )
        self._scheduler = Scheduler(
            self._events,
            now=now,
            deliver=self._deliverer.deliver,
            on_deliver_deferred=self._deliverer.deliver_deferred,
        )
        self._watchers: dict[int, FolderWatcher] = {}
        self._event_loop: asyncio.AbstractEventLoop | None = None
        self._change_tasks: set[asyncio.Task[None]] = set()
        self._watch_tasks: set[asyncio.Task[None]] = set()
        self._native_firings: dict[int, list[datetime]] = {}
        self._events_lock = asyncio.Lock()
        self._closed_events = False
        self._events_notices: tuple[str, ...] = ()
        self._last_events_failure = ""
        self._catalog: ProviderCatalog | None = None
        self._think: dict[str, bool | None] = {}
        self._reason_checked = False
        self._reasoning_generation = 0
        self._chat: Conversation | None = None
        self._policy: BoundaryPolicy | None = None
        self._consultant: str | None = None
        self._guardian: Guardian | None = None
        self._assistant_config = AssistantConfig()
        self._config_mcp = ConfigMcp()
        self._mcp_config_notices: tuple[str, ...] = ()
        self._mcp_startup_notices: tuple[str, ...] = ()
        self._mcp: McpWiring | None = None
        self._retired_mcp: list[McpWiring] = []
        self._mcp_lock = asyncio.Lock()
        self._requested: tuple[ProviderCatalog, BoundaryConfig, PermissionsConfig] | None = None
        self._problem: str | None = None
        self._gate: PolicyGate | None = None
        self._voice_config = VoiceConfig()
        self._voice: VoiceWiring | None = None
        self._retired_voices: list[VoiceWiring] = []
        self._voice_startup_notices: tuple[str, ...] = ()
        self._closed_voice = False
        self._voice_lock = asyncio.Lock()
        self._memories = MemoriesRepository(conn)
        self._fragments = FragmentsRepository(conn)
        self._meta = MemoryMeta(conn)
        self._vectors = VectorsRepository(conn, self._meta)
        self._memory_config = MemoryConfig()
        self._memory: Memory | None = None
        self._retired_memories: list[Memory] = []
        self._memory_closing_tasks: set[asyncio.Task[None]] = set()
        self._embedder_factory = embedder_factory
        self._loaded_vectors = False
        self._vectors_error: str | None = None
        self._memory_notices: tuple[str, ...] = ()
        self._closed_memory = False
        self._shared: list[SharedEmbedder] = []
        self._documents_repo = DocumentsRepository(conn)
        self._chunks = ChunksRepository(conn)
        self._documents_config = DocumentsConfig()
        self._documents: Documents | None = None
        self._retired_documents: list[Documents] = []
        self._watch: Watch | None = None
        self._retired_watches: list[Watch] = []
        self._documents_permission = _GuardianPermission(self)
        self._folder_locks: dict[str, asyncio.Lock] = {}
        self._resolved_items: dict[str, Path] = {}
        self._sweeps: set[str] = set()
        self._to_purge: list[Path] = []
        self._declared_folders: tuple[Path, ...] = ()
        self._documents_tasks: set[asyncio.Task[None]] = set()
        self._documents_notices: tuple[str, ...] = ()
        self._documents_closed = False
        self.reload()

    @classmethod
    def open_(
        cls,
        db_path: Path,
        config_path: Path,
        *,
        confirmer: Confirmer | None = None,
        permission_confirmer: PermissionConfirmer | None = None,
        mcp_permission_confirmer: McpPermissionConfirmer | None = None,
        mcp_client_factory: Callable[[McpServer], McpClient] | None = None,
        engine_factory: EngineFactory | None = None,
        embedder_factory: Callable[[str, str], Embedder] | None = None,
        notifier: Notifier | None = None,
        notices_state: Callable[[], str] = lambda: "acepta",
        active_window: Callable[[], bool] = lambda: False,
        on_fire: Callable[[FiredEvent], None] | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> Services:
        conn = open_db(db_path)
        try:
            return cls(
                conn,
                db_path,
                config_path,
                confirmer=confirmer,
                permission_confirmer=permission_confirmer,
                mcp_permission_confirmer=mcp_permission_confirmer,
                mcp_client_factory=mcp_client_factory,
                engine_factory=engine_factory,
                embedder_factory=embedder_factory,
                notifier=notifier,
                notices_state=notices_state,
                active_window=active_window,
                on_fire=on_fire,
                now=now,
            )
        except BaseException:
            conn.close()
            raise

    def close(self) -> None:
        self._closed_events = True
        self._stop_watchers()
        self._scheduler.cancel()
        self._conn.close()

    def __enter__(self) -> Services:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def problem(self) -> str | None:
        return self._problem

    @property
    def catalog(self) -> ProviderCatalog | None:
        return self._catalog

    @property
    def chat(self) -> Conversation | None:
        return self._chat

    @property
    def policy(self) -> BoundaryPolicy | None:
        return self._policy

    @property
    def gate(self) -> PolicyGate | None:
        return self._gate

    @property
    def config_path(self) -> Path:
        return self._config_path

    @property
    def has_config(self) -> bool:
        return self._config_path.exists()

    def reload(self) -> None:
        try:
            catalog = ProviderCatalog.from_toml(self._config_path)
            config = boundary_config_of(self._config_path)
            data = read_toml(self._config_path)
            assistant = assistant_config(data)
            permissions = permissions_config(data)
            mcp, mcp_notices = config_mcp(data)
            voice = voice_config(data)
            memory = memory_config(data)
            documents = documents_config(data)
        except (
            ProviderConfigError,
            InvalidAssistantConfig,
            InvalidPermissionsConfig,
            InvalidMcpConfig,
            InvalidVoiceConfig,
            InvalidMemoryConfig,
            InvalidDocumentsConfig,
        ) as error:
            self._install_catalog(None)
            self._chat = None
            self._policy = None
            self._consultant = None
            self._guardian = None
            self._gate = None
            self._forget_mcp()
            self._forget_voice()
            self._problem = str(error)
            self._no_core()
            return
        except Exception as error:
            self._install_catalog(None)
            self._chat = None
            self._policy = None
            self._consultant = None
            self._guardian = None
            self._gate = None
            self._forget_mcp()
            self._forget_voice()
            self._problem = f"No se pudo leer la configuracion de proveedores: {error}"
            self._no_core()
            return
        self._assistant_config = assistant
        self._config_mcp = mcp
        self._mcp_config_notices = mcp_notices
        self._voice_config = voice
        self._replace_voice()
        self._memory_config = memory
        self._documents_config = documents
        self.use_catalog(catalog, config, permissions)

    def _no_core(self) -> None:
        self._sync_watches()

    def use_catalog(
        self,
        catalog: ProviderCatalog,
        config: BoundaryConfig | None = None,
        permissions: PermissionsConfig | None = None,
    ) -> None:
        config = config or BoundaryConfig()
        permissions = permissions or PermissionsConfig()
        self._requested = (catalog, config, permissions)
        self._replace_mcp()
        self._arm()

    def _arm(self) -> None:
        try:
            self._assemble_core()
        finally:
            self._sync_watches()

    def _assemble_core(self) -> None:
        assert self._requested is not None
        catalog, config, permissions = self._requested
        if not catalog.available():
            self._install_catalog(catalog)
            self._chat = None
            self._policy = None
            self._consultant = None
            self._guardian = None
            self._gate = None
            self._memory, self._documents = self._assemble_sources(None, None)
            self._problem = self._no_providers_message(catalog)
            return

        router = Router(catalog, default=catalog.available()[0])
        local = router.local()
        policy = BoundaryPolicy(config, None if local is None else LocalClassifier(local))

        gate = PolicyGate(
            self._audit,
            policy=policy,
            confirmer=self._confirmer,
            boundary=self._boundary,
            on_remember=self.remember_marks,
        )
        consultant = self._choose_consultant(catalog, config)
        consultation = (
            None
            if consultant is None
            else Consultation(
                gate,
                consultant,
                remote_message(self._assistant_config),
                config.consultation_context,
                config.consultation_messages,
            )
        )
        guardian = build_guardian(
            permissions,
            self._db_path,
            self._config_path,
            permission_confirmer=self._permission_confirmer,
        )
        memory, documents = self._assemble_sources(local, guardian)
        tools: list[Tool] = [
            ReadFile(guardian, conversation_actions=self._actions),
            ListFolder(guardian, conversation_actions=self._actions),
            *self._events_tools_of(guardian),
        ]
        if consultation is not None and config.consultation_tool == "si":
            tools.append(ConsultTool(consultation))
        if memory is not None and memory.active:
            tools.extend((Remember(memory), Forget(memory)))
        if documents is not None:
            tools.extend(
                (
                    SearchDocuments(documents),
                    ReadDocument(documents, guardian, self._actions),
                )
            )
        from_mcp: list[Tool] = [] if self._mcp is None else self._mcp.tools(gate, self._mcp_actions)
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
        identity = Identity(
            self._assistant_config,
            tuple(self._visible_items(catalog)),
            has_consultation=consultation is not None,
        )
        chat = Conversation(
            router=router,
            context=ContextBuilder(self._messages, identity=identity),
            gate=gate,
            messages=self._messages,
            policy=policy,
            agent=agent,
            memory=memory,
            documents=documents,
        )
        self._install_catalog(catalog)
        self._chat = chat
        self._policy = policy
        self._consultant = None if consultant is None else consultant.name
        self._guardian = guardian
        self._gate = gate
        self._memory = memory
        self._documents = documents
        self._problem = None

    def _install_catalog(self, catalog: ProviderCatalog | None) -> None:
        if catalog is not self._catalog:
            self._think = {}
            self._reason_checked = False
        self._catalog = catalog

    def _events_tools_of(self, guardian: Guardian) -> list[Tool]:
        return [
            ScheduleReminder(
                self._events,
                guardian,
                now=self._now,
                on_change=self._on_event_change,
            ),
            WatchRequest(self._events, guardian, now=self._now, on_change=self._on_event_change),
            ListEvents(self._events, guardian, now=self._now, on_change=self._on_event_change),
            CancelEvent(self._events, guardian, now=self._now, on_change=self._on_event_change),
        ]

    @staticmethod
    def _choose_consultant(catalog: ProviderCatalog, config: BoundaryConfig) -> ModelProvider | None:
        return choose_consultant(config, catalog)

    def _no_providers_message(self, catalog: ProviderCatalog) -> str:
        omitted = catalog.omitted()
        if not omitted:
            return (
                f"{self._config_path} no declara ningún proveedor utilizable. Añade al menos un bloque [[proveedor]]."
            )
        missing = ", ".join(omitted)
        return (
            f"{self._config_path} es válido, pero ninguno de sus proveedores se "
            f"puede usar todavía: les falta la clave de API ({missing}). "
            "Añádela en Ajustes."
        )

    def create_config_from_template(self) -> None:
        create_config(self._config_path)
        self.reload()

    def providers(self) -> list[tuple[str, bool]]:
        return [] if self._catalog is None else self._visible_items(self._catalog)

    @staticmethod
    def _visible_items(catalog: ProviderCatalog) -> list[tuple[str, bool]]:
        return visible_providers(catalog)

    def omitted(self) -> list[str]:
        return [] if self._catalog is None else self._catalog.omitted()

    def detail(self, identifier: str) -> tuple[str, int, bool] | None:
        if self._catalog is None:
            return None
        try:
            provider = self._catalog.get(identifier)
        except KeyError:
            return None
        return provider.model, provider.context_limit, provider.is_remote

    def consultant(self) -> str | None:
        return self._consultant

    def has_consultation(self) -> bool:
        return self._consultant is not None

    async def check_reasoning(self) -> None:
        self._reasoning_generation += 1
        generation = self._reasoning_generation
        catalog = self._catalog
        responses: dict[str, bool | None] = {}
        if catalog is not None:
            for identifier in catalog.available():
                provider = catalog.get(identifier)
                if provider.is_remote or not isinstance(provider, KnowsIfItReasons):
                    continue
                try:
                    responses[identifier] = await asyncio.wait_for(provider.can_reason(), REASONING_CHECK_SECONDS)
                except Exception:
                    responses[identifier] = None
        if catalog is self._catalog and generation == self._reasoning_generation:
            self._think = responses
            self._reason_checked = True

    def reasoning_available(self, provider_ident: str | None) -> tuple[bool, str]:
        identifier = self._id_local() if provider_ident is None else provider_ident
        if self._catalog is None or identifier is None:
            return False, REASON_ONLY_LOCAL
        try:
            provider = self._catalog.get(identifier)
        except KeyError:
            return False, REASON_ONLY_LOCAL
        if provider.is_remote or not isinstance(provider, KnowsIfItReasons):
            return False, REASON_ONLY_LOCAL
        if not self._reason_checked:
            return False, REASON_CHECKING
        knows = self._think.get(identifier)
        if knows is True:
            return True, ""
        if knows is False:
            return False, REASON_UNKNOWN
        return False, REASON_FAILED

    def _id_local(self) -> str | None:
        if self._catalog is None:
            return None
        for identifier in self._catalog.available():
            if not self._catalog.get(identifier).is_remote:
                return identifier
        return None

    def save_key(self, provider: str, key: str) -> None:
        try:
            set_api_key(provider, key)
        except Exception as error:
            raise ProviderConfigError(
                f"No se pudo guardar la clave de {provider!r} en el almacen de credenciales: {error}"
            ) from error
        self.reload()

    def retire_key(self, provider: str) -> None:
        try:
            delete_api_key(provider)
        except Exception as error:
            raise ProviderConfigError(
                f"No se pudo retirar la clave de {provider!r} del almacen de credenciales: {error}"
            ) from error
        self.reload()

    def list_conversations(self) -> list[tuple[int, str]]:
        return self._conversations.list_all()

    def list_conversations_with_activity(self) -> list[tuple[int, str, datetime]]:
        return self._conversations.list_with_activity()

    def create_conversation(self, title: str) -> int:
        return self._conversations.create(title)

    def rename_conversation(self, conv_id: int, title: str) -> None:
        self._conversations.rename(conv_id, title)

    def delete_conversation(self, conv_id: int) -> None:
        if self._memory is not None:
            self._memory.forget_conversation(conv_id)
        self._conversations.delete(conv_id)

    def history(self, conv_id: int) -> list[Message]:
        return self._messages.history(conv_id)

    def spending(self, conv_id: int | None = None, since: datetime | None = None) -> float:
        return self._audit.total_cost(conv_id=conv_id, since=since)

    def remember_marks(self, marks: tuple[Mark, ...]) -> None:
        kinds = sorted({m.kind for m in marks if m.kind in BUILTIN_TYPES})
        for kind in kinds:
            if self._policy is not None:
                self._policy.remember_kind(kind)
            with contextlib.suppress(OSError):
                add_marked(self._config_path, kind)

    def boundary_rows(self, boundary_limit: int = 200) -> list[dict[str, object]]:
        return [dict(row) for row in self._boundary.last_items(boundary_limit)]

    def action_rows(self, boundary_limit: int = 200) -> list[dict[str, object]]:
        return [dict(row) for row in self._actions.last_items(boundary_limit)]

    @property
    def discarded_permissions(self) -> tuple[str, ...]:
        return () if self._guardian is None else self._guardian.discarded_items

    async def start_mcp(self) -> None:
        async with self._mcp_lock:
            await self._close_retired()
            if self._mcp is None or self._chat is None:
                return
            wiring = self._mcp
            notices, discovered = await wiring.start_up()
            if self._mcp is not wiring:
                return
            self._mcp_startup_notices = notices
            if discovered:
                self._arm()
                self.start_memory()
                await self.start_documents()

    def add_mcp_startup_notice(self, message: str) -> None:
        self._mcp_startup_notices = (*self._mcp_startup_notices, message)

    async def close_mcp(self) -> None:
        self._retire_mcp()
        try:
            if self._requested is not None:
                self._arm()
        finally:
            await self._close_retired()

    @property
    def mcp_notices(self) -> tuple[str, ...]:
        return (*self._mcp_config_notices, *self._mcp_startup_notices)

    def mcp_action_rows(self, boundary_limit: int = 200) -> list[dict[str, object]]:
        return [dict(row) for row in self._mcp_actions.last_items(boundary_limit)]

    def _replace_mcp(self) -> None:
        self._retire_mcp()
        self._mcp_startup_notices = ()
        if not self._config_mcp.servers:
            return
        self._mcp = build_mcp(
            self._config_mcp,
            self._config_path,
            mcp_confirmer=self._mcp_permission_confirmer,
            client_factory=self._mcp_client_factory,
        )

    def _retire_mcp(self) -> None:
        if self._mcp is not None:
            self._retired_mcp.append(self._mcp)
        self._mcp = None

    def _forget_mcp(self) -> None:
        self._retire_mcp()
        self._config_mcp = ConfigMcp()
        self._mcp_config_notices = ()
        self._mcp_startup_notices = ()

    async def _close_retired(self) -> None:
        while self._retired_mcp:
            wiring = self._retired_mcp.pop(0)
            await wiring.close()

    @property
    def voice_config(self) -> VoiceConfig:
        return self._voice_config

    @property
    def voice(self) -> VoiceWiring | None:
        return self._voice

    @property
    def voice_available(self) -> tuple[bool, str]:
        if self._closed_voice:
            return False, CLOSED_VOICE
        wiring = self._voice
        if wiring is None:
            return False, f"Configura [voz] en {self._config_path.name}"
        if not wiring.started:
            return False, "La voz todavía está arrancando"
        if wiring.missing:
            names = dict.fromkeys(file.engine for file in wiring.missing)
            return False, "faltan modelos: " + ", ".join(names)
        if wiring.stt is None:
            return False, wiring.no_stt_reason
        return True, ""

    @property
    def reading_available(self) -> bool:
        wiring = self._voice
        return wiring is not None and wiring.started and wiring.tts is not None

    @property
    def voice_missing(self) -> tuple[ModelFile, ...]:
        return () if self._voice is None else self._voice.missing

    @property
    def voice_notices(self) -> tuple[str, ...]:
        own_items = () if self._voice is None else self._voice.notices
        return (*own_items, *self._voice_startup_notices)

    def add_voice_notice(self, message: str) -> None:
        self._voice_startup_notices = (*self._voice_startup_notices, message)

    async def start_voice(self) -> None:
        async with self._voice_lock:
            await self._close_retired_voices()
            if self._closed_voice:
                return
            wiring = self._voice
            if wiring is None or (wiring.started and not wiring.missing):
                return
            try:
                await self._build_engines(wiring)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                wiring.no_stt_reason = reason_of(error)
                wiring.notices = (
                    *wiring.notices,
                    f"El arranque de la voz falló de forma inesperada: {wiring.no_stt_reason}",
                )
                wiring.started = True

    async def _build_engines(self, wiring: VoiceWiring) -> None:
        root = models.root()
        wiring.missing = models.missing(wiring.config, root)
        if wiring.missing:
            wiring.started = True
            return
        loop = asyncio.get_running_loop()
        factory = self._engine_factory
        stt_future = loop.run_in_executor(wiring.listen_executor, factory.stt, wiring.config, self._config_path, root)
        tts_future = loop.run_in_executor(wiring.speak_executor, factory.tts, wiring.config, self._config_path, root)
        pending_ones: list[Pending] = [
            (stt_future, wiring.listen_executor),
            (tts_future, wiring.speak_executor),
        ]
        notices: list[str] = []
        try:
            try:
                wiring.stt = await stt_future
            except Exception as error:
                wiring.no_stt_reason = reason_of(error)
                notices.append(f"El motor de oír no arrancó: {wiring.no_stt_reason}")
            pending_ones.pop(0)
            try:
                wiring.tts = await tts_future
            except Exception as error:
                notices.append(f"El motor de hablar no arrancó: {reason_of(error)}")
            pending_ones.pop(0)
        except asyncio.CancelledError:
            collect_orphans(tuple(pending_ones))
            raise
        wiring.notices = tuple(notices)
        wiring.started = True

    async def close_voice(self) -> None:
        self._closed_voice = True
        self._retire_voice()
        await self._close_retired_voices()

    async def transcribe(self, conv_id: int, audio: Audio) -> tuple[Transcription, VoiceDone | None]:
        available, reason = self.voice_available
        wiring = self._voice
        if not available or wiring is None or wiring.stt is None:
            raise VoiceError(reason)
        if not audio.pcm or audio.rms() < RMS_SILENCE_THRESHOLD:
            return Transcription("", audio.duration_s), None
        engine = wiring.stt
        loop = asyncio.get_running_loop()
        if not engine.is_remote:
            return await loop.run_in_executor(wiring.listen_executor, engine.transcribe, audio), None
        destination = wiring.remote_target
        gate = self._gate
        if gate is None:
            raise VoiceError("sin conversación posible no hay Frontera que anote el egreso: el audio no sale")
        gate.record_opaque_egress(
            conv_id,
            destination=destination,
            trigger=TRANSCRIBE_TRIGGER,
            excerpt=audio_excerpt(audio),
        )
        try:
            transcription = await loop.run_in_executor(wiring.listen_executor, engine.transcribe, audio)
        except VoiceError as error:
            raise TranscriptionFailed(
                error.reason,
                VoiceDone(destination, TRANSCRIBE_ACTION, audio.duration_s, 0, None, reason=error.reason),
            ) from error
        self._audit.record(
            conv_id,
            destination,
            engine.id,
            [],
            input_tokens=0,
            output_tokens=0,
            usd_cost=transcription.usd_cost,
            summary=audio_excerpt(audio),
        )
        return transcription, VoiceDone(destination, TRANSCRIBE_ACTION, audio.duration_s, 0, transcription.usd_cost)

    def record_speech_spending(self, conv_id: int, done_item: VoiceDone, *, model: str) -> None:
        if done_item.denied:
            return
        self._audit.record(
            conv_id,
            done_item.destination,
            model,
            [],
            input_tokens=0,
            output_tokens=0,
            usd_cost=done_item.usd_cost,
            summary=spoken_excerpt(done_item.characters),
        )

    async def cross_text(self, text: str, *, conv_id: int, destination: str, trigger: str, cancel: CancelToken) -> bool:
        gate = self._gate
        if gate is None:
            return False
        return await gate.cross_text(text, conv_id=conv_id, destination=destination, trigger=trigger, cancel=cancel)

    async def download_voice_models(self, progress: Callable[[int, int], None], cancel: CancelToken) -> None:
        wiring = self._voice
        if wiring is None or not wiring.missing:
            return
        await models.download(wiring.missing, models.root(), progress=progress, cancel=cancel)
        await self.start_voice()

    def _replace_voice(self) -> None:
        self._retire_voice()
        self._voice_startup_notices = ()
        if self._closed_voice:
            return
        self._voice = build_voice(self._voice_config)

    def _retire_voice(self) -> None:
        if self._voice is not None:
            self._retired_voices.append(self._voice)
        self._voice = None

    def _forget_voice(self) -> None:
        self._retire_voice()
        self._voice_config = VoiceConfig()
        self._voice_startup_notices = ()

    async def _close_retired_voices(self) -> None:
        if not self._retired_voices:
            return
        wirings = list(self._retired_voices)
        notices = await asyncio.gather(*(wiring.close() for wiring in wirings))
        for one in notices:
            for notice in one:
                self.add_voice_notice(notice)
        closed_ones = {id(wiring) for wiring in wirings}
        self._retired_voices[:] = [one for one in self._retired_voices if id(one) not in closed_ones]

    def _assemble_sources(
        self, local: ModelProvider | None, guardian: Guardian | None
    ) -> tuple[Memory | None, Documents | None]:
        previous = self._documents
        self._retire_memory()
        self._retire_documents()
        wants_memory = not self._closed_memory
        wants_documents = not self._documents_closed and self._documents_config.active
        if (self._memory_config.active or wants_documents) and not self._loaded_vectors:
            self._vectors_error = load_vectors(self._conn)
            self._loaded_vectors = True
            self._vectors.complete_tables()
        with_ollama = isinstance(local, OllamaProvider)
        memory_vectorizes = wants_memory and self._memory_config.active and with_ollama
        documents_vectorize = wants_documents and with_ollama
        embedder: Embedder | None = None
        if memory_vectorizes or documents_vectorize:
            assert isinstance(local, OllamaProvider)
            embedder = self._new_embedder(local)
        memory_embedder, documents_embedder, shared = share_embedder(
            embedder, memory=memory_vectorizes, documents=documents_vectorize
        )
        if shared is not None:
            self._shared.append(shared)
        memory = (
            Memory(
                self._memory_config,
                self._conversations,
                self._messages,
                self._memories,
                self._fragments,
                Index(
                    self._fragments,
                    self._vectors.for_("fragmentos"),
                    self._meta,
                    memory_embedder,
                ),
                self._meta,
            )
            if wants_memory
            else None
        )
        if not wants_documents:
            return memory, None
        self._note_removed_folders()
        index = Index(
            self._chunks,
            self._vectors.for_("trozos"),
            self._meta,
            documents_embedder,
            excludes_conversation=False,
        )
        documents = Documents(
            self._documents_config,
            self._documents_repo,
            index,
            Sweeper(
                self._documents_repo,
                self._chunks,
                self._vectors.for_("trozos"),
                self._documents_config,
                index,
                permission=self._documents_permission,
            ),
            permission=self._documents_permission,
        )
        if previous is not None:
            documents.inherit_past(previous)
        self._watch = (
            None
            if guardian is None
            else Watch(
                self._documents_config,
                guardian,
                self._on_index,
                clock=self._sleep,
            )
        )
        return memory, documents

    def _new_embedder(self, local: OllamaProvider) -> Embedder:
        model = self._memory_config.embeddings
        if self._embedder_factory is not None:
            return self._embedder_factory(model, local.base_url)
        return OllamaEmbedder(model, local.base_url)

    def _retire_memory(self) -> None:
        if self._memory is not None:
            self._retired_memories.append(self._memory)
            self._memory = None

    @property
    def memory(self) -> Memory | None:
        return self._memory

    def start_memory(self) -> None:
        if self._retired_memories:
            task = asyncio.get_running_loop().create_task(self._close_retired_memories())
            self._memory_closing_tasks.add(task)
            task.add_done_callback(self._memory_close_finished)
        if self._memory is not None:
            self._memory.start_up()

    def _memory_close_finished(self, task: asyncio.Task[None]) -> None:
        self._memory_closing_tasks.discard(task)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            self.add_memory_notice(f"la memoria anterior no se cerró bien: {error}")

    @property
    def memory_notices(self) -> tuple[str, ...]:
        return self._memory_notices

    def add_memory_notice(self, message: str) -> None:
        self._memory_notices = (*self._memory_notices, message)

    async def close_memory(self) -> None:
        self._closed_memory = True
        if self._memory is not None:
            self._retired_memories.append(self._memory)
            self._memory = None
        await self._close_retired_memories()
        for shared in self._shared:
            with contextlib.suppress(Exception):
                await shared.close()

    async def _close_retired_memories(self) -> None:
        if not self._retired_memories:
            return
        retired_items = list(self._retired_memories)
        outcomes = await asyncio.gather(*(one.close() for one in retired_items), return_exceptions=True)
        closed_items: set[int] = set()
        for one, outcome in zip(retired_items, outcomes, strict=True):
            if isinstance(outcome, BaseException):
                self.add_memory_notice(f"la memoria anterior no se cerró bien: {outcome}")
            else:
                closed_items.add(id(one))
        self._retired_memories[:] = [one for one in self._retired_memories if id(one) not in closed_items]

    def memories(self) -> list[dict[str, object]]:
        if self._memory is None:
            return []
        return [
            {
                "id": memory_item.id,
                "texto": memory_item.text,
                "origen": memory_item.origin,
                "fecha": memory_item.created,
                "activa": memory_item.active,
            }
            for memory_item in self._memory.list_()
        ]

    async def add_memory(self, text: str) -> int:
        if self._memory is None:
            raise RuntimeError(NO_MEMORY)
        return await self._memory.add(text)

    async def edit_memory(self, memory_id: int, text: str) -> None:
        if self._memory is None:
            raise RuntimeError(NO_MEMORY)
        await self._memory.edit(memory_id, text)

    def delete_memory(self, memory_id: int) -> None:
        if self._memory is not None:
            self._memory.delete(memory_id)

    def activate_memory(self, memory_id: int, active: bool) -> None:
        if self._memory is not None:
            self._memory.activate(memory_id, active)

    def undo_remember(self, memory_id: int) -> None:
        if self._memory is not None:
            self._memory.undo_remember(memory_id)

    def undo_forget(self, memory_id: int) -> None:
        if self._memory is not None:
            self._memory.undo_forget(memory_id)

    def mark_private(self, conv_id: int, private: bool) -> None:
        if self._memory is None:
            raise RuntimeError(NO_MEMORY)
        self._memory.mark_private(conv_id, private)

    def is_private(self, conv_id: int) -> bool:
        return self._conversations.is_private(conv_id)

    def private_items(self) -> frozenset[int]:
        return self._conversations.private_items()

    def memory_state(self) -> dict[str, object]:
        if self._memory is not None:
            state = self._memory.state()
        else:
            total, pending_ones = self._fragments.count()
            state = IndexState(
                model="",
                dims=None,
                fragments=total,
                pending_ones=pending_ones,
                error="la memoria no está armada",
                vectors=False,
            )
        return {**asdict(state), "vectores_error": self._vectors_error}

    def reindex(self) -> None:
        if self._memory is None:
            raise RuntimeError(NO_MEMORY)
        self._memory.reindex()

    @property
    def documents(self) -> Documents | None:
        return self._documents

    @property
    def watch(self) -> Watch | None:
        return self._watch

    async def start_documents(self) -> None:
        await self._close_retired_documents()
        if self._documents is None:
            return
        try:
            self._documents.start_up()
        except sqlite3.Error as error:
            self.add_documents_notice(f"el índice de documentos no arrancó: {error}")
        task = asyncio.get_running_loop().create_task(self._bring_up_to_date())
        self._documents_tasks.add(task)
        task.add_done_callback(self._catch_up_finished)

    def _catch_up_finished(self, task: asyncio.Task[None]) -> None:
        self._documents_tasks.discard(task)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            self.add_documents_notice(f"el barrido de documentos falló: {error}")

    async def _bring_up_to_date(self) -> None:
        for folder in self._take_to_purge():
            self._purge_folder(folder)
        documents = self._documents
        if documents is None or not documents.active:
            return
        for folder in self._documents_config.folders:
            await self._sweep(folder, only_if_missing=True)
        watch = self._watch
        if watch is not None:
            await watch.start_up()

    async def _sweep(self, folder: Path, *, only_if_missing: bool = False) -> None:
        if not self._granted(folder):
            return
        async with self._lock(folder):
            if only_if_missing and self._folder_key(folder) in self._sweeps:
                return
            documents = self._documents
            if documents is None:
                return
            result = await documents.sweep(folder)
            self._resolved_items[self._folder_key(folder)] = result.folder
            self._sweeps.add(self._folder_key(folder))

    async def _on_index(self, folder: Path, path: str) -> bool:
        documents = self._documents
        if documents is None or self._documents_closed:
            return False
        if not self._granted(folder):
            return False
        try:
            if path == WHOLE_FOLDER:
                await self._sweep(folder)
                return False
            async with self._lock(folder):
                return await documents.index(folder, path)
        except asyncio.CancelledError:
            task = asyncio.current_task()
            if task is None or task.cancelling():
                raise
            self.add_documents_notice(f"«{folder}» {path or WHOLE_FOLDER}: se canceló sin que nadie lo pidiera")
            return False

    async def _sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)

    def _lock(self, folder: Path) -> asyncio.Lock:
        key = self._folder_key(folder)
        lock = self._folder_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._folder_locks[key] = lock
        return lock

    def _folder_key(self, folder: Path) -> str:
        key = ntpath.normcase(str(folder))
        if any(ntpath.normcase(str(another)) == key for another in self._documents_config.folders):
            return key
        for declared, resolved in self._resolved_items.items():
            if ntpath.normcase(str(resolved)) == key:
                return declared
        return key

    def _granted(self, folder: Path) -> bool:
        return not self._documents_permission.reason_not_to_sweep(str(folder))

    def _note_removed_folders(self) -> None:
        keys = {ntpath.normcase(str(c)) for c in self._documents_config.folders}
        for previous in self._declared_folders:
            key = ntpath.normcase(str(previous))
            if key not in keys:
                self._to_purge.append(previous)
                self._sweeps.discard(key)
        self._declared_folders = self._documents_config.folders

    def _take_to_purge(self) -> list[Path]:
        pending_ones, self._to_purge = self._to_purge, []
        return pending_ones

    def _purge_folder(self, folder: Path) -> None:
        keys = {str(folder)}
        resolved = self._resolved_items.pop(ntpath.normcase(str(folder)), None)
        if resolved is not None:
            keys.add(str(resolved))
        vectors = self._vectors.for_("trozos")
        with self._chunks.transaction():
            for key in keys:
                vectors.delete(self._documents_repo.delete_folder(key))

    async def close_documents(self) -> None:
        self._documents_closed = True
        tasks, self._documents_tasks = set(self._documents_tasks), set()
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._retire_documents()
        await self._close_retired_documents()

    def _retire_documents(self) -> None:
        if self._documents is not None:
            self._retired_documents.append(self._documents)
            self._documents = None
        if self._watch is not None:
            self._retired_watches.append(self._watch)
            self._watch = None

    async def _close_retired_documents(self) -> None:
        await self._close_each(self._retired_watches, "una vigilancia")
        await self._close_each(self._retired_documents, "un índice de documentos")

    async def _close_each[T: (Watch, Documents)](self, retired_items: list[T], what: str) -> None:
        if not retired_items:
            return
        some = list(retired_items)
        outcomes = await asyncio.gather(*(one.close() for one in some), return_exceptions=True)
        closed_items: set[int] = set()
        for one, outcome in zip(some, outcomes, strict=True):
            if isinstance(outcome, BaseException):
                self.add_documents_notice(f"{what} anterior no se cerró bien: {outcome}")
            else:
                closed_items.add(id(one))
        retired_items[:] = [one for one in retired_items if id(one) not in closed_items]

    @property
    def documents_notices(self) -> tuple[str, ...]:
        watch = self._watch
        return self._documents_notices + (() if watch is None else watch.failures)

    def add_documents_notice(self, message: str) -> None:
        self._documents_notices = (*self._documents_notices, message)

    def documents_folders(self) -> list[dict[str, object]]:
        if self._documents is not None:
            seen_items = self._documents.folders()
        else:
            seen_items = tuple(
                FolderView(
                    folder=folder,
                    indexed_items=self._tally(folder, DocumentState.INDEXED),
                    pending_ones=self._tally(folder, DocumentState.PENDING),
                    problems=sum(
                        self._tally(folder, state)
                        for state in (
                            DocumentState.WITHOUT_TEXT,
                            DocumentState.TOO_LARGE,
                            DocumentState.UNREADABLE,
                        )
                    ),
                )
                for folder in self._documents_config.folders
            )
        rows: list[dict[str, object]] = []
        for view in seen_items:
            no_permission = self._documents_permission.reason_not_to_sweep(str(view.folder))
            if no_permission:
                state = NO_PERMISSION
            elif view.sweeper is None:
                state = NOT_SWEPT
            else:
                state = str(view.sweeper.state)
            rows.append(
                {
                    "carpeta": str(view.folder),
                    "estado": state,
                    "indexados": view.indexed_items,
                    "pendientes": view.pending_ones,
                    "problemas": view.problems,
                    "motivo": (
                        no_permission if no_permission else ("" if view.sweeper is None else view.sweeper.reason)
                    ),
                    "barrido": view.moment,
                }
            )
        return rows

    def _tally(self, folder: Path, state: DocumentState) -> int:
        return self._documents_repo.count_by_state(str(folder)).get(state, 0)

    def documents_state(self) -> dict[str, object]:
        if self._documents is not None:
            state = self._documents.state()
        else:
            total, pending_ones = self._chunks.count()
            state = IndexState(
                model="",
                dims=None,
                fragments=total,
                pending_ones=pending_ones,
                error=(DOCUMENTS_OFF if not self._documents_config.active else UNARMED_DOCUMENTS),
                vectors=False,
            )
        return {**asdict(state), "vectores_error": self._vectors_error}

    def document_path(self, document_id: int) -> Path | None:
        if self._documents is None:
            return None
        return self._documents.path_of(document_id)

    def add_folder(self, folder: str) -> None:
        if self._documents is None:
            raise RuntimeError(NO_DOCUMENTS)
        evaluated = evaluate_path(folder)
        if not isinstance(evaluated, EvaluatedPath):
            raise RuntimeError(COULD_NOT_ADD.format(folder=folder, reason=evaluated.reason))
        current_ones = self._toml_folders()
        if any(PureWindowsPath(one) == PureWindowsPath(folder) for one in current_ones):
            return
        self.write_folders([*current_ones, folder])

    def remove_folder(self, folder: str) -> None:
        if self._documents is None:
            raise RuntimeError(NO_DOCUMENTS)
        current_ones = self._toml_folders()
        remaining = [one for one in current_ones if PureWindowsPath(one) != PureWindowsPath(folder)]
        if len(remaining) == len(current_ones):
            return
        self.write_folders(remaining)

    def write_folders(self, folders: Sequence[str]) -> None:
        write_folders(self._config_path, folders)
        self.reload()

    def _toml_folders(self) -> list[str]:
        section = read_toml(self._config_path).get("documentos", {})
        if not isinstance(section, dict):
            return []
        raw_items = section.get("carpetas", [])
        if not isinstance(raw_items, list):
            return []
        return [one for one in raw_items if isinstance(one, str)]

    def reason_not_to_grant(self, folder: str) -> str:
        guardian = self._guardian
        if guardian is None:
            return NO_PERMISSIONS
        return guardian.reason_not_to_grant(folder)

    def grant_folder(self, folder: str) -> None:
        guardian = self._guardian
        if guardian is None:
            raise RuntimeError(NO_PERMISSIONS)
        reason = guardian.always_grant_folder(folder)
        if reason:
            raise RuntimeError(COULD_NOT_GRANT.format(folder=folder, reason=reason))
        self.reload()

    def reindex_folder(self, folder: Path) -> None:
        if self._documents is None:
            raise RuntimeError(NO_DOCUMENTS)
        task = asyncio.get_running_loop().create_task(self._sweep(folder))
        self._documents_tasks.add(task)
        task.add_done_callback(self._catch_up_finished)

    async def start_events(self) -> None:
        async with self._events_lock:
            if self._closed_events:
                self._add_notice(STARTUP_AFTER_CLOSE_NOTICE)
                return
            self._event_loop = asyncio.get_running_loop()
            self._scheduler.start_up()
            await self._equalize_watches()

    async def close_events(self) -> None:
        self._closed_events = True
        self._stop_watchers()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self._scheduler.stop(), 5.0)
        self._event_loop = None

    def _stop_watchers(self) -> None:
        watchers, self._watchers = self._watchers, {}
        for watcher in watchers.values():
            with contextlib.suppress(Exception):
                watcher.stop(deadline_s=2.0)

    def _on_event_change(self) -> None:
        self._scheduler.wake()
        self._sync_watches()

    def _sync_watches(self) -> None:
        loop = self._event_loop
        if loop is None or self._closed_events:
            return
        task = loop.create_task(self._arm_watches())
        self._watch_tasks.add(task)
        task.add_done_callback(self._watch_tasks.discard)

    async def _arm_watches(self) -> None:
        async with self._events_lock:
            await self._equalize_watches()

    async def _equalize_watches(self) -> None:
        if self._event_loop is None or self._closed_events:
            return
        armed_items: dict[int, Event] = {}
        for event in self._events.live_items():
            if event.kind is EventType.FOLDER and event.state is EventState.ARMED and event.id is not None:
                armed_items[event.id] = event
        for event_ident in [i for i in self._watchers if i not in armed_items]:
            await self._release_watcher(event_ident)
        if self._guardian is None:
            if not armed_items:
                return
            for event_ident in list(self._watchers):
                await self._release_watcher(event_ident)
            self._add_notice(NO_GUARDIAN_NOTICE)
            return
        self._retire_notice(NO_GUARDIAN_NOTICE)
        for event_ident, event in armed_items.items():
            try:
                await self._arm_one(event_ident, event)
            except Exception as error:
                self._note_event(error)

    async def _arm_one(self, event_ident: int, event: Event) -> None:
        trigger = event.trigger
        if not isinstance(trigger, FolderTrigger):  # pragma: no cover
            return
        guardian = self._guardian
        if guardian is None:
            return
        if not guardian.always_granted_folder(trigger.path):
            self._lose(event_ident, FOLDER_NOT_ALLOWED)
            await self._release_watcher(event_ident)
            return
        noted = self._watchers.get(event_ident)
        if noted is not None:
            if noted.alive:
                return
            await self._release_watcher(event_ident)
        watcher = FolderWatcher(
            trigger.path,
            on_event=partial(self._from_watcher_thread, event_ident),
        )
        self._watchers[event_ident] = watcher
        try:
            await asyncio.to_thread(watcher.start_up)
        except (OSError, RuntimeError) as error:
            self._watchers.pop(event_ident, None)
            self._lose(event_ident, f"{NOT_WATCHABLE_PREFIX}{error}")
            return
        if not watcher.ready:
            self._watchers.pop(event_ident, None)
            with contextlib.suppress(Exception):
                await asyncio.to_thread(watcher.stop, 2.0)
            self._lose(event_ident, DID_NOT_START_IN_TIME)

    async def _release_watcher(self, event_ident: int) -> None:
        watcher = self._watchers.pop(event_ident, None)
        if watcher is None:
            return
        with contextlib.suppress(Exception):
            await asyncio.to_thread(watcher.stop, 2.0)

    def _from_watcher_thread(self, event_ident: int, change: FolderChange) -> None:
        loop = self._event_loop
        if loop is None:
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(self._enqueue_change, event_ident, change)

    def _enqueue_change(self, event_ident: int, change: FolderChange) -> None:
        if self._closed_events:
            return
        task = asyncio.ensure_future(self._treat_change(event_ident, change))
        self._change_tasks.add(task)
        task.add_done_callback(self._change_tasks.discard)

    async def _treat_change(self, event_ident: int, change: FolderChange) -> None:
        try:
            event = self._events.get(event_ident)
            if event is None or event.state is not EventState.ARMED:
                return
            if change.reason == SILENCED_REASON:
                self._events.change_state(event_ident, EventState.MUTED)
                self._event_row(event_ident, SILENCED_BY_HOUR)
                self._sync_watches()
                return
            if change.reason == GONE_REASON or change.reason.startswith(NOT_WATCHABLE_PREFIX):
                self._events.change_state(event_ident, EventState.LOST)
                await self._deliverer.deliver(event, False, 1, extra_detail=change.reason)
                self._sync_watches()
                return
            await self._deliverer.deliver(event, False, 1, extra_detail=change_detail(change))
        except Exception as error:
            self._note_event(error)

    async def receive_native(self, obj: NativeEvent) -> None:
        if self._closed_events:
            return

        from proyecto_y.events import native

        if isinstance(obj, native.Resumed):
            await self._scheduler.reconcile()
            await self._deliver_resumption()
            return
        if isinstance(obj, native.VolumeChange):
            await self._volume(obj)
            return
        if isinstance(obj, native.EnergyChange):
            await self._energy(obj)

    async def _volume(self, change: VolumeChange) -> None:
        state = CONNECTED if change.arrival else RETIRED
        detail = f"{change.letter}: {state} «{change.label}»"
        for event in self._watches(EventType.USB):
            await self._deliver_watch(event, detail)

    async def _energy(self, change: EnergyChange) -> None:
        for event in self._watches(EventType.ENERGY):
            trigger = event.trigger
            if not isinstance(trigger, EnergyTrigger):  # pragma: no cover
                continue
            parts: list[str] = []
            if change.ac is not None and trigger.ac_dc:
                parts.append(PLUGGED_IN if change.ac else UNPLUGGED)
            if change.low_battery and trigger.low_battery:
                pct = "" if change.battery_pct is None else f": {change.battery_pct} %"
                parts.append(f"{LOW_BATTERY}{pct}")
            if not parts:
                continue
            await self._deliver_watch(event, SEPARATOR.join(parts))

    async def _deliver_resumption(self) -> None:
        for event in self._watches(EventType.ENERGY):
            trigger = event.trigger
            if isinstance(trigger, EnergyTrigger) and trigger.resume:
                await self._deliver_watch(event, RESUMED)

    def _watches(self, kind: EventType) -> list[Event]:
        return [event for event in self._events.live_items() if event.kind is kind and event.state is EventState.ARMED]

    async def _deliver_watch(self, event: Event, detail: str) -> None:
        event_ident = event.id
        if event_ident is None:  # pragma: no cover
            return
        if self._exceeds_limit(event_ident):
            self._events.change_state(event_ident, EventState.MUTED)
            self._event_row(event_ident, SILENCED_BY_HOUR)
            return
        await self._deliverer.deliver(event, False, 1, extra_detail=detail)

    def _exceeds_limit(self, event_ident: int) -> bool:
        boundary_limit = self._now() - NATIVES_WINDOW
        recent = [m for m in self._native_firings.get(event_ident, []) if m > boundary_limit]
        passes = len(recent) >= NATIVES_PER_HOUR_LIMIT
        if not passes:
            recent.append(self._now())
        self._native_firings[event_ident] = recent
        return passes

    def event_rows(self, boundary_limit: int = 200) -> list[dict[str, object]]:
        descriptions = {event.id: neutralized_description(event) for event in self._events.list_(boundary_limit)}
        rows = []
        for raw_text in self._events.last_rows(boundary_limit):
            row = dict(raw_text)
            row["descripcion"] = descriptions.get(row["id"], "")
            rows.append(row)
        return rows

    def armed_events(self) -> int:
        return len(self._events.armed_items())

    def cancel_event(self, event_ident: int) -> bool:
        event = self._events.get(event_ident)
        if event is None or event.state not in (EventState.ARMED, EventState.MUTED):
            return False
        self._events.change_state(event_ident, EventState.CANCELLED)
        self._scheduler.wake()
        self._sync_watches()
        return True

    def reactivate_event(self, event_ident: int) -> bool:
        event = self._events.get(event_ident)
        if event is None or event.state is not EventState.MUTED:
            return False
        self._events.change_state(event_ident, EventState.ARMED)
        self._scheduler.wake()
        self._native_firings.pop(event_ident, None)
        self._sync_watches()
        return True

    def events_notices(self) -> tuple[str, ...]:
        notices = list(self._events_notices)
        from_notifier = getattr(self._notifier, "last_error", "")
        for label, error in (
            (CLOCK_NOTICE, self._scheduler.last_error),
            (DELIVERY_NOTICE, self._deliverer.last_error),
            (TOAST_NOTICE, from_notifier if isinstance(from_notifier, str) else ""),
            (WATCH_NOTICE, self._last_events_failure),
        ):
            if error:
                notices.append(f"{label}: {error}")
        return tuple(notices)

    def add_events_notice(self, message: str) -> None:
        self._add_notice(message)

    def retire_notices(self, conv_id: int) -> None:
        self._deliverer.on_opening_conversation(conv_id)

    def _lose(self, event_ident: int, reason: str) -> None:
        self._events.change_state(event_ident, EventState.LOST)
        self._event_row(event_ident, reason)

    def _event_row(self, event_ident: int, detail: str) -> None:
        self._events.record_firing(
            event_ident,
            delivered_as=DeliveredAs.LOST,
            detail=detail,
            moment=self._now(),
        )

    def _add_notice(self, message: str) -> None:
        if message not in self._events_notices:
            self._events_notices = (*self._events_notices, message)

    def _retire_notice(self, message: str) -> None:
        self._events_notices = tuple(a for a in self._events_notices if a != message)

    def _note_event(self, error: Exception) -> None:
        self._last_events_failure = f"{type(error).__name__}: {error}"
