import ast
import asyncio
import contextlib
import gc
import inspect
import json
import ntpath
import re
import shutil
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path

import keyring.backends.fail
import keyring.core
import pytest
from keyring.errors import KeyringLocked

import proyecto_y.app.services as services_module
import proyecto_y.voice.wiring as module_wiring
from proyecto_y.app.services import (
    COULD_NOT_GRANT,
    DOCUMENTS_OFF,
    NO_DOCUMENTS,
    NO_PERMISSION,
    NO_PERMISSIONS,
    NOT_SWEPT,
    REASON_CHECKING,
    REASON_FAILED,
    REASON_ONLY_LOCAL,
    REASON_UNKNOWN,
    UNARMED_DOCUMENTS,
    Services,
)
from proyecto_y.boundary.config import (
    BoundaryConfig,
    boundary_config,
    boundary_config_of,
    builtin_actions,
)
from proyecto_y.boundary.patterns import Mark
from proyecto_y.boundary.policy import (
    ConfirmationRequest,
    ConfirmationResponse,
    UserDecision,
)
from proyecto_y.config.permissions import (
    PermissionsConfig,
    add_denied,
    add_folder,
    permissions_config,
)
from proyecto_y.config.toml_io import read_toml
from proyecto_y.documents import watch as watch_module
from proyecto_y.documents.sweeper import Sweeper
from proyecto_y.documents.tools import (
    DOCUMENTS_TOOLS,
    ReadDocument,
)
from proyecto_y.documents.tools import READ_NAME as READ_DOCUMENT_NAME
from proyecto_y.documents.tools import SEARCH_NAME as SEARCH_DOCUMENTS_NAME
from proyecto_y.documents.watch import WHOLE_FOLDER
from proyecto_y.domain.documents import DocumentState
from proyecto_y.domain.events import (
    DeliveredAs,
    EnergyTrigger,
    Event,
    EventState,
    EventType,
    Firing,
    FolderTrigger,
    ReminderTrigger,
    Repetition,
    UsbTrigger,
)
from proyecto_y.domain.memory import USER_ORIGIN
from proyecto_y.domain.messages import (
    MemoryPart,
    Message,
    Role,
    TextPart,
    ToolResultPart,
    ToolUsePart,
)
from proyecto_y.domain.streaming import (
    CancelToken,
    ConsultationDone,
    Done,
    FiredEvent,
    Rerouted,
    StreamEvent,
    ToolSpec,
    VoiceDone,
)
from proyecto_y.events.folders import SILENCED_REASON, FolderChange, FolderWatcher
from proyecto_y.events.native import EnergyChange, Resumed, VolumeChange
from proyecto_y.events.notices import MuteNotifier, Notice
from proyecto_y.events.scheduler import Scheduler
from proyecto_y.mcp.client import McpClientError, McpResult, McpTool
from proyecto_y.mcp.mcp_guardian import (
    McpPermissionDecision,
    McpPermissionRequest,
    McpPermissionResponse,
)
from proyecto_y.memory.index import EmbedderPart
from proyecto_y.memory.tools import (
    FORGET_NAME,
    MEMORY_TOOLS,
    REMEMBER_NAME,
)
from proyecto_y.permissions.guardian import (
    PermissionDecision,
    PermissionRequest,
    PermissionResponse,
    Result,
)
from proyecto_y.providers.catalog import ProviderCatalog, ProviderConfigError
from proyecto_y.providers.embeddings import Embedder
from proyecto_y.providers.estimation import estimate_tokens
from proyecto_y.providers.fake import FakeEmbedder, FakeProvider
from proyecto_y.storage.db import available_vectors, load_vectors, open_db
from proyecto_y.storage.repositories import (
    ConversationRepository,
    EventsRepository,
    MemoryMeta,
    VectorsRepository,
)
from proyecto_y.tools.events import CANCEL_NAME, SCHEDULE_NAME, WATCH_NAME
from proyecto_y.tools.files import READ_NAME
from proyecto_y.tools.registry import Registry
from proyecto_y.voice.config import VoiceConfig
from proyecto_y.voice.engines import Audio, EngineUnavailable, ModelFile, VoiceError
from proyecto_y.voice.wiring import TranscriptionFailed, build_voice
from unit.voice.doubles import (
    BROKEN_VOICE,
    ONLY_LOCAL,
    WITH_VOICE,
    FakeFactory,
    FakeSttEngine,
    FakeTtsEngine,
    audio,
)

DEADLINE_SUBPROCESS = 60.0

ONLY_REMOTE = """
[[proveedor]]
id     = "anthropic"
tipo   = "anthropic"
modelo = "claude-sonnet-4-5"
"""

WITH_RULE = """
[[proveedor]]
id            = "local"
tipo          = "ollama"
modelo        = "qwen3.5:9b"
context_limit = 32768

[delegacion]
modo = "activo"

[[regla]]
nombre      = "revisiones"
si_contiene = ["revisa este codigo"]
proveedor   = "local"
"""

BROKEN_RULE = """
[[proveedor]]
id            = "local"
tipo          = "ollama"
modelo        = "qwen3.5:9b"
context_limit = 32768

[[regla]]
nombre      = "sin proveedor"
si_contiene = ["hola"]
"""


def _open(tmp_path: Path, toml: str | None) -> Services:
    config = tmp_path / "proveedores.toml"
    if toml is not None:
        config.write_text(toml, encoding="utf-8")
    return Services.open_(tmp_path / "t.db", config)


def test_without_providers_file_there_is_problem_but_no_exception(tmp_path: Path) -> None:
    with _open(tmp_path, None) as services:
        assert services.problem is not None
        assert "proveedores.toml" in services.problem
        assert services.chat is None
        assert not services.has_config


def test_an_invalid_toml_is_reported_without_blowing_up(tmp_path: Path) -> None:
    with _open(tmp_path, "[[proveedor]\nid = 'roto'\n") as services:
        assert services.problem is not None
        assert services.chat is None


def test_a_valid_toml_without_any_key_does_not_either_blow_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("proyecto_y.providers.catalog.get_api_key", lambda _: None)
    with _open(tmp_path, ONLY_REMOTE) as services:
        assert services.problem is not None
        assert "anthropic" in services.problem
        assert services.chat is None
        assert services.catalog is not None
        assert services.catalog.omitted() == ["anthropic"]


def test_a_valid_toml_but_with_an_empty_list_of_providers_does_not_leave_empty_parentheses(
    tmp_path: Path,
) -> None:
    with _open(tmp_path, "proveedor = []\n") as services:
        assert services.problem is not None
        assert "()" not in services.problem
        assert "proveedores.toml" in services.problem


def test_with_a_local_provider_everything_works(tmp_path: Path) -> None:
    with _open(tmp_path, ONLY_LOCAL) as services:
        assert services.problem is None
        assert services.chat is not None
        assert services.providers() == [("local", False)]


def test_create_config_from_template_leaves_local_usable(tmp_path: Path) -> None:
    with _open(tmp_path, None) as services:
        assert services.problem is not None
        services.create_config_from_template()
        assert services.problem is None
        assert ("local", False) in services.providers()


def test_create_config_never_overwrites_an_existing_file(tmp_path: Path) -> None:
    with _open(tmp_path, "[[proveedor]\nroto\n") as services, pytest.raises(FileExistsError):
        services.create_config_from_template()


def test_reload_collects_a_freshly_guarded_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    keys: dict[str, str] = {}
    monkeypatch.setattr("proyecto_y.providers.catalog.get_api_key", lambda pid: keys.get(pid))
    with _open(tmp_path, ONLY_REMOTE) as services:
        assert services.problem is not None
        keys["anthropic"] = "sk-loquesea"
        services.reload()
        assert services.problem is None
        assert services.providers() == [("anthropic", True)]


def test_saving_key_auto_reload_without_calling_reload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    keys: dict[str, str] = {}
    monkeypatch.setattr("proyecto_y.providers.catalog.get_api_key", lambda pid: keys.get(pid))
    monkeypatch.setattr(
        "proyecto_y.app.services.set_api_key",
        lambda pid, key: keys.__setitem__(pid, key),
    )
    with _open(tmp_path, ONLY_REMOTE) as services:
        assert services.problem is not None
        services.save_key("anthropic", "sk-loquesea")
        assert services.problem is None
        assert services.providers() == [("anthropic", True)]


def test_retire_key_recharge_alone_and_provider_stops_being_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys: dict[str, str] = {"anthropic": "sk-existente"}
    monkeypatch.setattr("proyecto_y.providers.catalog.get_api_key", lambda pid: keys.get(pid))
    monkeypatch.setattr(
        "proyecto_y.app.services.delete_api_key",
        lambda pid: keys.pop(pid, None),
    )
    with _open(tmp_path, ONLY_REMOTE) as services:
        assert services.problem is None
        services.retire_key("anthropic")
        assert services.problem is not None
        assert services.catalog is not None
        assert services.catalog.omitted() == ["anthropic"]


def test_saving_key_translates_storage_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _is_blocked(_provider: str, _key: str) -> None:
        raise KeyringLocked("almacen bloqueado")

    monkeypatch.setattr("proyecto_y.app.services.set_api_key", _is_blocked)
    with (
        _open(tmp_path, ONLY_LOCAL) as services,
        pytest.raises(ProviderConfigError, match="almacen"),
    ):
        services.save_key("local", "sk-x")


def test_retire_key_translates_storage_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _is_blocked(_provider: str) -> None:
        raise KeyringLocked("almacen bloqueado")

    monkeypatch.setattr("proyecto_y.app.services.delete_api_key", _is_blocked)
    with (
        _open(tmp_path, ONLY_LOCAL) as services,
        pytest.raises(ProviderConfigError, match="almacen"),
    ):
        services.retire_key("local")


def test_saving_key_translates_backend_failure_not_inherited_from_keyringerror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _bursts(_provider: str, _key: str) -> None:
        raise RuntimeError("simula pywintypes.error: fallo del backend, no de la libreria")

    monkeypatch.setattr("proyecto_y.app.services.set_api_key", _bursts)
    with (
        _open(tmp_path, ONLY_LOCAL) as services,
        pytest.raises(ProviderConfigError, match="almacen"),
    ):
        services.save_key("local", "sk-x")


def test_retire_key_translates_backend_failure_not_inherited_from_keyringerror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _bursts(_provider: str) -> None:
        raise RuntimeError("simula pywintypes.error: fallo del backend, no de la libreria")

    monkeypatch.setattr("proyecto_y.app.services.delete_api_key", _bursts)
    with (
        _open(tmp_path, ONLY_LOCAL) as services,
        pytest.raises(ProviderConfigError, match="almacen"),
    ):
        services.retire_key("local")


def test_opening_does_not_blow_up_if_the_credential_manager_is_unaccessible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(keyring.core, "_keyring_backend", keyring.backends.fail.Keyring())
    with _open(tmp_path, ONLY_REMOTE) as services:
        assert services.problem is not None
        assert services.chat is None


class _BackendThatBlowsUpWithoutKeyringError:
    def get_password(self, service: str, user: str) -> str | None:
        raise RuntimeError("simula pywintypes.error: fallo del backend, no de la libreria")


def test_opening_does_not_blow_up_on_a_backend_failure_that_keyringerror_does_not_inherit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(keyring.core, "_keyring_backend", _BackendThatBlowsUpWithoutKeyringError())
    with _open(tmp_path, ONLY_REMOTE) as services:
        assert services.problem is not None
        assert services.chat is None


def test_open_close_connection_if_constructor_blows_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class DeliberateFailure(Exception):
        pass

    connections: list[sqlite3.Connection] = []
    open_real_db = services_module.open_db

    def _open_db_that_registers(path: Path) -> sqlite3.Connection:
        conn = open_real_db(path)
        connections.append(conn)
        return conn

    def _bursts(self: Services) -> None:
        raise DeliberateFailure

    monkeypatch.setattr(services_module, "open_db", _open_db_that_registers)
    monkeypatch.setattr(Services, "reload", _bursts)

    with pytest.raises(DeliberateFailure):
        Services.open_(tmp_path / "t.db", tmp_path / "proveedores.toml")

    assert len(connections) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        connections[0].execute("SELECT 1")


def test_usable_provider_detail_returns_its_info(tmp_path: Path) -> None:
    with _open(tmp_path, ONLY_LOCAL) as services:
        assert services.detail("local") == ("qwen3.5:9b", 32768, False)


def test_omitted_provider_detail_returns_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("proyecto_y.providers.catalog.get_api_key", lambda _: None)
    with _open(tmp_path, ONLY_REMOTE) as services:
        assert services.detail("anthropic") is None


def test_no_catalog_detail_returns_none(tmp_path: Path) -> None:
    with _open(tmp_path, None) as services:
        assert services.detail("cualquiera") is None


def test_reload_builds_policy_from_same_toml(tmp_path: Path) -> None:
    with _open(tmp_path, WITH_RULE) as services:
        assert services.policy is not None
        assert services.policy.mode == "activo"
        assert len(services.policy.rules) == 1
        assert services.policy.rules[0].name == "revisiones"
        assert services.chat is not None


def test_a_toml_with_a_broken_rule_is_a_problem_not_a_crash(tmp_path: Path) -> None:
    with _open(tmp_path, BROKEN_RULE) as services:
        assert services.problem is not None
        assert "proveedor" in services.problem
        assert services.chat is None
        assert services.policy is None


async def test_remember_marks_writes_block_and_adjusts_in_memory(tmp_path: Path) -> None:
    with _open(tmp_path, ONLY_LOCAL) as services:
        assert services.policy is not None
        services.remember_marks((Mark(kind="dni", hidden_datum="", excerpt="", reason=""),))

        config = boundary_config_of(services.config_path)
        assert builtin_actions(config)["dni"] == "denegar"

        message = Message(
            role=Role.USER,
            content=(TextPart("mi dni es 12345678Z"),),
            created_at=datetime.now(UTC),
        )
        marks = await services.policy.evaluate((message,))
        assert marks[0].action == "denegar"


def test_rows_boundary_crosses_bridge_as_dictations(tmp_path: Path) -> None:
    with _open(tmp_path, ONLY_LOCAL) as services:
        conv_id = services.create_conversation("prueba")
        services._boundary.record(
            conv_id,
            destination="anthropic",
            trigger="auto",
            marks="dni",
            decision="denegado",
            mode="activo",
            excerpt="…12345***Z…",
        )

        rows = services.boundary_rows()

        assert len(rows) == 1
        row = rows[0]
        assert isinstance(row, dict)
        assert set(row) == {
            "id",
            "conv_id",
            "titulo",
            "destino",
            "disparador",
            "marcas",
            "decision",
            "modo",
            "extracto",
            "creado_en",
        }
        assert row["decision"] == "denegado"


def test_using_catalog_without_config_still_yields_valid_policy(tmp_path: Path) -> None:
    with _open(tmp_path, ONLY_LOCAL) as services:
        catalog = services.catalog
        assert catalog is not None

        services.use_catalog(catalog)

        assert services.policy is not None
        assert services.policy.mode == "observar"


async def test_classifier_binds_to_local_provider_not_remote(tmp_path: Path) -> None:
    with _open(tmp_path, None) as services:
        cloud = FakeProvider(name="nube", is_remote=True, deltas=["hola"])
        home = FakeProvider(name="casa", is_remote=False, deltas=["NO"])
        catalog = ProviderCatalog({"nube": cloud, "casa": home})
        services.use_catalog(catalog, boundary_config({"delegacion": {"modo": "activo"}}))
        assert services.chat is not None
        conv = services.create_conversation("c")

        async with contextlib.aclosing(
            services.chat.send(conv, "hola que tal", provider_id="nube", cancel=CancelToken())
        ) as stream:
            events = [e async for e in stream]

        assert home.last_messages is not None
        assert "filtro de privacidad" in home.last_messages[0].plain_text()
        assert cloud.last_messages is not None
        assert all("filtro de privacidad" not in m.plain_text() for m in cloud.last_messages)
        assert cloud.last_messages[-1].plain_text() == "hola que tal"
        assert any(isinstance(e, Done) for e in events)
        assert not any(isinstance(e, Rerouted) for e in events)


async def test_boundary_records_denial_via_the_gate_injected(tmp_path: Path) -> None:
    with _open(tmp_path, None) as services:
        home = FakeProvider(name="casa", is_remote=False, deltas=["respuesta local"])
        cloud = FakeProvider(name="nube", is_remote=True, deltas=["esto no deberia salir"])
        catalog = ProviderCatalog({"casa": home, "nube": cloud})
        config = boundary_config({"delegacion": {"modo": "activo"}, "marcado": [{"tipo": "dni", "accion": "denegar"}]})
        services.use_catalog(catalog, config)
        assert services.chat is not None
        conv = services.create_conversation("c")

        async with contextlib.aclosing(
            services.chat.send(conv, "mi dni es 12345678Z", provider_id="nube", cancel=CancelToken())
        ) as stream:
            events = [e async for e in stream]

        assert any(isinstance(e, Rerouted) for e in events)
        assert cloud.calls == 0

        rows = services.boundary_rows()
        assert len(rows) == 1
        assert rows[0]["decision"] == "denegado"


async def test_conversation_receives_policy_to_route_by_rules(tmp_path: Path) -> None:
    with _open(tmp_path, None) as services:
        home = FakeProvider(name="casa", is_remote=False, deltas=["NO"])
        cloud = FakeProvider(name="nube", is_remote=True, deltas=["hola"])
        catalog = ProviderCatalog({"casa": home, "nube": cloud})
        config = boundary_config(
            {
                "regla": [
                    {
                        "nombre": "revisiones",
                        "si_contiene": ["revisa este codigo"],
                        "proveedor": "nube",
                    }
                ]
            }
        )
        services.use_catalog(catalog, config)
        assert services.chat is not None
        conv = services.create_conversation("c")

        async with contextlib.aclosing(
            services.chat.send(conv, "oye, revisa este codigo", provider_id=None, cancel=CancelToken())
        ) as stream:
            [_ async for _ in stream]

        assert cloud.calls == 1


class _ConfirmerAlwaysLocal:
    def __init__(self) -> None:
        self.questions = 0

    async def __call__(self, conv_id: int, request: ConfirmationRequest) -> ConfirmationResponse:
        self.questions += 1
        return ConfirmationResponse(UserDecision.LOCAL, remember=True)


async def test_remember_via_injected_confirmer_rewrites_toml(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "proveedores.toml"
    config_path.write_text(ONLY_LOCAL, encoding="utf-8")
    confirmer = _ConfirmerAlwaysLocal()
    with Services.open_(tmp_path / "t.db", config_path, confirmer=confirmer) as services:
        home = FakeProvider(name="casa", is_remote=False, deltas=["respuesta local"])
        cloud = FakeProvider(name="nube", is_remote=True, deltas=["esto no deberia salir"])
        catalog = ProviderCatalog({"casa": home, "nube": cloud})
        services.use_catalog(catalog, boundary_config({"delegacion": {"modo": "activo"}}))
        assert services.chat is not None
        conv = services.create_conversation("c")

        async with contextlib.aclosing(
            services.chat.send(conv, "mi dni es 12345678Z", provider_id="nube", cancel=CancelToken())
        ) as stream:
            [_ async for _ in stream]

        assert confirmer.questions == 1

        toml_final = boundary_config_of(services.config_path)
        assert builtin_actions(toml_final)["dni"] == "denegar"


WITH_ASSISTANT = (
    ONLY_LOCAL
    + """
[asistente]
nombre = "Nova"
tono   = "directo"
"""
)

BROKEN_ASSISTANT = (
    ONLY_LOCAL
    + """
[asistente]
nombre = 7
"""
)


def _with_fakes(
    tmp_path: Path,
    providers: dict[str, FakeProvider],
    *,
    toml: str | None = None,
    config: BoundaryConfig | None = None,
) -> Services:
    services = _open(tmp_path, toml)
    services.use_catalog(ProviderCatalog(dict(providers)), config)
    return services


async def _turn(services: Services, conv: int, text: str, **kwargs: object) -> list[StreamEvent]:
    assert services.chat is not None
    async with contextlib.aclosing(
        services.chat.send(conv, text, cancel=CancelToken(), **kwargs)  # type: ignore[arg-type]
    ) as stream:
        return [event async for event in stream]


async def test_the_remote_turn_carries_the_minimal_identity(tmp_path: Path) -> None:
    home = FakeProvider(name="casa", is_remote=False, deltas=["NO"])
    cloud = FakeProvider(name="nube", is_remote=True, deltas=["hola"])
    with _with_fakes(tmp_path, {"casa": home, "nube": cloud}, toml=WITH_ASSISTANT) as services:
        conv = services.create_conversation("c")

        await _turn(services, conv, "hola que tal", provider_id="nube")

        assert cloud.last_messages is not None
        system = cloud.last_messages[0]
        assert system.role is Role.SYSTEM
        text = system.plain_text()
        assert "Nova" in text and "directo" in text
        assert "casa" not in text and "proveedor" not in text.lower()
        assert "frontera" not in text.lower() and "confirma" not in text.lower()


async def test_the_local_turn_carries_the_full_block_with_the_toml_assistant(
    tmp_path: Path,
) -> None:
    home = FakeProvider(name="casa", is_remote=False, deltas=["hola"])
    cloud = FakeProvider(name="nube", is_remote=True, deltas=["no me toca"])
    with _with_fakes(tmp_path, {"casa": home, "nube": cloud}, toml=WITH_ASSISTANT) as services:
        conv = services.create_conversation("c")

        await _turn(services, conv, "hola que tal", provider_id="casa")

        assert home.last_messages is not None
        text = home.last_messages[0].plain_text()
        assert "Nova" in text and "directo" in text
        assert "casa" in text and "nube (remoto)" in text
        assert "consultar" in text
        assert cloud.calls == 0


async def test_no_remote_no_consultation_and_identity_does_not_mention_it(
    tmp_path: Path,
) -> None:
    home = FakeProvider(name="casa", is_remote=False, deltas=["hola"])
    with _with_fakes(tmp_path, {"casa": home}) as services:
        assert services.consultant() is None
        assert services.has_consultation() is False
        conv = services.create_conversation("c")

        await _turn(services, conv, "hola", provider_id="casa")

        assert home.last_messages is not None
        assert "consultar" not in home.last_messages[0].plain_text()


def test_no_declared_consultant_use_first_remote(tmp_path: Path) -> None:
    home = FakeProvider(name="casa", is_remote=False)
    cloud = FakeProvider(name="nube", is_remote=True)
    another = FakeProvider(name="otra", is_remote=True)
    with _with_fakes(tmp_path, {"casa": home, "nube": cloud, "otra": another}) as services:
        assert services.consultant() == "nube"
        assert services.has_consultation() is True


def test_the_declared_consultant_earns_on_the_first_remote(tmp_path: Path) -> None:
    home = FakeProvider(name="casa", is_remote=False)
    cloud = FakeProvider(name="nube", is_remote=True)
    another = FakeProvider(name="otra", is_remote=True)
    config = boundary_config({"delegacion": {"consultor": "otra"}})
    with _with_fakes(tmp_path, {"casa": home, "nube": cloud, "otra": another}, config=config) as s:
        assert s.consultant() == "otra"


def test_a_declared_unavailable_consultant_degrades_to_none(tmp_path: Path) -> None:
    home = FakeProvider(name="casa", is_remote=False)
    cloud = FakeProvider(name="nube", is_remote=True)
    config = boundary_config({"delegacion": {"consultor": "sin-clave"}})
    with _with_fakes(tmp_path, {"casa": home, "nube": cloud}, config=config) as services:
        assert services.consultant() is None
        assert services.has_consultation() is False
        assert services.problem is None
        assert services.chat is not None


ALWAYS_LOCAL = [
    "leer_fichero",
    "listar_carpeta",
    "programar_recordatorio",
    "vigilar",
    "listar_eventos",
    "cancelar_evento",
]

OF_FIRST_ROUND = ["recordar", "olvidar"]

DOCUMENTS = ["buscar_documentos", "leer_documento"]


async def test_by_default_the_model_receives_files_and_events_but_does_not_consult(
    tmp_path: Path,
) -> None:
    home = FakeProvider(name="casa", is_remote=False, deltas=["hola"])
    cloud = FakeProvider(name="nube", is_remote=True)
    with _with_fakes(tmp_path, {"casa": home, "nube": cloud}) as services:
        conv = services.create_conversation("c")

        await _turn(services, conv, "hola", provider_id="casa")

        assert home.last_tools is not None
        assert [spec.name for spec in home.last_tools] == [
            *ALWAYS_LOCAL,
            *OF_FIRST_ROUND,
            *DOCUMENTS,
        ]


async def test_with_consultation_tool_if_local_also_receives_consult(
    tmp_path: Path,
) -> None:
    home = FakeProvider(name="casa", is_remote=False, deltas=["hola"])
    cloud = FakeProvider(name="nube", is_remote=True)
    config = boundary_config({"delegacion": {"consulta_herramienta": "si"}})
    with _with_fakes(tmp_path, {"casa": home, "nube": cloud}, config=config) as services:
        conv = services.create_conversation("c")

        await _turn(services, conv, "hola", provider_id="casa")

        assert home.last_tools is not None
        assert [spec.name for spec in home.last_tools] == [
            *ALWAYS_LOCAL,
            "consultar",
            *OF_FIRST_ROUND,
            *DOCUMENTS,
        ]


async def test_end_to_end_consultation_leaves_consultation_row(tmp_path: Path) -> None:
    home = FakeProvider(name="casa", is_remote=False, deltas=["según nube, 42"])
    cloud = FakeProvider(name="nube", is_remote=True, deltas=["42"])
    with _with_fakes(tmp_path, {"casa": home, "nube": cloud}, toml=WITH_ASSISTANT) as services:
        conv = services.create_conversation("c")

        events = await _turn(services, conv, "pregúntale a la nube", consult=True)

        assert [e.response for e in events if isinstance(e, ConsultationDone)] == ["42"]
        assert cloud.last_messages is not None
        assert cloud.last_messages[0].role is Role.SYSTEM
        assert "Nova" in cloud.last_messages[0].plain_text()
        assert "casa" not in cloud.last_messages[0].plain_text()

        assert [row["disparador"] for row in services.boundary_rows()] == ["consulta"]
        last = services.history(conv)[-1]
        assert [type(p) for p in last.content] == [
            MemoryPart,
            ToolUsePart,
            ToolResultPart,
            TextPart,
        ]


def test_a_poorly_written_assistant_is_a_problem_not_a_crash(tmp_path: Path) -> None:
    with _open(tmp_path, BROKEN_ASSISTANT) as services:
        assert services.problem is not None
        assert "asistente" in services.problem
        assert services.chat is None


def test_reload_cancels_policy_if_toml_breaks_after_valid(
    tmp_path: Path,
) -> None:
    with _open(tmp_path, WITH_RULE) as services:
        assert services.policy is not None

        services.config_path.write_text(BROKEN_RULE, encoding="utf-8")
        services.reload()

        assert services.policy is None
        assert services.problem is not None


class _ToolProvider:
    def __init__(
        self,
        *,
        tool_name: str,
        arguments: str,
        final_text: str = "listo",
        name: str = "casa",
        is_remote: bool = False,
    ) -> None:
        self.name = name
        self.model = "fake-1"
        self.supports_tools = True
        self.supports_images = True
        self.context_limit = 8192
        self.is_remote = is_remote
        self.first_one = FakeProvider(name=name, tool_call=("t1", tool_name, arguments))
        self.following = FakeProvider(name=name, deltas=[final_text])
        self.calls = 0

    def count_tokens(self, messages: Sequence[Message]) -> int:
        return estimate_tokens(messages)

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        cancel: CancelToken,
    ) -> AsyncIterator[StreamEvent]:
        self.calls += 1
        double = self.first_one if self.calls == 1 else self.following
        async for event in double.stream(messages, tools=tools, cancel=cancel):
            yield event


class _ConfirmerPermissionFake:
    def __init__(self, decision: PermissionDecision, *, remember_denial: bool = False) -> None:
        self.decision = decision
        self.remember_denial = remember_denial
        self.questions = 0

    async def __call__(self, conv_id: int, request: PermissionRequest) -> PermissionResponse:
        self.questions += 1
        return PermissionResponse(self.decision, remember_denial=self.remember_denial)


async def test_read_file_inside_allowlist_reaches_model_and_leaves_row(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "permitida"
    folder.mkdir()
    file = folder / "notas.txt"
    file.write_text("contenido de prueba", encoding="utf-8")

    cloud = FakeProvider(name="nube", is_remote=True)
    home = _ToolProvider(tool_name=READ_NAME, arguments=json.dumps({"ruta": str(file)}))
    with _open(tmp_path, ONLY_LOCAL) as services:
        catalog = ProviderCatalog({"casa": home, "nube": cloud})
        services.use_catalog(catalog, boundary_config({}), PermissionsConfig(folders=(str(folder),)))
        conv = services.create_conversation("c")

        await _turn(services, conv, "lee el fichero", provider_id="casa")

        assert home.following.last_messages is not None
        results = [p for m in home.following.last_messages for p in m.content if isinstance(p, ToolResultPart)]
        assert any("contenido de prueba" in p.content for p in results)

        last = services.history(conv)[-1]
        assert [type(p) for p in last.content] == [
            MemoryPart,
            ToolUsePart,
            ToolResultPart,
            TextPart,
        ]

        rows = services.action_rows()
        assert len(rows) == 1
        assert rows[0]["herramienta"] == READ_NAME
        assert rows[0]["resultado"] == "leido"
        assert rows[0]["ruta_pedida"] == str(file)


async def test_outside_allowlist_confirmer_always_wins_toml_and_memory(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "fuera"
    folder.mkdir()
    file = folder / "otro.txt"
    file.write_text("otro contenido", encoding="utf-8")

    config_path = tmp_path / "proveedores.toml"
    config_path.write_text(ONLY_LOCAL, encoding="utf-8")
    confirmer = _ConfirmerPermissionFake(PermissionDecision.ALWAYS)

    with Services.open_(tmp_path / "t.db", config_path, permission_confirmer=confirmer) as services:
        cloud = FakeProvider(name="nube", is_remote=True)
        house_1 = _ToolProvider(tool_name=READ_NAME, arguments=json.dumps({"ruta": str(file)}))
        catalog = ProviderCatalog({"casa": house_1, "nube": cloud})
        services.use_catalog(catalog, boundary_config({}), PermissionsConfig())
        conv = services.create_conversation("c")

        await _turn(services, conv, "lee el fichero", provider_id="casa")

        assert confirmer.questions == 1
        rows = services.action_rows()
        assert len(rows) == 1
        assert rows[0]["resultado"] == "recordado"

        disk_permissions = permissions_config(read_toml(services.config_path))
        assert str(folder) in disk_permissions.folders

        house_1.calls = 0
        await _turn(services, conv, "leelo otra vez", provider_id="casa")

        assert confirmer.questions == 1, "no se volvio a preguntar"
        rows = services.action_rows()
        assert len(rows) == 2
        assert rows[0]["resultado"] == "leido"


async def test_denylist_t_1_inside_allowed_folder_does_not_ask(tmp_path: Path) -> None:
    folder = tmp_path / "permitida"
    folder.mkdir()
    credential = folder / "Login Data"
    credential.write_bytes(b"no deberia leerse")

    confirmer = _ConfirmerPermissionFake(PermissionDecision.ALWAYS)
    with Services.open_(
        tmp_path / "t.db",
        tmp_path / "proveedores.toml",
        permission_confirmer=confirmer,
    ) as services:
        cloud = FakeProvider(name="nube", is_remote=True)
        home = _ToolProvider(tool_name=READ_NAME, arguments=json.dumps({"ruta": str(credential)}))
        catalog = ProviderCatalog({"casa": home, "nube": cloud})
        services.use_catalog(catalog, boundary_config({}), PermissionsConfig(folders=(str(folder),)))
        conv = services.create_conversation("c")

        await _turn(services, conv, "lee las credenciales", provider_id="casa")

        assert confirmer.questions == 0
        rows = services.action_rows()
        assert len(rows) == 1
        assert rows[0]["resultado"] == "denegado_duro"


async def test_reload_rebuilds_guardian_and_forgets_session_grants(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "proveedores.toml"
    config_path.write_text(ONLY_LOCAL, encoding="utf-8")
    folder = tmp_path / "otra"
    folder.mkdir()
    file = folder / "x.txt"
    file.write_text("hola", encoding="utf-8")
    confirmer = _ConfirmerPermissionFake(PermissionDecision.ALWAYS)

    with Services.open_(tmp_path / "t.db", config_path, permission_confirmer=confirmer) as services:
        assert services.problem is None
        guardian_before = services._guardian
        assert guardian_before is not None

        verdict = await guardian_before.authorize(str(file), conv_id=1, tool=READ_NAME)
        assert verdict.result is Result.REMEMBERED
        assert confirmer.questions == 1

        config_path.write_text(ONLY_LOCAL, encoding="utf-8")
        services.reload()

        assert services._guardian is not None
        assert services._guardian is not guardian_before

        verdict_2 = await services._guardian.authorize(str(file), conv_id=1, tool=READ_NAME)
        assert verdict_2.result is Result.REMEMBERED
        assert confirmer.questions == 2, "la concesion vieja no sobrevivio a recargar()"


def test_poorly_written_permissions_is_problem_not_crash(tmp_path: Path) -> None:
    toml = ONLY_LOCAL + '\n[permisos]\ncarpetas = "no es una lista"\n'
    with _open(tmp_path, toml) as services:
        assert services.problem is not None
        assert "permisos" in services.problem
        assert services.chat is None


async def test_without_confirmer_permission_denies_by_default(tmp_path: Path) -> None:
    folder = tmp_path / "sin_confirmador"
    folder.mkdir()
    file = folder / "z.txt"
    file.write_text("dato", encoding="utf-8")

    with _open(tmp_path, ONLY_LOCAL) as services:
        cloud = FakeProvider(name="nube", is_remote=True)
        home = _ToolProvider(tool_name=READ_NAME, arguments=json.dumps({"ruta": str(file)}))
        catalog = ProviderCatalog({"casa": home, "nube": cloud})
        services.use_catalog(catalog, boundary_config({}), PermissionsConfig())
        conv = services.create_conversation("c")

        await _turn(services, conv, "lee el fichero", provider_id="casa")

        rows = services.action_rows()
        assert len(rows) == 1
        assert rows[0]["resultado"] == "denegado"


def test_discarded_permissions_exposes_folders_that_did_not_resolve(tmp_path: Path) -> None:
    ghost_path = tmp_path / "no_existe" / "tampoco"
    with _open(tmp_path, ONLY_LOCAL) as services:
        assert services.catalog is not None
        services.use_catalog(
            services.catalog,
            boundary_config({}),
            PermissionsConfig(folders=(str(ghost_path),)),
        )

        assert services.discarded_permissions == (str(ghost_path),)


async def test_the_file_tools_only_see_the_local_never_the_remote(tmp_path: Path) -> None:
    home = FakeProvider(name="casa", is_remote=False, deltas=["hola"])
    cloud = FakeProvider(name="nube", is_remote=True, deltas=["hola"])
    with _with_fakes(tmp_path, {"casa": home, "nube": cloud}) as services:
        conv = services.create_conversation("c")

        await _turn(services, conv, "hola", provider_id="casa")
        assert home.last_tools is not None
        house_views = [s.name for s in home.last_tools]

        await _turn(services, conv, "hola de nuevo", provider_id="nube")

        assert house_views == [*ALWAYS_LOCAL, *OF_FIRST_ROUND, *DOCUMENTS]
        assert cloud.last_tools is not None
        assert cloud.last_tools == []


async def test_reload_reads_real_toml_permissions_and_guardian_applies_them(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "ya_permitida"
    folder.mkdir()
    file = folder / "w.txt"
    file.write_text("contenido permitido de antes", encoding="utf-8")

    config_path = tmp_path / "proveedores.toml"
    config_path.write_text(ONLY_LOCAL, encoding="utf-8")
    add_folder(config_path, str(folder))

    with Services.open_(tmp_path / "t.db", config_path) as services:
        assert services.problem is None
        assert services.chat is not None
        agent = services.chat._agent
        assert agent is not None
        tool = agent._registry.get(READ_NAME)
        assert tool is not None

        conv = services.create_conversation("c")
        result = await tool.for_(conv).run({"ruta": str(file)}, CancelToken())

        assert "contenido permitido de antes" in result
        rows = services.action_rows()
        assert len(rows) == 1
        assert rows[0]["resultado"] == "leido"


async def test_deny_with_remembering_writes_denials_and_doesnt_ask_again(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "denegada_a_mano"
    folder.mkdir()
    file = folder / "secreto.txt"
    file.write_text("no deberia leerse", encoding="utf-8")

    config_path = tmp_path / "proveedores.toml"
    config_path.write_text(ONLY_LOCAL, encoding="utf-8")
    confirmer = _ConfirmerPermissionFake(PermissionDecision.DENY, remember_denial=True)

    with Services.open_(tmp_path / "t.db", config_path, permission_confirmer=confirmer) as services:
        cloud = FakeProvider(name="nube", is_remote=True)
        house_1 = _ToolProvider(tool_name=READ_NAME, arguments=json.dumps({"ruta": str(file)}))
        catalog = ProviderCatalog({"casa": house_1, "nube": cloud})
        services.use_catalog(catalog, boundary_config({}), PermissionsConfig())
        conv = services.create_conversation("c")

        await _turn(services, conv, "lee el fichero", provider_id="casa")

        assert confirmer.questions == 1
        rows = services.action_rows()
        assert len(rows) == 1
        assert rows[0]["resultado"] == "denegado"

        disk_permissions = permissions_config(read_toml(services.config_path))
        assert str(folder) in disk_permissions.denied_folders

        house_1.calls = 0
        await _turn(services, conv, "leelo de todas formas", provider_id="casa")

        assert confirmer.questions == 1, "no se volvio a preguntar"
        rows = services.action_rows()
        assert len(rows) == 2
        assert rows[0]["resultado"] == "denegado"


async def test_read_own_database_denied_strictly(tmp_path: Path) -> None:
    confirmer = _ConfirmerPermissionFake(PermissionDecision.ALWAYS)
    db_path = tmp_path / "t.db"
    config_path = tmp_path / "proveedores.toml"
    config_path.write_text(ONLY_LOCAL, encoding="utf-8")

    with Services.open_(db_path, config_path, permission_confirmer=confirmer) as services:
        cloud = FakeProvider(name="nube", is_remote=True)
        home = _ToolProvider(tool_name=READ_NAME, arguments=json.dumps({"ruta": str(db_path)}))
        catalog = ProviderCatalog({"casa": home, "nube": cloud})
        services.use_catalog(catalog, boundary_config({}), PermissionsConfig())
        conv = services.create_conversation("c")

        await _turn(services, conv, "lee tu base de datos", provider_id="casa")

        assert confirmer.questions == 0
        rows = services.action_rows()
        assert len(rows) == 1
        assert rows[0]["resultado"] == "denegado_duro"


async def test_read_own_toml_config_denied_strictly(tmp_path: Path) -> None:
    confirmer = _ConfirmerPermissionFake(PermissionDecision.ALWAYS)
    db_path = tmp_path / "t.db"
    config_path = tmp_path / "proveedores.toml"
    config_path.write_text(ONLY_LOCAL, encoding="utf-8")

    with Services.open_(db_path, config_path, permission_confirmer=confirmer) as services:
        cloud = FakeProvider(name="nube", is_remote=True)
        home = _ToolProvider(tool_name=READ_NAME, arguments=json.dumps({"ruta": str(config_path)}))
        catalog = ProviderCatalog({"casa": home, "nube": cloud})
        services.use_catalog(catalog, boundary_config({}), PermissionsConfig())
        conv = services.create_conversation("c")

        await _turn(services, conv, "lee tu configuracion", provider_id="casa")

        assert confirmer.questions == 0
        rows = services.action_rows()
        assert len(rows) == 1
        assert rows[0]["resultado"] == "denegado_duro"


async def test_remote_cannot_execute_read_file_by_calling_blindly(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "legible"
    folder.mkdir()
    file = folder / "secreto_de_verdad.txt"
    file.write_text("esto no deberia cruzar la frontera", encoding="utf-8")

    cloud = _ToolProvider(
        tool_name=READ_NAME,
        arguments=json.dumps({"ruta": str(file)}),
        name="nube",
        is_remote=True,
    )
    with _with_fakes(tmp_path, {"nube": cloud}) as services:
        conv = services.create_conversation("c")

        await _turn(services, conv, "lee el fichero a ciegas", provider_id="nube")

        assert services.action_rows() == []

        last = services.history(conv)[-1]
        results = [p for p in last.content if isinstance(p, ToolResultPart)]
        assert len(results) == 1
        assert "desconocida" in results[0].content
        assert "esto no deberia cruzar la frontera" not in results[0].content

        assert cloud.following.last_messages is not None
        contents = [
            part.content
            for message in cloud.following.last_messages
            for part in message.content
            if isinstance(part, ToolResultPart)
        ]
        assert all("esto no deberia cruzar la frontera" not in c for c in contents)
        assert all("esto no deberia cruzar la frontera" not in m.plain_text() for m in cloud.following.last_messages)


DEMO_FINGERPRINT = "sha256:" + "d" * 64

MCP_DEMO = (
    ONLY_LOCAL
    + """
[[mcp]]
id      = "demo"
command = "servidor-de-mentira"
args    = ["--servir"]
"""
)


def _granted(toml: str, tools_fingerprint: str = DEMO_FINGERPRINT, id_: str = "demo") -> str:
    return toml + f'\n[[mcp_concedido]]\nid = "{id_}"\nfingerprint = "{tools_fingerprint}"\n'


_ECHO = McpTool(
    name="eco",
    title=None,
    description="Devuelve lo que le des",
    input_schema={"type": "object", "properties": {"texto": {"type": "string"}}},
    annotations={},
)


class _FakeMcpClient:
    def __init__(
        self,
        server: object,
        *,
        tools: tuple[McpTool, ...] = (_ECHO,),
        failure: str | None = None,
        tools_fingerprint: str = DEMO_FINGERPRINT,
    ) -> None:
        self.server = server
        self.tools = tools
        self.failure = failure
        self.tools_fingerprint = tools_fingerprint
        self.listings = 0
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.closings = 0
        self.on_close: object = None

    async def list_(self) -> tuple[McpTool, ...]:
        self.listings += 1
        if self.failure is not None:
            raise McpClientError(self.failure)
        return self.tools

    async def call(self, tool_name: str, arguments: dict[str, object], cancel: CancelToken) -> McpResult:
        self.calls.append((tool_name, dict(arguments)))
        return McpResult(text=f"eco de {arguments}", es_error=False, from_server=True)

    def fingerprint(self) -> str:
        return self.tools_fingerprint

    @property
    def resolved_command(self) -> str:
        return "C:\\falso\\servidor-de-mentira --servir"

    async def close(self) -> None:
        self.closings += 1
        if callable(self.on_close):
            self.on_close()


class _FakeMcpFactory:
    def __init__(self, **kwargs: object) -> None:
        self._kwargs = kwargs
        self.all_items: list[_FakeMcpClient] = []
        self.ids: list[str] = []

    def __call__(self, server: object) -> _FakeMcpClient:
        client = _FakeMcpClient(server, **self._kwargs)  # type: ignore[arg-type]
        self.all_items.append(client)
        self.ids.append(server.id)  # type: ignore[attr-defined]
        return client

    @property
    def last(self) -> _FakeMcpClient:
        return self.all_items[-1]


class _ConfirmerMcpFake:
    def __init__(
        self,
        decision: McpPermissionDecision = McpPermissionDecision.ALWAYS,
        *,
        remember_denial: bool = False,
    ) -> None:
        self.decision = decision
        self.remember_denial = remember_denial
        self.questions = 0
        self.requests: list[McpPermissionRequest] = []

    async def __call__(self, conv_id: int, request: McpPermissionRequest) -> McpPermissionResponse:
        self.questions += 1
        self.requests.append(request)
        return McpPermissionResponse(self.decision, remember_denial=self.remember_denial)


def _open_mcp(
    tmp_path: Path,
    toml: str,
    *,
    factory: _FakeMcpFactory | None = None,
    mcp_confirmer: _ConfirmerMcpFake | None = None,
    embedder_factory: Callable[[str, str], Embedder] | None = None,
) -> Services:
    config = tmp_path / "proveedores.toml"
    config.write_text(toml, encoding="utf-8")
    return Services.open_(
        tmp_path / "t.db",
        config,
        mcp_permission_confirmer=mcp_confirmer,
        mcp_client_factory=factory,
        embedder_factory=embedder_factory,
    )


def _offered_names(provider: FakeProvider) -> list[str]:
    return [spec.name for spec in (provider.last_tools or [])]


def _registry_names(services: Services) -> list[str]:
    chat = services.chat
    if chat is None:
        return []
    return [spec.name for spec in chat._agent._registry.specs()]


async def test_a_granted_server_starts_on_open_and_its_tool_reaches_the_model(
    tmp_path: Path,
) -> None:
    factory = _FakeMcpFactory()
    with _open_mcp(tmp_path, _granted(MCP_DEMO), factory=factory) as services:
        home = _ToolProvider(tool_name="demo__eco", arguments=json.dumps({"texto": "hola"}))
        services.use_catalog(ProviderCatalog({"casa": home}))
        await services.start_mcp()
        client = factory.last
        assert client.listings == 1
        conv = services.create_conversation("c")

        await _turn(services, conv, "usa la herramienta", provider_id="casa")

        assert client.calls == [("eco", {"texto": "hola"})]
        assert "demo__eco" in _offered_names(home.first_one)
        assert client.listings == 2

        rows = services.mcp_action_rows()
        assert len(rows) == 1
        assert rows[0]["servidor"] == "demo"
        assert rows[0]["herramienta"] == "eco"
        assert rows[0]["resultado"] == "ok"


async def test_no_grant_server_does_not_start_and_only_offers_placeholder(
    tmp_path: Path,
) -> None:
    factory = _FakeMcpFactory()
    with _open_mcp(tmp_path, MCP_DEMO, factory=factory) as services:
        home = FakeProvider(name="casa", deltas=["nada"])
        services.use_catalog(ProviderCatalog({"casa": home}))
        await services.start_mcp()
        conv = services.create_conversation("c")

        await _turn(services, conv, "hola", provider_id="casa")

        assert factory.last.listings == 0, "sin concesion no se arranca nada al abrir"
        assert "demo__conectar" in _offered_names(home)
        assert "demo__eco" not in _offered_names(home)


async def test_refreshing_the_placeholder_writes_the_grant_with_its_fingerprint(
    tmp_path: Path,
) -> None:
    factory = _FakeMcpFactory()
    confirmer = _ConfirmerMcpFake()
    with _open_mcp(tmp_path, MCP_DEMO, factory=factory, mcp_confirmer=confirmer) as services:
        home = _ToolProvider(tool_name="demo__conectar", arguments="{}")
        services.use_catalog(ProviderCatalog({"casa": home}))
        await services.start_mcp()
        conv = services.create_conversation("c")

        await _turn(services, conv, "conecta el servidor", provider_id="casa")

        assert confirmer.questions == 1
        assert confirmer.requests[0].tools == (_ECHO,)
        assert confirmer.requests[0].resolved_command == factory.last.resolved_command

        data = read_toml(services.config_path)
        assert data["mcp_concedido"] == [{"id": "demo", "fingerprint": DEMO_FINGERPRINT}]

        results = [p for p in services.history(conv)[-1].content if isinstance(p, ToolResultPart)]
        assert "demo__eco" in results[0].content

        rows = services.mcp_action_rows()
        assert len(rows) == 1
        assert rows[0]["herramienta"] == "conectar"
        assert rows[0]["resultado"] == "recordado"


async def test_deny_and_remember_at_launch_writes_the_denial_to_toml(
    tmp_path: Path,
) -> None:
    factory = _FakeMcpFactory()
    confirmer = _ConfirmerMcpFake(McpPermissionDecision.DENY, remember_denial=True)
    with _open_mcp(tmp_path, MCP_DEMO, factory=factory, mcp_confirmer=confirmer) as services:
        home = _ToolProvider(tool_name="demo__conectar", arguments="{}")
        services.use_catalog(ProviderCatalog({"casa": home}))
        await services.start_mcp()
        conv = services.create_conversation("c")

        await _turn(services, conv, "conecta el servidor", provider_id="casa")

        data = read_toml(services.config_path)
        assert data["mcp_denegado"] == [{"id": "demo"}]
        assert "mcp_concedido" not in data
        assert services.mcp_action_rows()[0]["resultado"] == "denegado"


async def test_an_expired_grant_is_substituted_and_not_duplicated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, ...]] = []
    real_retire = services_module.retire_mcp_grant
    real_grant = services_module.add_mcp_grant

    def spy_retire(path: Path, id_: str) -> None:
        calls.append(("retirar", id_))
        real_retire(path, id_)

    def spy_grant(path: Path, id_: str, tools_fingerprint: str) -> None:
        calls.append(("conceder", id_, tools_fingerprint))
        real_grant(path, id_, tools_fingerprint)

    monkeypatch.setattr(services_module, "retire_mcp_grant", spy_retire)
    monkeypatch.setattr(services_module, "add_mcp_grant", spy_grant)

    old_fingerprint = "sha256:" + "0" * 64
    factory = _FakeMcpFactory()
    confirmer = _ConfirmerMcpFake()
    toml = _granted(MCP_DEMO, tools_fingerprint=old_fingerprint)
    with _open_mcp(tmp_path, toml, factory=factory, mcp_confirmer=confirmer) as services:
        home = _ToolProvider(tool_name="demo__eco", arguments=json.dumps({"texto": "hola"}))
        services.use_catalog(ProviderCatalog({"casa": home}))
        await services.start_mcp()
        conv = services.create_conversation("c")

        await _turn(services, conv, "usa la herramienta", provider_id="casa")

        assert confirmer.questions == 1
        assert old_fingerprint in confirmer.requests[0].diff
        assert DEMO_FINGERPRINT in confirmer.requests[0].diff

        data = read_toml(services.config_path)
        assert data["mcp_concedido"] == [{"id": "demo", "fingerprint": DEMO_FINGERPRINT}]
        assert calls == [("retirar", "demo"), ("conceder", "demo", DEMO_FINGERPRINT)]


async def test_the_approved_premiere_holds_the_toolset_in_its_own_wiring(
    tmp_path: Path,
) -> None:
    factory = _FakeMcpFactory()
    confirmer = _ConfirmerMcpFake()
    with _open_mcp(tmp_path, MCP_DEMO, factory=factory, mcp_confirmer=confirmer) as services:
        home = _ToolProvider(tool_name="demo__conectar", arguments="{}")
        services.use_catalog(ProviderCatalog({"casa": home}))
        await services.start_mcp()
        conv = services.create_conversation("c")
        await _turn(services, conv, "conecta el servidor", provider_id="casa")
        assert "demo__conectar" in _registry_names(services)

        await services.start_mcp()

        assert "demo__eco" in _registry_names(services)
        assert "demo__conectar" not in _registry_names(services)
        assert factory.last.listings == 1, "el toolset ya se conocia: no se vuelve a listar"


async def test_denied_debut_does_not_save_any_toolset(tmp_path: Path) -> None:
    factory = _FakeMcpFactory()
    confirmer = _ConfirmerMcpFake(McpPermissionDecision.DENY)
    with _open_mcp(tmp_path, MCP_DEMO, factory=factory, mcp_confirmer=confirmer) as services:
        home = _ToolProvider(tool_name="demo__conectar", arguments="{}")
        services.use_catalog(ProviderCatalog({"casa": home}))
        await services.start_mcp()
        conv = services.create_conversation("c")
        await _turn(services, conv, "conecta el servidor", provider_id="casa")

        await services.start_mcp()

        assert "demo__eco" not in _registry_names(services)
        assert "demo__conectar" in _registry_names(services)


async def test_starting_mcp_twice_does_not_list_again(tmp_path: Path) -> None:
    factory = _FakeMcpFactory()
    with _open_mcp(tmp_path, _granted(MCP_DEMO), factory=factory) as services:
        services.use_catalog(ProviderCatalog({"casa": FakeProvider(name="casa")}))

        await services.start_mcp()
        await services.start_mcp()

        assert factory.last.listings == 1


async def test_after_server_refreshed_starts_provides_its_tools(
    tmp_path: Path,
) -> None:
    factory = _FakeMcpFactory()
    confirmer = _ConfirmerMcpFake()
    with _open_mcp(tmp_path, MCP_DEMO, factory=factory, mcp_confirmer=confirmer) as services:
        home = _ToolProvider(tool_name="demo__conectar", arguments="{}")
        services.use_catalog(ProviderCatalog({"casa": home}))
        await services.start_mcp()
        conv = services.create_conversation("c")
        await _turn(services, conv, "conecta el servidor", provider_id="casa")

        services.reload()
        another = FakeProvider(name="casa", deltas=["ya esta"])
        services.use_catalog(ProviderCatalog({"casa": another}))
        await services.start_mcp()
        await _turn(services, conv, "y ahora usala", provider_id="casa")

        assert "demo__eco" in _offered_names(another)
        assert "demo__conectar" not in _offered_names(another)
        assert confirmer.questions == 1


async def test_a_denied_server_in_toml_never_even_constructs(
    tmp_path: Path,
) -> None:
    factory = _FakeMcpFactory()
    toml = MCP_DEMO + '\n[[mcp_denegado]]\nid = "demo"\n'
    with _open_mcp(tmp_path, toml, factory=factory) as services:
        home = FakeProvider(name="casa", deltas=["nada"])
        services.use_catalog(ProviderCatalog({"casa": home}))
        await services.start_mcp()
        conv = services.create_conversation("c")

        await _turn(services, conv, "hola", provider_id="casa")

        assert factory.ids == []
        assert not [n for n in _offered_names(home) if n.startswith("demo__")]


async def test_an_disabled_server_does_not_appear_anywhere(tmp_path: Path) -> None:
    factory = _FakeMcpFactory()
    toml = _granted(MCP_DEMO).replace('args    = ["--servir"]', 'args    = ["--servir"]\ndesactivado = true')
    with _open_mcp(tmp_path, toml, factory=factory) as services:
        home = FakeProvider(name="casa", deltas=["nada"])
        services.use_catalog(ProviderCatalog({"casa": home}))
        await services.start_mcp()
        conv = services.create_conversation("c")

        await _turn(services, conv, "hola", provider_id="casa")

        assert factory.ids == []
        assert not [n for n in _offered_names(home) if n.startswith("demo__")]


async def test_reload_closes_old_clients_before_building_new_ones(
    tmp_path: Path,
) -> None:
    factory = _FakeMcpFactory()
    with _open_mcp(tmp_path, _granted(MCP_DEMO), factory=factory) as services:
        services.use_catalog(ProviderCatalog({"casa": FakeProvider(name="casa")}))
        await services.start_mcp()
        old = factory.last
        assert old.listings == 1

        services.reload()
        await services.start_mcp()

        assert old.closings == 1
        assert factory.last is not old
        assert factory.last.listings == 1


async def test_close_mcp_shuts_down_all_clients(tmp_path: Path) -> None:
    factory = _FakeMcpFactory()
    with _open_mcp(tmp_path, _granted(MCP_DEMO), factory=factory) as services:
        services.use_catalog(ProviderCatalog({"casa": FakeProvider(name="casa")}))
        await services.start_mcp()

        await services.close_mcp()

        assert all(client.closings == 1 for client in factory.all_items)


async def test_close_mcp_stops_distributing_before_closing_nothing(tmp_path: Path) -> None:
    factory = _FakeMcpFactory()
    with _open_mcp(tmp_path, _granted(MCP_DEMO), factory=factory) as services:
        services.use_catalog(ProviderCatalog({"casa": FakeProvider(name="casa")}))
        await services.start_mcp()
        assert "demo__eco" in _registry_names(services)

        photos: list[list[str]] = []
        for client in factory.all_items:
            client.on_close = lambda: photos.append(_registry_names(services))

        await services.close_mcp()

        assert photos, "alguien tenia que cerrarse"
        assert all(not [n for n in photo if n.startswith("demo__")] for photo in photos)


async def test_a_server_that_does_not_start_does_not_prevent_opening_and_the_notice_mentions_it(
    tmp_path: Path,
) -> None:
    factory = _FakeMcpFactory(failure="no se pudo arrancar demo: el ejecutable no existe")
    with _open_mcp(tmp_path, _granted(MCP_DEMO), factory=factory) as services:
        home = FakeProvider(name="casa", deltas=["nada"])
        services.use_catalog(ProviderCatalog({"casa": home}))
        await services.start_mcp()
        conv = services.create_conversation("c")

        await _turn(services, conv, "hola", provider_id="casa")

        assert services.problem is None
        assert any("demo" in notice for notice in services.mcp_notices)
        assert "demo__conectar" in _offered_names(home)


class _FakeWiring:
    def __init__(self, *, launches: bool = False) -> None:
        self.launches = launches
        self.closed = False

    async def close(self) -> None:
        if self.launches:
            raise asyncio.CancelledError()
        self.closed = True


async def test_close_retired_cancelled_halfway_does_not_lose_pending(
    tmp_path: Path,
) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    with Services.open_(tmp_path / "t.db", config) as services:
        first = _FakeWiring(launches=True)
        second = _FakeWiring()
        services._retired_mcp = [first, second]  # type: ignore[list-item]

        with pytest.raises(asyncio.CancelledError):
            await services._close_retired()

        assert services._retired_mcp == [second]
        assert second.closed is False

        await services._close_retired()
        assert services._retired_mcp == []
        assert second.closed is True


async def test_two_concurrent_mcp_starts_on_same_wiring_are_serialized(
    tmp_path: Path,
) -> None:
    factory = _FakeMcpFactory()
    with _open_mcp(tmp_path, _granted(MCP_DEMO), factory=factory) as services:
        services.use_catalog(ProviderCatalog({"casa": FakeProvider(name="casa")}))
        client = factory.last

        slowly = asyncio.Event()
        original_list = client.list_

        async def slow_list() -> tuple[McpTool, ...]:
            await slowly.wait()
            return await original_list()

        client.list_ = slow_list  # type: ignore[method-assign]

        task_a = asyncio.ensure_future(services.start_mcp())
        await asyncio.sleep(0)
        task_b = asyncio.ensure_future(services.start_mcp())
        await asyncio.sleep(0)

        slowly.set()
        await task_a
        await task_b

        assert client.listings == 1


async def test_late_start_mcp_after_reload_does_not_trigger_current_notices(
    tmp_path: Path,
) -> None:
    factory = _FakeMcpFactory()
    with _open_mcp(tmp_path, _granted(MCP_DEMO), factory=factory) as services:
        services.use_catalog(ProviderCatalog({"casa": FakeProvider(name="casa")}))
        old_client = factory.last

        is_blocked = asyncio.Event()
        let_fail = asyncio.Event()

        async def list_old_slow_and_fails() -> tuple[McpTool, ...]:
            is_blocked.set()
            await let_fail.wait()
            raise McpClientError("simulado: el viejo ya no deberia importar")

        old_client.list_ = list_old_slow_and_fails  # type: ignore[method-assign]

        old_task = asyncio.ensure_future(services.start_mcp())
        await is_blocked.wait()

        services.reload()
        new_client = factory.last
        assert new_client is not old_client

        new_task = asyncio.ensure_future(services.start_mcp())
        await asyncio.sleep(0)

        let_fail.set()
        await old_task
        await new_task

        assert services.mcp_notices == ()
        assert new_client.listings >= 1


async def test_late_start_mcp_does_not_arm_twice_or_trigger_key_notice_instantly(
    tmp_path: Path,
) -> None:
    factory = _FakeMcpFactory()
    with _open_mcp(tmp_path, _granted(MCP_DEMO), factory=factory) as services:
        services.use_catalog(ProviderCatalog({"casa": FakeProvider(name="casa")}))
        old_wiring = services._mcp
        old_client = factory.last
        assert old_wiring is not None
        old_wiring.pending_arming = True

        arm_calls = 0
        arm_original = services._arm

        def arm_spy() -> None:
            nonlocal arm_calls
            arm_calls += 1
            arm_original()

        services._arm = arm_spy  # type: ignore[method-assign]

        old_blocked = asyncio.Event()
        let_fail = asyncio.Event()

        async def list_old_slow_and_fails() -> tuple[McpTool, ...]:
            old_blocked.set()
            await let_fail.wait()
            raise McpClientError("simulado: el viejo ya no deberia importar")

        old_client.list_ = list_old_slow_and_fails  # type: ignore[method-assign]

        old_task = asyncio.ensure_future(services.start_mcp())
        await old_blocked.wait()

        services.reload()
        new_client = factory.last
        assert new_client is not old_client
        arm_calls_after_reload = arm_calls

        new_blocked = asyncio.Event()
        leave_new = asyncio.Event()
        new_original_list = new_client.list_

        async def new_slow_list() -> tuple[McpTool, ...]:
            new_blocked.set()
            await leave_new.wait()
            return await new_original_list()

        new_client.list_ = new_slow_list  # type: ignore[method-assign]

        new_task = asyncio.ensure_future(services.start_mcp())
        await asyncio.sleep(0)

        let_fail.set()
        await old_task

        assert services.mcp_notices == ()
        assert arm_calls == arm_calls_after_reload

        await new_blocked.wait()
        leave_new.set()
        await new_task

        assert services.mcp_notices == ()
        assert new_client.listings >= 1


def test_mcp_notices_shows_credential_notices_from_toml(tmp_path: Path) -> None:
    toml = MCP_DEMO + '\n[mcp.env]\nAPI_TOKEN = "no-me-guardes-aqui"\n'
    with _open_mcp(tmp_path, toml, factory=_FakeMcpFactory()) as services:
        assert any("API_TOKEN" in notice for notice in services.mcp_notices)


def test_an_invalid_mcp_exits_via_the_same_error_path(tmp_path: Path) -> None:
    toml = ONLY_LOCAL + '\n[[mcp]]\nid = "1mal"\ncommand = "x"\n'
    with _open_mcp(tmp_path, toml) as services:
        assert services.problem is not None
        assert "1mal" in services.problem
        assert services.chat is None


async def test_remote_cannot_see_or_execute_mcp_tools(tmp_path: Path) -> None:
    factory = _FakeMcpFactory()
    with _open_mcp(tmp_path, _granted(MCP_DEMO), factory=factory) as services:
        cloud = _ToolProvider(
            tool_name="demo__eco",
            arguments=json.dumps({"texto": "hola"}),
            name="nube",
            is_remote=True,
        )
        services.use_catalog(ProviderCatalog({"nube": cloud}))
        await services.start_mcp()
        conv = services.create_conversation("c")

        await _turn(services, conv, "usala a ciegas", provider_id="nube")

        assert "demo__eco" not in _offered_names(cloud.first_one)
        assert factory.last.calls == []
        assert services.mcp_action_rows() == []
        results = [p for p in services.history(conv)[-1].content if isinstance(p, ToolResultPart)]
        assert "desconocida" in results[0].content


_MODULES_SCRIPT = (
    "import sys\n"
    "from pathlib import Path\n"
    "from proyecto_y.app.services import Services\n"
    "services = Services.open_(Path(sys.argv[1]), Path(sys.argv[2]))\n"
    "services.close()\n"
    "print('proyecto_y.mcp.client' in sys.modules, 'mcp' in sys.modules)\n"
)


def _modules_after_opening(tmp_path: Path, toml: str) -> list[str]:
    config = tmp_path / "proveedores.toml"
    config.write_text(toml, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-c", _MODULES_SCRIPT, str(tmp_path / "t.db"), str(config)],
        capture_output=True,
        text=True,
        check=False,
        timeout=DEADLINE_SUBPROCESS,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout.split()


def test_without_mcp_in_toml_imports_nothing_from_mcp(tmp_path: Path) -> None:
    assert _modules_after_opening(tmp_path, ONLY_LOCAL) == ["False", "False"]


def test_with_an_mcp_in_the_toml_the_facade_enters_but_still_not_the_sdk(tmp_path: Path) -> None:
    assert _modules_after_opening(tmp_path, MCP_DEMO) == ["True", "False"]


def _open_with_voice(tmp_path: Path, factory: FakeFactory, toml: str = WITH_VOICE) -> Services:
    config = tmp_path / "proveedores.toml"
    config.write_text(toml, encoding="utf-8")
    return Services.open_(tmp_path / "t.db", config, engine_factory=factory)


@contextlib.asynccontextmanager
async def _voice(tmp_path: Path, factory: FakeFactory, toml: str = WITH_VOICE) -> AsyncIterator[Services]:
    services = _open_with_voice(tmp_path, factory, toml)
    try:
        await services.start_voice()
        yield services
    finally:
        await services.close_voice()
        services.close()


def test_without_voice_in_the_toml_voice_is_shutdown_with_reason(tmp_path: Path) -> None:
    with _open(tmp_path, ONLY_LOCAL) as services:
        available, reason = services.voice_available
        assert available is False
        assert "Configura [voz]" in reason
        assert services.voice_config.active is False
        assert services.voice_missing == ()
        assert services.voice_notices == ()
        assert services.voice is None


def test_a_mispronounced_voice_section_is_a_problem_not_a_crash(tmp_path: Path) -> None:
    with _open(tmp_path, BROKEN_VOICE) as services:
        assert services.problem is not None
        assert "[voz] stt" in services.problem
        assert services.chat is None
        assert services.voice_config.active is False
        assert services.voice_available[0] is False


async def test_start_voice_builds_doubles_in_its_executors(tmp_path: Path, without_missing_files: None) -> None:
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())

    async with _voice(tmp_path, factory) as services:
        assert services.voice_available == (True, "")
        assert services.voice_config.active is True
        assert services.voice is not None
        assert services.voice.stt is factory.stt_fake
        assert services.voice.tts is factory.fake_tts
        assert services.voice_notices == ()
        assert factory.threads["stt"].startswith("voz-oir")
        assert factory.threads["tts"].startswith("voz-hablar")
        _name, config, path, root = factory.calls[0]
        assert config.active is True
        assert path == services.config_path
        assert root == tmp_path / "modelos"

    assert factory.stt_fake is not None and factory.stt_fake.closings == 1
    assert factory.fake_tts is not None and factory.fake_tts.closings == 1


async def test_starting_voice_twice_does_not_reconstruct_anything(tmp_path: Path, without_missing_files: None) -> None:
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())

    async with _voice(tmp_path, factory) as services:
        await services.start_voice()
        assert [tool_name for tool_name, *_ in factory.calls] == ["stt", "tts"]


def test_before_starting_voice_it_is_not_available_yet(tmp_path: Path, without_missing_files: None) -> None:
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())
    with _open_with_voice(tmp_path, factory) as services:
        available, reason = services.voice_available
        assert available is False
        assert "arrancando" in reason
        assert factory.calls == []


async def test_with_missing_files_no_engine_is_built(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROYECTO_Y_MODELOS_VOZ", str(tmp_path / "modelos"))
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())

    async with _voice(tmp_path, factory) as services:
        available, reason = services.voice_available
        assert available is False
        assert reason == "faltan modelos: whisper:small, piper:es_ES-davefx-medium"
        assert {file.engine for file in services.voice_missing} == {
            "whisper:small",
            "piper:es_ES-davefx-medium",
        }
        assert factory.calls == []
        assert services.voice is not None and services.voice.stt is None


async def test_an_engine_that_does_not_start_is_notice_and_the_other_continues(
    tmp_path: Path, without_missing_files: None
) -> None:
    factory = FakeFactory(
        stt_failure=EngineUnavailable("instala proyecto_y[voz]: falta faster_whisper"),
        tts=FakeTtsEngine(),
    )

    async with _voice(tmp_path, factory) as services:
        available, reason = services.voice_available
        assert available is False
        assert reason == "instala proyecto_y[voz]: falta faster_whisper"
        assert services.voice is not None
        assert services.voice.stt is None
        assert services.voice.tts is factory.fake_tts
        assert len(services.voice_notices) == 1
        assert "faster_whisper" in services.voice_notices[0]


async def test_a_speaking_engine_fallen_does_not_shut_down_voice(tmp_path: Path, without_missing_files: None) -> None:
    factory = FakeFactory(stt=FakeSttEngine(), tts_failure=RuntimeError("winrt se cayo"))

    async with _voice(tmp_path, factory) as services:
        assert services.voice_available == (True, "")
        assert services.voice is not None and services.voice.tts is None
        assert len(services.voice_notices) == 1
        assert "RuntimeError: winrt se cayo" in services.voice_notices[0]


async def test_transcribe_local_returns_text_and_leaves_no_trace(tmp_path: Path, without_missing_files: None) -> None:
    stt = FakeSttEngine(text="hola")
    factory = FakeFactory(stt=stt, tts=FakeTtsEngine())

    async with _voice(tmp_path, factory) as services:
        conv = services.create_conversation("c")
        transcription, done_item = await services.transcribe(conv, audio(1.0))

        assert transcription.text == "hola"
        assert transcription.duration_s == 1.0
        assert done_item is None
        assert len(stt.audios) == 1
        assert services.boundary_rows() == []
        assert services.spending(conv) == 0.0


async def test_transcribe_remote_leaves_audio_spending_voice_done_row(
    tmp_path: Path, without_missing_files: None
) -> None:
    stt = FakeSttEngine(text="hola", is_remote=True, cost=0.001, identifier="openai-stt:x")
    factory = FakeFactory(stt=stt, tts=FakeTtsEngine())

    async with _voice(tmp_path, factory) as services:
        conv = services.create_conversation("c")
        transcription, done_item = await services.transcribe(conv, audio(4.2))

        assert transcription.text == "hola"
        assert done_item == VoiceDone("openai", "transcribir", 4.2, 0, 0.001)
        rows = services.boundary_rows()
        assert len(rows) == 1
        assert rows[0]["conv_id"] == conv
        assert rows[0]["destino"] == "openai"
        assert rows[0]["disparador"] == "voz:transcribir"
        assert rows[0]["marcas"] == "audio"
        assert rows[0]["decision"] == "enviado"
        assert rows[0]["extracto"] == "🎤 4,2 s"
        assert services.spending(conv) == pytest.approx(0.001)
        row = services._conn.execute(
            "SELECT proveedor, modelo, tokens_entrada, tokens_salida, resumen FROM salidas_externas"
        ).fetchall()
        assert [tuple(f) for f in row] == [("openai", "openai-stt:x", 0, 0, "🎤 4,2 s")]


async def test_transcribe_remote_that_fails_leaves_row_and_relaunches_with_done(
    tmp_path: Path, without_missing_files: None
) -> None:
    stt = FakeSttEngine(is_remote=True, error="sin red")
    factory = FakeFactory(stt=stt, tts=FakeTtsEngine())

    async with _voice(tmp_path, factory) as services:
        conv = services.create_conversation("c")
        with pytest.raises(TranscriptionFailed) as captured:
            await services.transcribe(conv, audio(2.0))

        assert captured.value.reason == "sin red"
        assert captured.value.done_item == VoiceDone("openai", "transcribir", 2.0, 0, None, reason="sin red")
        assert isinstance(captured.value, VoiceError)
        assert len(services.boundary_rows()) == 1
        assert services.spending(conv) == 0.0


async def test_local_engine_failure_restart_without_done(tmp_path: Path, without_missing_files: None) -> None:
    factory = FakeFactory(stt=FakeSttEngine(error="Whisper: kaputt"), tts=FakeTtsEngine())

    async with _voice(tmp_path, factory) as services:
        conv = services.create_conversation("c")
        with pytest.raises(VoiceError) as captured:
            await services.transcribe(conv, audio(1.0))

        assert captured.value.reason == "Whisper: kaputt"
        assert not isinstance(captured.value, TranscriptionFailed)
        assert services.boundary_rows() == []


@pytest.mark.parametrize("clip", [audio(1.0, level=0), Audio(pcm=b""), audio(1.0, level=50)])
async def test_silence_does_not_reach_the_engine_or_leave_a_row(
    tmp_path: Path, without_missing_files: None, clip: Audio
) -> None:
    stt = FakeSttEngine(is_remote=True, cost=0.001)
    factory = FakeFactory(stt=stt, tts=FakeTtsEngine())

    async with _voice(tmp_path, factory) as services:
        conv = services.create_conversation("c")
        transcription, done_item = await services.transcribe(conv, clip)

        assert transcription.text == ""
        assert transcription.duration_s == clip.duration_s
        assert done_item is None
        assert stt.audios == []
        assert services.boundary_rows() == []
        assert services.spending(conv) == 0.0


async def test_transcribe_without_voice_is_voice_error_with_reason(tmp_path: Path) -> None:
    with _open(tmp_path, ONLY_LOCAL) as services:
        conv = services.create_conversation("c")
        with pytest.raises(VoiceError) as captured:
            await services.transcribe(conv, audio(1.0))
        assert "Configura [voz]" in captured.value.reason


async def test_transcribe_without_possible_conversation_does_not_extract_audio(
    tmp_path: Path, without_missing_files: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("proyecto_y.providers.catalog.get_api_key", lambda _: None)
    stt = FakeSttEngine(is_remote=True)
    factory = FakeFactory(stt=stt, tts=FakeTtsEngine())

    async with _voice(tmp_path, factory, toml=ONLY_REMOTE + "\n[voz]\n") as services:
        assert services.chat is None
        assert services.voice_available == (True, "")
        with pytest.raises(VoiceError):
            await services.transcribe(1, audio(1.0))
        assert stt.audios == []


async def test_register_spending_speak_notes_row_and_denied_no(tmp_path: Path, without_missing_files: None) -> None:
    tts = FakeTtsEngine(is_remote=True, identifier="openai-tts:nuevo")
    factory = FakeFactory(stt=FakeSttEngine(), tts=tts)

    async with _voice(tmp_path, factory) as services:
        conv = services.create_conversation("c")
        services.record_speech_spending(conv, VoiceDone("openai", "hablar", 1.5, 40, 0.0006), model="openai-tts:viejo")
        services.record_speech_spending(
            conv,
            VoiceDone("openai", "hablar", 0.0, 40, None, denied=True),
            model="openai-tts:viejo",
        )

        assert services.spending(conv) == pytest.approx(0.0006)
        row = services._conn.execute(
            "SELECT proveedor, modelo, tokens_entrada, tokens_salida, resumen FROM salidas_externas"
        ).fetchall()
        assert [tuple(f) for f in row] == [("openai", "openai-tts:viejo", 0, 0, "🔊 40 caracteres")]


async def test_cross_text_delegates_to_the_current_door(tmp_path: Path, without_missing_files: None) -> None:
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine(is_remote=True))

    async with _voice(tmp_path, factory) as services:
        conv = services.create_conversation("c")
        before = services.gate
        assert before is not None
        services.reload()
        await services.start_voice()
        assert services.gate is not before

        left = await services.cross_text(
            "hola", conv_id=conv, destination="openai", trigger="voz:hablar", cancel=CancelToken()
        )

        assert left is True
        rows = services.boundary_rows()
        assert len(rows) == 1
        assert rows[0]["disparador"] == "voz:hablar"
        assert rows[0]["destino"] == "openai"


async def test_no_door_to_cross_text_does_not_allow_exit(tmp_path: Path) -> None:
    with _open(tmp_path, None) as services:
        assert services.gate is None
        left = await services.cross_text(
            "hola", conv_id=1, destination="openai", trigger="voz:hablar", cancel=CancelToken()
        )
        assert left is False


async def test_reload_rearms_voice_and_closes_previous_engines(tmp_path: Path, without_missing_files: None) -> None:
    stt_old, old_tts = FakeSttEngine(), FakeTtsEngine()
    factory = FakeFactory(stt=stt_old, tts=old_tts)

    async with _voice(tmp_path, factory) as services:
        old = services.voice
        assert old is not None
        old_executor = old.speak_executor
        factory.stt_fake, factory.fake_tts = FakeSttEngine(text="nuevo"), FakeTtsEngine()

        services.reload()
        assert services.voice is not old
        assert services.voice_available[0] is False
        await services.start_voice()

        assert services.voice_available == (True, "")
        assert services.voice is not None
        assert services.voice.stt is factory.stt_fake
        assert stt_old.closings == 1
        assert old_tts.closings == 1
        with pytest.raises(RuntimeError):
            old_executor.submit(lambda: None)
        conv = services.create_conversation("c")
        transcription, _ = await services.transcribe(conv, audio(1.0))
        assert transcription.text == "nuevo"


async def test_a_toml_that_breaks_shuts_down_voice_and_retires_engines(
    tmp_path: Path, without_missing_files: None
) -> None:
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())

    async with _voice(tmp_path, factory) as services:
        services.config_path.write_text("[[proveedor]\nroto", encoding="utf-8")
        services.reload()
        await services.start_voice()

        assert services.problem is not None
        assert services.voice is None
        assert services.voice_config.active is False
        assert services.voice_available[0] is False
        assert factory.stt_fake is not None and factory.stt_fake.closings == 1


async def test_a_mid_close_cancellation_leaves_threads_behind(tmp_path: Path, without_missing_files: None) -> None:
    slow = threading.Event()
    inside = threading.Event()

    class _SttSlowOnClose(FakeSttEngine):
        def close(self) -> None:
            inside.set()
            slow.wait(5.0)
            super().close()

    stt_old, old_tts = _SttSlowOnClose(), FakeTtsEngine()
    factory = FakeFactory(stt=stt_old, tts=old_tts)

    async with _voice(tmp_path, factory) as services:
        old = services.voice
        assert old is not None
        factory.stt_fake, factory.fake_tts = FakeSttEngine(), FakeTtsEngine()
        services.reload()
        task = asyncio.create_task(services.start_voice())
        await _until(inside.is_set, "el cierre del stt viejo no llego a su hilo", 5.0)
        assert not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        slow.set()
        assert old_tts.closings == 0

        await services.close_voice()

        assert stt_old.closings >= 1
        assert old_tts.closings == 1
        with pytest.raises(RuntimeError):
            old.speak_executor.submit(lambda: None)
        with pytest.raises(RuntimeError):
            old.listen_executor.submit(lambda: None)


async def test_start_voice_with_already_closed_voice_drains_retired_equally(
    tmp_path: Path, without_missing_files: None
) -> None:
    stt_old, old_tts = FakeSttEngine(), FakeTtsEngine()
    factory = FakeFactory(stt=stt_old, tts=old_tts)

    services = _open_with_voice(tmp_path, factory)
    try:
        await services.start_voice()
        old = services.voice
        assert old is not None
        factory.stt_fake, factory.fake_tts = FakeSttEngine(), FakeTtsEngine()
        services.reload()
        assert stt_old.closings == 0 and old_tts.closings == 0
        services._closed_voice = True

        await services.start_voice()

        assert stt_old.closings == 1
        assert old_tts.closings == 1
        with pytest.raises(RuntimeError):
            old.listen_executor.submit(lambda: None)
        with pytest.raises(RuntimeError):
            old.speak_executor.submit(lambda: None)
        assert factory.stt_fake.closings == 0
        assert services.voice_available[0] is False
    finally:
        await services.close_voice()
        services.close()


async def test_closing_voice_does_not_wait_for_a_stuck_transcription(
    tmp_path: Path, without_missing_files: None
) -> None:
    slow = threading.Event()
    lifebuoy = threading.Timer(5.0, slow.set)
    stt, tts = FakeSttEngine(slow=slow), FakeTtsEngine()
    factory = FakeFactory(stt=stt, tts=tts)
    services = _open_with_voice(tmp_path, factory)
    try:
        await services.start_voice()
        conv = services.create_conversation("c")
        task = asyncio.create_task(services.transcribe(conv, audio(1.0)))
        await _until(lambda: stt.audios != [], "el clip no llego al ejecutor de oir", 5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        lifebuoy.start()
        begins = time.monotonic()
        await services.close_voice()
        took = time.monotonic() - begins

        assert took < module_wiring.ENGINE_CLOSE_SECONDS * 2
        assert stt.closings == 0
        assert tts.closings == 1
        assert services.voice_notices == ("El motor de oír no soltó su hilo en 1,5 s; terminará por su cuenta",)
    finally:
        lifebuoy.cancel()
        slow.set()
        services.close()


async def test_removed_cables_close_simultaneously_and_not_in_row(tmp_path: Path, without_missing_files: None) -> None:
    slow = threading.Event()
    lifebuoy = threading.Timer(10.0, slow.set)
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())
    services = _open_with_voice(tmp_path, factory)
    retired_items = []
    try:
        await services.start_voice()
        for _ in range(3):
            wiring = build_voice(VoiceConfig(active=True))
            assert wiring is not None
            wiring.listen_executor.submit(slow.wait)
            retired_items.append(wiring)
        services._retired_voices.extend(retired_items)

        lifebuoy.start()
        begins = time.monotonic()
        await services.close_voice()
        took = time.monotonic() - begins

        assert took < module_wiring.ENGINE_CLOSE_SECONDS * 2
        assert took >= module_wiring.ENGINE_CLOSE_SECONDS * 0.9
        assert services.voice_notices.count("El motor de oír no soltó su hilo en 1,5 s; terminará por su cuenta") == 3
        assert services._retired_voices == []
    finally:
        lifebuoy.cancel()
        slow.set()
        for wiring in retired_items:
            wiring.listen_executor.shutdown(wait=False)
            wiring.speak_executor.shutdown(wait=False)
        services.close()


async def test_cancellation_between_two_engines_closes_orphan(tmp_path: Path, without_missing_files: None) -> None:
    slow = threading.Event()
    tts = FakeTtsEngine()
    factory = FakeFactory(stt=FakeSttEngine(), tts=tts, stt_slow=slow)
    services = _open_with_voice(tmp_path, factory)
    try:
        task = asyncio.create_task(services.start_voice())
        await _until(lambda: "stt" in factory.threads, "el motor de oir no empezo a cargar", 5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        await _until(lambda: tts.closings == 1, "el motor de hablar huerfano no se cerro", 5.0)
        assert services.voice is not None and services.voice.tts is None
    finally:
        slow.set()
        await services.close_voice()
        services.close()


async def test_closing_voice_does_not_wait_for_an_engine_half_built(
    tmp_path: Path, without_missing_files: None
) -> None:
    slow = threading.Event()
    lifebuoy = threading.Timer(5.0, slow.set)
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine(), stt_slow=slow)
    services = _open_with_voice(tmp_path, factory)
    try:
        task = asyncio.create_task(services.start_voice())
        await _until(lambda: "stt" in factory.threads, "el motor de oir no empezo a cargar", 5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert services.voice is not None and services.voice.stt is None

        lifebuoy.start()
        begins = time.monotonic()
        await services.close_voice()
        took = time.monotonic() - begins

        assert took < module_wiring.ENGINE_CLOSE_SECONDS * 2
        assert services.voice_notices == ("El motor de oír no soltó su hilo en 1,5 s; terminará por su cuenta",)
    finally:
        lifebuoy.cancel()
        slow.set()
        services.close()


async def test_cancellation_in_second_await_does_not_close_already_assigned_engine(
    tmp_path: Path, without_missing_files: None
) -> None:
    slow = threading.Event()
    stt = FakeSttEngine()
    factory = FakeFactory(stt=stt, tts=FakeTtsEngine(), slow_tts=slow)
    services = _open_with_voice(tmp_path, factory)
    try:
        task = asyncio.create_task(services.start_voice())
        await _until(
            lambda: services.voice is not None and services.voice.stt is stt,
            "el motor de oir no llego a asignarse",
            5.0,
        )
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        wiring = services.voice
        assert wiring is not None and wiring.stt is stt

        await asyncio.wrap_future(wiring.listen_executor.submit(lambda: None))

        assert stt.closings == 0
    finally:
        slow.set()
        await services.close_voice()
        services.close()


async def test_an_unexpected_start_voice_failure_does_not_leave_voice_permanently_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROYECTO_Y_MODELOS_VOZ", str(tmp_path / "modelos"))

    def _missing_broken(_config: object, _base: object) -> tuple[ModelFile, ...]:
        raise PermissionError(13, "acceso denegado")

    monkeypatch.setattr("proyecto_y.voice.models.missing", _missing_broken)
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())
    services = _open_with_voice(tmp_path, factory)
    try:
        await services.start_voice()

        available, reason = services.voice_available
        assert available is False
        assert reason == "PermissionError: [Errno 13] acceso denegado"
        assert services.voice_notices == (
            "El arranque de la voz falló de forma inesperada: PermissionError: [Errno 13] acceso denegado",
        )
        assert factory.calls == []
    finally:
        await services.close_voice()
        services.close()


async def test_closing_voice_is_terminal_and_a_subsequent_reload_resurrects_nothing(
    tmp_path: Path, without_missing_files: None
) -> None:
    before = threading.active_count()
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())
    services = _open_with_voice(tmp_path, factory)
    try:
        await services.start_voice()
        assert services.voice_available == (True, "")

        await services.close_voice()
        services.reload()
        await services.start_voice()

        assert services.voice is None
        assert services.voice_available == (False, services_module.CLOSED_VOICE)
        assert len(factory.calls) == 2
        assert threading.active_count() <= before
    finally:
        services.close()


async def test_download_voice_models_fetches_missing_and_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROYECTO_Y_MODELOS_VOZ", str(tmp_path / "modelos"))
    downloaded: list[tuple[tuple[ModelFile, ...], Path]] = []

    async def _download_fake(
        files: tuple[ModelFile, ...],
        base: Path,
        *,
        progress: Callable[[int, int], None],
        cancel: CancelToken,
    ) -> None:
        downloaded.append((files, base))
        progress(0, 10)
        progress(10, 10)
        monkeypatch.setattr("proyecto_y.voice.models.missing", lambda _config, _base: ())

    monkeypatch.setattr("proyecto_y.voice.models.download", _download_fake)
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())
    progresses: list[tuple[int, int]] = []

    async with _voice(tmp_path, factory) as services:
        were_missing = services.voice_missing
        assert were_missing
        assert factory.calls == []

        await services.download_voice_models(
            lambda done_items, total: progresses.append((done_items, total)), CancelToken()
        )

        assert downloaded == [(were_missing, tmp_path / "modelos")]
        assert progresses == [(0, 10), (10, 10)]
        assert services.voice_available == (True, "")
        assert services.voice_missing == ()
        assert len(factory.calls) == 2


async def test_download_without_missing_does_not_touch_network(
    tmp_path: Path, without_missing_files: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _should_not(*args: object, **kwargs: object) -> None:
        raise AssertionError("descargar() no se llama sin ficheros que falten")

    monkeypatch.setattr("proyecto_y.voice.models.download", _should_not)
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())

    async with _voice(tmp_path, factory) as services:
        await services.download_voice_models(lambda _h, _t: None, CancelToken())
        assert services.voice_available == (True, "")


async def test_available_reading_only_with_speaking_engine_built(tmp_path: Path, without_missing_files: None) -> None:
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())

    async with _voice(tmp_path, factory) as services:
        assert services.reading_available is True


async def test_no_speaking_engine_no_reading_even_if_voice_available(
    tmp_path: Path, without_missing_files: None
) -> None:
    factory = FakeFactory(stt=FakeSttEngine(), tts_failure=RuntimeError("winrt se cayo"))

    async with _voice(tmp_path, factory) as services:
        assert services.voice_available == (True, "")
        assert services.reading_available is False


def test_before_starting_voice_there_is_no_reading_either(tmp_path: Path, without_missing_files: None) -> None:
    factory = FakeFactory(stt=FakeSttEngine(), tts=FakeTtsEngine())
    with _open_with_voice(tmp_path, factory) as services:
        assert services.reading_available is False


def test_no_voice_in_toml_no_reading(tmp_path: Path) -> None:
    with _open(tmp_path, ONLY_LOCAL) as services:
        assert services.reading_available is False


def test_add_voice_notice_adds_to_notices(tmp_path: Path) -> None:
    with _open(tmp_path, WITH_VOICE) as services:
        services.add_voice_notice("el arranque de la voz fallo: boom")
        assert services.voice_notices == ("el arranque de la voz fallo: boom",)
        services.reload()
        assert services.voice_notices == ()


_VOICE_SCRIPT = (
    "import sys\n"
    "from pathlib import Path\n"
    "from proyecto_y.app.services import Services\n"
    "services = Services.open_(Path(sys.argv[1]), Path(sys.argv[2]))\n"
    "services.close()\n"
    "pesados = ('faster_whisper', 'piper', 'kokoro_onnx', 'onnxruntime')\n"
    "cargados = sorted(m for m in sys.modules if m in pesados or m.startswith('winrt'))\n"
    "print(services.voice_config.active, cargados)\n"
)


def _heavy_after_opening(tmp_path: Path, toml: str) -> str:
    config = tmp_path / "proveedores.toml"
    config.write_text(toml, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-c", _VOICE_SCRIPT, str(tmp_path / "t.db"), str(config)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout.strip()


def test_no_voice_in_toml_no_voice_library_imported(tmp_path: Path) -> None:
    assert _heavy_after_opening(tmp_path, ONLY_LOCAL) == "False []"


def test_with_voice_in_toml_not_even_after_starting_voice(tmp_path: Path) -> None:
    assert _heavy_after_opening(tmp_path, WITH_VOICE) == "True []"


_QT_SCRIPT = (
    "import sys\n"
    "from pathlib import Path\n"
    "from proyecto_y.app.services import Services\n"
    "services = Services.open_(Path(sys.argv[1]), Path(sys.argv[2]))\n"
    "services.close()\n"
    "print(any(m == 'PySide6' or m.startswith('PySide6.') for m in sys.modules))\n"
)


def test_opening_services_does_not_load_qt(tmp_path: Path) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-c", _QT_SCRIPT, str(tmp_path / "t.db"), str(config)],
        capture_output=True,
        text=True,
        check=False,
        timeout=DEADLINE_SUBPROCESS,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.split() == ["False"]


BASE_3D = datetime(2026, 9, 4, 12, 0, tzinfo=UTC)

DEADLINE_3D = 10.0


class _Clock:
    def __init__(self, moment: datetime = BASE_3D) -> None:
        self.moment = moment

    def __call__(self) -> datetime:
        return self.moment

    def advance(self, **how_much: float) -> None:
        self.moment += timedelta(**how_much)


class _BrokenNotifier:
    def __init__(self) -> None:
        self.last_error = "toast no mostrado: -2143420143"

    def notify(self, notice: Notice) -> None:
        raise RuntimeError("el toaster no responde")

    def retire(self, event_ident: int) -> None:
        return None

    def retire_conversation(self, conv_id: int) -> None:
        return None


def _seed(tmp_path: Path, *events: Event) -> list[int]:
    conn = open_db(tmp_path / "t.db")
    try:
        ConversationRepository(conn).create("origen")
        repo = EventsRepository(conn)
        return [repo.create(event) for event in events]
    finally:
        conn.close()


def _reminder(next_in: datetime, *, text: str = "tomar el jarabe") -> Event:
    return Event(
        id=None,
        conv_id=1,
        kind=EventType.REMINDER,
        trigger=ReminderTrigger(
            local_datetime=next_in.strftime("%Y-%m-%dT%H:%M"),
            zone="UTC",
            repetition=Repetition.ONE_TIME,
        ),
        text=text,
        state=EventState.ARMED,
        created_at=BASE_3D - timedelta(days=1),
        next_in=next_in,
        last_firing=None,
    )


def _watch(
    kind: EventType,
    trigger: FolderTrigger | UsbTrigger | EnergyTrigger,
    *,
    state: EventState = EventState.ARMED,
) -> Event:
    return Event(
        id=None,
        conv_id=1,
        kind=kind,
        trigger=trigger,
        text="",
        state=state,
        created_at=BASE_3D - timedelta(days=1),
        next_in=None,
        last_firing=None,
    )


def _open_events(
    tmp_path: Path,
    *,
    toml: str = ONLY_LOCAL,
    now: Callable[[], datetime] | None = None,
    notifier: object = None,
    firings: list[FiredEvent] | None = None,
    notices_state: Callable[[], str] = lambda: "acepta",
    active_window: Callable[[], bool] = lambda: False,
) -> Services:
    config = tmp_path / "proveedores.toml"
    if not config.exists():
        config.write_text(toml, encoding="utf-8")
    return Services.open_(
        tmp_path / "t.db",
        config,
        notifier=notifier,  # type: ignore[arg-type]
        notices_state=notices_state,
        active_window=active_window,
        on_fire=None if firings is None else firings.append,
        now=_Clock() if now is None else now,
    )


async def _until(condition: Callable[[], bool], message: str, deadline: float = DEADLINE_3D) -> None:
    boundary_limit = time.monotonic() + deadline
    while time.monotonic() < boundary_limit:
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError(message)


def _fasts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        services_module,
        "FolderWatcher",
        partial(FolderWatcher, window_s=0.2, stable_s=0.2, heartbeat_s=0.2),
    )


def _watch_threads() -> list[str]:
    return [h.name for h in threading.enumerate() if h.name.startswith("vigilante:")]


async def _synchronized(services: Services) -> None:
    await _until(lambda: not services._watch_tasks, "quedo una sincronizacion en vuelo")


def _live_watcher(services: Services) -> Callable[[], bool]:
    return lambda: any(watcher.alive for watcher in services._watchers.values())


def _firings(services: Services, event_ident: int) -> list[Firing]:
    return services._events.firings(event_ident)


async def test_starting_delivery_as_lost_what_expired_with_the_app_closed(
    tmp_path: Path,
) -> None:
    expired, future = _seed(
        tmp_path,
        _reminder(BASE_3D - timedelta(minutes=30), text="tomar el jarabe"),
        _reminder(BASE_3D + timedelta(hours=3), text="regar las plantas"),
    )
    notifier = MuteNotifier()
    firings: list[FiredEvent] = []
    with _open_events(tmp_path, notifier=notifier, firings=firings) as services:
        await services.start_events()
        await _until(lambda: bool(notifier.notified_items), "el vencido no llego a avisar")

        (notice,) = notifier.notified_items
        assert notice.event_ident == expired
        assert notice.title == "Recordatorio perdido"
        assert notice.body == "tomar el jarabe"
        assert [d.detail for d in _firings(services, expired)] == [firings[0].detail]
        assert firings[0].lost is True
        assert [f["estado"] for f in services.event_rows() if f["id"] == future] == ["armado"]

        await services.close_events()


async def test_starting_events_twice_does_not_leave_two_clocks(tmp_path: Path) -> None:
    _seed(tmp_path, _reminder(BASE_3D + timedelta(hours=3)))
    with _open_events(tmp_path, notifier=MuteNotifier()) as services:
        await services.start_events()
        await services.start_events()

        clocks = [t for t in asyncio.all_tasks() if t.get_name() == Scheduler.TASK_NAME]
        assert len(clocks) == 1

        await services.close_events()
        assert not services._scheduler.alive


async def test_close_events_are_terminal_and_a_late_startup_resurrects_nothing(
    tmp_path: Path,
) -> None:
    _seed(tmp_path, _reminder(BASE_3D + timedelta(hours=3)))
    with _open_events(tmp_path, notifier=MuteNotifier()) as services:
        await services.start_events()
        await services.close_events()
        await services.close_events()

        await services.start_events()

        assert not services._scheduler.alive
        assert services._watchers == {}


async def test_reload_does_not_recreate_deliverer_or_scheduler(tmp_path: Path) -> None:
    with _open_events(tmp_path, notifier=MuteNotifier()) as services:
        deliverer = services._deliverer
        scheduler = services._scheduler

        services.reload()

        assert services._deliverer is deliverer
        assert services._scheduler is scheduler


async def test_an_armed_folder_watch_truly_watches_and_stops_on_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "descargas"
    folder.mkdir()
    path = str(folder.resolve())
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    add_folder(config, path)
    _seed(tmp_path, _watch(EventType.FOLDER, FolderTrigger(path=path)))
    _fasts(monkeypatch)
    firings: list[FiredEvent] = []

    with _open_events(tmp_path, notifier=MuteNotifier(), firings=firings) as services:
        await services.start_events()
        (watcher,) = services._watchers.values()
        assert watcher.alive

        (folder / "factura.pdf").write_bytes(b"%PDF-1.7")
        await _until(lambda: bool(firings), "la carpeta no aviso del fichero nuevo")

        assert "factura.pdf" in firings[0].detail
        assert firings[0].kind == "carpeta"

        await services.close_events()

        assert not watcher.alive
        assert services._watchers == {}
    assert _watch_threads() == []


async def test_a_watch_without_permanent_grant_is_lost_and_does_not_open_any_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "ya_no_permitida"
    folder.mkdir()
    path = str(folder.resolve())
    [event_ident] = _seed(tmp_path, _watch(EventType.FOLDER, FolderTrigger(path=path)))
    _fasts(monkeypatch)

    with _open_events(tmp_path, notifier=MuteNotifier()) as services:
        await services.start_events()

        assert services._watchers == {}
        assert [f["estado"] for f in services.event_rows()] == ["perdido"]
        assert [d.detail for d in _firings(services, event_ident)] == [services_module.FOLDER_NOT_ALLOWED]
        await services.close_events()
    assert _watch_threads() == []


async def test_a_watch_whose_folder_no_longer_exists_is_lost_by_alerting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    add_folder(config, str(tmp_path.resolve()))
    path = str((tmp_path / "borrada").resolve())
    [event_ident] = _seed(tmp_path, _watch(EventType.FOLDER, FolderTrigger(path=path)))
    _fasts(monkeypatch)
    firings: list[FiredEvent] = []

    with _open_events(tmp_path, notifier=MuteNotifier(), firings=firings) as services:
        await services.start_events()
        await _until(lambda: bool(firings), "nadie aviso de la carpeta que no esta")

        assert "la carpeta ya no está" in firings[0].detail
        assert [f["estado"] for f in services.event_rows()] == ["perdido"]
        assert len(_firings(services, event_ident)) == 1
        await _until(lambda: services._watchers == {}, "el vigilante sigue apuntado")

        await services.close_events()
    assert _watch_threads() == []


async def test_without_usable_configuration_watchers_neither_arm_nor_get_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "descargas"
    folder.mkdir()
    config = tmp_path / "proveedores.toml"
    config.write_text(BROKEN_RULE, encoding="utf-8")
    _seed(
        tmp_path,
        _watch(EventType.FOLDER, FolderTrigger(path=str(folder.resolve()))),
    )
    _fasts(monkeypatch)

    with _open_events(tmp_path, notifier=MuteNotifier()) as services:
        await services.start_events()

        assert services._watchers == {}
        assert [f["estado"] for f in services.event_rows()] == ["armado"]
        assert services_module.NO_GUARDIAN_NOTICE in services.events_notices()

        await services.close_events()
    assert _watch_threads() == []


async def test_cancel_an_event_for_its_watcher_and_restart_starts_another(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "descargas"
    folder.mkdir()
    path = str(folder.resolve())
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    add_folder(config, path)
    [event_ident] = _seed(tmp_path, _watch(EventType.FOLDER, FolderTrigger(path=path)))
    _fasts(monkeypatch)

    with _open_events(tmp_path, notifier=MuteNotifier()) as services:
        await services.start_events()
        (first,) = services._watchers.values()

        assert services.cancel_event(event_ident) is True

        assert [f["estado"] for f in services.event_rows()] == ["cancelado"]
        await _until(lambda: not first.alive, "el vigilante cancelado sigue vivo")
        assert services._watchers == {}
        assert services.cancel_event(event_ident) is False
        assert services.reactivate_event(event_ident) is False

        services._events.change_state(event_ident, EventState.MUTED)
        assert services.reactivate_event(event_ident) is True

        await _until(_live_watcher(services), "no nacio el vigilante nuevo")
        (second,) = services._watchers.values()
        assert second is not first
        assert second.alive

        await services.close_events()
    assert _watch_threads() == []


def _toml_permissions(config: Path) -> PermissionsConfig:
    return permissions_config(read_toml(config))


class _DoubleWatcher:
    def __init__(
        self,
        path: str,
        on_event: Callable[[object], None],
        *,
        delay: float = 0.0,
        startup_ready: bool = True,
        **_rest: object,
    ) -> None:
        self.path = path
        self.on_event = on_event
        self.delay = delay
        self.startup_ready = startup_ready
        self.alive = False
        self.ready = False
        self.stopped = False
        self.startup_thread = ""

    def start_up(self) -> None:
        self.startup_thread = threading.current_thread().name
        time.sleep(self.delay)
        self.alive = True
        self.ready = self.startup_ready

    def stop(self, deadline_s: float = 2.0) -> None:
        self.stopped = True
        self.alive = False


def _doubles(monkeypatch: pytest.MonkeyPatch, **kwargs: object) -> None:
    monkeypatch.setattr(services_module, "FolderWatcher", partial(_DoubleWatcher, **kwargs))


def _with_grant(tmp_path: Path, tool_name: str = "descargas") -> tuple[Path, Path, str]:
    folder = tmp_path / tool_name
    folder.mkdir()
    path = str(folder.resolve())
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    add_folder(config, path)
    return config, folder, path


async def test_retire_half_session_grant_for_thread_and_loses_watch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, folder, path = _with_grant(tmp_path)
    [event_ident] = _seed(tmp_path, _watch(EventType.FOLDER, FolderTrigger(path=path)))
    _fasts(monkeypatch)
    firings: list[FiredEvent] = []

    with _open_events(tmp_path, notifier=MuteNotifier(), firings=firings) as services:
        await services.start_events()
        (watcher,) = services._watchers.values()
        assert watcher.alive

        config.write_text(ONLY_LOCAL, encoding="utf-8")
        services.reload()

        await _until(lambda: not watcher.alive, "el hilo siguio leyendo sin concesion")
        assert services._watchers == {}
        assert [f["estado"] for f in services.event_rows()] == ["perdido"]
        assert [d.detail for d in _firings(services, event_ident)] == [services_module.FOLDER_NOT_ALLOWED]

        (folder / "factura.pdf").write_bytes(b"%PDF-1.7")
        await asyncio.sleep(0.5)
        assert firings == []

        await services.close_events()
    assert _watch_threads() == []


async def test_without_guardian_threads_stop_and_rows_remain_armed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, _folder, path = _with_grant(tmp_path)
    good = config.read_text(encoding="utf-8")
    _seed(tmp_path, _watch(EventType.FOLDER, FolderTrigger(path=path)))
    _fasts(monkeypatch)

    with _open_events(tmp_path, notifier=MuteNotifier()) as services:
        await services.start_events()
        (first,) = services._watchers.values()

        config.write_text(BROKEN_RULE, encoding="utf-8")
        services.reload()

        await _until(lambda: not first.alive, "el hilo siguio leyendo sin Guardian")
        assert services._watchers == {}
        assert [f["estado"] for f in services.event_rows()] == ["armado"]
        assert services_module.NO_GUARDIAN_NOTICE in services.events_notices()

        config.write_text(good, encoding="utf-8")
        services.reload()

        await _until(_live_watcher(services), "arreglar el TOML no las devolvio")
        (second,) = services._watchers.values()
        assert second is not first
        assert second.alive

        await services.close_events()
    assert _watch_threads() == []


async def test_a_reload_that_preserves_the_grant_does_not_touch_the_watcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _config, _folder, path = _with_grant(tmp_path)
    _seed(tmp_path, _watch(EventType.FOLDER, FolderTrigger(path=path)))
    _fasts(monkeypatch)

    with _open_events(tmp_path, notifier=MuteNotifier()) as services:
        await services.start_events()
        (first,) = services._watchers.values()

        services.reload()
        await _synchronized(services)

        assert list(services._watchers.values()) == [first]
        assert first.alive

        await services.close_events()
    assert _watch_threads() == []


async def test_without_folder_watch_a_broken_toml_does_not_speak_of_folders(
    tmp_path: Path,
) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(BROKEN_RULE, encoding="utf-8")
    _seed(tmp_path, _watch(EventType.USB, UsbTrigger()))

    with _open_events(tmp_path, notifier=MuteNotifier()) as services:
        await services.start_events()

        assert services.events_notices() == ()
        assert services.problem is not None

        await services.close_events()


async def test_a_watcher_that_returns_without_being_ready_is_lost_instead_of_staying_ghost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _config, _folder, path = _with_grant(tmp_path)
    [event_ident] = _seed(tmp_path, _watch(EventType.FOLDER, FolderTrigger(path=path)))
    _doubles(monkeypatch, startup_ready=False)

    with _open_events(tmp_path, notifier=MuteNotifier()) as services:
        await services.start_events()

        assert services._watchers == {}
        assert [f["estado"] for f in services.event_rows()] == ["perdido"]
        assert [d.detail for d in _firings(services, event_ident)] == [services_module.DID_NOT_START_IN_TIME]

        await services.close_events()


async def test_arming_watches_does_not_freeze_the_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _config, _folder, path = _with_grant(tmp_path)
    _seed(tmp_path, _watch(EventType.FOLDER, FolderTrigger(path=path)))
    _doubles(monkeypatch, delay=1.0)
    order: list[str] = []

    with _open_events(tmp_path, notifier=MuteNotifier()) as services:
        startup = asyncio.ensure_future(services.start_events())

        async def quickly() -> None:
            await asyncio.sleep(0.05)
            order.append("el bucle respondio")

        await quickly()
        assert order == ["el bucle respondio"]
        assert not startup.done()

        await startup
        order.append("arranco la vigilancia")

        assert order == ["el bucle respondio", "arranco la vigilancia"]
        (watcher,) = services._watchers.values()
        assert watcher.startup_thread != threading.current_thread().name

        await services.close_events()


async def test_a_turn_that_watches_starts_the_thread_and_another_that_cancels_it_for(
    tmp_path: Path,
) -> None:
    config, _folder, path = _with_grant(tmp_path)
    permissions = _toml_permissions(config)
    watch = _ToolProvider(
        tool_name=WATCH_NAME,
        arguments=json.dumps({"tipo": "carpeta", "ruta": path}),
    )

    with _open_events(tmp_path, notifier=MuteNotifier()) as services:
        await services.start_events()
        services.use_catalog(ProviderCatalog({"casa": watch}), None, permissions)  # type: ignore[dict-item]
        await _synchronized(services)
        conv = services.create_conversation("c")

        await _turn(services, conv, "vigila mis descargas", provider_id="casa")

        [row] = services.event_rows()
        assert (row["tipo"], row["estado"]) == ("carpeta", "armado")
        await _until(
            lambda: _watch_threads() != [],
            "el turno creo la fila pero nadie arranco el hilo",
            deadline=2.0,
        )

        cancel = _ToolProvider(tool_name=CANCEL_NAME, arguments=json.dumps({"id": row["id"]}))
        services.use_catalog(ProviderCatalog({"casa": cancel}), None, permissions)  # type: ignore[dict-item]
        await _synchronized(services)

        await _turn(services, conv, "déjalo ya", provider_id="casa")

        assert [f["estado"] for f in services.event_rows()] == ["cancelado"]
        await _until(
            lambda: _watch_threads() == [],
            "el evento se cancelo y su hilo sigue leyendo",
            deadline=2.0,
        )

        await services.close_events()
    assert _watch_threads() == []


_SCRIPT_AFTER_CLOSE = (
    "import asyncio, gc, sys\n"
    "from pathlib import Path\n"
    "from proyecto_y.app.services import Services\n"
    "from proyecto_y.events.folders import FolderChange\n"
    "from proyecto_y.events.native import Resumed\n"
    "async def after_shutdown(services):\n"
    "    await services.start_events()\n"
    "    await services.close_events()\n"
    "    services.close()\n"
    "    services._enqueue_change(1, FolderChange('C:/x', ('a.txt',), 1))\n"
    "    await services.receive_native(Resumed())\n"
    "    print('tareas', len(services._change_tasks))\n"
    "services = Services.open_(Path(sys.argv[1]), Path(sys.argv[2]))\n"
    "loop = asyncio.new_event_loop()\n"
    "loop.run_until_complete(after_shutdown(services))\n"
    "loop.close()\n"
    "gc.collect()\n"
    "print('fin')\n"
)


def test_after_events_close_no_late_message_creates_task(tmp_path: Path) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT_AFTER_CLOSE, str(tmp_path / "t.db"), str(config)],
        capture_output=True,
        text=True,
        check=False,
        timeout=DEADLINE_SUBPROCESS,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.split() == ["tareas", "0", "fin"]
    assert "Task was destroyed" not in result.stderr
    assert "Task exception was never retrieved" not in result.stderr
    assert result.stderr == ""


async def test_close_leaves_events_closed_and_a_subsequent_startup_only_notifies(
    tmp_path: Path,
) -> None:
    _seed(tmp_path, _reminder(BASE_3D + timedelta(hours=3)))
    with _open_events(tmp_path, notifier=MuteNotifier()) as services:
        await services.start_events()
        assert services._scheduler.alive

        services.close()

        assert not services._scheduler.alive
        await services.start_events()

        assert not services._scheduler.alive
        assert services_module.STARTUP_AFTER_CLOSE_NOTICE in services.events_notices()


def test_a_single_change_is_counted_in_singular() -> None:
    one = FolderChange("C:/descargas", ("factura.pdf",), 1)
    two = FolderChange("C:/descargas", ("factura.pdf", "nota.txt"), 2)

    assert services_module.change_detail(one) == "1 cambio: factura.pdf"
    assert services_module.change_detail(two) == "2 cambios: factura.pdf, nota.txt"


def test_an_incomplete_change_may_not_be_finished_yet() -> None:
    halfway = FolderChange("C:/descargas", ("iso.img",), 1, is_finished=False)

    detail = services_module.change_detail(halfway)

    assert detail == f"1 cambio: iso.img{services_module.NOT_FINISHED}"
    assert services_module.change_detail(FolderChange("C:/descargas", ("iso.img",), 1)) == "1 cambio: iso.img", (
        "terminado por defecto: no se anyade nada"
    )


def test_wiring_hour_limit_is_same_as_watcher_limit() -> None:
    watcher = FolderWatcher("C:/descargas", lambda _change: None)

    assert watcher.per_hour_limit == services_module.NATIVES_PER_HOUR_LIMIT
    assert not watcher.alive


async def test_a_muted_folder_keeps_the_same_prose_as_a_usb_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _config, _folder, path = _with_grant(tmp_path)
    [event_ident] = _seed(tmp_path, _watch(EventType.FOLDER, FolderTrigger(path=path)))
    _doubles(monkeypatch)

    with _open_events(tmp_path, notifier=MuteNotifier()) as services:
        await services.start_events()

        services._enqueue_change(event_ident, FolderChange(path, (), 0, SILENCED_REASON))
        await _until(lambda: not services._change_tasks, "el cambio no se atendio")

        assert [f["estado"] for f in services.event_rows()] == ["silenciado"]
        assert [d.detail for d in _firings(services, event_ident)] == [services_module.SILENCED_BY_HOUR]
        await _until(lambda: not services._watchers, "el vigilante silenciado sigue apuntado")

        await services.close_events()


async def test_reactivate_forgets_previous_hour_fires(tmp_path: Path) -> None:
    clock = _Clock()
    [event_ident] = _seed(tmp_path, _watch(EventType.USB, UsbTrigger()))
    firings: list[FiredEvent] = []
    with _open_events(tmp_path, notifier=MuteNotifier(), firings=firings, now=clock) as services:
        for number in range(services_module.NATIVES_PER_HOUR_LIMIT + 1):
            await services.receive_native(VolumeChange(letter="E:", label=f"disco{number}", arrival=True, guid=""))
        assert [f["estado"] for f in services.event_rows()] == ["silenciado"]
        delivered_items = len(firings)

        assert services.reactivate_event(event_ident) is True
        await services.receive_native(VolumeChange(letter="E:", label="el de despues", arrival=True, guid=""))

        assert len(firings) == delivered_items + 1
        assert [f["estado"] for f in services.event_rows()] == ["armado"]


async def test_in_flight_change_not_delivered_if_user_already_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _config, _folder, path = _with_grant(tmp_path)
    [event_ident] = _seed(tmp_path, _watch(EventType.FOLDER, FolderTrigger(path=path)))
    _doubles(monkeypatch)
    firings: list[FiredEvent] = []

    with _open_events(tmp_path, notifier=MuteNotifier(), firings=firings) as services:
        await services.start_events()

        services._enqueue_change(event_ident, FolderChange(path, ("factura.pdf",), 1))
        assert services.cancel_event(event_ident) is True
        await _until(lambda: not services._change_tasks, "el cambio no se atendio")

        assert firings == []
        assert _firings(services, event_ident) == []
        assert [f["estado"] for f in services.event_rows()] == ["cancelado"]

        await services.close_events()


async def test_native_received_resumed_reconciles_clock(tmp_path: Path) -> None:
    [expired] = _seed(tmp_path, _reminder(BASE_3D - timedelta(minutes=30)))
    notifier = MuteNotifier()
    with _open_events(tmp_path, notifier=notifier) as services:
        await services.receive_native(Resumed())

        assert [a.title for a in notifier.notified_items] == ["Recordatorio perdido"]
        assert len(_firings(services, expired)) == 1


async def test_with_window_in_front_on_fire_exits_via_chat_and_signal_too(
    tmp_path: Path,
) -> None:
    [expired] = _seed(tmp_path, _reminder(BASE_3D - timedelta(minutes=30)))
    notifier = MuteNotifier()
    firings: list[FiredEvent] = []
    with _open_events(tmp_path, notifier=notifier, firings=firings, active_window=lambda: True) as services:
        await services.receive_native(Resumed())

        assert notifier.notified_items == []
        assert [d.delivered_as for d in _firings(services, expired)] == [DeliveredAs.CHAT]
        assert [d.event_id for d in firings] == [expired]


async def test_a_volume_arrives_at_all_usb_watchers_with_letter_and_label(
    tmp_path: Path,
) -> None:
    _seed(
        tmp_path,
        _watch(EventType.USB, UsbTrigger()),
        _watch(EventType.USB, UsbTrigger()),
    )
    firings: list[FiredEvent] = []
    with _open_events(tmp_path, notifier=MuteNotifier(), firings=firings) as services:
        await services.receive_native(VolumeChange(letter="E:", label="COPIAS", arrival=True, guid=""))
        await services.receive_native(VolumeChange(letter="E:", label="COPIAS", arrival=False, guid=""))

        assert len(firings) == 4
        assert all("E:" in d.detail and "COPIAS" in d.detail for d in firings)
        assert [d.detail.endswith("conectado «COPIAS»") for d in firings[:2]] == [True, True]
        assert [d.detail.endswith("retirado «COPIAS»") for d in firings[2:]] == [True, True]


async def test_the_firing_that_exceeds_the_hourly_limit_silences_usb_watch(
    tmp_path: Path,
) -> None:
    [event_ident] = _seed(tmp_path, _watch(EventType.USB, UsbTrigger()))
    firings: list[FiredEvent] = []
    with _open_events(tmp_path, notifier=MuteNotifier(), firings=firings) as services:
        for number in range(services_module.NATIVES_PER_HOUR_LIMIT):
            await services.receive_native(VolumeChange(letter="E:", label=f"disco{number}", arrival=True, guid=""))
        assert len(firings) == services_module.NATIVES_PER_HOUR_LIMIT
        assert [f["estado"] for f in services.event_rows()] == ["armado"]

        await services.receive_native(VolumeChange(letter="E:", label="el que sobra", arrival=True, guid=""))

        assert len(firings) == services_module.NATIVES_PER_HOUR_LIMIT
        assert [f["estado"] for f in services.event_rows()] == ["silenciado"]
        assert _firings(services, event_ident)[-1].detail == services_module.SILENCED_BY_HOUR


async def test_the_energy_only_fires_what_its_trigger_asked_for(tmp_path: Path) -> None:
    _seed(
        tmp_path,
        _watch(EventType.ENERGY, EnergyTrigger()),
        _watch(EventType.ENERGY, EnergyTrigger(ac_dc=False, resume=False)),
    )
    firings: list[FiredEvent] = []
    with _open_events(tmp_path, notifier=MuteNotifier(), firings=firings) as services:
        await services.receive_native(EnergyChange(ac=False))
        assert [d.detail.endswith("desenchufado") for d in firings] == [True]

        await services.receive_native(EnergyChange(battery_pct=15, low_battery=True))
        assert [d.detail.endswith("batería baja: 15 %") for d in firings[1:]] == [True, True]

        await services.receive_native(Resumed())
        assert [d.detail.endswith("reanudado") for d in firings[3:]] == [True]


async def test_the_four_event_tools_are_registered_and_wake_up_the_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _ToolProvider(
        tool_name=SCHEDULE_NAME,
        arguments=json.dumps(
            {"cuando_local": "2026-09-05T09:00", "texto": "tomar el jarabe"},
        ),
    )
    with _open_events(tmp_path, notifier=MuteNotifier()) as services:
        services.use_catalog(ProviderCatalog({"casa": home}))  # type: ignore[dict-item]
        awakenings: list[int] = []
        monkeypatch.setattr(services._scheduler, "wake", lambda: awakenings.append(1))
        conv = services.create_conversation("c")

        await _turn(services, conv, "recuérdame el jarabe", provider_id="casa")

        rows = services.event_rows()
        assert [f["tipo"] for f in rows] == ["recordatorio"]
        assert rows[0]["texto"] == "tomar el jarabe"
        assert awakenings


async def test_event_rows_bring_chip_columns(tmp_path: Path) -> None:
    _seed(tmp_path, _reminder(BASE_3D + timedelta(hours=3)))
    with _open_events(tmp_path, notifier=MuteNotifier()) as services:
        (row,) = services.event_rows()

        assert isinstance(row, dict)
        assert set(row) == {
            "id",
            "conv_id",
            "creado_en",
            "titulo",
            "tipo",
            "texto",
            "estado",
            "proximo_en",
            "ultimo_disparo",
            "descripcion",
        }
        assert row["titulo"] == "origen"
        assert row["descripcion"] == "viernes 4 de septiembre, 15:00 (UTC), una vez"


async def test_event_rows_describe_the_watched_folder(tmp_path: Path) -> None:
    hostile = "C:\\Users\\maria\\Desca\u202egpj.exe"
    _seed(
        tmp_path,
        _watch(EventType.FOLDER, FolderTrigger(path=hostile)),
        _watch(EventType.USB, UsbTrigger()),
    )
    with _open_events(tmp_path, notifier=MuteNotifier()) as services:
        by_kind = {str(row["tipo"]): row for row in services.event_rows()}

        folder = str(by_kind["carpeta"]["descripcion"])
        assert "\u202e" not in folder, "la ruta la escribio el usuario: se neutraliza"
        assert folder.startswith("C:\\Users\\maria\\Desca")
        assert by_kind["usb"]["descripcion"] == "USB"


async def test_notice_events_joins_the_last_error_and_the_startup_one(
    tmp_path: Path,
) -> None:
    _seed(tmp_path, _reminder(BASE_3D - timedelta(minutes=30)))
    with _open_events(tmp_path, notifier=_BrokenNotifier()) as services:
        assert services.events_notices() == (f"{services_module.TOAST_NOTICE}: toast no mostrado: -2143420143",)

        await services.receive_native(Resumed())
        services.add_events_notice("el arranque falló de forma inesperada: boom")

        notices = services.events_notices()
        assert notices[0] == "el arranque falló de forma inesperada: boom"
        assert any(a.startswith(services_module.DELIVERY_NOTICE) for a in notices)
        assert any("el toaster no responde" in a for a in notices)


async def test_a_clock_failure_arrives_with_its_own_label(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed(tmp_path, _reminder(BASE_3D + timedelta(hours=1)))
    with _open_events(tmp_path, notifier=MuteNotifier()) as services:

        def _bursts() -> list[Event]:
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(services._events, "armed_items", _bursts)

        await services.start_events()
        await _until(lambda: bool(services._scheduler.last_error), "el reloj no anoto el fallo")

        notices = services.events_notices()
        assert notices == (f"{services_module.CLOCK_NOTICE}: OperationalError: database is locked",)


async def test_remove_notices_removes_from_history_the_toasts_of_that_conversation(
    tmp_path: Path,
) -> None:
    [expired] = _seed(tmp_path, _reminder(BASE_3D - timedelta(minutes=30)))
    notifier = MuteNotifier()
    with _open_events(tmp_path, notifier=notifier) as services:
        await services.receive_native(Resumed())
        assert notifier.retired_items == []

        services.retire_notices(1)

        assert notifier.retired_items == [expired]


class _FailingWatcher(_DoubleWatcher):
    def start_up(self) -> None:
        time.sleep(self.delay)
        raise OSError("la unidad de red no responde")


def _notice_text(services: Services) -> str:
    return " | ".join(services.events_notices())


async def test_a_toml_that_breaks_mid_slow_startup_does_not_leave_an_assertionerror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, _folder, first_one = _with_grant(tmp_path, "una")
    another = tmp_path / "otra"
    another.mkdir()
    second_one = str(another.resolve())
    add_folder(config, second_one)
    _seed(
        tmp_path,
        _watch(EventType.FOLDER, FolderTrigger(path=first_one)),
        _watch(EventType.FOLDER, FolderTrigger(path=second_one)),
    )
    _doubles(monkeypatch, delay=0.4)

    with _open_events(tmp_path, notifier=MuteNotifier()) as services:
        startup = asyncio.create_task(services.start_events())
        await _until(lambda: bool(services._watchers), "el primer arranque no empezo")

        config.write_text(BROKEN_RULE, encoding="utf-8")
        services.reload()
        await startup
        await _synchronized(services)

        assert "AssertionError" not in _notice_text(services)
        assert services_module.NO_GUARDIAN_NOTICE in services.events_notices()
        assert services._watchers == {}
        assert [f["estado"] for f in services.event_rows()] == ["armado", "armado"]

        await services.close_events()


async def test_reactivate_with_dead_watcher_still_targeted_starts_a_new_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _config, _folder, path = _with_grant(tmp_path)
    [event_ident] = _seed(tmp_path, _watch(EventType.FOLDER, FolderTrigger(path=path)))
    _fasts(monkeypatch)

    with _open_events(tmp_path, notifier=MuteNotifier()) as services:
        await services.start_events()
        (first,) = services._watchers.values()
        assert first.alive

        services._events.change_state(event_ident, EventState.MUTED)
        first.stop()
        assert not first.alive
        assert list(services._watchers.values()) == [first]

        assert services.reactivate_event(event_ident) is True
        await _synchronized(services)

        (second,) = services._watchers.values()
        assert second is not first
        assert second.alive
        assert all(v.alive for v in services._watchers.values())

        await services.close_events()
    assert _watch_threads() == []


@pytest.mark.parametrize("startup_ready", [False, None], ids=["sin_estar_listo", "revienta"])
async def test_stopping_events_mid_slow_startup_does_not_leave_keyerror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, startup_ready: bool | None
) -> None:
    _config, _folder, path = _with_grant(tmp_path)
    _seed(tmp_path, _watch(EventType.FOLDER, FolderTrigger(path=path)))
    if startup_ready is None:
        monkeypatch.setattr(services_module, "FolderWatcher", partial(_FailingWatcher, delay=0.4))
    else:
        _doubles(monkeypatch, delay=0.4, startup_ready=startup_ready)

    with _open_events(tmp_path, notifier=MuteNotifier()) as services:
        startup = asyncio.create_task(services.start_events())
        await _until(lambda: bool(services._watchers), "el arranque no empezo")

        await services.close_events()
        await startup

        assert "KeyError" not in _notice_text(services)
        assert services._watchers == {}


async def test_fixing_toml_removes_stopped_watch_voice_notice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config, _folder, path = _with_grant(tmp_path)
    good = config.read_text(encoding="utf-8")
    _seed(tmp_path, _watch(EventType.FOLDER, FolderTrigger(path=path)))
    _doubles(monkeypatch)

    with _open_events(tmp_path, notifier=MuteNotifier()) as services:
        await services.start_events()

        config.write_text(BROKEN_RULE, encoding="utf-8")
        services.reload()
        await _synchronized(services)
        assert services_module.NO_GUARDIAN_NOTICE in services.events_notices()

        config.write_text(good, encoding="utf-8")
        services.reload()
        await _synchronized(services)

        assert services_module.NO_GUARDIAN_NOTICE not in services.events_notices()
        assert all(v.alive for v in services._watchers.values())
        assert services._watchers

        await services.close_events()


SHUTDOWN_MEMORY = (
    ONLY_LOCAL
    + """
[memoria]
activa = false
"""
)

SHUTDOWN_DOCUMENTS_SECTION = """
[documentos]
activa = false
"""

BROKEN_MEMORY = (
    ONLY_LOCAL
    + """
[memoria]
activa = "si"
"""
)

OTHER_MODEL = (
    ONLY_LOCAL
    + """
[memoria]
embeddings = "otro-modelo"
"""
)


class _EmbedderFactory:
    def __init__(self) -> None:
        self.requested_items: list[tuple[str, str]] = []
        self.done_items: list[FakeEmbedder] = []

    def __call__(self, model: str, base_url: str) -> FakeEmbedder:
        self.requested_items.append((model, base_url))
        done = FakeEmbedder()
        self.done_items.append(done)
        return done


def _open_with_memory(tmp_path: Path, toml: str = ONLY_LOCAL, *, factory: _EmbedderFactory | None = None) -> Services:
    config = tmp_path / "proveedores.toml"
    config.write_text(toml, encoding="utf-8")
    return Services.open_(tmp_path / "t.db", config, embedder_factory=factory or _EmbedderFactory())


def _registry(services: Services) -> Registry:
    chat = services.chat
    assert chat is not None
    assert chat._agent is not None
    return chat._agent._registry


def test_with_memory_active_conversation_receives_a_memory(tmp_path: Path) -> None:
    with _open_with_memory(tmp_path) as services:
        assert services.memory is not None
        assert services.memory.active is True
        chat = services.chat
        assert chat is not None
        assert chat._memory is services.memory


def test_the_two_memory_tools_enter_the_registry(tmp_path: Path) -> None:
    with _open_with_memory(tmp_path) as services:
        names = _registry_names(services)

        assert REMEMBER_NAME in names
        assert FORGET_NAME in names


def test_remember_and_forget_are_only_local_and_first_round(tmp_path: Path) -> None:
    with _open_with_memory(tmp_path) as services:
        registry = _registry(services)

        assert registry.local_only_names() >= MEMORY_TOOLS
        assert registry.first_round_names() == MEMORY_TOOLS


def test_with_memory_shutdown_no_tools_to_offer(tmp_path: Path) -> None:
    with _open_with_memory(tmp_path, SHUTDOWN_MEMORY) as services:
        assert services.memory is not None
        assert services.memory.active is False
        names = _registry_names(services)

        assert REMEMBER_NAME not in names
        assert FORGET_NAME not in names


def test_a_miswritten_memory_section_is_a_problem_not_a_crash(tmp_path: Path) -> None:
    with _open_with_memory(tmp_path, BROKEN_MEMORY) as services:
        assert services.problem is not None
        assert "[memoria] activa" in services.problem
        assert services.chat is None


def test_embedder_requested_with_toml_model_and_local_server(
    tmp_path: Path,
) -> None:
    factory = _EmbedderFactory()
    with _open_with_memory(tmp_path, factory=factory) as services:
        assert services.memory_state()["vectors"] is True
        assert factory.requested_items == [("bge-m3", "http://127.0.0.1:11434")]


def test_reload_with_another_embedding_model_rebuilds_the_embedder(
    tmp_path: Path,
) -> None:
    factory = _EmbedderFactory()
    with _open_with_memory(tmp_path, factory=factory) as services:
        (tmp_path / "proveedores.toml").write_text(OTHER_MODEL, encoding="utf-8")

        services.reload()

        assert factory.requested_items == [
            ("bge-m3", "http://127.0.0.1:11434"),
            ("otro-modelo", "http://127.0.0.1:11434"),
        ]


def test_no_local_ollama_provider_embedder_exists_memory_continues(
    tmp_path: Path,
) -> None:
    factory = _EmbedderFactory()
    with _open_with_memory(tmp_path, factory=factory) as services:
        home = FakeProvider(name="casa", is_remote=False)
        services.use_catalog(ProviderCatalog({"casa": home}))

        assert services.memory is not None
        assert services.memory.active is True
        assert services.memory_state()["vectors"] is False
        assert factory.requested_items == [("bge-m3", "http://127.0.0.1:11434")]


def test_on_open_with_memory_vector_extension_loaded(tmp_path: Path) -> None:
    with _open_with_memory(tmp_path) as services:
        assert available_vectors(services._conn) is True
        assert services.memory_state()["vectores_error"] is None


def test_load_vectors_runs_once_per_connection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for_real = services_module.load_vectors
    times = 0

    def count(conn: sqlite3.Connection) -> str | None:
        nonlocal times
        times += 1
        return for_real(conn)

    monkeypatch.setattr(services_module, "load_vectors", count)
    with _open_with_memory(tmp_path) as services:
        services.reload()
        services.reload()

        assert times == 1


def test_with_two_sections_shutdown_neither_attempts_loading_extension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(services_module, "load_vectors", lambda _conn: pytest.fail("no tocaba cargar"))
    with _open_with_memory(tmp_path, SHUTDOWN_MEMORY + SHUTDOWN_DOCUMENTS_SECTION) as services:
        assert services.memory_state()["vectors"] is False
        assert services.documents_state()["vectors"] is False


def test_with_memory_shutdown_but_documents_on_extension_loads(
    tmp_path: Path,
) -> None:
    with _open_with_memory(tmp_path, SHUTDOWN_MEMORY) as services:
        assert available_vectors(services._conn) is True
        assert services.memory_state()["vectors"] is False
        assert services.documents_state()["vectors"] is True


def _base_of_the_4a(path: Path, dims: int) -> None:
    conn = open_db(path)
    try:
        assert load_vectors(conn) is None
        for table, key in (("vec_fragmentos", "fragmento_id"), ("vec_recuerdos", "recuerdo_id")):
            conn.execute(
                f"CREATE VIRTUAL TABLE {table} USING vec0("
                f"{key} INTEGER PRIMARY KEY, emb float[{dims}] distance_metric=cosine)"
            )
        meta = MemoryMeta(conn)
        meta.set("dims", str(dims))
        meta.set("modelo", FakeEmbedder().model)
        VectorsRepository(conn, meta).insert_fragments([(7, [1.0] + [0.0] * (dims - 1))])
    finally:
        conn.close()


def test_on_opening_a_base_of_4_it_creates_vec_chunks_before_any_vector(
    tmp_path: Path,
) -> None:
    _base_of_the_4a(tmp_path / "t.db", 16)

    with _open_with_memory(tmp_path) as services:
        tables = {f[0] for f in services._conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "vec_trozos" in tables
        chunks = services._vectors.for_("trozos")
        chunks.delete([1])
        chunks.insert([(1, [0.25] * 16)])
        assert [i for i, _ in chunks.knn([0.25] * 16, 1)] == [1]
        assert [i for i, _ in services._vectors.fragments_knn([1.0] + [0.0] * 15, 1)] == [7]


def test_the_vector_loading_failure_is_shown_in_the_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(services_module, "load_vectors", lambda _conn: "no se pudo cargar: boom")
    with _open_with_memory(tmp_path) as services:
        assert services.memory_state()["vectores_error"] == "no se pudo cargar: boom"


def test_state_memory_holds_state_index_keys(tmp_path: Path) -> None:
    with _open_with_memory(tmp_path) as services:
        state = services.memory_state()

        assert set(state) == {
            "model",
            "dims",
            "fragments",
            "pending_ones",
            "error",
            "vectors",
            "vectores_error",
        }


async def test_memories_are_dicts_with_what_the_window_renders(tmp_path: Path) -> None:
    with _open_with_memory(tmp_path) as services:
        memory_id = await services.add_memory("Soy alérgico a las nueces")

        [row] = services.memories()
        assert row["id"] == memory_id
        assert row["texto"] == "Soy alérgico a las nueces"
        assert row["origen"] == USER_ORIGIN
        assert row["activa"] is True
        assert isinstance(row["fecha"], datetime)
        assert row["fecha"].tzinfo is not None, "la ventana la pinta en LOCAL: sin zona no puede"


async def test_add_memory_passes_through_facade_and_indexes_it(tmp_path: Path) -> None:
    factory = _EmbedderFactory()
    with _open_with_memory(tmp_path, factory=factory) as services:
        await services.add_memory("Soy alérgico a las nueces")

        [embedder] = factory.done_items
        assert embedder.calls == [(("Soy alérgico a las nueces",), False)]


async def test_add_empty_memory_raises_valueerror(tmp_path: Path) -> None:
    with _open_with_memory(tmp_path) as services, pytest.raises(ValueError):
        await services.add_memory("   ")


async def test_edit_memory_changes_text(tmp_path: Path) -> None:
    with _open_with_memory(tmp_path) as services:
        memory_id = await services.add_memory("uno")

        await services.edit_memory(memory_id, "dos")

        assert [f["texto"] for f in services.memories()] == ["dos"]


async def test_delete_removes_the_memory_from_the_list(tmp_path: Path) -> None:
    with _open_with_memory(tmp_path) as services:
        memory_id = await services.add_memory("uno")

        services.delete_memory(memory_id)

        assert services.memories() == []


async def test_activate_memory_shuts_down_and_reboots_it(tmp_path: Path) -> None:
    with _open_with_memory(tmp_path) as services:
        memory_id = await services.add_memory("uno")

        services.activate_memory(memory_id, False)
        assert [f["activa"] for f in services.memories()] == [False]

        services.activate_memory(memory_id, True)
        assert [f["activa"] for f in services.memories()] == [True]


async def test_undo_record_deletes_the_memory(tmp_path: Path) -> None:
    with _open_with_memory(tmp_path) as services:
        memory_id = await services.add_memory("uno")

        services.undo_remember(memory_id)

        assert services.memories() == []


def test_undo_record_on_one_that_already_does_not_exist_does_not_blow_up(tmp_path: Path) -> None:
    with _open_with_memory(tmp_path) as services:
        services.undo_remember(999)

        assert services.memories() == []


async def test_undo_forget_returns_memory_to_active(tmp_path: Path) -> None:
    with _open_with_memory(tmp_path) as services:
        memory_id = await services.add_memory("uno")
        services.activate_memory(memory_id, False)

        services.undo_forget(memory_id)

        assert [f["activa"] for f in services.memories()] == [True]


def test_undo_forget_on_one_that_does_not_exist_does_not_blow_up(tmp_path: Path) -> None:
    with _open_with_memory(tmp_path) as services:
        services.undo_forget(999)

        assert services.memories() == []


def test_mark_private_is_private_and_privates(tmp_path: Path) -> None:
    with _open_with_memory(tmp_path) as services:
        conv = services.create_conversation("c")
        another = services.create_conversation("otra")
        frag = services._fragments.add(conv, 1, "una ronda", datetime.now(UTC))
        assert frag is not None
        services._vectors.prepare(3)
        services._vectors.insert_fragments([(frag, [1.0, 0.0, 0.0])])
        assert services.is_private(conv) is False

        services.mark_private(conv, True)

        assert services.is_private(conv) is True
        assert services.private_items() == frozenset({conv})
        assert services.is_private(another) is False
        assert services._vectors.fragments_knn([1.0, 0.0, 0.0], 5) == []
        assert services._fragments.count() == (0, 0)


def test_deleting_a_conversation_taking_its_vectors(tmp_path: Path) -> None:
    with _open_with_memory(tmp_path) as services:
        conv = services.create_conversation("c")
        frag = services._fragments.add(conv, 1, "una ronda", datetime.now(UTC))
        assert frag is not None
        services._vectors.prepare(3)
        services._vectors.insert_fragments([(frag, [1.0, 0.0, 0.0])])
        assert services._vectors.fragments_knn([1.0, 0.0, 0.0], 5) != []

        services.delete_conversation(conv)

        assert services._vectors.fragments_knn([1.0, 0.0, 0.0], 5) == []


def test_reindex_returns_all_as_pending(tmp_path: Path) -> None:
    with _open_with_memory(tmp_path) as services:
        conv = services.create_conversation("c")
        frag = services._fragments.add(conv, 1, "una ronda", datetime.now(UTC))
        assert frag is not None
        services._fragments.mark_vectorized([frag])
        assert services.memory_state()["pending_ones"] == 0

        services.reindex()

        assert services.memory_state()["pending_ones"] == 1


async def test_start_memory_performs_backfill_and_close_memory_releases_embedder(
    tmp_path: Path,
) -> None:
    factory = _EmbedderFactory()
    with _open_with_memory(tmp_path, factory=factory) as services:
        services.start_memory()
        assert services._meta.get("backfill") == "1"

        await services.close_memory()

        [embedder] = factory.done_items
        assert embedder.closed is True


async def test_a_reload_retires_previous_memory_and_startup_closes_it(
    tmp_path: Path,
) -> None:
    factory = _EmbedderFactory()
    with _open_with_memory(tmp_path, factory=factory) as services:
        services.start_memory()
        (tmp_path / "proveedores.toml").write_text(OTHER_MODEL, encoding="utf-8")

        services.reload()
        services.start_memory()
        await services.start_documents()

        old, new = factory.done_items
        await _until(lambda: old.closed, "la memoria retirada no se cerro", deadline=5.0)
        assert new.closed is False
        await services.close_documents()
        await services.close_memory()


async def test_two_consecutive_reloads_do_not_lose_any_retired_memory(
    tmp_path: Path,
) -> None:
    factory = _EmbedderFactory()
    with _open_with_memory(tmp_path, factory=factory) as services:
        services.start_memory()

        services.reload()
        services.reload()
        services.start_memory()
        await services.start_documents()

        first_one, second_one, _alive = factory.done_items
        await _until(lambda: first_one.closed and second_one.closed, "alguna retirada quedo sin cerrar", 5.0)
        await services.close_documents()
        await services.close_memory()


async def test_mcp_debut_restart_memory(tmp_path: Path) -> None:
    mcp_factory = _FakeMcpFactory()
    factory = _EmbedderFactory()
    with _open_mcp(tmp_path, _granted(MCP_DEMO), factory=mcp_factory, embedder_factory=factory) as services:
        services.start_memory()

        await services.start_mcp()

        assert "demo__eco" in _registry_names(services), "el estreno rearmo el nucleo"
        old, new = factory.done_items
        await _until(lambda: old.closed, "la memoria del armado anterior no se cerro", 5.0)
        assert new.closed is False
        memory = services.memory
        assert memory is not None
        assert memory._index._task is not None, "la memoria viva se quedo sin vectorizador"
        await services.close_documents()
        await services.close_memory()


ONLY_REMOTE_WITHOUT_MEMORY = (
    ONLY_REMOTE
    + """
[memoria]
activa = false
"""
)


def _open_without_memory(tmp_path: Path) -> Services:
    return _open(tmp_path, "[[proveedor]\nid = 'roto'\n")


def test_no_usable_providers_memory_reflects_current_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("proyecto_y.providers.catalog.get_api_key", lambda _: None)
    with _open_with_memory(tmp_path) as services:
        assert services.memory is not None
        assert services.memory.active is True
        (tmp_path / "proveedores.toml").write_text(ONLY_REMOTE_WITHOUT_MEMORY, encoding="utf-8")

        services.reload()

        assert services.chat is None
        assert services.memory is not None
        assert services.memory.active is False


async def test_without_armed_memory_write_notifies_instead_of_faking(tmp_path: Path) -> None:
    with _open_without_memory(tmp_path) as services:
        assert services.memory is None

        with pytest.raises(RuntimeError, match=re.escape(services_module.NO_MEMORY)):
            await services.add_memory("hola")
        with pytest.raises(RuntimeError, match=re.escape(services_module.NO_MEMORY)):
            await services.edit_memory(1, "hola")
        with pytest.raises(RuntimeError, match=re.escape(services_module.NO_MEMORY)):
            services.mark_private(1, True)
        with pytest.raises(RuntimeError, match=re.escape(services_module.NO_MEMORY)):
            services.reindex()


def test_without_armed_memory_window_continues_reading(tmp_path: Path) -> None:
    with _open_without_memory(tmp_path) as services:
        conv = services.create_conversation("c")

        assert services.memories() == []
        assert services.is_private(conv) is False
        assert services.private_items() == frozenset()


def test_without_armed_memory_state_counts_truthful_fragments(tmp_path: Path) -> None:
    with _open_without_memory(tmp_path) as services:
        conv = services.create_conversation("c")
        services._fragments.add(conv, 1, "una ronda", datetime.now(UTC))

        state = services.memory_state()

        assert state["fragments"] == 1
        assert state["pending_ones"] == 1
        assert state["model"] == ""
        assert state["dims"] is None
        assert state["error"] == "la memoria no está armada"


async def test_a_failure_when_closing_retired_memory_is_counted_and_not_lost(
    tmp_path: Path,
) -> None:
    loop = asyncio.get_running_loop()
    looses: list[dict[str, object]] = []
    loop.set_exception_handler(lambda _loop, context: looses.append(context))
    with _open_with_memory(tmp_path) as services:
        services.start_memory()
        services.reload()
        [withdrawal] = services._retired_memories

        async def explodes() -> None:
            raise RuntimeError("boom al cerrar")

        withdrawal.close = explodes  # type: ignore[method-assign]
        services.start_memory()

        await _until(lambda: services.memory_notices != (), "el fallo no llego a los avisos")
        assert any("boom al cerrar" in notice for notice in services.memory_notices)
        gc.collect()
        await asyncio.sleep(0)
        assert looses == [], "la excepcion de la tarea se quedo sin recoger"

        del withdrawal.close
        await services.close_memory()


async def test_cancel_closing_of_withdrawals_does_not_notify_or_blow_up(
    tmp_path: Path,
) -> None:
    loop = asyncio.get_running_loop()
    looses: list[dict[str, object]] = []
    loop.set_exception_handler(lambda _loop, context: looses.append(context))
    with _open_with_memory(tmp_path) as services:
        services.start_memory()
        services.reload()
        [withdrawal] = services._retired_memories

        async def does_not_end() -> None:
            await asyncio.sleep(10)

        withdrawal.close = does_not_end  # type: ignore[method-assign]
        services.start_memory()
        [task] = services._memory_closing_tasks
        await asyncio.sleep(0)

        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

        assert task.cancelled() is True
        assert services.memory_notices == ()
        assert looses == [], "el callback se convirtio en otra excepcion sin recoger"
        assert services._memory_closing_tasks == set()

        del withdrawal.close
        await services.close_memory()


async def test_a_broken_retirement_does_not_block_cleaning_of_the_others(tmp_path: Path) -> None:
    with _open_with_memory(tmp_path) as services:
        services.start_memory()
        services.reload()
        services.reload()
        broken, _healthy = services._retired_memories

        async def explodes() -> None:
            raise RuntimeError("boom permanente")

        broken.close = explodes  # type: ignore[method-assign]
        services.start_memory()

        await _until(lambda: services.memory_notices != (), "el fallo no llego a los avisos")
        assert len(services.memory_notices) == 1
        assert "boom permanente" in services.memory_notices[0]
        assert [id(one) for one in services._retired_memories] == [id(broken)]

        del broken.close
        await services.close_memory()


def test_without_armed_memory_state_does_not_claim_vectors_exist(tmp_path: Path) -> None:
    with _open_without_memory(tmp_path) as services:
        assert load_vectors(services._conn) is None, "la extension SI esta cargada"

        assert services.memory_state()["vectors"] is False


class _DocumentWatcher:
    def __init__(self, path: str, on_event: object) -> None:
        self.path = path
        self.on_event = on_event
        self.started = 0
        self.stopped = 0
        self.ready = True

    def start_up(self) -> None:
        self.started += 1

    def stop(self, deadline_s: float = 2.0) -> None:
        self.stopped += 1


class _FactoryOfWatchdogs:
    def __init__(self, services: Services | None = None) -> None:
        self.created: dict[str, _DocumentWatcher] = {}
        self.all_items: list[_DocumentWatcher] = []
        self.indexed_on_open: dict[str, int] = {}
        self._services = services

    def __call__(self, path: str, on_event: object) -> _DocumentWatcher:
        if self._services is not None:
            tally = self._services._documents_repo.count_by_state(path)
            self.indexed_on_open[path] = tally.get("indexado", 0)
        watcher = _DocumentWatcher(path, on_event)
        self.created[path] = watcher
        self.all_items.append(watcher)
        return watcher


def _no_real_guardians(monkeypatch: pytest.MonkeyPatch, services: Services | None = None) -> _FactoryOfWatchdogs:
    factory = _FactoryOfWatchdogs(services)
    monkeypatch.setattr(watch_module, "_open_watcher", factory)
    return factory


class _FactoryWithModel(_EmbedderFactory):
    def __call__(self, model: str, base_url: str) -> FakeEmbedder:
        done = super().__call__(model, base_url)
        done.model = model
        return done


def _toml_documents(*folders: Path, active: bool = True, extra: str = "") -> str:
    items = ", ".join(f'"{c.as_posix()}"' for c in folders)
    return ONLY_LOCAL + f"\n[documentos]\nactiva = {str(active).lower()}\ncarpetas = [{items}]\n" + extra


def _folder_with(tmp_path: Path, tool_name: str, *files: str) -> Path:
    folder = tmp_path / tool_name
    folder.mkdir()
    for file in files:
        (folder / file).write_text(f"# {file}\n\nla fianza del piso\n", encoding="utf-8")
    return folder


def _junction(link: Path, destination: Path) -> None:
    import _winapi

    _winapi.CreateJunction(str(destination), str(link))
    assert link.resolve() == destination.resolve()


def _open_with_documents(
    tmp_path: Path,
    *folders: Path,
    grant: Sequence[Path] | None = None,
    active: bool = True,
    factory: _EmbedderFactory | None = None,
    extra: str = "",
) -> Services:
    config = tmp_path / "proveedores.toml"
    config.write_text(_toml_documents(*folders, active=active, extra=extra), encoding="utf-8")
    for folder in folders if grant is None else grant:
        add_folder(config, str(folder.resolve()))
    return Services.open_(tmp_path / "t.db", config, embedder_factory=factory or _EmbedderFactory())


async def _up_to_date(services: Services) -> None:
    await services.start_documents()
    await asyncio.gather(*services._documents_tasks)


async def _shut_down_documents(services: Services) -> None:
    await services.close_documents()
    await services.close_memory()


def _account(services: Services, table: str) -> int:
    return int(services._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


def _row(services: Services, folder: Path) -> dict[str, object]:
    key = ntpath.normcase(str(folder.resolve()))
    [row] = [f for f in services.documents_folders() if ntpath.normcase(str(f["carpeta"])) == key]
    return row


def test_with_active_documents_the_conversation_receives_a_facade(tmp_path: Path) -> None:
    with _open_with_documents(tmp_path) as services:
        assert services.documents is not None
        assert services.documents.active is True
        chat = services.chat
        assert chat is not None
        assert chat._documents is services.documents


def test_the_two_document_tools_enter_the_registry(tmp_path: Path) -> None:
    with _open_with_documents(tmp_path) as services:
        names = _registry_names(services)

        assert SEARCH_DOCUMENTS_NAME in names
        assert READ_DOCUMENT_NAME in names


def test_the_two_document_tools_are_only_local_and_in_all_rounds(tmp_path: Path) -> None:
    with _open_with_documents(tmp_path) as services:
        registry = _registry(services)

        assert registry.local_only_names() >= DOCUMENTS_TOOLS
        assert not (DOCUMENTS_TOOLS & registry.first_round_names())
        assert registry.local_only_names() >= MEMORY_TOOLS
        assert registry.first_round_names() == MEMORY_TOOLS


def test_read_document_receives_guardian_and_action_repository(tmp_path: Path) -> None:
    with _open_with_documents(tmp_path) as services:
        tool = _registry(services).get(READ_DOCUMENT_NAME)

        assert isinstance(tool, ReadDocument)
        assert tool._access is services.documents
        assert tool._permission is services._guardian
        assert tool._actions is services._actions


def test_with_documents_off_no_index_tools_or_watch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    requested_items: list[str] = []
    for_real = VectorsRepository.for_

    def note(self: VectorsRepository, source: str) -> object:
        requested_items.append(source)
        return for_real(self, source)

    monkeypatch.setattr(VectorsRepository, "for_", note)
    with _open_with_documents(tmp_path, active=False) as services:
        chat = services.chat
        assert chat is not None

        assert services.documents is None
        assert services.watch is None
        assert chat._documents is None
        names = _registry_names(services)
        assert SEARCH_DOCUMENTS_NAME not in names
        assert READ_DOCUMENT_NAME not in names
        assert "fragmentos" in requested_items
        assert "trozos" not in requested_items


async def test_with_documents_shutdown_start_does_not_scan_or_open_guardians(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _folder_with(tmp_path, "papeles", "contrato.md")
    factory = _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, folder, active=False) as services:
        await _up_to_date(services)

        assert factory.created == {}
        assert services._documents_repo.count_by_state(str(folder.resolve())) == {}
        await _shut_down_documents(services)


BROKEN_DOCUMENTS = (
    ONLY_LOCAL
    + """
[documentos]
trozos = 99
"""
)


def test_a_miswritten_documents_section_is_a_problem_not_a_crash(tmp_path: Path) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(BROKEN_DOCUMENTS, encoding="utf-8")
    with Services.open_(tmp_path / "t.db", config) as services:
        assert services.problem is not None
        assert "[documentos] trozos" in services.problem
        assert services.chat is None
        assert services.documents is None


def test_the_document_config_gets_caught_in_the_same_clause_as_the_others() -> None:
    source = inspect.getsource(Services.reload)
    tree = ast.parse(textwrap.dedent(source))
    clauses = [node for node in ast.walk(tree) if isinstance(node, ast.ExceptHandler)]
    tuples = [c.type for c in clauses if isinstance(c.type, ast.Tuple)]
    assert len(tuples) == 1, "recargar() tiene que tener UNA sola clausula de config"
    names = {n.id for n in tuples[0].elts if isinstance(n, ast.Name)}
    assert names == {
        "ProviderConfigError",
        "InvalidAssistantConfig",
        "InvalidPermissionsConfig",
        "InvalidMcpConfig",
        "InvalidVoiceConfig",
        "InvalidMemoryConfig",
        "InvalidDocumentsConfig",
    }


def _part_of(index: object) -> object:
    return index._embedder  # type: ignore[attr-defined]


def test_embedder_is_same_object_for_both_indices(tmp_path: Path) -> None:
    factory = _EmbedderFactory()
    with _open_with_documents(tmp_path, factory=factory) as services:
        memory, documents = services.memory, services.documents
        assert memory is not None and documents is not None

        assert factory.requested_items == [("bge-m3", "http://127.0.0.1:11434")]
        assert len(factory.done_items) == 1
        one = _part_of(memory._index)
        another = _part_of(documents._index)
        assert one is not another, "cada indice cierra lo SUYO"
        assert isinstance(one, EmbedderPart)
        assert one._shared is another._shared
        assert services._shared == [one._shared]


async def test_until_both_indices_release_their_part_the_client_remains_alive(
    tmp_path: Path,
) -> None:
    factory = _EmbedderFactory()
    with _open_with_documents(tmp_path, factory=factory) as services:
        services.start_memory()
        await services.start_documents()
        [client] = factory.done_items

        await services.close_documents()

        assert client.closed is False, "la memoria todavia tiene su parte"

        await services.close_memory()

        assert client.closed is True


async def test_close_memory_closes_shared_even_if_part_is_lost(
    tmp_path: Path,
) -> None:
    factory = _EmbedderFactory()
    with _open_with_documents(tmp_path, factory=factory) as services:
        [shared] = services._shared
        shared.part()
        [client] = factory.done_items

        await services.close_documents()
        await services.close_memory()

        assert client.closed is True


def test_with_documents_off_memory_receives_bare_embedder(
    tmp_path: Path,
) -> None:
    factory = _EmbedderFactory()
    with _open_with_documents(tmp_path, active=False, factory=factory) as services:
        memory = services.memory
        assert memory is not None

        assert _part_of(memory._index) is factory.done_items[0]


def test_with_memory_shutdown_documents_receive_bare_embedder(
    tmp_path: Path,
) -> None:
    factory = _EmbedderFactory()
    config = tmp_path / "proveedores.toml"
    config.write_text(SHUTDOWN_MEMORY, encoding="utf-8")
    with Services.open_(tmp_path / "t.db", config, embedder_factory=factory) as services:
        documents = services.documents
        memory = services.memory
        assert documents is not None and memory is not None

        assert _part_of(documents._index) is factory.done_items[0]
        assert _part_of(memory._index) is None


def test_the_chunk_index_excludes_conversation_and_serves_chunks(
    tmp_path: Path,
) -> None:
    with _open_with_documents(tmp_path) as services:
        documents, memory = services.documents, services.memory
        assert documents is not None and memory is not None

        assert documents._index._with_conversations is None
        assert documents._index._no_conversations is services._chunks
        assert memory._index._with_conversations is services._fragments


async def test_starting_documents_sweeps_then_raises_guardians(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _folder_with(tmp_path, "papeles", "contrato.md", "factura.md")
    factory = _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, folder) as services:
        factory._services = services

        await _up_to_date(services)

        path = str(folder.resolve())
        assert list(factory.created) == [path]
        assert factory.indexed_on_open[path] == 2
        assert factory.created[path].started == 1
        await _shut_down_documents(services)


async def test_starting_documents_does_not_wait_for_sweep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _folder_with(tmp_path, "papeles", "contrato.md")
    _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, folder) as services:
        documents = services.documents
        assert documents is not None
        loose = asyncio.Event()
        for_real = documents.sweep

        async def sweep_space(that: Path) -> object:
            await loose.wait()
            return await for_real(that)

        monkeypatch.setattr(documents, "sweep", sweep_space)

        async with asyncio.timeout(5):
            await services.start_documents()

        [task] = services._documents_tasks
        assert task.done() is False, "el arranque se quedo esperando al barrido"
        assert services.documents_state()["pending_ones"] == 0
        loose.set()
        await task
        assert _row(services, folder)["indexados"] == 1
        await _shut_down_documents(services)


async def test_the_sweep_passes_through_the_facade_and_the_row_shows_the_last_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _folder_with(tmp_path, "papeles", "contrato.md")
    _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, folder) as services:
        assert _row(services, folder)["barrido"] is None
        assert _row(services, folder)["estado"] == NOT_SWEPT

        await _up_to_date(services)

        row = _row(services, folder)
        assert isinstance(row["barrido"], datetime)
        assert row["indexados"] == 1
        assert row["estado"] == "barrida"
        await _shut_down_documents(services)


async def test_a_folder_without_grant_remains_without_permission_and_is_not_watched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    granted = _folder_with(tmp_path, "papeles", "contrato.md")
    foreign = _folder_with(tmp_path, "ajenos", "secreto.md")
    factory = _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, granted, foreign, grant=[granted]) as services:
        await _up_to_date(services)

        assert _row(services, granted)["estado"] == "barrida"
        assert _row(services, granted)["indexados"] == 1
        assert _row(services, foreign)["estado"] == NO_PERMISSION
        assert _row(services, foreign)["indexados"] == 0
        assert list(factory.created) == [str(granted.resolve())]
        await _shut_down_documents(services)


async def test_retiring_the_grant_keeps_the_folder_out_of_the_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roles = _folder_with(tmp_path, "papeles", "contrato.md")
    _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, roles) as services:
        await _up_to_date(services)
        [document] = services._documents_repo.by_folder(str(roles.resolve()))
        assert _row(services, roles)["indexados"] == 1
        documents = services.documents
        assert documents is not None
        assert len(await documents.search("fianza", k=5)) == 1
        assert services.document_path(document.id) is not None

        (tmp_path / "proveedores.toml").write_text(_toml_documents(roles), encoding="utf-8")
        services.reload()
        await _up_to_date(services)

        row = _row(services, roles)
        assert row["estado"] == NO_PERMISSION
        assert row["indexados"] == 1, "la fila tiene que seguir diciendo que hay algo dentro"
        assert services._documents_repo.by_folder(str(roles.resolve())) != []
        assert _account(services, "trozos") == 1
        assert _account(services, "vec_trozos") == 1
        reloaded = services.documents
        assert reloaded is not None
        assert await reloaded.search("fianza", k=5) == ()
        turn = reloaded.prepare_turn(1)
        assert turn is not None
        assert await reloaded.retrieve(turn, "fianza") == ((), False)
        assert services.document_path(document.id) is None
        await _shut_down_documents(services)


async def test_a_broken_providers_toml_grants_nothing_and_does_not_purge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roles = _folder_with(tmp_path, "papeles", "contrato.md")
    _no_real_guardians(monkeypatch)
    config = tmp_path / "proveedores.toml"
    good = config.read_bytes
    with _open_with_documents(tmp_path, roles) as services:
        await _up_to_date(services)
        whole = good()
        documents = services.documents
        assert documents is not None
        assert len(await documents.search("fianza", k=5)) == 1

        config.write_text("[[proveedor\nid = 'x'\n", encoding="utf-8")
        services.reload()

        assert services._guardian is None
        assert services.documents is documents
        assert _row(services, roles)["estado"] == NO_PERMISSION
        assert await documents.search("fianza", k=5) == ()
        assert _account(services, "documentos") == 1
        assert _account(services, "trozos") == 1
        assert _account(services, "vec_trozos") == 1

        config.write_bytes(whole)
        services.reload()
        await _up_to_date(services)

        round_ = services.documents
        assert round_ is not None
        assert len(await round_.search("fianza", k=5)) == 1
        assert _row(services, roles)["indexados"] == 1
        await _shut_down_documents(services)


async def test_the_row_states_without_permission_for_a_folder_already_swept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roles = _folder_with(tmp_path, "papeles", "contrato.md")
    _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, roles) as services:
        await _up_to_date(services)
        assert _row(services, roles)["estado"] == "barrida"

        (tmp_path / "proveedores.toml").write_text(_toml_documents(roles), encoding="utf-8")
        services.reload()
        await _up_to_date(services)

        row = _row(services, roles)
        assert row["estado"] == NO_PERMISSION
        assert row["barrido"] is not None
        await _shut_down_documents(services)


async def test_the_row_explains_it_has_no_permission_and_causes_are_distinct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    protected = _folder_with(tmp_path, ".env.d", "uno.md")
    without_grant = _folder_with(tmp_path, "ajenos", "dos.md")
    _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, protected, without_grant, grant=[protected]) as services:
        await _up_to_date(services)

        t2_row = _row(services, protected)
        empty_row = _row(services, without_grant)

        assert t2_row["estado"] == NO_PERMISSION
        assert empty_row["estado"] == NO_PERMISSION
        assert t2_row["motivo"], "la protegida tiene que decir que lo está"
        assert empty_row["motivo"], "y la no concedida, que le falta el permiso"
        assert t2_row["motivo"] != empty_row["motivo"], (
            "dos causas distintas con el mismo texto dejan al usuario sin saber cuál de las dos puede arreglar"
        )
        assert "protegid" in str(t2_row["motivo"])
        await _shut_down_documents(services)


async def test_without_permission_the_row_does_not_drag_the_reason_of_the_last_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roles = _folder_with(tmp_path, "papeles", "contrato.md")
    _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, roles) as services:
        await _up_to_date(services)
        shutil.rmtree(roles)
        services.reindex_folder(roles)
        await asyncio.gather(*services._documents_tasks)

        granted = _row(services, roles)
        assert granted["estado"] == "no existe"
        assert granted["motivo"], "concedida, el motivo del sistema SI se dice"

        services.reload()
        await _up_to_date(services)

        round_ = _row(services, roles)
        assert round_["estado"] == "no existe", "una carpeta que no esta no es «sin permiso»"
        assert round_["motivo"], "y su motivo sigue siendo el suyo"

        roles.mkdir()
        (tmp_path / "proveedores.toml").write_text(_toml_documents(roles), encoding="utf-8")
        services.reload()
        await _up_to_date(services)

        row = _row(services, roles)
        assert row["estado"] == NO_PERMISSION
        assert row["barrido"] is not None, "la pasada sigue apuntada"
        assert row["motivo"], "el motivo del PERMISO si va: es el vigente"
        assert str(granted["motivo"]) not in str(row["motivo"]), (
            "pero el de la pasada anterior no se arrastra: explicaria otra cosa"
        )
        assert "permiso" in str(row["motivo"]) or "permitid" in str(row["motivo"])
        await _shut_down_documents(services)


async def test_reindexing_a_folder_without_grant_does_not_index_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    granted = _folder_with(tmp_path, "papeles", "contrato.md")
    foreign = _folder_with(tmp_path, "ajenos", "secreto.md")
    _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, granted, foreign, grant=[granted]) as services:
        await _up_to_date(services)

        services.reindex_folder(foreign)
        await asyncio.gather(*services._documents_tasks)

        assert services._documents_repo.by_folder(str(foreign.resolve())) == []
        assert _row(services, foreign)["indexados"] == 0
        assert _row(services, foreign)["estado"] == NO_PERMISSION
        services.reindex_folder(granted)
        await asyncio.gather(*services._documents_tasks)
        assert _row(services, granted)["indexados"] == 1
        await _shut_down_documents(services)


async def test_folder_watch_without_grant_does_not_index_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    granted = _folder_with(tmp_path, "papeles", "contrato.md")
    foreign = _folder_with(tmp_path, "ajenos", "secreto.md")
    _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, granted, foreign, grant=[granted]) as services:
        await _up_to_date(services)

        assert await services._on_index(foreign, "secreto.md") is False
        assert await services._on_index(foreign, WHOLE_FOLDER) is False

        assert services._documents_repo.by_folder(str(foreign.resolve())) == []
        (granted / "factura.md").write_text("# factura\n\nla fianza\n", encoding="utf-8")
        assert await services._on_index(granted, "factura.md") is False
        assert len(services._documents_repo.by_folder(str(granted.resolve()))) == 2
        await _shut_down_documents(services)


async def test_callback_redirects_entire_folder_to_rescan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _folder_with(tmp_path, "papeles", "contrato.md")
    _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, folder) as services:
        await _up_to_date(services)
        (folder / "factura.md").write_text("# factura\n\notra cosa\n", encoding="utf-8")

        requeue = await services._on_index(folder, WHOLE_FOLDER)

        assert requeue is False
        assert _row(services, folder)["indexados"] == 2
        await _shut_down_documents(services)


async def test_directing_the_whole_folder_to_index_would_index_nothing_and_silently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _folder_with(tmp_path, "papeles", "contrato.md")
    _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, folder) as services:
        documents = services.documents
        assert documents is not None

        result = await documents._sweeper.index(folder, WHOLE_FOLDER)

        assert (result.state, result.requeue, result.error) == (None, False, False)
        assert _row(services, folder)["indexados"] == 0
        await services._on_index(folder, WHOLE_FOLDER)
        assert _row(services, folder)["indexados"] == 1
        await _shut_down_documents(services)


async def test_callback_redirects_loose_file_to_index_only_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _folder_with(tmp_path, "papeles")
    _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, folder) as services:
        await _up_to_date(services)
        (folder / "uno.md").write_text("# uno\n\nla fianza\n", encoding="utf-8")
        (folder / "dos.md").write_text("# dos\n\nla fianza\n", encoding="utf-8")

        requeue = await services._on_index(folder, "uno.md")

        assert requeue is False
        assert [d.path for d in services._documents_repo.by_folder(str(folder.resolve()))] == ["uno.md"]
        await _shut_down_documents(services)


async def test_on_indexing_does_not_emit_own_cancelation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _folder_with(tmp_path, "papeles", "contrato.md")
    _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, folder) as services:
        documents = services.documents
        assert documents is not None

        async def bursts(that: Path, path: str) -> bool:
            raise asyncio.CancelledError

        monkeypatch.setattr(documents, "index", bursts)

        assert await services._on_index(folder, "contrato.md") is False
        assert any("canceló" in notice for notice in services.documents_notices)
        await _shut_down_documents(services)


async def test_on_indexing_prevents_closing_cancelation_from_rising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _folder_with(tmp_path, "papeles", "contrato.md")
    _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, folder) as services:
        documents = services.documents
        assert documents is not None
        inside = asyncio.Event()

        async def wait_time(that: Path, path: str) -> bool:
            inside.set()
            await asyncio.sleep(30)
            return False

        monkeypatch.setattr(documents, "index", wait_time)
        task = asyncio.create_task(services._on_index(folder, "contrato.md"))
        await inside.wait()

        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task
        assert services.documents_notices == ()
        await _shut_down_documents(services)


async def test_the_sweep_and_a_reindex_of_the_same_folder_do_not_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _folder_with(tmp_path, "papeles", "contrato.md")
    _no_real_guardians(monkeypatch)
    inside = 0
    peak = 0
    times = 0
    for_real = Sweeper.sweep

    async def counting(self: Sweeper, that: Path) -> object:
        nonlocal inside, peak, times
        inside += 1
        times += 1
        peak = max(peak, inside)
        try:
            await asyncio.sleep(0)
            return await for_real(self, that)
        finally:
            inside -= 1

    monkeypatch.setattr(Sweeper, "sweep", counting)
    with _open_with_documents(tmp_path, folder) as services:
        await services.start_documents()
        services.reindex_folder(folder)
        await asyncio.gather(*services._documents_tasks)

        assert peak == 1, "dos barridos de la misma carpeta a la vez"
        assert times == 2
        assert _row(services, folder)["indexados"] == 1
        await _shut_down_documents(services)


async def test_two_overlapping_starts_do_not_scan_the_same_folder_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _folder_with(tmp_path, "papeles", "contrato.md")
    _no_real_guardians(monkeypatch)
    times = 0
    for_real = Sweeper.sweep

    async def slow(self: Sweeper, that: Path) -> object:
        nonlocal times
        times += 1
        await asyncio.sleep(0.05)
        return await for_real(self, that)

    monkeypatch.setattr(Sweeper, "sweep", slow)
    with _open_with_documents(tmp_path, folder) as services:
        await services.start_documents()
        await services.start_documents()
        await asyncio.gather(*services._documents_tasks)

        assert times == 1, "la misma carpeta barrida dos veces sin haber cambiado"
        assert _row(services, folder)["indexados"] == 1
        await _shut_down_documents(services)


async def test_a_sweep_that_blows_up_reaches_the_footer_of_the_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _folder_with(tmp_path, "papeles", "contrato.md")
    _no_real_guardians(monkeypatch)

    async def bursts(self: Sweeper, that: Path) -> object:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(Sweeper, "sweep", bursts)
    with _open_with_documents(tmp_path, folder) as services:
        await services.start_documents()
        await asyncio.gather(*services._documents_tasks, return_exceptions=True)
        await asyncio.sleep(0)

        assert any("barrido de documentos" in notice for notice in services.documents_notices)
        assert "database is locked" in services.documents_notices[-1]
        assert services._documents_tasks == set()

        services.reindex_folder(folder)
        await asyncio.gather(*services._documents_tasks, return_exceptions=True)
        await asyncio.sleep(0)

        assert len(services.documents_notices) == 2
        assert "database is locked" in services.documents_notices[-1]
        assert services._documents_tasks == set()
        await _shut_down_documents(services)


async def test_a_sweep_that_blows_up_is_retryed_on_reload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _folder_with(tmp_path, "papeles", "contrato.md")
    _no_real_guardians(monkeypatch)
    times = 0
    for_real = Sweeper.sweep

    async def once_bad(self: Sweeper, that: Path) -> object:
        nonlocal times
        times += 1
        if times == 1:
            raise sqlite3.OperationalError("database is locked")
        return await for_real(self, that)

    monkeypatch.setattr(Sweeper, "sweep", once_bad)
    with _open_with_documents(tmp_path, folder) as services:
        await services.start_documents()
        await asyncio.gather(*services._documents_tasks, return_exceptions=True)
        await asyncio.sleep(0)
        assert _row(services, folder)["indexados"] == 0

        services.reload()
        await _up_to_date(services)

        assert times == 2
        assert _row(services, folder)["indexados"] == 1
        await _shut_down_documents(services)


async def test_a_removed_and_restored_folder_is_not_purged_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _folder_with(tmp_path, "papeles", "contrato.md")
    _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, folder) as services:
        await _up_to_date(services)
        assert _account(services, "documentos") == 1

        services.remove_folder(str(folder))
        await _up_to_date(services)
        assert _account(services, "documentos") == 0

        services.add_folder(str(folder))
        await _up_to_date(services)
        assert _account(services, "documentos") == 1

        services.reload()
        await _up_to_date(services)

        assert _account(services, "documentos") == 1
        assert _account(services, "trozos") == 1
        assert _row(services, folder)["indexados"] == 1
        await _shut_down_documents(services)


async def test_the_two_spellings_of_a_folder_take_the_same_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roles = _folder_with(tmp_path, "papeles", "contrato.md")
    link = tmp_path / "link"
    _no_real_guardians(monkeypatch)
    inside = 0
    peak = 0
    seen_items: list[str] = []
    for_real = Sweeper.sweep

    async def counting(self: Sweeper, that: Path) -> object:
        nonlocal inside, peak
        inside += 1
        peak = max(peak, inside)
        seen_items.append(str(that))
        try:
            await asyncio.sleep(0)
            return await for_real(self, that)
        finally:
            inside -= 1

    monkeypatch.setattr(Sweeper, "sweep", counting)
    with _open_with_documents(tmp_path, link, grant=[tmp_path]) as services:
        assert services._documents_config.folders == (link,)
        _junction(link, roles)
        await _up_to_date(services)
        assert services._resolved_items == {ntpath.normcase(str(link)): roles.resolve()}
        facade = services.documents
        assert facade is not None
        assert len(await facade.search("fianza", k=5)) == 1
        seen_items.clear()
        peak = 0

        services.reindex_folder(roles)
        services.reindex_folder(link)
        await asyncio.gather(*services._documents_tasks)

        assert peak == 1, "dos barridos de la misma carpeta, uno por cada grafia"
        assert seen_items == [str(roles), str(link)]
        assert _row(services, link)["indexados"] == 1
        await _shut_down_documents(services)


async def test_remove_a_folder_also_deletes_rows_of_resolved_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roles = _folder_with(tmp_path, "papeles", "contrato.md")
    link = tmp_path / "link"
    _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, link, grant=[tmp_path]) as services:
        _junction(link, roles)
        await _up_to_date(services)
        assert services._documents_repo.by_folder(str(roles.resolve())) != []
        assert services._documents_repo.by_folder(str(link)) == []
        assert _account(services, "trozos") == 1

        services.remove_folder(str(link))
        await _up_to_date(services)

        assert services._documents_config.folders == ()
        assert _account(services, "documentos") == 0
        assert _account(services, "trozos") == 0
        assert _account(services, "vec_trozos") == 0
        await _shut_down_documents(services)


async def test_reload_with_another_list_adds_removes_and_rescans_only_what_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remains = _folder_with(tmp_path, "queda", "uno.md")
    goes_away = _folder_with(tmp_path, "goes_away", "dos.md")
    arrives = _folder_with(tmp_path, "llega", "tres.md")
    _no_real_guardians(monkeypatch)
    sweeps: list[str] = []
    for_real = Sweeper.sweep

    async def pointing(self: Sweeper, that: Path) -> object:
        sweeps.append(that.name)
        return await for_real(self, that)

    monkeypatch.setattr(Sweeper, "sweep", pointing)
    with _open_with_documents(tmp_path, remains, goes_away) as services:
        await _up_to_date(services)
        assert sweeps == ["queda", "goes_away"]
        assert _row(services, goes_away)["indexados"] == 1
        config = tmp_path / "proveedores.toml"
        config.write_text(_toml_documents(remains, arrives), encoding="utf-8")
        add_folder(config, str(remains.resolve()))
        add_folder(config, str(arrives.resolve()))

        services.reload()
        await _up_to_date(services)

        assert sweeps == ["queda", "goes_away", "llega"], "se rebarrio lo que no cambio"
        assert services._documents_repo.by_folder(str(goes_away.resolve())) == [], (
            "la carpeta quitada dejo sus documentos dentro"
        )
        assert _row(services, arrives)["indexados"] == 1
        assert _row(services, remains)["indexados"] == 1
        await _shut_down_documents(services)


async def test_a_reload_does_not_empty_the_last_sweep_column(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _folder_with(tmp_path, "papeles", "contrato.md")
    _no_real_guardians(monkeypatch)
    sweeps: list[str] = []
    for_real = Sweeper.sweep

    async def pointing(self: Sweeper, that: Path) -> object:
        sweeps.append(that.name)
        return await for_real(self, that)

    monkeypatch.setattr(Sweeper, "sweep", pointing)
    with _open_with_documents(tmp_path, folder) as services:
        await _up_to_date(services)
        before = _row(services, folder)["barrido"]
        assert isinstance(before, datetime)

        services.reload()
        await _up_to_date(services)

        assert sweeps == ["papeles"], "se rebarrio lo que no habia cambiado"
        row = _row(services, folder)
        assert row["barrido"] == before
        assert row["estado"] == "barrida"
        await _shut_down_documents(services)


async def test_reload_with_another_embeddings_requeues_the_two_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _folder_with(tmp_path, "papeles", "contrato.md")
    _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, folder, factory=_FactoryWithModel()) as services:
        conv = services.create_conversation("c")
        services._fragments.add(conv, 1, "la fianza del piso", datetime.now(UTC))
        services.start_memory()
        await _up_to_date(services)
        memory, documents = services.memory, services.documents
        assert memory is not None and documents is not None
        await memory._index.vectorize_pending_once()
        await documents._index.vectorize_pending_once()
        assert services._fragments.count()[1] == 0
        assert services._chunks.count()[1] == 0
        (tmp_path / "proveedores.toml").write_text(
            _toml_documents(folder, extra='\n[memoria]\nembeddings = "otro-modelo"\n'),
            encoding="utf-8",
        )
        add_folder(tmp_path / "proveedores.toml", str(folder.resolve()))

        services.reload()
        services.start_memory()

        assert services._fragments.count()[1] == 1
        assert services._chunks.count()[1] == 1
        await _shut_down_documents(services)


async def test_mcp_debut_restart_documents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _folder_with(tmp_path, "papeles", "contrato.md")
    vigilante_factory = _no_real_guardians(monkeypatch)
    config = tmp_path / "proveedores.toml"
    config.write_text(
        _granted(MCP_DEMO) + f'\n[documentos]\ncarpetas = ["{folder.as_posix()}"]\n',
        encoding="utf-8",
    )
    add_folder(config, str(folder.resolve()))
    mcp_factory = _FakeMcpFactory()
    with Services.open_(
        tmp_path / "t.db",
        config,
        mcp_client_factory=mcp_factory,
        embedder_factory=_EmbedderFactory(),
    ) as services:
        await _up_to_date(services)
        first_one = services.watch
        assert first_one is not None and first_one.watched_items == (folder.resolve(),)

        await services.start_mcp()
        await asyncio.gather(*services._documents_tasks)

        assert "demo__eco" in _registry_names(services), "el estreno rearmo el nucleo"
        documents = services.documents
        second_one = services.watch
        assert documents is not None and second_one is not None
        assert second_one is not first_one, "el rearmado tiene que construir una nueva"
        assert documents._index._task is not None, "la fachada viva sin vectorizador"
        assert second_one.watched_items == (folder.resolve(),), "la vigilancia nueva sin hilos"
        first, second = vigilante_factory.all_items
        assert (first.stopped, second.stopped) == (1, 0)
        await _shut_down_documents(services)


async def test_close_documents_for_watchdogs_and_cancel_vectorizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _folder_with(tmp_path, "papeles", "contrato.md")
    factory = _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, folder) as services:
        await _up_to_date(services)
        documents = services.documents
        assert documents is not None
        task = documents._index._task
        assert task is not None and task.done() is False

        await services.close_documents()

        assert factory.created[str(folder.resolve())].stopped == 1
        assert task.done() is True
        assert services._documents_tasks == set()
        assert services.documents is None
        await services.close_memory()


async def test_the_shutdown_of_documents_is_terminal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _folder_with(tmp_path, "papeles", "contrato.md")
    factory = _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, folder) as services:
        await services.close_documents()

        services.reload()
        await _up_to_date(services)

        assert services.documents is None
        assert services.watch is None
        assert factory.created == {}
        await services.close_memory()


def _no_documents(tmp_path: Path) -> Services:
    return _open(tmp_path, "[[proveedor]\nid = 'roto'\n")


def test_without_facade_document_writes_notify(tmp_path: Path) -> None:
    with _no_documents(tmp_path) as services:
        assert services.documents is None

        for call_made in (
            lambda: services.add_folder("C:/papeles"),
            lambda: services.remove_folder("C:/papeles"),
            lambda: services.reindex_folder(Path("C:/papeles")),
        ):
            with pytest.raises(RuntimeError, match=NO_DOCUMENTS):
                call_made()


def test_without_facade_account_state_true_chunks(tmp_path: Path) -> None:
    with _no_documents(tmp_path) as services:
        document = services._documents_repo.high(
            "C:/papeles",
            "contrato.md",
            size=1,
            mtime_ns=1,
            hash_="h",
            pages=None,
            state=DocumentState.INDEXED,
        )
        services._chunks.add_batch(document, [(0, "l. 1", "Fianza", "la fianza")])

        state = services.documents_state()

        assert state["fragments"] == 1
        assert state["pending_ones"] == 1
        assert state["error"] == UNARMED_DOCUMENTS
        assert state["vectors"] is False
        assert services.document_path(document) is None


def test_with_section_shutdown_state_says_it_in_other_words(tmp_path: Path) -> None:
    with _open_with_documents(tmp_path, active=False) as services:
        assert services.documents_state()["error"] == DOCUMENTS_OFF


def test_without_facade_window_still_listing_folders(tmp_path: Path) -> None:
    folder = tmp_path / "papeles"
    folder.mkdir()
    with _open_with_documents(tmp_path, folder, active=False) as services:
        services._documents_repo.high(
            str(folder.resolve()),
            "contrato.md",
            size=1,
            mtime_ns=1,
            hash_="h",
            pages=None,
            state=DocumentState.INDEXED,
        )

        [row] = services.documents_folders()

        assert row["carpeta"] == str(folder.resolve())
        assert row["indexados"] == 1


async def test_add_folder_writes_toml_reloads_and_scans_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    new = _folder_with(tmp_path, "papeles", "contrato.md")
    _no_real_guardians(monkeypatch)
    config = tmp_path / "proveedores.toml"
    with _open_with_documents(tmp_path) as services:
        add_folder(config, str(new.resolve()))
        services.reload()

        services.add_folder(str(new.resolve()))
        await _up_to_date(services)

        assert read_toml(config)["documentos"]["carpetas"] == [str(new.resolve())]
        assert _row(services, new)["indexados"] == 1
        await _shut_down_documents(services)


def test_adding_a_path_rejected_by_battery_does_not_touch_toml(tmp_path: Path) -> None:
    roles = tmp_path / "papeles"
    roles.mkdir()
    config = tmp_path / "proveedores.toml"
    with _open_with_documents(tmp_path, roles) as services:
        before = config.read_bytes()

        for bad in (r"\\servidor\recurso\papeles", "papeles", "CON"):
            with pytest.raises(RuntimeError, match="No se puede añadir"):
                services.add_folder(bad)

        assert config.read_bytes() == before, "el TOML no se toca"
        assert services.problem is None, "y el nucleo sigue en pie"
        assert services.documents is not None
        assert [f["carpeta"] for f in services.documents_folders()] == [str(roles.resolve())]

        another = tmp_path / "otros"
        another.mkdir()
        services.add_folder(str(another))

        assert str(another.resolve()) in read_toml(config)["documentos"]["carpetas"]


def test_add_existing_folder_does_not_touch_file(tmp_path: Path) -> None:
    folder = tmp_path / "papeles"
    folder.mkdir()
    config = tmp_path / "proveedores.toml"
    with _open_with_documents(tmp_path, folder) as services:
        before = config.read_bytes()

        services.add_folder(str(folder.resolve()).upper())

        assert config.read_bytes() == before


async def test_remove_folder_removes_it_from_toml_and_deletes_its_documents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _folder_with(tmp_path, "papeles", "contrato.md")
    another = _folder_with(tmp_path, "otros", "nota.md")
    _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, folder, another) as services:
        await _up_to_date(services)
        assert services._chunks.count()[0] == 2

        services.remove_folder(str(folder.resolve()))
        await _up_to_date(services)

        assert read_toml(tmp_path / "proveedores.toml")["documentos"]["carpetas"] == [another.as_posix()]
        assert services._documents_repo.by_folder(str(folder.resolve())) == []
        assert len(services._documents_repo.by_folder(str(another.resolve()))) == 1
        await _shut_down_documents(services)


def test_write_folders_preserves_rest_of_section_and_file(
    tmp_path: Path,
) -> None:
    config = tmp_path / "proveedores.toml"
    with _open_with_documents(tmp_path, extra="trozos = 5\n# una nota del usuario\n") as services:
        services.write_folders(["C:/papeles", "D:/otros"])

        data = read_toml(config)
        assert data["documentos"]["carpetas"] == ["C:/papeles", "D:/otros"]
        assert data["documentos"]["trozos"] == 5
        assert "# una nota del usuario" in config.read_text(encoding="utf-8")
        assert data["proveedor"][0]["id"] == "local"


async def test_reindex_folder_rescans_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _folder_with(tmp_path, "papeles", "contrato.md")
    _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, folder) as services:
        await _up_to_date(services)
        (folder / "factura.md").write_text("# factura\n\nla fianza\n", encoding="utf-8")

        services.reindex_folder(folder)

        assert _row(services, folder)["indexados"] == 1, "no esperó a la tarea"
        await asyncio.gather(*services._documents_tasks)
        assert _row(services, folder)["indexados"] == 2
        await _shut_down_documents(services)


def test_granting_a_junction_to_a_prohibited_root_does_not_work(tmp_path: Path) -> None:
    roles = tmp_path / "papeles"
    roles.mkdir()
    shortcut = tmp_path / "atajo_a_la_raiz"
    _junction(shortcut, Path(tmp_path.anchor))
    config = tmp_path / "proveedores.toml"
    with _open_with_documents(tmp_path, roles, grant=[]) as services:
        with pytest.raises(RuntimeError, match="raíz de una unidad"):
            services.grant_folder(str(shortcut))
        assert permissions_config(read_toml(config)).folders == ()

        services.grant_folder(str(roles))

        assert permissions_config(read_toml(config)).folders == (str(roles.resolve()),)


async def test_granting_a_denied_folder_does_not_index_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    banned = _folder_with(tmp_path, "vetada", "diario.md")
    ordinary = _folder_with(tmp_path, "papeles", "contrato.md")
    _no_real_guardians(monkeypatch)
    config = tmp_path / "proveedores.toml"
    with _open_with_documents(tmp_path, banned, ordinary, grant=[]) as services:
        add_denied(config, str(banned.resolve()))
        services.reload()
        await _up_to_date(services)

        with pytest.raises(RuntimeError, match="denegadas"):
            services.grant_folder(str(banned))
        services.grant_folder(str(ordinary))
        await _up_to_date(services)

        assert _row(services, banned)["estado"] == NO_PERMISSION
        assert _row(services, banned)["indexados"] == 0
        assert _row(services, ordinary)["estado"] == "barrida"
        assert _row(services, ordinary)["indexados"] == 1
        await _shut_down_documents(services)


async def test_granting_the_folder_allows_it_to_write_and_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    roles = _folder_with(tmp_path, "papeles", "contrato.md")
    _no_real_guardians(monkeypatch)
    config = tmp_path / "proveedores.toml"
    with _open_with_documents(tmp_path, roles, grant=[]) as services:
        await _up_to_date(services)
        assert _row(services, roles)["estado"] == NO_PERMISSION
        assert _row(services, roles)["indexados"] == 0

        services.grant_folder(str(roles.resolve()))
        await _up_to_date(services)

        assert permissions_config(read_toml(config)).folders == (str(roles.resolve()),)
        assert _row(services, roles)["estado"] == "barrida"
        assert _row(services, roles)["indexados"] == 1
        await _shut_down_documents(services)


async def test_granting_raises_its_watcher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    roles = _folder_with(tmp_path, "papeles", "contrato.md")
    factory = _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, roles, grant=[]) as services:
        await _up_to_date(services)
        assert list(factory.created) == []

        services.grant_folder(str(roles.resolve()))
        await _up_to_date(services)

        assert list(factory.created) == [str(roles.resolve())]
        await _shut_down_documents(services)


def test_grant_a_folder_that_the_guardian_does_not_grant_raises(tmp_path: Path) -> None:
    folder = tmp_path / "papeles"
    folder.mkdir()
    config = tmp_path / "proveedores.toml"
    with _open_with_documents(tmp_path, folder, grant=[]) as services:
        root = Path(tmp_path.anchor)

        with pytest.raises(RuntimeError) as failure:
            services.grant_folder(str(root))

        assert str(failure.value) == COULD_NOT_GRANT.format(folder=str(root), reason="es la raíz de una unidad")
        assert permissions_config(read_toml(config)).folders == ()


def test_granting_without_guardian_launches_and_the_reason_does_not_say_it_can(
    tmp_path: Path,
) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text("esto no es TOML [[[", encoding="utf-8")
    with Services.open_(tmp_path / "t.db", config) as services:
        assert services._guardian is None

        assert services.reason_not_to_grant("D:/papeles") == NO_PERMISSIONS
        with pytest.raises(RuntimeError, match=NO_PERMISSIONS):
            services.grant_folder("D:/papeles")


def test_reason_for_not_granting_answers_what_guardian_says(tmp_path: Path) -> None:
    folder = tmp_path / "papeles"
    folder.mkdir()
    with _open_with_documents(tmp_path, folder) as services:
        assert services.reason_not_to_grant(str(folder)) == ""
        assert services.reason_not_to_grant(tmp_path.anchor) == "es la raíz de una unidad"


async def test_document_answers_by_id_and_filters_undeclared_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _folder_with(tmp_path, "papeles", "contrato.md")
    _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path, folder) as services:
        await _up_to_date(services)
        [document] = services._documents_repo.by_folder(str(folder.resolve()))

        assert services.document_path(document.id) == folder.resolve() / "contrato.md"

        foreign = services._documents_repo.high(
            "C:/fuera",
            "secreto.md",
            size=1,
            mtime_ns=1,
            hash_="h",
            pages=None,
            state=DocumentState.INDEXED,
        )
        assert services.document_path(foreign) is None
        await _shut_down_documents(services)


def test_document_notices_also_carry_the_watch_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _no_real_guardians(monkeypatch)
    with _open_with_documents(tmp_path) as services:
        watch = services.watch
        assert watch is not None
        watch._note("no se pudo vigilar «C:/x»")
        services.add_documents_notice("el índice no arrancó")

        assert services.documents_notices == (
            "el índice no arrancó",
            "no se pudo vigilar «C:/x»",
        )


_DOCUMENTS_SCRIPT = (
    "import asyncio, gc, sys\n"
    "from pathlib import Path\n"
    "from proyecto_y.app.services import Services\n"
    "async def vida(services):\n"
    "    services.start_memory()\n"
    "    await services.start_documents()\n"
    "    await asyncio.sleep(0)\n"
    "    await services.close_documents()\n"
    "    await services.close_memory()\n"
    "    services.close()\n"
    "    print('tareas', len(services._documents_tasks))\n"
    "services = Services.open_(Path(sys.argv[1]), Path(sys.argv[2]))\n"
    "loop = asyncio.new_event_loop()\n"
    "loop.run_until_complete(vida(services))\n"
    "loop.close()\n"
    "gc.collect()\n"
    "print('fin')\n"
)


def test_the_shutdown_of_documents_does_not_leave_even_one_task_alive(tmp_path: Path) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-c", _DOCUMENTS_SCRIPT, str(tmp_path / "t.db"), str(config)],
        capture_output=True,
        text=True,
        check=False,
        timeout=DEADLINE_SUBPROCESS,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.split() == ["tareas", "0", "fin"]
    assert "Task was destroyed" not in result.stderr
    assert "Task exception was never retrieved" not in result.stderr
    assert result.stderr == ""


class _Asked(FakeProvider):
    def __init__(
        self,
        *,
        wait_time: asyncio.Event | None = None,
        bursts: Exception | None = None,
        name: str = "fake",
        is_remote: bool = False,
        reasons: bool | None = False,
    ) -> None:
        super().__init__(name=name, is_remote=is_remote, reasons=reasons)
        self.questions = 0
        self._wait_time = wait_time
        self._bursts = bursts

    async def can_reason(self) -> bool | None:
        self.questions += 1
        if self._wait_time is not None:
            await self._wait_time.wait()
        if self._bursts is not None:
            raise self._bursts
        return await super().can_reason()


class _LocalWithoutQuestion:
    def __init__(self, name: str) -> None:
        self._fake = FakeProvider(name=name)
        self.name = name
        self.model = "mudo-1"
        self.supports_tools = True
        self.supports_images = False
        self.context_limit = 8192
        self.is_remote = False

    def count_tokens(self, messages: Sequence[Message]) -> int:
        return self._fake.count_tokens(messages)

    def stream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        cancel: CancelToken,
        think: bool = False,
    ) -> AsyncIterator[StreamEvent]:
        return self._fake.stream(messages, tools=tools, cancel=cancel, think=think)


def _with_catalog(tmp_path: Path, providers: dict[str, object]) -> Services:
    services = _open(tmp_path, ONLY_LOCAL)
    services.use_catalog(ProviderCatalog(providers))  # type: ignore[arg-type]
    return services


async def test_check_reasoning_question_only_locals_that_can_answer(
    tmp_path: Path,
) -> None:
    cloud = _Asked(name="nube", is_remote=True, reasons=True)
    home = _Asked(name="casa", reasons=True)
    mute = _LocalWithoutQuestion("mudo")
    with _with_catalog(tmp_path, {"nube": cloud, "casa": home, "mudo": mute}) as services:
        await services.check_reasoning()

        assert cloud.questions == 0
        assert home.questions == 1
        assert services.catalog is not None
        assert services.catalog.get("casa") is home
        assert services.reasoning_available("casa") == (True, "")
        assert services.reasoning_available("nube") == (False, REASON_ONLY_LOCAL)
        assert services.reasoning_available("mudo") == (False, REASON_ONLY_LOCAL)


def test_reasons_have_the_spec_text() -> None:
    assert REASON_UNKNOWN == "Este modelo no sabe pensar"
    assert REASON_FAILED == "No se pudo preguntar a Ollama si este modelo sabe pensar"
    assert REASON_ONLY_LOCAL == "Solo los modelos locales de Ollama enseñan su razonamiento"
    assert REASON_CHECKING == "Comprobando si este modelo sabe pensar…"


async def test_model_that_cannot_think_and_one_that_cannot_answer_provide_different_reasons(
    tmp_path: Path,
) -> None:
    does_not_know = _Asked(name="does_not_know", reasons=False)
    silenced = _Asked(name="callado", reasons=None)
    with _with_catalog(tmp_path, {"does_not_know": does_not_know, "callado": silenced}) as services:
        await services.check_reasoning()

        assert services.reasoning_available("does_not_know") == (False, REASON_UNKNOWN)
        assert services.reasoning_available("callado") == (False, REASON_FAILED)


async def test_before_the_first_check_the_reason_is_checking(
    tmp_path: Path,
) -> None:
    home = _Asked(name="casa", reasons=True)
    cloud = _Asked(name="nube", is_remote=True, reasons=True)
    with _with_catalog(tmp_path, {"casa": home, "nube": cloud}) as services:
        assert services.reasoning_available("casa") == (False, REASON_CHECKING)
        assert services.reasoning_available(None) == (False, REASON_CHECKING)
        assert services.reasoning_available("nube") == (False, REASON_ONLY_LOCAL)

        await services.check_reasoning()

        assert services.reasoning_available("casa") == (True, "")


async def test_a_question_that_does_not_return_in_time_stays_as_unable_to_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(services_module, "REASONING_CHECK_SECONDS", 0.05)
    hung = _Asked(name="colgado", wait_time=asyncio.Event(), reasons=True)
    behind = _Asked(name="detras", reasons=True)
    with _with_catalog(tmp_path, {"colgado": hung, "detras": behind}) as services:
        await asyncio.wait_for(services.check_reasoning(), 5.0)

        assert hung.questions == 1
        assert services.reasoning_available("colgado") == (False, REASON_FAILED)
        assert services.reasoning_available("detras") == (True, "")


def test_question_deadline_is_five_seconds() -> None:
    assert services_module.REASONING_CHECK_SECONDS == 5.0


@pytest.mark.parametrize(
    "error",
    [RecursionError("json anidado"), RuntimeError("inesperado")],
    ids=["recursion", "runtime"],
)
async def test_a_question_that_blows_up_stays_as_unable_to_complete_and_does_not_raise(
    tmp_path: Path, error: Exception
) -> None:
    broken = _Asked(name="roto", bursts=error, reasons=True)
    behind = _Asked(name="detras", reasons=True)
    with _with_catalog(tmp_path, {"roto": broken, "detras": behind}) as services:
        await services.check_reasoning()

        assert services.reasoning_available("roto") == (False, REASON_FAILED)
        assert services.reasoning_available("detras") == (True, "")


async def test_cancellation_of_verification_does_not_swallow(
    tmp_path: Path,
) -> None:
    hung = _Asked(name="colgado", wait_time=asyncio.Event(), reasons=True)
    with _with_catalog(tmp_path, {"colgado": hung}) as services:
        task = asyncio.create_task(services.check_reasoning())
        while hung.questions == 0:
            await asyncio.sleep(0)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

        assert task.cancelled()
        assert services.reasoning_available("colgado") == (False, REASON_CHECKING)


@pytest.mark.parametrize(
    ("first", "reason"),
    [
        (_Asked(name="primero", reasons=False), REASON_UNKNOWN),
        (_LocalWithoutQuestion("primero"), REASON_ONLY_LOCAL),
    ],
    ids=["does_not_know", "no_sabe_contestar"],
)
async def test_auto_and_consult_check_router_local(tmp_path: Path, first: object, reason: str) -> None:
    cloud = _Asked(name="nube", is_remote=True, reasons=True)
    second = _Asked(name="segundo", reasons=True)
    providers = {"nube": cloud, "primero": first, "segundo": second}
    with _with_catalog(tmp_path, providers) as services:
        await services.check_reasoning()
        assert services.chat is not None
        assert services.chat._router.local() is first

        assert services.reasoning_available(None) == (False, reason)


async def test_auto_with_local_that_thinks_can(tmp_path: Path) -> None:
    cloud = _Asked(name="nube", is_remote=True, reasons=False)
    home = _Asked(name="casa", reasons=True)
    with _with_catalog(tmp_path, {"nube": cloud, "casa": home}) as services:
        await services.check_reasoning()

        assert services.reasoning_available(None) == (True, "")


async def test_auto_without_any_local_gives_reason_for_only_locals(tmp_path: Path) -> None:
    cloud = _Asked(name="nube", is_remote=True, reasons=True)
    with _with_catalog(tmp_path, {"nube": cloud}) as services:
        await services.check_reasoning()

        assert services.reasoning_available(None) == (False, REASON_ONLY_LOCAL)
        assert services.reasoning_available("no_existe") == (False, REASON_ONLY_LOCAL)


async def test_no_catalog_no_reasoning_and_no_launch(tmp_path: Path) -> None:
    with _open(tmp_path, None) as services:
        assert services.catalog is None
        await services.check_reasoning()

        assert services.reasoning_available(None) == (False, REASON_ONLY_LOCAL)
        assert services.reasoning_available("local") == (False, REASON_ONLY_LOCAL)


async def test_reload_checks_again_until_next_check(
    tmp_path: Path,
) -> None:
    local = _Asked(name="local", reasons=True)
    with _with_catalog(tmp_path, {"local": local}) as services:
        await services.check_reasoning()
        assert services.reasoning_available("local") == (True, "")

        services.reload()

        assert services.reasoning_available("local") == (False, REASON_CHECKING)
        await services.check_reasoning()
        assert services.reasoning_available("local") == (False, REASON_FAILED)


async def test_rearm_with_same_catalog_doesnt_forget_verified(
    tmp_path: Path,
) -> None:
    home = _Asked(name="casa", reasons=True)
    with _with_catalog(tmp_path, {"casa": home}) as services:
        await services.check_reasoning()

        services._arm()

        assert services.reasoning_available("casa") == (True, "")
        assert home.questions == 1


async def test_an_old_check_does_not_step_on_the_new_catalog(tmp_path: Path) -> None:
    release = asyncio.Event()
    old = _Asked(name="local", wait_time=release, reasons=True)
    with _with_catalog(tmp_path, {"local": old}) as services:
        task = asyncio.create_task(services.check_reasoning())
        while old.questions == 0:
            await asyncio.sleep(0)

        services.reload()
        release.set()
        await asyncio.wait_for(task, 5.0)

        assert services.reasoning_available("local") == (False, REASON_CHECKING)


class _OnlyTheFirstCrashes(FakeProvider):
    def __init__(self, name: str) -> None:
        super().__init__(name=name, reasons=True)
        self.questions = 0

    async def can_reason(self) -> bool | None:
        self.questions += 1
        if self.questions == 1:
            await asyncio.Event().wait()
        return True


async def test_with_same_catalog_sends_last_check_launched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(services_module, "REASONING_CHECK_SECONDS", 0.3)
    local = _OnlyTheFirstCrashes("local")
    with _with_catalog(tmp_path, {"local": local}) as services:
        old = asyncio.create_task(services.check_reasoning())
        while local.questions == 0:
            await asyncio.sleep(0)

        await services.check_reasoning()
        after_new = services.reasoning_available("local")
        await asyncio.wait_for(old, 5.0)

        assert after_new == (True, "")
        assert services.reasoning_available("local") == (True, "")
