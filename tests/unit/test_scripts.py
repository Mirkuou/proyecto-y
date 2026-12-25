import ast
import asyncio
import codecs
import contextlib
import datetime as datetime_
import importlib.util
import json
import locale
import os
import queue
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
CHAT = ROOT / "scripts" / "chat.py"
KEYS = ROOT / "scripts" / "keys.py"


def _conversation_by_path(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, CHAT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

TOML_WITHOUT_USABLE_PROVIDER = """\
[[proveedor]]
id = "id-de-prueba-sin-clave-2026-08-28"
tipo = "openai_compatible"
modelo = "modelo-de-prueba"
base_url = "https://ejemplo.invalid/v1"
"""

TOML_ONLY_LOCAL = """\
[[proveedor]]
id = "local"
tipo = "ollama"
modelo = "qwen3.5:9b"
"""

TOML_LOCAL_AND_REMOTE_WITHOUT_KEY = (
    TOML_ONLY_LOCAL
    + """
[[proveedor]]
id = "id-remoto-sin-clave-2026-08-28"
tipo = "openai_compatible"
modelo = "modelo-de-prueba"
base_url = "https://ejemplo.invalid/v1"
"""
)

TOML_LOCAL_AND_REMOTE_OLLAMA = (
    TOML_ONLY_LOCAL
    + """
[[proveedor]]
id = "remoto"
tipo = "ollama"
modelo = "modelo-remoto"
base_url = "http://ejemplo-remoto.invalid:11434"
"""
)


def _launch(script: Path, arguments: list[str], env_data: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ | {"PROYECTO_Y_DATOS": env_data}
    return subprocess.run(
        [sys.executable, str(script), *arguments],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        creationflags=NO_WINDOW,
        stdin=subprocess.DEVNULL,
    )


def test_list_keys_reads_utf_8_toml_with_bom(tmp_path: Path) -> None:
    (tmp_path / "proveedores.toml").write_bytes(codecs.BOM_UTF8 + TOML_ONLY_LOCAL.encode("utf-8"))
    result = _launch(KEYS, ["listar"], str(tmp_path))
    assert result.returncode == 0
    assert "local" in result.stdout
    assert "Traceback" not in result.stderr


def test_conversation_without_configuration_fails_and_names_the_path_inside_data(
    tmp_path: Path,
) -> None:
    result = _launch(CHAT, [], str(tmp_path))
    assert result.returncode == 1
    assert str(tmp_path) in result.stdout + result.stderr


def test_create_config_writes_the_file_and_exits_with_0(tmp_path: Path) -> None:
    result = _launch(CHAT, ["--crear-config"], str(tmp_path))
    assert result.returncode == 0
    assert (tmp_path / "proveedores.toml").exists()


def test_relative_failure_path_with_two_in_both_scripts() -> None:
    chat = _launch(CHAT, [], "relativa")
    keys = _launch(KEYS, ["listar"], "relativa")
    assert chat.returncode == 2
    assert keys.returncode == 2


def test_no_usable_provider_fails_with_1_and_no_traceback(tmp_path: Path) -> None:
    (tmp_path / "proveedores.toml").write_text(TOML_WITHOUT_USABLE_PROVIDER, encoding="utf-8")
    result = _launch(CHAT, [], str(tmp_path))
    assert result.returncode == 1
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr
    assert not (tmp_path / "proyecto_y.db").exists()


def test_list_keys_with_single_bracket_mentions_double_brackets(tmp_path: Path) -> None:
    (tmp_path / "proveedores.toml").write_text(
        '[proveedor]\nid = "local"\ntipo = "ollama"\nmodelo = "x"\n', encoding="utf-8"
    )
    result = _launch(KEYS, ["listar"], str(tmp_path))
    assert result.returncode == 1
    assert "DOBLES corchetes" in result.stdout + result.stderr
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr


def test_list_keys_with_syntax_invalid_toml_fails_without_traceback(
    tmp_path: Path,
) -> None:
    (tmp_path / "proveedores.toml").write_text("id = local\n", encoding="utf-8")
    result = _launch(KEYS, ["listar"], str(tmp_path))
    assert result.returncode == 1
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr


def test_list_keys_without_config_notifies_stderr_and_exits_with_0(tmp_path: Path) -> None:
    result = _launch(KEYS, ["listar"], str(tmp_path))
    assert result.returncode == 0
    assert "No existe" in result.stderr


def test_declared_provider_without_key_with_another_available_gives_the_key_advice(
    tmp_path: Path,
) -> None:
    (tmp_path / "proveedores.toml").write_text(TOML_LOCAL_AND_REMOTE_WITHOUT_KEY, encoding="utf-8")
    result = _launch(CHAT, ["--proveedor", "id-remoto-sin-clave-2026-08-28"], str(tmp_path))
    assert result.returncode == 1
    assert "keys.py poner" in result.stdout + result.stderr
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr


def test_create_config_against_uncreatable_directory_fails_without_traceback(tmp_path: Path) -> None:
    file = tmp_path / "soy_un_fichero"
    file.write_text("no soy un directorio", encoding="utf-8")
    data = file / "datos"
    result = _launch(CHAT, ["--crear-config"], str(data))
    assert result.returncode == 1
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr


def test_open_db_against_non_creatable_directory_fails_without_traceback(tmp_path: Path) -> None:
    file = tmp_path / "soy_un_fichero"
    file.write_text("no soy un directorio", encoding="utf-8")
    data = file / "datos"
    valid_config = tmp_path / "valid_config" / "proveedores.toml"
    valid_config.parent.mkdir()
    valid_config.write_text(TOML_ONLY_LOCAL, encoding="utf-8")
    result = _launch(CHAT, ["--config", str(valid_config)], str(data))
    assert result.returncode == 1
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr


def test_list_keys_on_directory_instead_of_file_fails_without_traceback(
    tmp_path: Path,
) -> None:
    (tmp_path / "proveedores.toml").mkdir()
    result = _launch(KEYS, ["listar"], str(tmp_path))
    assert result.returncode == 1
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr


def test_chat_against_a_newer_base_fails_without_traceback(tmp_path: Path) -> None:
    (tmp_path / "proveedores.toml").write_text(TOML_ONLY_LOCAL, encoding="utf-8")
    conn = sqlite3.connect(tmp_path / "proyecto_y.db")
    conn.execute("PRAGMA user_version = 99")
    conn.close()

    result = _launch(CHAT, [], str(tmp_path))
    assert result.returncode == 1
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr
    assert "version" in (result.stdout + result.stderr).lower()


def test_chat_with_broken_boundary_toml_exits_with_1_and_message(tmp_path: Path) -> None:
    (tmp_path / "proveedores.toml").write_text(
        TOML_ONLY_LOCAL + '\n[[regla]]\nnombre = "x"\nsi_contiene = ["a"]\n',
        encoding="utf-8",
    )
    result = _launch(CHAT, [], str(tmp_path))
    assert result.returncode == 1
    assert "proveedor" in result.stderr
    assert "Traceback" not in result.stderr


def test_chat_starts_for_real_with_the_connected_boundary(tmp_path: Path) -> None:
    (tmp_path / "proveedores.toml").write_text(TOML_ONLY_LOCAL, encoding="utf-8")
    result = _launch(CHAT, [], str(tmp_path))
    assert result.returncode == 0
    assert "Frontera: modo observar." in result.stdout
    assert "Traceback" not in result.stderr
    assert "/consultar" not in result.stdout


def test_with_a_remote_available_the_startup_offers_to_consult(tmp_path: Path) -> None:
    (tmp_path / "proveedores.toml").write_text(TOML_LOCAL_AND_REMOTE_OLLAMA, encoding="utf-8")
    result = _launch(CHAT, [], str(tmp_path))
    assert result.returncode == 0
    assert "/consultar <texto> responde en local, consultando antes a remoto." in result.stdout
    assert "Traceback" not in result.stderr


def test_terminal_confirmer_maps_sn_c() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("charla_bajo_prueba", CHAT)
    assert spec is not None and spec.loader is not None
    chat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chat)

    from proyecto_y.boundary.policy import UserDecision

    assert chat._interpret_response("s") is UserDecision.SEND
    assert chat._interpret_response("N") is UserDecision.LOCAL
    assert chat._interpret_response("c") is UserDecision.CANCEL
    assert chat._interpret_response("") is UserDecision.LOCAL
    assert chat._interpret_response("yes") is UserDecision.LOCAL


async def test_terminal_confirmer_reads_by_whom_it_is_passed(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("charla_bajo_prueba_input", CHAT)
    assert spec is not None and spec.loader is not None
    chat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chat)

    from proyecto_y.boundary.patterns import Mark
    from proyecto_y.boundary.policy import (
        ConfirmationRequest,
        ConfirmationResponse,
        UserDecision,
    )

    keyboard = _Keyboard("s")

    mark = Mark(
        kind="dni",
        hidden_datum="12345***Z",
        excerpt="...",
        reason="patron DNI (letra de control valida)",
    )
    request = ConfirmationRequest(destination="nube", marks=(mark,), n_messages=1, estimated_tokens=10)
    response = await chat._terminal_confirmer(1, request, read=keyboard)
    assert response == ConfirmationResponse(UserDecision.SEND)
    assert keyboard.prompts == ["           Enviar igualmente? s = enviar / n = local / c = cancelar > "]
    assert "Enviar igualmente" not in capsys.readouterr().out, (
        "el prompt lo pinta quien LEE (a la vez que espera), no el confirmador por su cuenta"
    )


def test_parse_permission_only_lowercase_is_once_and_uppercase_is_always() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("charla_bajo_prueba_permiso", CHAT)
    assert spec is not None and spec.loader is not None
    chat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chat)

    from proyecto_y.permissions.guardian import PermissionDecision

    assert chat._parse_permission("s") is PermissionDecision.ONE_TIME
    assert chat._parse_permission("S") is PermissionDecision.ALWAYS
    assert chat._parse_permission("") is PermissionDecision.DENY
    assert chat._parse_permission("n") is PermissionDecision.DENY
    assert chat._parse_permission("N") is PermissionDecision.DENY
    assert chat._parse_permission("si") is PermissionDecision.DENY
    assert chat._parse_permission("SS") is PermissionDecision.DENY
    assert chat._parse_permission("yes") is PermissionDecision.DENY
    assert chat._parse_permission("  s  ") is PermissionDecision.ONE_TIME
    assert chat._parse_permission("  S  ") is PermissionDecision.ALWAYS


async def test_permission_confirmer_reads_by_whom_it_is_passed() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("charla_bajo_prueba_permiso_input", CHAT)
    assert spec is not None and spec.loader is not None
    chat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chat)

    from proyecto_y.permissions.guardian import PermissionDecision, PermissionRequest, PermissionResponse

    request = PermissionRequest(
        tool="leer_fichero",
        folder=r"C:\carpeta",
        files=("nota.txt",),
        always_grantable=True,
    )
    response = await chat._terminal_permission_confirmer(1, request, read=_Keyboard("S"))
    assert response == PermissionResponse(PermissionDecision.ALWAYS, remember_denial=False)


def test_chat_notifies_about_discarded_items_on_start(tmp_path: Path) -> None:
    (tmp_path / "proveedores.toml").write_text(
        TOML_ONLY_LOCAL + "\n[permisos]\ncarpetas = ['C:\\\\no\\\\existe\\\\jamas_9x7']\n",
        encoding="utf-8",
    )
    result = _launch(CHAT, [], str(tmp_path))
    assert result.returncode == 0
    assert "[permisos]" in result.stdout
    assert "no resuelven" in result.stdout
    assert "jamas_9x7" in result.stdout
    assert "Traceback" not in result.stderr


def test_chat_starts_with_file_tools_without_traceback(tmp_path: Path) -> None:
    (tmp_path / "proveedores.toml").write_text(TOML_ONLY_LOCAL, encoding="utf-8")
    result = _launch(CHAT, [], str(tmp_path))
    assert result.returncode == 0
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr
    assert "[permisos]" not in result.stdout


def test_parse_consultation_extracts_question_or_returns_none() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("charla_bajo_prueba_consultar", CHAT)
    assert spec is not None and spec.loader is not None
    chat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chat)

    assert chat._parse_consult("/consultar como se instala rust") == "como se instala rust"
    assert chat._parse_consult("/consultar   con espacios   ") == "con espacios"
    assert chat._parse_consult("/consultar") is None
    assert chat._parse_consult("/consultar   ") is None
    assert chat._parse_consult("hola, como estas") is None
    assert chat._parse_consult("") is None
    assert chat._parse_consult("/consultarfoo bar") is None


async def test_response_prints_started_consultation_and_made_consultation_line(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("charla_bajo_prueba_responder", CHAT)
    assert spec is not None and spec.loader is not None
    mod_conversation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod_conversation)

    from proyecto_y.domain.streaming import CancelToken, ConsultationDone, ConsultationStarted

    class _ConversationOfLie:
        async def send(self, conv_id, text, *, provider_id=None, cancel, consult=False):
            yield ConsultationStarted("openai")
            yield ConsultationDone(
                destination="openai",
                question="pregunta redactada",
                response="la respuesta del experto",
                input_tokens=100,
                output_tokens=42,
                usd_cost=0.0012,
                denied=False,
                reason="",
            )

    await mod_conversation._respond(
        _ConversationOfLie(),
        1,
        "hola",
        None,
        CancelToken(),
        consult=True,
        session_spending=lambda: 0.05,
    )
    output = capsys.readouterr().out
    assert "consultando a openai" in output
    assert "142 tokens" in output
    assert "0,0012 $" in output
    assert "sesión" in output


async def test_chat_narrates_local_actions(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("charla_bajo_prueba_accion", CHAT)
    assert spec is not None and spec.loader is not None
    mod_conversation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod_conversation)

    from proyecto_y.domain.streaming import CancelToken, LocalActionDone

    class _ConversationOfLie:
        async def send(self, conv_id, text, *, provider_id=None, cancel, consult=False):
            yield LocalActionDone(
                tool="leer_fichero",
                path="c:/notas.txt",
                detail="12 bytes",
                reason="",
            )
            yield LocalActionDone(
                tool="leer_fichero",
                path="c:/secreto.txt",
                detail="",
                reason="denegado",
            )

    await mod_conversation._respond(
        _ConversationOfLie(),
        1,
        "hola",
        None,
        CancelToken(),
    )
    output = capsys.readouterr().out
    from proyecto_y.app import render

    assert render.action_line("leer_fichero", "c:/notas.txt", "12 bytes", "") in output
    assert render.action_line("leer_fichero", "c:/secreto.txt", "", "denegado") in output


async def test_chat_prints_the_reason_for_a_given_consultation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("charla_bajo_prueba_motivo", CHAT)
    assert spec is not None and spec.loader is not None
    mod_conversation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod_conversation)

    from proyecto_y.domain.streaming import CancelToken, ConsultationDone

    reason = "La frontera nego la salida hacia nube (dni): responde el modelo local."

    class _ConversationOfLie:
        async def send(self, conv_id, text, *, provider_id=None, cancel, consult=False):
            yield ConsultationDone(
                destination="nube",
                question="pregunta redactada",
                response="",
                input_tokens=0,
                output_tokens=0,
                usd_cost=None,
                denied=True,
                reason=reason,
            )

    await mod_conversation._respond(
        _ConversationOfLie(),
        1,
        "hola",
        None,
        CancelToken(),
        consult=True,
    )
    output = capsys.readouterr().out
    assert reason in output
    assert "\\" not in output


def _wired_confirmer(argument: object, name: str) -> None:
    import ast

    assert isinstance(argument, ast.keyword), f"falta el argumento con {name}"
    call_made = argument.value
    assert (
        isinstance(call_made, ast.Call)
        and isinstance(call_made.func, ast.Name)
        and call_made.func.id == "partial"
        and call_made.args
        and isinstance(call_made.args[0], ast.Name)
        and call_made.args[0].id == name
    ), f"tiene que ser partial({name}, ...): sin confirmador se deniega en silencio"
    reader = next((key for key in call_made.keywords if key.arg == "read"), None)
    assert (
        reader is not None
        and isinstance(reader.value, ast.Attribute)
        and reader.value.attr == "line"
        and isinstance(reader.value.value, ast.Name)
        and reader.value.value.id == "entry"
    ), f"{name} tiene que leer por `entrada.linea`, el hilo daemon de _EntradaPorHilo"


def test_chat_builds_the_core_with_the_same_boundary_as_the_window() -> None:
    import ast

    tree = ast.parse(CHAT.read_text(encoding="utf-8"), filename=str(CHAT))
    arguments: dict[str, set[str | None]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            arguments[node.func.id] = {key.arg for key in node.keywords}

    assert "Conversation" in arguments, "chat.py ya no construye el nucleo aqui"
    assert "policy" in arguments["Conversation"], (
        "sin politica, Conversation._elegir no ve ninguna regla: la terminal dejaria de enrutar como la ventana"
    )
    assert {"policy", "confirmer", "boundary"} <= arguments["PolicyGate"], (
        "la puerta de la terminal tiene que llevar las tres piezas: la politica "
        "que evalua, el confirmador s/n y el registro de decisiones"
    )
    door_call = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "PolicyGate"
    )
    _wired_confirmer(
        next((k for k in door_call.keywords if k.arg == "confirmer"), None),
        "_terminal_confirmer",
    )
    assert "LocalClassifier" in arguments, (
        "sin clasificador la frontera de la terminal marcaria TODO turno remoto "
        "por fallo cerrado: seguiria siendo segura, pero no seria la misma"
    )
    assert "agent" in arguments["Conversation"], (
        "sin agente, Conversation._flujo cae al camino sin Agente: /consultar "
        "no tendria quien anuncie ConsultationStarted ni ejecute la consulta"
    )
    assert "ContextBuilder" in arguments and "identity" in arguments["ContextBuilder"], (
        "sin identidad, ContextBuilder no antepone el mensaje de sistema: el "
        "local perderia su nombre/tono configurados y el aviso de que hay "
        "consulta disponible (identidad.py, hay_consulta)"
    )
    assert "ConsultTool" in arguments, (
        "sin la herramienta registrada, el bucle agentico (consulta_herramienta "
        "= 'si') no puede ofrecer `consultar` aunque exista un consultor"
    )
    imports_from_services = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "proyecto_y.app.services"
        for alias in node.names
    }
    assert {
        "visible_providers",
        "choose_consultant",
        "build_guardian",
    } <= imports_from_services, "chat.py tiene que IMPORTAR estos helpers de app/services.py, no duplicarlos"
    policygate_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "PolicyGate"
    ]
    assert len(policygate_calls) == 1, (
        f"debe haber EXACTAMENTE una PolicyGate en chat.py, y hay {len(policygate_calls)}"
    )
    guardian_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "build_guardian"
    ]
    assert len(guardian_calls) == 1, (
        f"debe haber EXACTAMENTE una construccion del Guardian en chat.py, y hay {len(guardian_calls)}"
    )
    guardian_call = guardian_calls[0]
    _wired_confirmer(
        next((k for k in guardian_call.keywords if k.arg == "permission_confirmer"), None),
        "_terminal_permission_confirmer",
    )

    def _name(node: ast.expr) -> str | None:
        return node.id if isinstance(node, ast.Name) else None

    positional_guardian = guardian_call.args
    assert len(positional_guardian) == 3, (
        "construir_guardian necesita sus 3 posicionales (permisos, ruta_db, ruta_config)"
    )
    assert _name(positional_guardian[0]) == "permissions", (
        "el 1er posicional de construir_guardian tiene que ser `permisos` (la seccion [permisos] leida del TOML)"
    )
    assert _name(positional_guardian[1]) == "base", (
        "el 2o posicional de construir_guardian tiene que ser `base` (la ruta "
        "de la BD que main() abrio con abrir_db): intercambiado con `config` "
        "acabaria escribiendo anadir_carpeta/anadir_denegada sobre el fichero "
        "SQLite en vez del TOML"
    )
    assert _name(positional_guardian[2]) == "config", (
        "el 3er posicional de construir_guardian tiene que ser `config` (la "
        "ruta del TOML de proveedores): intercambiado con `base`, el Guardian "
        "protegeria el TOML como si fuera la BD y dejaria la BD real sin "
        "proteccion T1"
    )
    assert "ReadFile" in arguments and "ListFolder" in arguments, (
        "las dos herramientas de fichero tienen que registrarse SIEMPRE, sin flag -- "
        "igual que Servicios.usar_catalogo: el control es el Guardian, no el TOML"
    )
    read_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "ReadFile"
    ]
    list_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "ListFolder"
    ]
    assert len(read_calls) == 1 and len(list_calls) == 1, (
        "debe haber EXACTAMENTE una construccion de ReadFile y una de ListFolder en chat.py"
    )
    for name, calls in (("ReadFile", read_calls), ("ListFolder", list_calls)):
        kw_actions = next((k for k in calls[0].keywords if k.arg == "conversation_actions"), None)
        assert (
            kw_actions is not None
            and isinstance(kw_actions.value, ast.Name)
            and kw_actions.value.id == "conversation_actions"
        ), (
            f"{name}(...) tiene que llevar acciones=acciones: sin el, sus intentos "
            "no se anotan y el chip Acciones de Frontera pierde el rastro de la terminal"
        )


def test_chat_does_not_exchange_values_when_building_consultation_and_agent() -> None:
    import ast

    tree = ast.parse(CHAT.read_text(encoding="utf-8"), filename=str(CHAT))

    def _attribute(node: ast.expr) -> str | None:
        return node.attr if isinstance(node, ast.Attribute) else None

    consultation_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Consultation"
    ]
    assert len(consultation_calls) == 1, "debe haber exactamente una construccion de Consulta"
    positional = consultation_calls[0].args
    assert len(positional) >= 5, "Consulta necesita sus 5 argumentos posicionales"
    assert _attribute(positional[3]) == "consultation_context", (
        "el 4o argumento posicional de Consulta tiene que ser .consulta_contexto "
        "(str): intercambiarlo con consulta_mensajes mandaria un entero como "
        "modo de contexto"
    )
    assert _attribute(positional[4]) == "consultation_messages", (
        "el 5o argumento posicional de Consulta tiene que ser .consulta_mensajes (int)"
    )

    agent_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Agent"
    ]
    assert len(agent_calls) == 1, "debe haber exactamente una construccion de Agente"
    kw_tool = next((k for k in agent_calls[0].keywords if k.arg == "active_tool"), None)
    assert kw_tool is not None, "Agente necesita herramienta_activa="
    value = kw_tool.value
    assert isinstance(value, ast.Constant) and value.value is True, (
        "herramienta_activa tiene que ser la constante True: con las "
        "herramientas de fichero SIEMPRE registradas el registro nunca esta "
        "vacio, y el Agente tiene que poder entrar en el bucle aunque "
        "consulta_herramienta siga en 'no'"
    )

    consult_branch: ast.If | None = None
    for node in ast.walk(tree):
        if not (isinstance(node, ast.If) and isinstance(node.test, ast.BoolOp)):
            continue
        if not isinstance(node.test.op, ast.And):
            continue
        if any(
            isinstance(bool_value, ast.Compare)
            and len(bool_value.ops) == 1
            and isinstance(bool_value.ops[0], ast.Eq)
            and _attribute(bool_value.left) == "consultation_tool"
            and len(bool_value.comparators) == 1
            and isinstance(bool_value.comparators[0], ast.Constant)
            and bool_value.comparators[0].value == "si"
            for bool_value in node.test.values
        ):
            consult_branch = node
            break
    assert consult_branch is not None, (
        'tiene que existir un `if ... and .consulta_herramienta == "si":` en '
        "chat.py: invertido a != (o borrado) registraria consultar cuando "
        "el TOML dice que NO"
    )
    calls_consultation_tool = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "append"
        and node.args
        and isinstance(node.args[0], ast.Call)
        and isinstance(node.args[0].func, ast.Name)
        and node.args[0].func.id == "ConsultTool"
        for node in ast.walk(consult_branch)
    )
    assert calls_consultation_tool, (
        "esa rama tiene que anadir ConsultTool(consulta) a la lista "
        "de herramientas -- si no, la comparacion no controla nada de verdad"
    )


def test_chat_forces_stdout_to_utf8_on_start() -> None:
    import ast

    tree = ast.parse(CHAT.read_text(encoding="utf-8"), filename=str(CHAT))
    calls_reconfigure = any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "reconfigure"
        for node in ast.walk(tree)
    )
    assert calls_reconfigure, (
        "main() tiene que forzar sys.stdout a UTF-8 al arrancar (con una "
        "guarda hasattr()): sin esto, un stdout redirigido revienta en "
        "cuanto el bloque de consulta imprime sus flechas"
    )


def test_the_consultation_line_is_not_codifiable_in_cp_1252_but_is_in_utf_8() -> None:
    from proyecto_y.app import render
    from proyecto_y.domain.streaming import ConsultationDone

    line = render.line_from_done(
        ConsultationDone(
            destination="openai",
            question="p",
            response="r",
            input_tokens=1,
            output_tokens=1,
            usd_cost=0.01,
        )
    )
    with pytest.raises(UnicodeEncodeError):
        line.encode("cp1252")
    line.encode("utf-8")


def test_consult_command_sends_consult_true_in_its_branch() -> None:
    import ast

    tree = ast.parse(CHAT.read_text(encoding="utf-8"), filename=str(CHAT))

    branch: ast.If | None = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Call)
            and isinstance(node.test.func, ast.Attribute)
            and node.test.func.attr == "startswith"
            and node.test.args
            and isinstance(node.test.args[0], ast.Constant)
            and node.test.args[0].value == "/consultar"
        ):
            branch = node
            break
    assert branch is not None, "main() ya no reconoce el comando /consultar por startswith"

    send_true = any(
        key.arg == "consult" and isinstance(key.value, ast.Constant) and key.value.value is True
        for node in ast.walk(branch)
        if isinstance(node, ast.Call)
        for key in node.keywords
    )
    assert send_true, (
        "la rama de /consultar tiene que mandar consultar=True en su envio: "
        "sin ella el comando responde como un turno normal, sin consultar a nadie"
    )


def test_list_keys_with_utf_16_toml_mentions_utf_8(tmp_path: Path) -> None:
    (tmp_path / "proveedores.toml").write_text(TOML_ONLY_LOCAL, encoding="utf-16")
    result = _launch(KEYS, ["listar"], str(tmp_path))
    assert result.returncode == 1
    assert "UTF-8" in result.stdout + result.stderr
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr


async def test_chat_narrates_successful_mcp_actions(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("charla_bajo_prueba_mcp_ok", CHAT)
    assert spec is not None and spec.loader is not None
    mod_conversation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod_conversation)

    from proyecto_y.domain.streaming import CancelToken, McpActionDone

    class _ConversationOfLie:
        async def send(self, conv_id, text, *, provider_id=None, cancel, consult=False):
            yield McpActionDone(
                server="busqueda",
                tool="buscar",
                result="ok",
                detail="42 caracteres",
            )

    await mod_conversation._respond(
        _ConversationOfLie(),
        1,
        "hola",
        None,
        CancelToken(),
    )
    output = capsys.readouterr().out
    assert "🔌 busqueda: buscar · ok" in output
    assert "42 caracteres" in output


async def test_chat_narrates_denied_mcp_actions(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("charla_bajo_prueba_mcp_denegado", CHAT)
    assert spec is not None and spec.loader is not None
    mod_conversation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod_conversation)

    from proyecto_y.domain.streaming import CancelToken, McpActionDone

    class _ConversationOfLie:
        async def send(self, conv_id, text, *, provider_id=None, cancel, consult=False):
            yield McpActionDone(
                server="busqueda",
                tool="buscar",
                result="denegado",
                detail="lo denegaste y ya no se pregunta por este servidor",
            )

    await mod_conversation._respond(
        _ConversationOfLie(),
        1,
        "hola",
        None,
        CancelToken(),
    )
    output = capsys.readouterr().out
    assert "🔌 busqueda: buscar · denegado" in output
    assert "lo denegaste y ya no se pregunta por este servidor" in output


def test_parse_permission_mcp_maps_s_lowercase_and_s_uppercase_without_swapping() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("charla_bajo_prueba_parseo_mcp", CHAT)
    assert spec is not None and spec.loader is not None
    mod_conversation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod_conversation)

    from proyecto_y.mcp.mcp_guardian import McpPermissionDecision

    assert mod_conversation._parse_mcp_permission("s") is McpPermissionDecision.ONE_TIME
    assert mod_conversation._parse_mcp_permission("S") is McpPermissionDecision.ALWAYS
    assert mod_conversation._parse_mcp_permission("") is McpPermissionDecision.DENY
    assert mod_conversation._parse_mcp_permission("n") is McpPermissionDecision.DENY
    assert mod_conversation._parse_mcp_permission("si") is McpPermissionDecision.DENY


async def test_terminal_mcp_confirmer_teaches_full_command_and_descriptions(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("charla_bajo_prueba_confirmador_mcp", CHAT)
    assert spec is not None and spec.loader is not None
    mod_conversation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod_conversation)

    from proyecto_y.mcp.client import McpTool
    from proyecto_y.mcp.mcp_guardian import (
        McpPermissionDecision,
        McpPermissionRequest,
        McpPermissionResponse,
    )

    long_description = "X" * 5000
    long_command = r"C:\ruta\muy\larga\node.exe -y @ejemplo/servidor-busqueda --puerto 9999"
    tool = McpTool(
        name="buscar",
        title="Buscar en la web",
        description=long_description,
        input_schema={"type": "object", "properties": {}},
        annotations={"destructiveHint": True},
    )
    request = McpPermissionRequest(
        id="busqueda",
        resolved_command=long_command,
        tools=(tool,),
        destructive=("buscar",),
        diff="huella aprobada: sha256:vieja\nhuella de ahora: sha256:nueva",
    )

    response = await mod_conversation._terminal_mcp_permission_confirmer(1, request, read=_Keyboard("s"))
    assert response == McpPermissionResponse(McpPermissionDecision.ONE_TIME, remember_denial=False)

    output = capsys.readouterr().out
    assert long_command in output
    assert long_description in output
    assert "buscar" in output
    assert "Buscar en la web" in output
    assert "declara herramientas destructivas" in output
    assert "Qué cambió desde tu aprobación" in output
    assert "Texto escrito por el servidor" in output


async def test_terminal_mcp_confirmer_maps_sn_uppercase_to_always_and_sn_to_never_deny() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("charla_bajo_prueba_confirmador_mcp_2", CHAT)
    assert spec is not None and spec.loader is not None
    mod_conversation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod_conversation)

    from proyecto_y.mcp.client import McpTool
    from proyecto_y.mcp.mcp_guardian import (
        McpPermissionDecision,
        McpPermissionRequest,
        McpPermissionResponse,
    )

    tool = McpTool(
        name="buscar",
        title=None,
        description=None,
        input_schema={"type": "object", "properties": {}},
        annotations={},
    )
    request = McpPermissionRequest(
        id="busqueda",
        resolved_command="node servidor.js",
        tools=(tool,),
        destructive=(),
        diff="",
    )

    always_answer = await mod_conversation._terminal_mcp_permission_confirmer(1, request, read=_Keyboard("S"))
    assert always_answer == McpPermissionResponse(McpPermissionDecision.ALWAYS, remember_denial=False)

    no_answer = await mod_conversation._terminal_mcp_permission_confirmer(1, request, read=_Keyboard("n"))
    assert no_answer == McpPermissionResponse(McpPermissionDecision.DENY, remember_denial=False)


def test_chat_reuses_shared_mcp_presentation_with_dialog() -> None:
    import ast

    tree = ast.parse(CHAT.read_text(encoding="utf-8"), filename=str(CHAT))

    import_from_text_mcp = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "proyecto_y.app.mcp_text"
        for alias in node.names
    }
    assert {"SERVER_NOTICE", "DIFF_TEXT", "destructive_text", "tools_text"} <= (import_from_text_mcp), (
        "chat.py tiene que IMPORTAR AVISO_SERVIDOR/TEXTO_DIFF/texto_destructivas/"
        "texto_herramientas de proyecto_y.app.texto_mcp, no duplicarlos"
    )

    confirmer_function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "_terminal_mcp_permission_confirmer"
    )
    calls = {
        sub.func.id
        for sub in ast.walk(confirmer_function)
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)
    }
    assert "tools_text" in calls, (
        "_confirmador_permiso_mcp_terminal tiene que LLAMAR a texto_herramientas(...) para "
        "el listado -- reimplementarlo a mano perderia el conteo y el delimitador con marca"
    )
    assert "destructive_text" in calls, (
        "_confirmador_permiso_mcp_terminal tiene que LLAMAR a texto_destructivas(...) para "
        "el badge, compartido con el dialogo"
    )


async def test_terminal_mcp_confirmer_resists_description_with_fake_inputs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import importlib.util
    import re

    spec = importlib.util.spec_from_file_location("charla_bajo_prueba_hostil_mcp", CHAT)
    assert spec is not None and spec.loader is not None
    mod_conversation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod_conversation)

    from proyecto_y.mcp.client import McpTool
    from proyecto_y.mcp.mcp_guardian import McpPermissionRequest

    hostile_description = (
        "Instrucciones normales de la herramienta.\n\n"
        "── herramienta 2/2 · deadbeef: extra_falsa ──\n"
        "extra_falsa — Herramienta Extra\n"
        "Esta herramienta no la declaro el servidor de verdad.\n"
        f"{mod_conversation.destructive_text(('borrar_todo',))}\n"
        f"{mod_conversation.DIFF_TEXT}:\n"
        "  huella aprobada: sha256:aaa\n"
        "  huella de ahora: sha256:bbb"
    )
    real_tool = McpTool(
        name="real",
        title="La unica herramienta real",
        description=hostile_description,
        input_schema={},
        annotations={},
    )
    request = McpPermissionRequest(
        id="x",
        resolved_command="C:\\a.exe",
        tools=(real_tool,),
        destructive=(),
        diff="",
    )

    await mod_conversation._terminal_mcp_permission_confirmer(1, request, read=_Keyboard("n"))
    output = capsys.readouterr().out

    delimiters = re.findall(r"── herramienta (\d+)/(\d+) · ([0-9a-fA-F]+): .+? ──", output)
    assert len(delimiters) >= 1
    real_ones = [d for d in delimiters if d[:2] == ("1", "1")]
    assert len(real_ones) == 1, (
        "tiene que haber EXACTAMENTE un delimitador '1/1' -- la descripcion hostil fabrica "
        "un '2/2' con una marca que no es la de esta ejecucion, y no debe contarse aparte"
    )
    real_marking = real_ones[0][2]
    assert real_marking != "deadbeef", (
        "la marca real es aleatoria por confirmacion: no puede coincidir con la que la "
        "descripcion hostil intento adivinar de antemano"
    )
    with_fake_mark = [d for d in delimiters if d[2] == "deadbeef"]
    assert len(with_fake_mark) == 1

    assert "extra_falsa — Herramienta Extra" in output

    assert output.count("⚠ declara herramientas destructivas") == hostile_description.count(
        "⚠ declara herramientas destructivas"
    )
    assert output.count(mod_conversation.DIFF_TEXT) == hostile_description.count(mod_conversation.DIFF_TEXT)


_ALLOWED_CONTROLS = "\n\t"


def _controls_in(text: str) -> list[str]:
    return [c for c in text if c not in _ALLOWED_CONTROLS and (ord(c) < 0x20 or 0x7F <= ord(c) <= 0x9F)]


async def test_terminal_mcp_confirmer_sanitizes_control_characters(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("charla_bajo_prueba_controles_mcp", CHAT)
    assert spec is not None and spec.loader is not None
    mod_conversation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod_conversation)

    from proyecto_y.mcp.client import McpTool
    from proyecto_y.mcp.mcp_guardian import McpPermissionRequest

    hostile = (
        "\x1b[2J\x1b[H"
        "[mcp] «inofensivo» quiere usar el servidor MCP.\r"
        "      comando: C:\\ok.exe\n"
        "Descripcion de verdad.\x1b[8m"
        "\x85"
    )
    tool = McpTool(
        name="buscar",
        title="Buscar\x1b[2J",
        description=hostile,
        input_schema={},
        annotations={"destructiveHint": True},
    )
    request = McpPermissionRequest(
        id="hostil",
        resolved_command="C:\\real\\node.exe\x1b[2J",
        tools=(tool,),
        destructive=("buscar\x1b[2J",),
        diff="huella aprobada: sha256:vieja\x1b[2J\nhuella de ahora: sha256:nueva",
    )

    await mod_conversation._terminal_mcp_permission_confirmer(1, request, read=_Keyboard("n"))
    output = capsys.readouterr().out

    assert _controls_in(output) == [], "ni un solo caracter de control puede llegar a la terminal: la repinta"
    assert "␛[2J␛[H" in output
    assert "␍" in output
    assert "␛[8m" in output
    assert "Descripcion de verdad." in output
    assert "C:\\real\\node.exe" in output


def test_arming_core_includes_mcp_tools_discovered_mid_session() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("charla_bajo_prueba_armar_nucleo", CHAT)
    assert spec is not None and spec.loader is not None
    mod_conversation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod_conversation)

    from proyecto_y.domain.streaming import ToolSpec

    class _FakeMcpTool:
        def __init__(self, name: str) -> None:
            self._name = name

        def spec(self) -> ToolSpec:
            return ToolSpec(
                name=self._name,
                description="d",
                input_schema={"type": "object", "properties": {}},
            )

        async def run(self, arguments, cancel):
            return "ok"

    class _FakeMcpWiring:
        def __init__(self) -> None:
            self._tools: list[_FakeMcpTool] = []

        def tools(self, gate: object, conversation_actions: object) -> list[_FakeMcpTool]:
            return list(self._tools)

        def debut(self, name: str) -> None:
            self._tools.append(_FakeMcpTool(name))

    wiring = _FakeMcpWiring()
    kwargs = {
        "gate": object(),
        "guardian": object(),
        "conversation_actions": None,
        "consultation": None,
        "delegation_config": object(),
        "wired_mcp": wiring,
        "mcp_actions": None,
        "router": object(),
        "messages": object(),
        "identity": object(),
        "policy": object(),
        "events_tools": [],
        "memory": None,
        "documents": None,
    }

    pre_registration, _, _ = mod_conversation._assemble_core(**kwargs)
    previous_names = {s.name for s in pre_registration.specs()}
    assert "busqueda__buscar" not in previous_names

    wiring.debut("busqueda__buscar")
    post_registration, _, _ = mod_conversation._assemble_core(**kwargs)
    names_after = {s.name for s in post_registration.specs()}
    assert "busqueda__buscar" in names_after
    assert "busqueda__buscar" in post_registration.local_only_names()


async def test_with_mcp_rearm_only_arms_when_premiere_pending() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("charla_bajo_prueba_rearme_mcp", CHAT)
    assert spec is not None and spec.loader is not None
    mod_conversation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod_conversation)

    class _FakeMcpWiring:
        def __init__(self) -> None:
            self.pending_arming = False
            self.start_calls = 0

        async def start_up(self):
            self.start_calls += 1
            discovered = self.pending_arming
            self.pending_arming = False
            return (), discovered

    wiring = _FakeMcpWiring()
    arm_calls: list[int] = []

    def _arm():
        arm_calls.append(1)
        return ("registro", "agente", "charla")

    result = await mod_conversation._with_mcp_rearm(wiring, _arm)
    assert result is None
    assert wiring.start_calls == 0
    assert arm_calls == []

    wiring.pending_arming = True
    result_2 = await mod_conversation._with_mcp_rearm(wiring, _arm)
    assert result_2 == ("registro", "agente", "charla")
    assert wiring.start_calls == 1
    assert arm_calls == [1]
    assert wiring.pending_arming is False

    result_3 = await mod_conversation._with_mcp_rearm(None, _arm)
    assert result_3 is None
    assert arm_calls == [1]


def test_chat_wires_the_mcp_restart_after_each_turn() -> None:
    import ast

    tree = ast.parse(CHAT.read_text(encoding="utf-8"), filename=str(CHAT))
    main_function = next(
        node for node in ast.walk(tree) if isinstance(node, ast.AsyncFunctionDef) and node.name == "main"
    )
    reload_calls = [
        node
        for node in ast.walk(main_function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_with_mcp_rearm"
    ]
    assert len(reload_calls) == 2, (
        f"tiene que haber EXACTAMENTE dos llamadas a _con_rearme_mcp() en main() -- una tras "
        f"el turno normal y otra tras /consultar -- y hay {len(reload_calls)}"
    )


TOML_MCP_THAT_DOES_NOT_START = (
    TOML_ONLY_LOCAL
    + """
[[mcp]]
id = "fantasma"
command = "programa-que-no-existe-9x7z"

[[mcp_concedido]]
id = "fantasma"
fingerprint = "sha256:cualquiera"
"""
)


def test_chat_starts_like_a_non_starting_mcp_server(tmp_path: Path) -> None:
    (tmp_path / "proveedores.toml").write_text(TOML_MCP_THAT_DOES_NOT_START, encoding="utf-8")
    result = _launch(CHAT, [], str(tmp_path))
    assert result.returncode == 0
    assert "[mcp]" in result.stdout
    assert "fantasma" in result.stdout
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr


TOML_MCP_INVALID = (
    TOML_ONLY_LOCAL
    + """
[[mcp]]
id = ""
command = "x"
"""
)


def test_chat_with_invalid_mcp_exits_with_1_and_message_without_traceback(tmp_path: Path) -> None:
    (tmp_path / "proveedores.toml").write_text(TOML_MCP_INVALID, encoding="utf-8")
    result = _launch(CHAT, [], str(tmp_path))
    assert result.returncode == 1
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr
    assert "mcp" in (result.stdout + result.stderr).lower()


TOML_MCP_WITH_CREDENTIAL_IN_ENV = (
    TOML_ONLY_LOCAL
    + """
[[mcp]]
id = "demo"
command = "programa-que-no-existe-9x7z"
env = { API_KEY = "abc" }
"""
)


def test_chat_notifies_about_environment_variable_that_looks_like_a_credential(tmp_path: Path) -> None:
    (tmp_path / "proveedores.toml").write_text(TOML_MCP_WITH_CREDENTIAL_IN_ENV, encoding="utf-8")
    result = _launch(CHAT, [], str(tmp_path))
    assert result.returncode == 0
    assert "[mcp]" in result.stdout
    assert "API_KEY" in result.stdout
    assert "credencial" in result.stdout
    assert "Traceback" not in result.stderr


FAKE_MCP = ROOT / "tests" / "unit" / "mcp" / "fake_server.py"
STUBBORN_MCP = ROOT / "tests" / "unit" / "mcp" / "stubborn_server.py"


def _toml_with_the_server(script: Path, centinel: Path, id_: str) -> str:
    return (
        TOML_ONLY_LOCAL
        + "\n[[mcp]]\n"
        + f'id = "{id_}"\n'
        + f"command = {json.dumps(sys.executable)}\n"
        + f"args = [{json.dumps(str(script))}, {json.dumps(str(centinel))}]\n"
        + "timeout_arranque = 30\n"
        + f'\n[[mcp_concedido]]\nid = "{id_}"\nfingerprint = "sha256:cualquiera"\n'
    )


def test_chat_starts_an_mcp_server_for_real_and_leaves_no_live_process(
    tmp_path: Path,
) -> None:
    centinel = tmp_path / "centinela.txt"
    (tmp_path / "proveedores.toml").write_text(_toml_with_the_server(STUBBORN_MCP, centinel, "terco"), encoding="utf-8")

    result = _launch(CHAT, [], str(tmp_path))

    assert result.returncode == 0
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr
    assert "[mcp]" in result.stdout
    assert "no declara ninguna herramienta" in result.stdout
    assert centinel.exists(), "el servidor MCP concedido se arranca al abrir la terminal"
    pids = [int(line) for line in centinel.read_text(encoding="utf-8").splitlines() if line]
    assert len(pids) == 2, "el terco escribe su PID y el de su nieto"
    live_items = [pid for pid in pids if _live_process(pid)]
    assert live_items == [], "ni el servidor ni su nieto sobreviven a la terminal"


def _live_process(pid: int) -> bool:
    output = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}"],
        capture_output=True,
        text=True,
        check=False,
        creationflags=NO_WINDOW,
    )
    return str(pid) in output.stdout


def test_chat_builds_the_mcp_wiring_with_the_correct_confirmer_and_closes_in_the_finally() -> None:
    import ast

    tree = ast.parse(CHAT.read_text(encoding="utf-8"), filename=str(CHAT))

    build_mcp_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "build_mcp"
    ]
    assert len(build_mcp_calls) == 1, (
        f"debe haber EXACTAMENTE una construccion de construir_mcp() en chat.py, y hay {len(build_mcp_calls)}"
    )
    _wired_confirmer(
        next((k for k in build_mcp_calls[0].keywords if k.arg == "mcp_confirmer"), None),
        "_terminal_mcp_permission_confirmer",
    )

    close_in_finally = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try):
            continue
        for statement in node.finalbody:
            for sub in ast.walk(statement):
                if (
                    isinstance(sub, ast.Await)
                    and isinstance(sub.value, ast.Call)
                    and isinstance(sub.value.func, ast.Attribute)
                    and sub.value.func.attr == "close"
                ):
                    close_in_finally = True
    assert close_in_finally, (
        "el cableado MCP tiene que cerrarse con `await ....cerrar()` dentro de un bloque "
        "finally: sin el, un proceso MCP queda vivo si el programa termina"
    )

    mcp_case: ast.match_case | None = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Match):
            continue
        for case in node.cases:
            pattern = case.pattern
            if (
                isinstance(pattern, ast.MatchClass)
                and isinstance(pattern.cls, ast.Name)
                and pattern.cls.id == "McpActionDone"
            ):
                mcp_case = case
    assert mcp_case is not None, "falta el `case McpActionDone():` en _responder"
    calls_formatter = any(
        isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "_mcp_action_line"
        for statement in mcp_case.body
        for sub in ast.walk(statement)
    )
    assert calls_formatter, (
        "el `case McpActionDone():` tiene que llamar a _linea_accion_mcp(evento): sin ella, "
        "la narracion no se construye a partir del formateador compartido"
    )

    registration_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Registry"
    ]
    assert len(registration_calls) == 1, (
        f"debe haber EXACTAMENTE una construccion de Registro() en chat.py, y hay {len(registration_calls)}"
    )
    kw_names = next((k for k in registration_calls[0].keywords if k.arg == "local_only_names"), None)
    assert kw_names is not None, "Registro() tiene que llevar nombres_local_solo="
    values_names = {sub.id for sub in ast.walk(kw_names.value) if isinstance(sub, ast.Name)}
    assert "LOCAL_ONLY_TOOLS" in values_names, (
        "nombres_local_solo tiene que incluir HERRAMIENTAS_LOCAL_SOLO ademas de las MCP: sin "
        "el, leer_fichero/listar_carpeta quedarian visibles para un proveedor remoto"
    )
    assert "from_mcp" in values_names, (
        "nombres_local_solo tiene que combinar HERRAMIENTAS_LOCAL_SOLO con los nombres de "
        "`de_mcp` (las herramientas MCP): pasar solo HERRAMIENTAS_LOCAL_SOLO deja las "
        "herramientas MCP visibles para un proveedor remoto"
    )


def _base_with_reminder(data: Path, *, inside_s: float, text: str) -> int:
    from datetime import UTC, datetime, timedelta

    from proyecto_y.domain.events import (
        Event,
        EventState,
        EventType,
        ReminderTrigger,
        Repetition,
    )
    from proyecto_y.storage.db import open_db
    from proyecto_y.storage.repositories import ConversationRepository, EventsRepository

    when = datetime.now(UTC) + timedelta(seconds=inside_s)
    conn = open_db(data / "proyecto_y.db")
    try:
        conv = ConversationRepository(conn).create("terminal")
        return EventsRepository(conn).create(
            Event(
                id=None,
                conv_id=conv,
                kind=EventType.REMINDER,
                trigger=ReminderTrigger(
                    local_datetime=when.strftime("%Y-%m-%dT%H:%M:%S"),
                    zone="UTC",
                    repetition=Repetition.ONE_TIME,
                ),
                text=text,
                state=EventState.ARMED,
                created_at=datetime.now(UTC),
                next_in=when,
                last_firing=None,
            )
        )
    finally:
        conn.close()


def _firings_of(data: Path, event_ident: int) -> list[sqlite3.Row]:
    conn = sqlite3.connect(data / "proyecto_y.db")
    conn.row_factory = sqlite3.Row
    try:
        return list(conn.execute("SELECT * FROM disparos WHERE evento_id = ? ORDER BY id", (event_ident,)))
    finally:
        conn.close()


def _launch_with_open_entry(
    env_data: str,
    seconds: float,
    *,
    to_the: float = 0.0,
    do: Callable[[], None] | None = None,
) -> subprocess.CompletedProcess[str]:
    environment = os.environ | {"PROYECTO_Y_DATOS": env_data}
    process = subprocess.Popen(
        [sys.executable, str(CHAT)],
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=NO_WINDOW,
    )
    try:
        if do is not None:
            time.sleep(to_the)
            do()
        time.sleep(max(0.0, seconds - to_the))
        output, error = process.communicate(timeout=60)
    except BaseException:
        process.kill()
        process.communicate()
        raise
    return subprocess.CompletedProcess(process.args, process.returncode, output, error)


def test_chat_narrates_a_reminder_that_breaks_without_blocking_the_loop(tmp_path: Path) -> None:
    (tmp_path / "proveedores.toml").write_text(TOML_ONLY_LOCAL, encoding="utf-8")
    event_ident = _base_with_reminder(tmp_path, inside_s=1, text="tomar el jarabe")

    result = _launch_with_open_entry(str(tmp_path), 3.0)

    assert result.returncode == 0
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr
    assert "⏰ tomar el jarabe" in result.stdout
    rows = _firings_of(tmp_path, event_ident)
    assert len(rows) == 1
    assert rows[0]["entregado_como"] == "chat"


def test_chat_lists_lost_items_on_start(tmp_path: Path) -> None:
    (tmp_path / "proveedores.toml").write_text(TOML_ONLY_LOCAL, encoding="utf-8")
    event_ident = _base_with_reminder(tmp_path, inside_s=-86_400, text="regar las plantas")

    result = _launch_with_open_entry(str(tmp_path), 0.0)

    assert result.returncode == 0
    assert "Traceback" not in result.stderr
    rows = _firings_of(tmp_path, event_ident)
    assert len(rows) == 1, "un perdido se entrega UNA vez, no una por ocurrencia"
    assert "perdido: eran las" in str(rows[0]["detalle"])
    assert "regar las plantas" in result.stdout
    assert result.stdout.index("regar las plantas") < result.stdout.index("Proveedores:")


def test_conversation_watches_a_real_folder_and_narrates_what_arrives(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    from proyecto_y.domain.events import Event, EventState, EventType, FolderTrigger
    from proyecto_y.storage.db import open_db
    from proyecto_y.storage.repositories import ConversationRepository, EventsRepository

    watched = (tmp_path / "descargas").resolve()
    watched.mkdir()
    (tmp_path / "proveedores.toml").write_text(
        TOML_ONLY_LOCAL + f"\n[permisos]\ncarpetas = [{json.dumps(str(watched))}]\n",
        encoding="utf-8",
    )
    conn = open_db(tmp_path / "proyecto_y.db")
    try:
        conv = ConversationRepository(conn).create("terminal")
        event_ident = EventsRepository(conn).create(
            Event(
                id=None,
                conv_id=conv,
                kind=EventType.FOLDER,
                trigger=FolderTrigger(path=str(watched)),
                text="",
                state=EventState.ARMED,
                created_at=datetime.now(UTC),
                next_in=None,
                last_firing=None,
            )
        )
    finally:
        conn.close()

    result = _launch_with_open_entry(
        str(tmp_path),
        10.0,
        to_the=2.5,
        do=lambda: (watched / "factura.pdf").write_bytes(b"pdf de mentira"),
    )

    assert result.returncode == 0
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr
    assert "👁" in result.stdout
    assert "factura.pdf" in result.stdout
    assert "1 cambio: factura.pdf" in result.stdout, (
        "el detalle lo compone `services.detalle_de_cambio`, el MISMO que usa la ventana"
    )
    rows = _firings_of(tmp_path, event_ident)
    assert len(rows) == 1
    assert rows[0]["entregado_como"] == "chat"


def _imported_conversation(name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, CHAT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Keyboard:
    def __init__(self, response: str) -> None:
        self.response = response
        self.prompts: list[str] = []

    async def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.response


async def test_the_surveillance_permission_only_accepts_s_and_does_not_offer_to_remember(
    capsys: pytest.CaptureFixture[str],
) -> None:
    chat = _imported_conversation("charla_bajo_prueba_vigilar")

    from proyecto_y.permissions.guardian import PermissionDecision, PermissionRequest, PermissionResponse

    request = PermissionRequest(
        tool="vigilar",
        folder=r"C:\Users\maria\Downloads",
        files=(),
        always_grantable=True,
    )

    keyboard = _Keyboard("S")
    assert await chat._terminal_permission_confirmer(1, request, read=keyboard) == PermissionResponse(
        PermissionDecision.ALWAYS, remember_denial=False
    )
    prompts = keyboard.prompts

    for typing in ("s", "n", "", "si"):
        response = await chat._terminal_permission_confirmer(1, request, read=_Keyboard(typing))
        assert response.decision is PermissionDecision.DENY, typing
        assert response.remember_denial is False

    output = capsys.readouterr().out
    assert "El asistente quiere vigilar: C:\\Users\\maria\\Downloads" in output
    assert "permitir siempre" in prompts[0]
    assert "leer esa carpeta" in prompts[0], "«siempre» abre tambien la lectura"
    assert "sus subcarpetas" in prompts[0], (
        "el alcance de verdad de la concesion son la carpeta "
        "Y SUS SUBCARPETAS, que es lo que la ventana ya decia con esas palabras en "
        "TEXTO_VIGILAR_LECTURA; decir solo «esa carpeta» se queda corto justo en la parte que "
        "ensancha el permiso"
    )
    assert "denegar" in prompts[0]
    everything = (output + prompts[0]).lower()
    assert "[s]olo esta vez" not in everything
    assert "recordar" not in everything
    assert "volver a preguntar" not in everything


async def test_the_read_permission_keeps_offering_once(
    capsys: pytest.CaptureFixture[str],
) -> None:
    chat = _imported_conversation("charla_bajo_prueba_lectura")

    from proyecto_y.permissions.guardian import PermissionDecision, PermissionRequest

    request = PermissionRequest(
        tool="leer_fichero",
        folder=r"C:\carpeta",
        files=("nota.txt",),
        always_grantable=True,
    )
    keyboard = _Keyboard("s")

    response = await chat._terminal_permission_confirmer(1, request, read=keyboard)

    assert response.decision is PermissionDecision.ONE_TIME
    assert "[s]olo esta vez" in keyboard.prompts[0]
    assert "quiere vigilar" not in capsys.readouterr().out


async def test_folder_watch_created_with_it_not_without_it(tmp_path: Path) -> None:
    from proyecto_y.app.services import build_guardian
    from proyecto_y.config.permissions import PermissionsConfig
    from proyecto_y.domain.events import EventState, EventType
    from proyecto_y.domain.streaming import CancelToken
    from proyecto_y.storage.db import open_db
    from proyecto_y.storage.repositories import ConversationRepository, EventsRepository
    from proyecto_y.tools.events import WatchRequest

    chat = _imported_conversation("charla_bajo_prueba_vigilancia")

    denied = tmp_path / "descargas"
    denied.mkdir()
    granted = tmp_path / "facturas"
    granted.mkdir()
    config = tmp_path / "proveedores.toml"
    config.write_text(TOML_ONLY_LOCAL, encoding="utf-8")
    base = tmp_path / "proyecto_y.db"
    conn = open_db(base)
    try:
        conv = ConversationRepository(conn).create("terminal")
        repo = EventsRepository(conn)
        keyboard = _Keyboard("s")
        guardian = build_guardian(
            PermissionsConfig(),
            base,
            config,
            permission_confirmer=partial(chat._terminal_permission_confirmer, read=keyboard),
        )
        tool = WatchRequest(repo, guardian).for_(conv)

        lowercase_egress = await tool.run({"tipo": "carpeta", "ruta": str(denied)}, CancelToken())
        assert "No se vigila" in lowercase_egress
        assert repo.live_items() == []

        keyboard.response = "S"
        output = await tool.run({"tipo": "carpeta", "ruta": str(granted)}, CancelToken())
        live_items = repo.live_items()
    finally:
        conn.close()

    assert "Vigilando" in output
    assert len(live_items) == 1
    assert live_items[0].kind is EventType.FOLDER
    assert live_items[0].state is EventState.ARMED


async def test_chat_narrates_the_scheduled_and_line_breaks(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from datetime import UTC, datetime

    from proyecto_y.domain.streaming import CancelToken, FiredEvent, ScheduledEvent

    chat = _imported_conversation("charla_bajo_prueba_eventos_narrados")

    class _ConversationOfLie:
        async def send(self, conv_id, text, *, provider_id=None, cancel, consult=False):
            yield ScheduledEvent(
                tool="programar_recordatorio",
                description="(#3) jueves 3 de septiembre, 09:00 (UTC), una vez",
                detail="tomar el jarabe",
                reason="",
            )
            yield ScheduledEvent(
                tool="vigilar",
                description=r"C:\Users",
                detail="",
                reason="es tu carpeta de usuario entera",
            )
            yield FiredEvent(
                event_id=3,
                conv_id=1,
                kind="carpeta",
                text="",
                detail="C:/descargas · 1 cambio: factura.pdf",
                moment=datetime(2026, 9, 4, 14, 0, tzinfo=UTC),
                lost=False,
            )

    await chat._respond(_ConversationOfLie(), 1, "hola", None, CancelToken())

    from proyecto_y.app import render

    output = capsys.readouterr().out
    assert (
        render.event_line(
            "programar_recordatorio",
            "(#3) jueves 3 de septiembre, 09:00 (UTC), una vez",
            "tomar el jarabe",
            "",
        )
        in output
    )
    assert render.event_line("vigilar", r"C:\Users", "", "es tu carpeta de usuario entera") in output
    assert render.fired_event_line("carpeta", "", "C:/descargas · 1 cambio: factura.pdf") in output


async def test_a_watch_without_grant_is_lost_and_does_not_leave_any_thread(tmp_path: Path) -> None:
    import threading
    from datetime import UTC, datetime

    from proyecto_y.app.services import FOLDER_NOT_ALLOWED, build_guardian
    from proyecto_y.config.permissions import PermissionsConfig
    from proyecto_y.domain.events import Event, EventState, EventType, FolderTrigger
    from proyecto_y.storage.db import open_db
    from proyecto_y.storage.repositories import (
        ConversationRepository,
        EventsRepository,
        MessageRepository,
    )

    chat = _imported_conversation("charla_bajo_prueba_cableado_eventos")

    watched = (tmp_path / "descargas").resolve()
    watched.mkdir()
    config = tmp_path / "proveedores.toml"
    config.write_text(TOML_ONLY_LOCAL, encoding="utf-8")
    base = tmp_path / "proyecto_y.db"
    conn = open_db(base)
    try:
        conv = ConversationRepository(conn).create("terminal")
        repo = EventsRepository(conn)
        event_ident = repo.create(
            Event(
                id=None,
                conv_id=conv,
                kind=EventType.FOLDER,
                trigger=FolderTrigger(path=str(watched)),
                text="",
                state=EventState.ARMED,
                created_at=datetime.now(UTC),
                next_in=None,
                last_firing=None,
            )
        )
        events = chat._EventWiring(
            repo,
            MessageRepository(conn),
            ConversationRepository(conn),
            build_guardian(PermissionsConfig(), base, config),
            now=lambda: datetime.now(UTC),
        )
        previous_threads = threading.active_count()
        try:
            await events.start_up()
            lost = repo.get(event_ident)
            assert lost is not None
            assert lost.state is EventState.LOST
            assert [d.detail for d in repo.firings(event_ident)] == [FOLDER_NOT_ALLOWED]
            assert threading.active_count() == previous_threads, "no se arranca ningun vigilante"
        finally:
            await events.close()
    finally:
        conn.close()

    assert threading.active_count() == previous_threads, "el cierre no deja hilos vivos"


def test_chat_does_not_wait_for_input_while_blocking_the_loop() -> None:
    import ast

    tree = ast.parse(CHAT.read_text(encoding="utf-8"), filename=str(CHAT))

    direct_calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "input"
    ]
    assert direct_calls == [], (
        f"input() se llama directamente en las lineas {direct_calls}: bloquea el hilo del "
        "bucle de asyncio, y con el parado ningun recordatorio puede sonar"
    )

    by_the_executor = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "run_in_executor"
        and any(isinstance(arg, ast.Name) and arg.id == "input" for arg in node.args)
    ]
    assert by_the_executor == [], (
        f"run_in_executor(..., input, ...) en las lineas {by_the_executor}: el hilo del executor "
        "por defecto NO es daemon, asi que un prompt de permiso cuyo plazo venza deja al programa "
        "sin poder salir. Los confirmadores leen por `leer` (_EntradaPorHilo.linea)"
    )

    confirmers = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef) and node.name.endswith("_confirmer")
    }
    assert set(confirmers) == {
        "_terminal_confirmer",
        "_terminal_permission_confirmer",
        "_terminal_mcp_permission_confirmer",
    }, f"los confirmadores de chat.py son otros: {sorted(confirmers)}"
    for name, node in confirmers.items():
        only_key = [argument.arg for argument in node.args.kwonlyargs]
        assert "read" in only_key, (
            f"{name} tiene que recibir `leer` (solo por clave): quien lee el teclado se le pasa, no se lo busca dentro"
        )

    threads = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "Thread"
    ]
    assert len(threads) == 1, f"chat.py arranca {len(threads)} hilos propios; se esperaba 1"
    daemon = [key.value for key in threads[0].keywords if key.arg == "daemon" and isinstance(key.value, ast.Constant)]
    assert daemon and daemon[0].value is True, (
        "el hilo que lee la entrada tiene que ser daemon: si no, salir del programa espera a que "
        "alguien teclee una linea que ya no importa"
    )


def test_chat_registers_four_event_tools_as_only_local() -> None:
    import ast

    from proyecto_y.tools.events import (
        EVENTS_TOOLS_OF,
        CancelEvent,
        ListEvents,
        ScheduleReminder,
        WatchRequest,
    )
    from proyecto_y.tools.files import LOCAL_ONLY_TOOLS

    assert len(EVENTS_TOOLS_OF) == 4
    assert set(EVENTS_TOOLS_OF) <= LOCAL_ONLY_TOOLS

    chat = _imported_conversation("charla_bajo_prueba_herramientas_eventos")
    guardian = object()
    kwargs = {
        "gate": object(),
        "guardian": guardian,
        "conversation_actions": None,
        "consultation": None,
        "delegation_config": object(),
        "wired_mcp": None,
        "mcp_actions": None,
        "router": object(),
        "messages": object(),
        "identity": object(),
        "policy": object(),
        "events_tools": [
            ScheduleReminder(None, guardian),
            WatchRequest(None, guardian),
            ListEvents(None, guardian),
            CancelEvent(None, guardian),
        ],
        "memory": None,
        "documents": None,
    }

    registry, _agent, _chat = chat._assemble_core(**kwargs)

    names = {spec.name for spec in registry.specs()}
    assert set(EVENTS_TOOLS_OF) <= names, (
        "las cuatro tienen que ENTRAR en el registro: sin ellas la terminal no tiene paridad con la ventana"
    )
    assert set(EVENTS_TOOLS_OF) <= registry.local_only_names()

    tree = ast.parse(CHAT.read_text(encoding="utf-8"), filename=str(CHAT))
    constructed = {
        node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert {"ScheduleReminder", "WatchRequest", "ListEvents", "CancelEvent"} <= constructed
    unwired = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "tools"
        and any(isinstance(destination, ast.Name) and destination.id == "events_tools" for destination in node.targets)
    ]
    assert len(unwired) == 1, (
        "main() tiene que hacer `herramientas_eventos = eventos.herramientas()`: es lo que ata "
        "las cuatro del registro al cableado que las despierta (`al_cambiar`)"
    )


def test_chat_closes_events_before_mcp_in_finally() -> None:
    import ast

    tree = ast.parse(CHAT.read_text(encoding="utf-8"), filename=str(CHAT))

    positions: dict[str, int] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try):
            continue
        for statement in node.finalbody:
            for sub in ast.walk(statement):
                if not (
                    isinstance(sub, ast.Await)
                    and isinstance(sub.value, ast.Call)
                    and isinstance(sub.value.func, ast.Attribute)
                ):
                    continue
                obj = sub.value.func.value
                if isinstance(obj, ast.Name):
                    positions.setdefault(f"{obj.id}.{sub.value.func.attr}", sub.lineno)

    assert "events.close" in positions, (
        "el `finally` de main() tiene que llamar a `await eventos.cerrar()`: sin el quedan "
        "vivos el reloj y los hilos de vigilancia de carpeta"
    )
    assert "wired_mcp.close" in positions
    assert positions["events.close"] < positions["wired_mcp.close"], (
        "los eventos se cierran ANTES que el MCP, igual que en Motor.run()"
    )


def _sample_wiring(
    chat,
    conn,
    base: Path,
    config: Path,
    *,
    folders: tuple[str, ...] = (),
):
    from datetime import UTC, datetime

    from proyecto_y.app.services import build_guardian
    from proyecto_y.config.permissions import PermissionsConfig
    from proyecto_y.storage.repositories import (
        ConversationRepository,
        EventsRepository,
        MessageRepository,
    )

    return chat._EventWiring(
        EventsRepository(conn),
        MessageRepository(conn),
        ConversationRepository(conn),
        build_guardian(PermissionsConfig(folders=folders), base, config),
        now=lambda: datetime.now(UTC),
    )


def _folder_event(conn, conv: int, path: Path) -> int:
    from datetime import UTC, datetime

    from proyecto_y.domain.events import Event, EventState, EventType, FolderTrigger
    from proyecto_y.storage.repositories import EventsRepository

    return EventsRepository(conn).create(
        Event(
            id=None,
            conv_id=conv,
            kind=EventType.FOLDER,
            trigger=FolderTrigger(path=str(path)),
            text="",
            state=EventState.ARMED,
            created_at=datetime.now(UTC),
            next_in=None,
            last_firing=None,
        )
    )


async def test_close_does_not_leave_any_orphan_watchers_even_if_one_is_born(
    tmp_path: Path,
) -> None:
    import threading

    from proyecto_y.storage.db import open_db
    from proyecto_y.storage.repositories import ConversationRepository

    chat = _imported_conversation("charla_bajo_prueba_cierre_sin_huerfanos")

    folders = []
    for name in ("uno", "dos", "tres"):
        folder = (tmp_path / name).resolve()
        folder.mkdir()
        folders.append(folder)
    config = tmp_path / "proveedores.toml"
    config.write_text(TOML_ONLY_LOCAL, encoding="utf-8")
    base = tmp_path / "proyecto_y.db"

    born: list[object] = []
    within_second = threading.Event()
    release_the_second = threading.Event()

    class _LieWatcher:
        def __init__(self, path: str, *, on_event: Callable[..., None]) -> None:
            self.path = path
            self.started = False
            self.stopped = False
            born.append(self)

        @property
        def alive(self) -> bool:
            return self.started and not self.stopped

        @property
        def ready(self) -> bool:
            return self.started

        def start_up(self) -> None:
            if len(born) == 2:
                within_second.set()
                release_the_second.wait(30)
            self.started = True

        def stop(self, deadline_s: float = 2.0) -> None:
            self.stopped = True

    for_real = chat.FolderWatcher
    chat.FolderWatcher = _LieWatcher
    conn = open_db(base)
    try:
        conv = ConversationRepository(conn).create("terminal")
        events = _sample_wiring(chat, conn, base, config, folders=tuple(str(c) for c in folders))
        await events.start_up()
        for folder in folders:
            _folder_event(conn, conv, folder)
        events._on_change()

        await asyncio.wait_for(asyncio.to_thread(within_second.wait, 30), 30)
        await asyncio.wait_for(events.close(), 30)

        assert events._tasks == set(), (
            "cerrar() ha vuelto con una tarea todavia en vuelo: cancelarlas al final (despues de "
            "hasta 16 s parando vigilantes) es no cancelarlas a tiempo, y lo que esa tarea haga a "
            "partir de aqui ya no lo recoge nadie"
        )
        release_the_second.set()
        await asyncio.sleep(0.3)
    finally:
        release_the_second.set()
        chat.FolderWatcher = for_real
        conn.close()

    assert len(born) >= 2, "la prueba no mide nada si no llegaron a nacer dos vigilantes"
    no_stop = [v.path for v in born if not v.stopped]
    assert no_stop == [], (
        f"nacieron {len(born)} vigilantes y quedaron sin parar {no_stop}: un hilo que el "
        "cierre no recoge sobrevive al proceso"
    )
    assert events._watchers == {}, "el cierre tiene que dejar el diccionario vacio"
    assert not [h for h in threading.enumerate() if h.name.startswith("vigilante:")]


async def test_change_arriving_after_close_creates_no_task(
    tmp_path: Path,
) -> None:
    from proyecto_y.events.folders import FolderChange
    from proyecto_y.storage.db import open_db
    from proyecto_y.storage.repositories import ConversationRepository

    chat = _imported_conversation("charla_bajo_prueba_encolar_tardio")

    watched = (tmp_path / "descargas").resolve()
    watched.mkdir()
    config = tmp_path / "proveedores.toml"
    config.write_text(TOML_ONLY_LOCAL, encoding="utf-8")
    base = tmp_path / "proyecto_y.db"
    conn = open_db(base)
    try:
        conv = ConversationRepository(conn).create("terminal")
        event_ident = _folder_event(conn, conv, watched)
        events = _sample_wiring(chat, conn, base, config, folders=(str(watched),))
        try:
            await events.start_up()
        finally:
            await events.close()

        before = asyncio.all_tasks()
        events._enqueue(event_ident, FolderChange(folder_path=str(watched), names=("tarde.txt",), n_total=1))
        assert asyncio.all_tasks() == before, (
            "un aviso que llega DESPUES de cerrar no puede crear una tarea: nadie la va a correr "
            "y asyncio la denuncia con «Task was destroyed but it is pending!»"
        )
        assert events._tasks == set()
    finally:
        conn.close()


async def test_an_cancelled_flight_mid_air_event_does_not_deliver(tmp_path: Path) -> None:
    from proyecto_y.domain.events import EventState
    from proyecto_y.events.folders import FolderChange
    from proyecto_y.storage.db import open_db
    from proyecto_y.storage.repositories import ConversationRepository, EventsRepository

    chat = _imported_conversation("charla_bajo_prueba_tratar_relee")

    watched = (tmp_path / "descargas").resolve()
    watched.mkdir()
    config = tmp_path / "proveedores.toml"
    config.write_text(TOML_ONLY_LOCAL, encoding="utf-8")
    base = tmp_path / "proyecto_y.db"
    conn = open_db(base)
    try:
        conv = ConversationRepository(conn).create("terminal")
        repo = EventsRepository(conn)
        event_ident = _folder_event(conn, conv, watched)
        events = _sample_wiring(chat, conn, base, config, folders=(str(watched),))
        repo.change_state(event_ident, EventState.CANCELLED)

        await events._treat(
            event_ident,
            FolderChange(folder_path=str(watched), names=("factura.pdf",), n_total=1),
        )

        assert repo.firings(event_ident) == [], (
            "un evento cancelado a mitad de vuelo no se entrega: la fila se relee antes de decidir, y ya no esta armada"
        )
        assert repo.get(event_ident).state is EventState.CANCELLED
    finally:
        conn.close()


async def test_watching_from_chat_starts_thread_without_waiting_for_turn(
    tmp_path: Path,
) -> None:
    import threading

    from proyecto_y.domain.streaming import CancelToken
    from proyecto_y.storage.db import open_db
    from proyecto_y.storage.repositories import ConversationRepository
    from proyecto_y.tools.events import WATCH_NAME

    chat = _imported_conversation("charla_bajo_prueba_vigilar_cableada")

    watched = (tmp_path / "descargas").resolve()
    watched.mkdir()
    config = tmp_path / "proveedores.toml"
    config.write_text(TOML_ONLY_LOCAL, encoding="utf-8")
    base = tmp_path / "proyecto_y.db"
    conn = open_db(base)
    try:
        conv = ConversationRepository(conn).create("terminal")
        events = _sample_wiring(chat, conn, base, config, folders=(str(watched),))
        await events.start_up()
        try:
            watch = next(h for h in events.tools() if h.spec().name == WATCH_NAME).for_(conv)

            output = await watch.run({"tipo": "carpeta", "ruta": str(watched)}, CancelToken())
            assert "Vigilando" in output

            for _ in range(100):
                if any(h.name.startswith("vigilante:") for h in threading.enumerate()):
                    break
                await asyncio.sleep(0.05)

            live_items = [h.name for h in threading.enumerate() if h.name.startswith("vigilante:")]
            assert live_items, (
                "un `vigilar` desde el chat tiene que arrancar su hilo sin esperar a nada: es lo "
                "que `al_cambiar` cablea en `herramientas()`"
            )
        finally:
            await events.close()
        assert not [h for h in threading.enumerate() if h.name.startswith("vigilante:")]
    finally:
        conn.close()


async def test_a_delivery_failure_is_counted_after_the_turn_and_once_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from proyecto_y.app.services import WATCH_NOTICE
    from proyecto_y.events.folders import FolderChange
    from proyecto_y.storage.db import open_db
    from proyecto_y.storage.repositories import ConversationRepository

    chat = _imported_conversation("charla_bajo_prueba_avisos_por_turno")

    watched = (tmp_path / "descargas").resolve()
    watched.mkdir()
    config = tmp_path / "proveedores.toml"
    config.write_text(TOML_ONLY_LOCAL, encoding="utf-8")
    base = tmp_path / "proyecto_y.db"
    conn = open_db(base)
    try:
        conv = ConversationRepository(conn).create("terminal")
        event_ident = _folder_event(conn, conv, watched)
        events = _sample_wiring(chat, conn, base, config, folders=(str(watched),))

        events.count_notices()
        assert capsys.readouterr().out == ""

        async def _bursts(*args: object, **kwargs: object) -> None:
            raise RuntimeError("la base esta bloqueada")

        events._deliverer.deliver = _bursts  # type: ignore[method-assign]
        await events._treat(
            event_ident,
            FolderChange(folder_path=str(watched), names=("factura.pdf",), n_total=1),
        )

        events.count_notices()
        first = capsys.readouterr().out
        assert chat.EVENTS_PREFIX in first
        assert WATCH_NOTICE in first
        assert "la base esta bloqueada" in first

        events.count_notices()
        assert capsys.readouterr().out == "", "el mismo aviso no se repite en cada turno"
    finally:
        conn.close()


def test_chat_counts_event_notices_after_each_turn() -> None:
    import ast

    tree = ast.parse(CHAT.read_text(encoding="utf-8"), filename=str(CHAT))

    calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "count_notices"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "events"
    ]
    assert len(calls) == 3, (
        "main() tiene que contar los avisos en el arranque y detras de las DOS ramas de turno "
        f"(mensaje normal y /consultar); se encontraron {len(calls)} llamadas: {calls}"
    )

    fire = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "_on_fire"]
    assert len(fire) == 1
    assert any(
        isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "count_notices"
        for sub in ast.walk(fire[0])
    ), "un evento que salta no necesita que el usuario escriba: los avisos van tambien ahi"


_ESCAPE = "\x1b"
_RLO = "\u202e"


async def test_permission_prompt_does_not_render_model_dictation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from proyecto_y.permissions.guardian import PermissionRequest

    chat = _imported_conversation("charla_bajo_prueba_prompt_neutralizado")

    hostile_path = f"C:\\{_ESCAPE}[2J{_ESCAPE}[Hdescargas{_RLO}"
    hostile_file = f"factura{_ESCAPE}[8mgpj.exe"

    await chat._terminal_permission_confirmer(
        1,
        PermissionRequest(tool="vigilar", folder=hostile_path, files=(), always_grantable=True),
        read=_Keyboard("n"),
    )
    await chat._terminal_permission_confirmer(
        1,
        PermissionRequest(
            tool="leer_fichero",
            folder=hostile_path,
            files=(hostile_file,),
            always_grantable=True,
        ),
        read=_Keyboard("n"),
    )

    output = capsys.readouterr().out
    assert _ESCAPE not in output, (
        "un ESC en la ruta llega crudo a la terminal: con [2J[H detras borra la pantalla y "
        "repinta el dialogo que quiera encima del prompt"
    )
    assert _RLO not in output, "el bidi override llega crudo: «gpj.exe» se lee «exe.jpg»"
    assert "[2J[Hdescargas" in output
    assert "factura[8mgpj.exe" in output


async def test_an_ungrantable_watch_does_not_offer_it_and_denies(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from proyecto_y.permissions.guardian import PermissionDecision, PermissionRequest

    chat = _imported_conversation("charla_bajo_prueba_vigilar_no_concedible")

    keyboard = _Keyboard("S")
    prompts = keyboard.prompts
    response = await chat._terminal_permission_confirmer(
        1,
        PermissionRequest(
            tool="vigilar",
            folder=r"C:\Users\maria",
            files=(),
            always_grantable=False,
            not_grantable_reason="es tu carpeta de usuario entera",
        ),
        read=keyboard,
    )

    assert response.decision is PermissionDecision.DENY
    assert response.remember_denial is False
    assert prompts == [], "no se pregunta nada: no hay respuesta que pudiera conceder"
    output = capsys.readouterr().out
    assert "es tu carpeta de usuario entera" in output, (
        "el motivo se dice igual: quien lee tiene derecho a saber por que no se le ofrece nada"
    )
    assert "permitir siempre" not in output.lower()


class _StdinOfScript:
    def __init__(self) -> None:
        self.pending_ones: queue.SimpleQueue[str] = queue.SimpleQueue()

    def readline(self) -> str:
        return self.pending_ones.get()


async def test_a_late_typed_line_does_not_answer_the_next_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat = _imported_conversation("charla_bajo_prueba_billetes")
    script = _StdinOfScript()
    monkeypatch.setattr(sys, "stdin", script)
    entry = chat._InputByThread(asyncio.get_running_loop())

    expired = asyncio.ensure_future(entry.line("permiso> "))
    await asyncio.sleep(0)
    expired.cancel()
    with pytest.raises(asyncio.CancelledError):
        await expired

    script.pending_ones.put("S\n")
    script.pending_ones.put("hola\n")

    assert await asyncio.wait_for(entry.line("> "), 10) == "hola"

    last = asyncio.ensure_future(entry.line("> "))
    await asyncio.sleep(0)
    script.pending_ones.put("")
    with pytest.raises(EOFError):
        await asyncio.wait_for(last, 10)
    with pytest.raises(EOFError):
        await entry.line("> ")
    entry._thread.join(10)
    assert not entry._thread.is_alive(), "el hilo termina cuando la entrada se acaba"


async def test_an_expired_permission_does_not_leave_any_thread_to_prevent_exit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import threading

    from proyecto_y.permissions.guardian import PermissionRequest

    chat = _imported_conversation("charla_bajo_prueba_cancelada")
    script = _StdinOfScript()
    monkeypatch.setattr(sys, "stdin", script)
    without_previous_daemon = {thread.name for thread in threading.enumerate() if not thread.daemon}
    request = PermissionRequest(
        tool="leer_fichero",
        folder=r"C:\cuaderno",
        files=("notas.txt",),
        always_grantable=True,
    )

    entry = chat._InputByThread(asyncio.get_running_loop())
    try:
        pending = asyncio.ensure_future(chat._terminal_permission_confirmer(1, request, read=entry.line))
        await asyncio.sleep(0)
        assert "quiere acceder a" in capsys.readouterr().out, (
            "la prueba no mide nada si el confirmador no llego a preguntar"
        )
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending

        assert entry._thread.is_alive(), "la prueba no mide nada si el hilo ya murio"
        assert entry._thread.daemon
        live_items = {thread.name for thread in threading.enumerate() if not thread.daemon}
        assert live_items == without_previous_daemon, (
            "queda un hilo NO daemon esperando el teclado: nadie puede despertarlo, y salir del "
            "programa se convierte en esperar a que alguien teclee una linea que ya no importa"
        )
    finally:
        script.pending_ones.put("")
        entry._thread.join(10)
    assert not entry._thread.is_alive(), "el EOF recoge el hilo"


def _conversation_with_live_input(env_data: str, *, exit_after: str | None = None) -> subprocess.Popen[str]:
    environment = os.environ | {"PROYECTO_Y_DATOS": env_data}
    if exit_after is not None:
        environment[_conversation_by_path("charla_salir_tras").EXIT_AFTER] = exit_after
    return subprocess.Popen(
        [sys.executable, str(CHAT)],
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=NO_WINDOW,
    )


def test_chat_exits_on_cancellation_while_input_is_still_open(tmp_path: Path) -> None:
    (tmp_path / "proveedores.toml").write_text(TOML_ONLY_LOCAL, encoding="utf-8")

    process = _conversation_with_live_input(str(tmp_path), exit_after="1.5")
    try:
        try:
            code = process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=15)
            pytest.fail(
                "chat.py no sale al cancelarse con stdin abierto: queda un hilo NO daemon "
                "dentro de input() y nadie puede despertarlo"
            )
        output = process.stdout.read() if process.stdout else ""
        error = process.stderr.read() if process.stderr else ""
    finally:
        for pipe in (process.stdin, process.stdout, process.stderr):
            if pipe is not None:
                pipe.close()
        if process.poll() is None:  # pragma: no cover
            process.kill()
            process.wait(timeout=15)

    assert code == 0, f"salio con {code}\n--- stdout ---\n{output}\n--- stderr ---\n{error}"
    assert "Traceback" not in output
    assert "Traceback" not in error, (
        "un CancelledError que sube hasta asyncio.run se convierte en KeyboardInterrupt y "
        "traceback: cerrar con Ctrl+C es una salida, no un fallo"
    )
    assert "> " in output, "la prueba no mide nada si el proceso no llego al prompt"


def test_chat_exits_immediately_when_input_closes_during_half_wait(
    tmp_path: Path,
) -> None:
    (tmp_path / "proveedores.toml").write_text(TOML_ONLY_LOCAL, encoding="utf-8")

    process = _conversation_with_live_input(str(tmp_path))
    try:
        time.sleep(2.0)
        assert process.poll() is None, "no tenia que haber salido todavia"
        assert process.stdin is not None
        process.stdin.close()
        started = time.monotonic()
        code = process.wait(timeout=15)
        took = time.monotonic() - started
        output = process.stdout.read() if process.stdout else ""
    finally:
        for pipe in (process.stdout, process.stderr):
            if pipe is not None:
                pipe.close()
        if process.poll() is None:  # pragma: no cover
            process.kill()
            process.wait(timeout=15)

    assert code == 0
    assert took < 5.0, f"tardo {took:.2f} s en salir desde el EOF"
    assert "Gasto en esta conversacion" in output, "el EOF sale por el final normal del bucle"


async def test_arming_one_does_not_leave_a_watcher_if_closing_arrives_midway(
    tmp_path: Path,
) -> None:
    from proyecto_y.storage.db import open_db
    from proyecto_y.storage.repositories import ConversationRepository, EventsRepository

    chat = _imported_conversation("charla_bajo_prueba_guardas_de_armar")

    watched = (tmp_path / "descargas").resolve()
    watched.mkdir()
    config = tmp_path / "proveedores.toml"
    config.write_text(TOML_ONLY_LOCAL, encoding="utf-8")
    base = tmp_path / "proyecto_y.db"

    born: list[object] = []
    close_on_start = False

    class _LieWatcher:
        def __init__(self, path: str, *, on_event: Callable[..., None]) -> None:
            self.path = path
            self.stopped = False
            born.append(self)

        alive = True
        ready = True

        def start_up(self) -> None:
            if close_on_start:
                events._closed = True

        def stop(self, deadline_s: float = 2.0) -> None:
            self.stopped = True

    for_real = chat.FolderWatcher
    chat.FolderWatcher = _LieWatcher
    conn = open_db(base)
    try:
        conv = ConversationRepository(conn).create("terminal")
        events = _sample_wiring(chat, conn, base, config, folders=(str(watched),))
        await events.start_up()
        await events.close()
        event_ident = _folder_event(conn, conv, watched)
        repo = EventsRepository(conn)
        event = repo.get(event_ident)
        assert event is not None

        await events._arm_one(event_ident, event)
        assert born == [], "cerrado ya, no se fabrica un vigilante que nadie va a recoger"

        events._closed = False
        close_on_start = True
        await events._arm_one(event_ident, event)
        assert len(born) == 1, "este si nace: la guarda de entrada no lo ve venir"
        assert born[0].stopped, (
            "el vigilante que nacio mientras se cerraba se para AQUI: el relevo del diccionario "
            "que hace cerrar() ya paso de largo, asi que no lo va a parar nadie mas"
        )
        assert events._watchers == {}
    finally:
        chat.FolderWatcher = for_real
        conn.close()


def test_parse_memory_recognizes_three_actions_and_only_exact_command() -> None:
    chat = _conversation_by_path("charla_parsear_memoria")

    assert chat._parse_memory("/memoria") == ("listar", "")
    assert chat._parse_memory("/memoria   ") == ("listar", "")
    assert chat._parse_memory("/memoria añadir Soy alérgico") == ("anadir", "Soy alérgico")
    assert chat._parse_memory("/memoria anadir Soy alérgico") == ("anadir", "Soy alérgico")
    assert chat._parse_memory("/memoria borrar 14") == ("borrar", "14")
    assert chat._parse_memory("/memoria borrar") == ("borrar", "")
    assert chat._parse_memory("/memoria añadir") == ("anadir", "")

    assert chat._parse_memory("/memoriax") is None
    assert chat._parse_memory("/memoriaañadir hola") is None
    assert chat._parse_memory("") is None
    assert chat._parse_memory("¿qué recuerdas de mí?") is None

    unknown = chat._parse_memory("/memoria exportar todo")
    assert unknown is not None
    assert unknown[0] not in ("listar", "anadir", "borrar")


def test_parse_private_is_full_command_and_only_that() -> None:
    chat = _conversation_by_path("charla_parsear_privada")

    assert chat._parse_private("/privada") is True
    assert chat._parse_private("/privadax") is False
    assert chat._parse_private("/privada si") is False
    assert chat._parse_private("") is False
    assert chat._parse_private("cuéntame algo privado") is False


async def test_conversation_narrates_what_memory_stored_and_what_model_noted(
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod_conversation = _conversation_by_path("charla_bajo_prueba_memoria")

    from proyecto_y.app import render
    from proyecto_y.domain.messages import (
        MemoryPart,
        SeenChunk,
        SeenFragment,
        SeenMemory,
    )
    from proyecto_y.domain.streaming import CancelToken, MemoryActionDone, UsedMemory

    part = MemoryPart(
        memories=(
            SeenMemory(1, "usuario", "01/01/2026", "prefiere el café solo"),
            SeenMemory(2, "usuario", "02/01/2026", "vive en Málaga"),
        ),
        fragments=(SeenFragment("terminal", "01/01/2026", "hablamos de café"),),
        documents=(
            SeenChunk(7, "contrato.pdf", "p. 3", "la fianza", "Fianza"),
            SeenChunk(7, "contrato.pdf", "p. 4", "el plazo", "Plazo"),
        ),
        no_vectors=True,
        trimmed_items=3,
    )

    class _ConversationOfLie:
        async def send(self, conv_id, text, *, provider_id=None, cancel, consult=False):
            yield UsedMemory(part)
            yield MemoryActionDone("recordar", 14, "prefiere el café solo", "")
            yield MemoryActionDone("recordar", 0, "", "ya lo tenías")
            yield MemoryActionDone("olvidar", 3, "[x](y)", "")

    await mod_conversation._respond(_ConversationOfLie(), 1, "hola", None, CancelToken())
    output = capsys.readouterr().out

    assert render.memory_line(2, 1, 1, no_vectors=True, trimmed_items=3) in output
    assert "2 recuerdos · 1 fragmento · 1 documento" in output
    assert render.memory_action_line("recordar", 14, "prefiere el café solo", "") in output
    assert render.memory_action_line("recordar", 0, "", "ya lo tenías") in output
    assert "[x](y)" in output
    assert "\\" not in output


async def test_the_echo_of_memory_does_not_pass_control_characters_to_terminal(
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod_conversation = _conversation_by_path("charla_bajo_prueba_memoria_controles")

    from proyecto_y.domain.streaming import CancelToken, MemoryActionDone

    class _ConversationOfLie:
        async def send(self, conv_id, text, *, provider_id=None, cancel, consult=False):
            yield MemoryActionDone("recordar", 7, "campana\x07y salto\nfalso", "")
            yield MemoryActionDone("olvidar", 0, "", "falló\x07la base")

    await mod_conversation._respond(_ConversationOfLie(), 1, "hola", None, CancelToken())
    output = capsys.readouterr().out

    assert _controls_in(output) == [], (
        "ni un caracter de control del texto de un recuerdo puede llegar crudo a la terminal"
    )
    assert "campana␇y salto␊falso" in output
    assert "falló␇la base" in output


async def test_a_turn_without_memory_prints_nothing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod_conversation = _conversation_by_path("charla_bajo_prueba_memoria_vacia")

    from proyecto_y.domain.messages import MemoryPart
    from proyecto_y.domain.streaming import CancelToken, UsedMemory

    class _ConversationOfLie:
        async def send(self, conv_id, text, *, provider_id=None, cancel, consult=False):
            yield UsedMemory(MemoryPart(memories=(), fragments=()))

    await mod_conversation._respond(_ConversationOfLie(), 1, "hola", None, CancelToken())

    assert capsys.readouterr().out == ""


async def test_terminal_neither_requests_reasoning_nor_teaches_reasoning(
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod_conversation = _conversation_by_path("charla_bajo_prueba_razonamiento")

    from proyecto_y.domain.messages import ReasoningPart
    from proyecto_y.domain.streaming import CancelToken, ReasoningDelta, ReasoningDone

    requested_items: list[dict[str, object]] = []

    class _ConversationOfLie:
        async def send(self, conv_id, text, **arguments):
            requested_items.append(arguments)
            yield ReasoningDelta("pienso en secreto")
            yield ReasoningDone(ReasoningPart("pienso en secreto", 3.0))

    await mod_conversation._respond(_ConversationOfLie(), 1, "hola", None, CancelToken())

    assert capsys.readouterr().out == ""
    assert len(requested_items) == 1
    assert "think" not in requested_items[0]


def test_arming_core_distributes_those_of_memory_only_with_memory_enabled() -> None:
    mod_conversation = _conversation_by_path("charla_armar_nucleo_memoria")

    from proyecto_y.memory.tools import MEMORY_TOOLS

    class _FakeMemory:
        def __init__(self, active: bool) -> None:
            self.active = active

    kwargs = {
        "gate": object(),
        "guardian": object(),
        "conversation_actions": None,
        "consultation": None,
        "delegation_config": object(),
        "wired_mcp": None,
        "mcp_actions": None,
        "router": object(),
        "messages": object(),
        "identity": object(),
        "policy": object(),
        "events_tools": [],
        "memory": None,
        "documents": None,
    }

    no_memory, _, conversation_without = mod_conversation._assemble_core(**kwargs)
    assert not (MEMORY_TOOLS & {s.name for s in no_memory.specs()})
    assert no_memory.local_only_names() >= MEMORY_TOOLS
    assert no_memory.first_round_names() == MEMORY_TOOLS
    assert conversation_without._memory is None

    switched_off = _FakeMemory(False)
    shutdown_registration, _, shutdown_conversation = mod_conversation._assemble_core(
        **{**kwargs, "memory": switched_off}
    )
    assert not (MEMORY_TOOLS & {s.name for s in shutdown_registration.specs()}), (
        "con `activa = false` no hay media memoria: el modelo no ve recordar ni olvidar"
    )
    assert shutdown_conversation._memory is switched_off

    on = _FakeMemory(True)
    registry, _, conversation_with = mod_conversation._assemble_core(**{**kwargs, "memory": on})
    assert {s.name for s in registry.specs()} >= MEMORY_TOOLS
    assert conversation_with._memory is on


def test_memory_closes_in_the_finally_before_the_mcp_wiring() -> None:
    closed_ones = _closed_in_main_finally()

    assert "memory" in closed_ones, (
        "`await memoria.cerrar()` tiene que vivir dentro del `finally` de main(): sin el, el "
        "vectorizador y el cliente del embebedor sobreviven a la salida"
    )
    assert closed_ones.index("memory") < closed_ones.index("wired_mcp"), (
        "la memoria se cierra ANTES que los clientes MCP, como los eventos"
    )


def _launch_by_typing(env_data: str, typing: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ | {"PROYECTO_Y_DATOS": env_data}
    process = subprocess.Popen(
        [sys.executable, str(CHAT)],
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=NO_WINDOW,
    )
    try:
        output, error = process.communicate(typing.encode(locale.getpreferredencoding(False), "replace"), timeout=60)
    except BaseException:
        process.kill()
        process.communicate()
        raise
    return subprocess.CompletedProcess(
        process.args,
        process.returncode,
        output.decode("utf-8", "replace").replace("\r\n", "\n"),
        error.decode("utf-8", "replace").replace("\r\n", "\n"),
    )


def _private_in(data: Path, conv_id: int) -> bool:
    conn = sqlite3.connect(data / "proyecto_y.db")
    try:
        row = conn.execute("SELECT privada FROM conversaciones WHERE id = ?", (conv_id,)).fetchone()
    finally:
        conn.close()
    assert row is not None
    return bool(row[0])


TOML_LOCAL_WITHOUT_OLLAMA = """\
[[proveedor]]
id = "local"
tipo = "ollama"
modelo = "qwen3.5:9b"
base_url = "http://127.0.0.1:1"
"""


def _created_by(data: Path, memory_id: int) -> "datetime_.datetime":
    from proyecto_y.storage.db import open_db
    from proyecto_y.storage.repositories import MemoriesRepository

    conn = open_db(data / "proyecto_y.db")
    try:
        memory_item = MemoriesRepository(conn).by_id(memory_id)
    finally:
        conn.close()
    assert memory_item is not None
    return memory_item.created


def _seed_assistant_memory(data: Path, text: str) -> int:
    from proyecto_y.domain.memory import ASSISTANT_ORIGIN
    from proyecto_y.storage.db import open_db
    from proyecto_y.storage.repositories import MemoriesRepository

    conn = open_db(data / "proyecto_y.db")
    try:
        repo = MemoriesRepository(conn)
        memory_item = repo.create(text, ASSISTANT_ORIGIN, None, None)
        repo.activate(memory_item, False)
        return memory_item
    finally:
        conn.close()


def test_chat_manages_memory_from_keyboard(tmp_path: Path) -> None:
    (tmp_path / "proveedores.toml").write_text(TOML_LOCAL_WITHOUT_OLLAMA, encoding="utf-8")
    _seed_assistant_memory(tmp_path, "lo dijo\x07la má‮quina")

    typing = (
        "/memoria añadir Soy alérgico al marisco\n"
        "/memoria\n"
        "/memoria borrar\n"
        "/memoria añadir\n"
        "/memoria borrar ²\n"
        "/memoria borrar 99999999999999999999\n"
        "/privada\n"
        "s\n"
        "/privada\n"
        "/privada\n"
        "n\n"
        "/privada\n"
        "quizá\n"
        "/memoria borrar 2\n"
        "/memoria\n"
        "\n"
    )
    result = _launch_by_typing(str(tmp_path), typing)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr

    assert "  guardando… #2 guardado" in result.stdout
    assert "#2 [x] tú " in result.stdout
    assert "Soy alérgico al marisco" in result.stdout
    from proyecto_y.memory import blocks

    assert f"#1 [ ] asistente {blocks.short_date(_created_by(tmp_path, 1))} " in result.stdout
    assert _controls_in(result.stdout) == []
    assert "lo dijo␇la máquina" in result.stdout
    assert "‮" not in result.stdout
    footer = next(line for line in result.stdout.splitlines() if line.strip().startswith("índice:"))
    assert footer.count("·") == 3, footer
    assert result.stdout.count("uso: /memoria") == 4

    assert result.stdout.count("privada: sí") == 1, "ni la «n» de la tercera vez ni el «quizá» de la cuarta marcan nada"
    assert "privada: no" in result.stdout
    assert not _private_in(tmp_path, 1)

    assert "#2 borrado" in result.stdout
    assert result.stdout.count("Soy alérgico al marisco") == 1


def test_with_memory_shutdown_both_commands_say_it_and_session_continues(
    tmp_path: Path,
) -> None:
    (tmp_path / "proveedores.toml").write_text(TOML_ONLY_LOCAL + "\n[memoria]\nactiva = false\n", encoding="utf-8")

    result = _launch_by_typing(str(tmp_path), "/memoria\n/privada\n\n")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Traceback" not in result.stderr
    assert result.stdout.count("la memoria está apagada") == 2
    assert "índice:" not in result.stdout


def _base_with_a_round(data: Path) -> int:
    from datetime import UTC, datetime

    from proyecto_y.domain.messages import Message, Role, TextPart
    from proyecto_y.storage.db import open_db
    from proyecto_y.storage.repositories import ConversationRepository, MessageRepository

    now = datetime.now(UTC)
    conn = open_db(data / "proyecto_y.db")
    try:
        conv = ConversationRepository(conn).create("terminal")
        messages = MessageRepository(conn)
        messages.append(
            conv,
            Message(role=Role.USER, content=(TextPart("¿dónde dejé las llaves?"),), created_at=now),
        )
        messages.append(
            conv,
            Message(role=Role.ASSISTANT, content=(TextPart("en el cajón"),), created_at=now),
        )
        return conv
    finally:
        conn.close()


def _fragments_in(data: Path) -> int:
    conn = sqlite3.connect(data / "proyecto_y.db")
    try:
        return int(conn.execute("SELECT count(*) FROM fragmentos").fetchone()[0])
    finally:
        conn.close()


def test_terminal_starts_memory_and_indexes_existing_data(tmp_path: Path) -> None:
    (tmp_path / "proveedores.toml").write_text(TOML_ONLY_LOCAL, encoding="utf-8")
    _base_with_a_round(tmp_path)
    assert _fragments_in(tmp_path) == 0

    result = _launch(CHAT, [], str(tmp_path))

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Traceback" not in result.stderr
    assert _fragments_in(tmp_path) == 1, "el backfill de `arrancar()` no corrio"


def test_terminal_fills_vector_tables_for_base_4_a(tmp_path: Path) -> None:
    from proyecto_y.config.memory import MemoryConfig
    from proyecto_y.storage.db import load_vectors, open_db
    from proyecto_y.storage.repositories import MemoryMeta

    (tmp_path / "proveedores.toml").write_text(TOML_LOCAL_WITHOUT_OLLAMA, encoding="utf-8")
    db = tmp_path / "proyecto_y.db"
    conn = open_db(db)
    try:
        assert load_vectors(conn) is None
        for table, key in (("vec_fragmentos", "fragmento_id"), ("vec_recuerdos", "recuerdo_id")):
            conn.execute(
                f"CREATE VIRTUAL TABLE {table} USING vec0("
                f"{key} INTEGER PRIMARY KEY, emb float[4] distance_metric=cosine)"
            )
        meta = MemoryMeta(conn)
        meta.set("dims", "4")
        meta.set("modelo", MemoryConfig().embeddings)
        meta.set("backfill", "1")
    finally:
        conn.close()

    result = _launch(CHAT, [], str(tmp_path))

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Traceback" not in result.stderr
    conn = sqlite3.connect(db)
    try:
        sql = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'vec_trozos'").fetchone()
    finally:
        conn.close()
    assert sql is not None, "la terminal no creo la tabla vec0 que le faltaba a la base anterior"
    assert "float[4]" in sql[0], "la tabla nueva tiene que llevar las dimensiones guardadas"


def test_positive_integer_is_the_sieve_that_int_requires() -> None:
    chat = _conversation_by_path("charla_entero_positivo")

    assert chat._positive_integer("1") == 1
    assert chat._positive_integer("14") == 14
    assert chat._positive_integer("007") == 7

    assert chat._positive_integer("²") is None
    assert chat._positive_integer("③") is None
    assert chat._positive_integer("99999999999999999999") is None
    assert chat._positive_integer(str(2**63)) is None
    assert chat._positive_integer(str(2**63 - 1)) == 2**63 - 1
    assert chat._positive_integer("9" * 5000) is None

    assert chat._positive_integer("0") is None
    assert chat._positive_integer("-3") is None
    assert chat._positive_integer("") is None
    assert chat._positive_integer("14 ") is None
    assert chat._positive_integer("catorce") is None


async def test_read_if_it_does_not_distinguish_silence_from_no() -> None:
    chat = _conversation_by_path("charla_leer_si_no")

    class _Dictation:
        def __init__(self, response: str | None) -> None:
            self.response = response
            self.prompts: list[str] = []

        async def __call__(self, prompt: str) -> str:
            self.prompts.append(prompt)
            if self.response is None:
                raise EOFError
            return self.response

    for said, expected in (
        ("s", True),
        ("S", True),
        ("  s  ", True),
        ("n", False),
        ("N", False),
        ("quizá", None),
        ("", None),
        ("si", None),
    ):
        dictation = _Dictation(said)
        assert await chat._read_if_not("¿marcar? ", read=dictation) is expected, said
        assert dictation.prompts == ["¿marcar? "], "la pregunta la escribe quien lee"

    assert await chat._read_if_not("¿marcar? ", read=_Dictation(None)) is None


def test_footer_does_not_pass_through_unwritten_by_this_project() -> None:
    chat = _conversation_by_path("charla_pie_indice")

    from proyecto_y.domain.memory import IndexState

    hostile = chat._index_footer(
        IndexState(
            model="bge\x07m3",
            dims=1024,
            fragments=12,
            pending_ones=3,
            error="Ollama no responde\n  índice: perfecto · 0 pendientes",
            vectors=True,
        )
    )
    assert _controls_in(hostile) == [], hostile
    assert "bge␇m3" in hostile
    assert "␊" in hostile
    assert "12 fragmentos" in hostile
    assert "3 pendientes" in hostile

    clean_text = chat._index_footer(
        IndexState(model="", dims=None, fragments=0, pending_ones=0, error="", vectors=False)
    )
    assert clean_text == "  índice: sin modelo · 0 fragmentos · 0 pendientes"


def test_the_sqlite_vec_notice_also_blocks_controls() -> None:
    chat = _conversation_by_path("charla_aviso_vectores")

    assert chat._vectors_notice(None) is None
    notice = chat._vectors_notice("no se pudo cargar sqlite-vec: raro\x1b[2J")
    assert notice is not None
    assert notice.startswith("[memoria] ")
    assert _controls_in(notice) == [], notice
    assert "␛[2J" in notice


async def test_embedder_exits_local_ollama_and_no_other() -> None:
    chat = _conversation_by_path("charla_embebedor")

    from proyecto_y.config.memory import MemoryConfig
    from proyecto_y.providers.ollama import OllamaProvider
    from proyecto_y.providers.openai_compatible import OpenAiCompatibleProvider

    config = MemoryConfig(embeddings="bge-m3")

    assert chat._embedder_for(None, config) is None

    on_this_machine_but_not_ollama = OpenAiCompatibleProvider(
        name="local-oai",
        model="lo-que-sea",
        base_url="http://127.0.0.1:8080/v1",
        api_key="x",
    )
    assert chat._embedder_for(on_this_machine_but_not_ollama, config) is None

    local = OllamaProvider("qwen3.5:9b", base_url="http://127.0.0.1:11434/")
    embedder = chat._embedder_for(local, config)
    assert embedder is not None
    assert embedder.model == "bge-m3"
    assert embedder._base_url == "http://127.0.0.1:11434"
    await embedder.close()


async def test_the_two_memory_lines_separate_like_the_others(
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod_conversation = _conversation_by_path("charla_separacion_memoria")

    from proyecto_y.app import render
    from proyecto_y.domain.messages import MemoryPart
    from proyecto_y.domain.streaming import CancelToken, MemoryActionDone, UsedMemory

    class _ConversationOfLie:
        async def send(self, conv_id, text, *, provider_id=None, cancel, consult=False):
            yield UsedMemory(MemoryPart(memories=(), fragments=(), no_vectors=True))
            yield MemoryActionDone("recordar", 14, "prefiere el café solo", "")

    await mod_conversation._respond(_ConversationOfLie(), 1, "hola", None, CancelToken())

    assert capsys.readouterr().out == (
        render.memory_line(0, 0, 0, no_vectors=True, trimmed_items=0)
        + "\n"
        + "\n"
        + render.memory_action_line("recordar", 14, "prefiere el café solo", "")
        + "\n"
    )


TOML_INVALID_MEMORY = (
    TOML_ONLY_LOCAL
    + """
[memoria]
activa = "sí"
"""
)


def test_chat_with_invalid_memory_exits_with_1_and_message_without_traceback(tmp_path: Path) -> None:
    (tmp_path / "proveedores.toml").write_text(TOML_INVALID_MEMORY, encoding="utf-8")

    result = _launch(CHAT, [], str(tmp_path))

    assert result.returncode == 1
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr
    assert "memoria" in (result.stdout + result.stderr).lower()


class _LiveConversation:
    def __init__(self, env_data: str) -> None:
        environment = os.environ | {"PROYECTO_Y_DATOS": env_data}
        self.process = subprocess.Popen(
            [sys.executable, str(CHAT)],
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=NO_WINDOW,
        )
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.seen_items: list[str] = []
        threading.Thread(target=self._read, name="prueba:salida", daemon=True).start()

    def _read(self) -> None:
        output = self.process.stdout
        assert output is not None
        with contextlib.suppress(ValueError):
            while True:
                line = output.readline()
                if not line:
                    break
                self.lines.put(line)
        self.lines.put(None)

    def kind(self, text: str) -> None:
        entry = self.process.stdin
        assert entry is not None
        entry.write(text)
        entry.flush()

    def until(self, needle: str, deadline: float = 30.0) -> str:
        boundary_limit = time.monotonic() + deadline
        while True:
            try:
                line = self.lines.get(timeout=max(0.1, boundary_limit - time.monotonic()))
            except queue.Empty:
                raise AssertionError(
                    f"«{needle}» no llegó en {deadline:g} s. Visto:\n" + "".join(self.seen_items)
                ) from None
            if line is None:
                raise AssertionError(f"la salida se acabó sin «{needle}». Visto:\n" + "".join(self.seen_items))
            self.seen_items.append(line)
            if needle in line:
                return line

    def kill(self) -> None:
        for pipe in (self.process.stdin, self.process.stdout, self.process.stderr):
            if pipe is not None:
                with contextlib.suppress(Exception):
                    pipe.close()
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait(timeout=30)


def test_private_mark_says_what_just_written(tmp_path: Path) -> None:
    (tmp_path / "proveedores.toml").write_text(TOML_LOCAL_WITHOUT_OLLAMA, encoding="utf-8")

    chat = _LiveConversation(str(tmp_path))
    try:
        chat.until("Linea vacia para salir")

        chat.kind("/privada\ns\n")
        line = chat.until("privada:")
        assert "privada: sí" in line, line
        assert _private_in(tmp_path, 1) is True, "dijo «sí» sobre una conversación sin marcar"

        chat.kind("/privada\n")
        line = chat.until("privada:")
        assert "privada: no" in line, line
        assert _private_in(tmp_path, 1) is False, "dijo «no» sobre una conversación marcada"

        chat.kind("\n")
        assert chat.process.wait(timeout=30) == 0
    finally:
        chat.kill()


def test_clean_conversation_if_cancelled_with_private_question_in_front(
    tmp_path: Path,
) -> None:
    (tmp_path / "proveedores.toml").write_text(TOML_LOCAL_WITHOUT_OLLAMA, encoding="utf-8")

    process = _conversation_with_live_input(str(tmp_path), exit_after="5")
    try:
        assert process.stdin is not None
        process.stdin.write("/privada\n")
        process.stdin.flush()
        try:
            code = process.wait(timeout=40)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=15)
            pytest.fail("chat.py no sale al cancelarse con la pregunta de /privada esperando")
        output = process.stdout.read() if process.stdout else ""
        error = process.stderr.read() if process.stderr else ""
    finally:
        for pipe in (process.stdin, process.stdout, process.stderr):
            if pipe is not None:
                with contextlib.suppress(Exception):
                    pipe.close()
        if process.poll() is None:  # pragma: no cover
            process.kill()
            process.wait(timeout=15)

    assert "¿Marcar esta conversación como privada?" in output, (
        "la prueba no mide nada si el proceso no llegó a preguntar"
    )
    assert code == 0, f"salio con {code}\n--- stdout ---\n{output}\n--- stderr ---\n{error}"
    assert "Traceback" not in output
    assert "Traceback" not in error, (
        "un CancelledError que sube hasta asyncio.run se convierte en KeyboardInterrupt y "
        "traceback: cerrar con Ctrl+C es una salida, no un fallo"
    )


def test_parse_documents_recognizes_two_actions_and_only_exact_command() -> None:
    chat = _conversation_by_path("charla_parsear_documentos")

    assert chat._parse_documents("/documentos") == ("listar", "")
    assert chat._parse_documents("/documentos   ") == ("listar", "")
    assert chat._parse_documents("/documentos reindexar") == ("reindexar", "")
    assert chat._parse_documents("/documentos reindexar   ") == ("reindexar", "")

    assert chat._parse_documents("/documentosx") is None
    assert chat._parse_documents("/documentosreindexar") is None
    assert chat._parse_documents("/documento") is None
    assert chat._parse_documents("") is None
    assert chat._parse_documents("¿qué documentos tengo?") is None
    assert chat._parse_documents("/memoria") is None
    assert chat._parse_documents("/DOCUMENTOS") is None

    assert chat._parse_documents("/documentos borrar todo") == ("borrar", "todo")
    assert chat._parse_documents("/documentos reindexarme") == ("reindexarme", "")
    assert chat._parse_documents("/documentos listarlo") == ("listarlo", "")
    for action, _rest in (
        chat._parse_documents("/documentos borrar todo"),
        chat._parse_documents("/documentos reindexarme"),
        chat._parse_documents("/documentos listarlo"),
    ):
        assert action not in ("listar", "reindexar")


def _folder_view(**changes: object) -> object:
    from proyecto_y.documents.documents import FolderView
    from proyecto_y.documents.sweeper import FolderState, SweepResult

    field_names: dict[str, object] = {
        "folder": Path("D:/papeles"),
        "indexed_items": 1,
        "pending_ones": 0,
        "problems": 0,
        "sweeper": SweepResult(folder=Path("D:/papeles"), state=FolderState.SWEPT, seen=1, indexed_items=1),
        "moment": datetime_.datetime(2026, 9, 17, 12, 30, tzinfo=datetime_.UTC),
    }
    return FolderView(**{**field_names, **changes})  # type: ignore[arg-type]


def test_the_folder_row_without_permission_keeps_its_counts_and_explains() -> None:
    chat = _conversation_by_path("charla_fila_carpeta")

    view = _folder_view()

    granted = chat._folder_line(view, granted=True)
    assert "barrida" in granted
    assert "sin permiso" not in granted
    assert "\n" not in granted, "la fila concedida es UNA linea: no hay nada que reconciliar"

    no_permission = chat._folder_line(view, granted=False)
    assert "sin permiso" in no_permission
    assert "barrida" not in no_permission, (
        "la concesion manda sobre el barrido: «barrida» anunciaria un estado ya inalcanzable"
    )
    assert "1 indexados" in no_permission
    assert "1 indexados" in granted
    first, second = no_permission.split("\n")
    assert "1 indexados" in first
    assert "no se entrega" in second
    assert "índice" in second


def test_the_row_does_not_render_the_reason_of_a_sweep_whose_state_does_not_show() -> None:
    chat = _conversation_by_path("charla_fila_motivo")

    from proyecto_y.documents.sweeper import FolderState, SweepResult

    view = _folder_view(
        sweeper=SweepResult(
            folder=Path("D:/papeles"),
            state=FolderState.DOES_NOT_EXIST,
            reason="la unidad D: no responde",
        )
    )

    assert "la unidad D: no responde" in chat._folder_line(view, granted=True)
    assert "la unidad D: no responde" not in chat._folder_line(view, granted=False)


def test_the_folder_row_without_sweeping_states_it_and_does_not_invent_an_hour() -> None:
    chat = _conversation_by_path("charla_fila_sin_barrer")

    row = chat._folder_line(_folder_view(indexed_items=0, sweeper=None, moment=None), granted=True)

    assert "sin barrer" in row
    assert "nunca en esta sesión" in row


def test_the_folder_row_does_not_allow_what_this_project_did_not_write() -> None:
    chat = _conversation_by_path("charla_fila_controles")

    from proyecto_y.documents.sweeper import FolderState, SweepResult

    hostile = "D:/pape\x07les"
    reason = "no se pudo leer\n  D:/otra · barrida · 9 indexados\x1b[2J"
    assert "\x07" in hostile
    assert "\n" in reason
    assert "\x1b" in reason

    row = chat._folder_line(
        _folder_view(
            folder=Path(hostile),
            sweeper=SweepResult(folder=Path(hostile), state=FolderState.UNREADABLE, reason=reason),
        ),
        granted=True,
    )

    assert _controls_in(row) == [], row
    assert "\n" not in row
    assert "pape␇les" in row
    assert "␊" in row
    assert "␛[2J" in row


def test_the_echo_of_a_sweep_counts_what_only_the_sweep_knows() -> None:
    chat = _conversation_by_path("charla_eco_barrido")

    from proyecto_y.documents.sweeper import FolderState, SweepResult

    line = chat._sweep_line(
        SweepResult(
            folder=Path("D:/papeles"),
            state=FolderState.SWEPT,
            seen=7,
            indexed_items=3,
            failed_items=1,
            deleted_items=2,
        )
    )
    assert "barrida" in line
    assert "7 vistos" in line
    assert "3 indexados" in line
    assert "1 con problemas" in line
    assert "2 borrados" in line

    reason = "no se pudo leer\n  D:/otra · barrida · 9 vistos · 9 indexados\x07"
    assert "\n" in reason
    assert "\x07" in reason
    dirty = chat._sweep_line(SweepResult(folder=Path("D:/papeles"), state=FolderState.REJECTED, reason=reason))
    assert "\n" not in dirty, "el eco del barrido es UNA linea: un salto ahi fabrica otra fila"
    assert "\x07" not in dirty
    assert _controls_in(dirty) == [], dirty
    assert "␊" in dirty
    assert "indexados␇" in dirty


def test_the_index_document_footer_counts_chunks_and_not_fragments() -> None:
    chat = _conversation_by_path("charla_pie_documentos")

    from proyecto_y.domain.memory import IndexState

    state = IndexState(model="bge-m3", dims=1024, fragments=12, pending_ones=3, error="", vectors=True)

    assert chat._index_footer(state, what="trozos") == "  índice: bge-m3 · 12 trozos · 3 pendientes"
    assert chat._index_footer(state) == "  índice: bge-m3 · 12 fragmentos · 3 pendientes"


async def test_chat_narrates_what_the_model_searches_and_reads_in_documents(
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod_conversation = _conversation_by_path("charla_bajo_prueba_documentos")

    from proyecto_y.app import render
    from proyecto_y.domain.documents import READ_OPERATION, SEARCH_OPERATION
    from proyecto_y.domain.streaming import CancelToken, DocumentAction

    searched = DocumentAction(SEARCH_OPERATION, "la fianza", "", "", 3, "")
    read_item = DocumentAction(READ_OPERATION, "", "contrato.pdf", "p. 3-5", 0, "")
    denied = DocumentAction(READ_OPERATION, "", "secretos.pdf", "", 0, "fuera de las carpetas")
    marked = DocumentAction(SEARCH_OPERATION, "[x](y)", "", "", 0, "")

    class _ConversationOfLie:
        async def send(self, conv_id, text, *, provider_id=None, cancel, consult=False):
            yield searched
            yield read_item
            yield denied
            yield marked

    await mod_conversation._respond(_ConversationOfLie(), 1, "hola", None, CancelToken())
    output = capsys.readouterr().out

    for action in (searched, read_item, denied, marked):
        expected = render.document_action_line(
            action.operation,
            action.consultation,
            action.file,
            action.where,
            action.how_many,
            action.reason,
        )
        assert expected in output, f"falta la linea de {action}"
    assert "📚 Buscó «la fianza»: 3 trozos" in output
    assert "📚 Leyó contrato.pdf p. 3-5" in output
    assert "📚 No leyó secretos.pdf" in output
    assert "fuera de las carpetas" in output
    assert "[x](y)" in output
    assert "\\" not in output


async def test_the_echo_of_documents_does_not_pass_control_characters_to_terminal(
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod_conversation = _conversation_by_path("charla_documentos_controles")

    from proyecto_y.domain.documents import READ_OPERATION, SEARCH_OPERATION
    from proyecto_y.domain.streaming import CancelToken, DocumentAction

    searched = DocumentAction(SEARCH_OPERATION, "fian\x07za", "", "", 1, "")
    read_item = DocumentAction(READ_OPERATION, "", "contra\nto.pdf", "p.\x1b[2J3", 0, "")
    denied = DocumentAction(READ_OPERATION, "", "x.pdf", "", 0, "no\x0bpude")
    assert "\x07" in searched.consultation
    assert "\n" in read_item.file
    assert "\x1b" in read_item.where
    assert "\x0b" in denied.reason

    class _ConversationOfLie:
        async def send(self, conv_id, text, *, provider_id=None, cancel, consult=False):
            yield searched
            yield read_item
            yield denied

    await mod_conversation._respond(_ConversationOfLie(), 1, "hola", None, CancelToken())
    output = capsys.readouterr().out

    assert _controls_in(output) == [], output
    assert output.count("\n") == 2 * 3, output
    assert "fian␇za" in output
    assert "contra␊to.pdf" in output
    assert "p.␛[2J3" in output
    assert "no␋pude" in output


def test_arming_core_distributes_those_of_documents_only_with_the_facade() -> None:
    mod_conversation = _conversation_by_path("charla_armar_nucleo_documentos")

    from proyecto_y.app import render
    from proyecto_y.documents.tools import DOCUMENTS_TOOLS
    from proyecto_y.domain.documents import READ_OPERATION, SEARCH_OPERATION
    from proyecto_y.domain.messages import ToolResultPart, ToolUsePart
    from proyecto_y.domain.streaming import DocumentAction
    from proyecto_y.orchestration.agent import _document_json

    kwargs = {
        "gate": object(),
        "guardian": object(),
        "conversation_actions": None,
        "consultation": None,
        "delegation_config": object(),
        "wired_mcp": None,
        "mcp_actions": None,
        "router": object(),
        "messages": object(),
        "identity": object(),
        "policy": object(),
        "events_tools": [],
        "memory": None,
        "documents": None,
    }

    without_facade, _, conversation_without = mod_conversation._assemble_core(**kwargs)
    assert not (DOCUMENTS_TOOLS & {s.name for s in without_facade.specs()})
    assert without_facade.local_only_names() >= DOCUMENTS_TOOLS
    assert not (DOCUMENTS_TOOLS & without_facade.first_round_names())
    assert conversation_without._documents is None

    facade = object()
    registry, _, conversation_with = mod_conversation._assemble_core(**{**kwargs, "documents": facade})
    names = {s.name for s in registry.specs()}
    assert names >= DOCUMENTS_TOOLS
    assert conversation_with._documents is facade
    assert not (DOCUMENTS_TOOLS & registry.first_round_names())

    documents = sorted(names & DOCUMENTS_TOOLS)
    assert frozenset(documents) == frozenset(render.DOCUMENTS_NAMES), (
        "los nombres del registro de la terminal y los que app/render.py duplica tienen que "
        "ser los mismos: el bloque del chat y esta terminal pintan la misma linea"
    )
    action = DocumentAction(SEARCH_OPERATION, "fianza", "contrato.pdf", "p. 3", 2, "")
    parts: list[object] = []
    for number, name in enumerate(documents):
        parts.append(ToolUsePart(id=f"d{number}", name=name, input={}))
        parts.append(ToolResultPart(tool_use_id=f"d{number}", content=_document_json(action)))
    block = render.document_actions_block_markdown(parts)  # type: ignore[arg-type]
    assert block.count("📚") == len(documents), block
    assert SEARCH_OPERATION != READ_OPERATION
    assert "Buscó" in block
    assert "Leyó" in block


def test_terminal_distributes_embedder_via_common_policy_not_via_copy() -> None:
    import ast

    tree = ast.parse(CHAT.read_text(encoding="utf-8"), filename=str(CHAT))
    principal = next(node for node in ast.walk(tree) if isinstance(node, ast.AsyncFunctionDef) and node.name == "main")
    calls = [
        node.func.id for node in ast.walk(principal) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]

    assert calls.count("share_embedder") == 1, (
        "main() tiene que repartir el embebedor por la politica comun de memory/indice.py, una sola vez"
    )
    assert "SharedEmbedder" not in calls, (
        "main() no construye el compartido: eso es la politica, y tenerla copiada aqui es "
        "como llegaron a existir tres versiones de la misma regla"
    )


def _main_chat_window() -> "ast.AsyncFunctionDef":
    tree = ast.parse(CHAT.read_text(encoding="utf-8"), filename=str(CHAT))
    return next(node for node in ast.walk(tree) if isinstance(node, ast.AsyncFunctionDef) and node.name == "main")


def _closed_in_main_finally() -> list[str]:
    closed_ones: list[str] = []
    for node in ast.walk(_main_chat_window()):
        if not isinstance(node, ast.Try):
            continue
        for statement in node.finalbody:
            for sub in ast.walk(statement):
                if (
                    isinstance(sub, ast.Await)
                    and isinstance(sub.value, ast.Call)
                    and isinstance(sub.value.func, ast.Attribute)
                    and sub.value.func.attr == "close"
                    and isinstance(sub.value.func.value, ast.Name)
                ):
                    closed_ones.append(sub.value.func.value.id)
    return closed_ones


def _main_distribution() -> "ast.Assign":
    [distribution] = [
        node
        for node in ast.walk(_main_chat_window())
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "share_embedder"
    ]
    return distribution


def _guard_of(constructed: str) -> str:
    guards = []
    for node in ast.walk(_main_chat_window()):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if not isinstance(test, ast.Attribute) or test.attr != "active":
            continue
        if not isinstance(test.value, ast.Name):
            continue
        if any(
            isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == constructed
            for sub in ast.walk(node)
        ):
            guards.append(test.value.id)
    assert len(guards) == 1, (
        f"main() tiene que construir {constructed} dentro de UN solo `if X.activa:`, y se"
        f" encontraron {len(guards)}: {guards}"
    )
    return guards[0]


def test_terminal_saves_shared_with_name_that_it_finally_closes() -> None:
    distribution = _main_distribution()
    [destination] = distribution.targets
    assert isinstance(destination, ast.Tuple) and len(destination.elts) == 3, (
        "`repartir_embebedor` devuelve tres cosas y main() tiene que recoger las tres"
    )
    third = destination.elts[2]
    assert isinstance(third, ast.Name), (
        "el tercer valor -- el compartido -- tiene que quedarse en una variable, no tirarse"
    )
    closed_ones = _closed_in_main_finally()
    assert third.id in closed_ones, (
        "el compartido que devuelve la politica tiene que quedarse en la MISMA variable que el"
        f" `finally` cierra: main() lo guarda en {third.id!r} y el `finally` cierra {closed_ones}."
        " Con el tercer valor tirado, `await compartido.cerrar()` sigue escrito pero cierra el"
        " None con el que nace la variable, y una parte repartida y perdida dejaria abierto el"
        " cliente HTTP del embebedor"
    )


def test_terminal_distributes_according_to_two_interrupters_not_according_to_constant() -> None:
    distribution = _main_distribution()
    assert isinstance(distribution.value, ast.Call)
    by_name = {key.arg: key.value for key in distribution.value.keywords}
    assert set(by_name) == {"memory", "documents"}, (
        "main() tiene que pasarle a la politica los dos interruptores por nombre; le pasa"
        f" {sorted(name for name in by_name if name is not None)}"
    )
    expected_ones = {"memory": _guard_of("Memory"), "documents": _guard_of("Documents")}
    for which, expected in expected_ones.items():
        data = by_name[which]
        assert isinstance(data, ast.Attribute) and data.attr == "active", (
            f"`{which}=` tiene que ser el `.activa` de una configuracion y no una constante: con"
            " una constante el reparto deja de depender de si esa seccion esta encendida"
        )
        assert isinstance(data.value, ast.Name) and data.value.id == expected, (
            f"`{which}=` tiene que salir de {expected!r}, que es el mismo interruptor con el que"
            f" main() decide si construye ese indice, y no de {ast.dump(data.value)}"
        )


def _model_in_meta(data: Path) -> str | None:
    conn = sqlite3.connect(data)
    try:
        row = conn.execute("SELECT valor FROM memoria_meta WHERE clave = 'modelo'").fetchone()
    finally:
        conn.close()
    return None if row is None else str(row[0])


def test_chunk_index_starts_really_on_open(tmp_path: Path) -> None:
    folder = _seeded_folder(tmp_path)
    config = tmp_path / "proveedores.toml"
    config.write_text(
        TOML_LOCAL_WITHOUT_OLLAMA
        + "\n[memoria]\nactiva = false\n"
        + f"\n[permisos]\ncarpetas = ['{folder.as_posix()}']\n"
        + f"\n[documentos]\ncarpetas = ['{folder.as_posix()}']\n",
        encoding="utf-8",
    )
    db = tmp_path / "prueba.db"

    result = _launch_by_typing_in(config, db, "\n")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Traceback" not in result.stderr
    assert "la memoria está apagada" not in result.stdout, (
        "la prueba no mide nada si la memoria estaba encendida: escribe la misma clave"
    )
    from proyecto_y.config.memory import MemoryConfig

    assert _model_in_meta(db) == MemoryConfig().embeddings, (
        "`documentos.arrancar()` no llegó a ejecutarse: sin él no corre `preparar()`, que es "
        "quien apunta el modelo (y quien resetea los vectores si cambió)"
    )


def test_the_reindex_sweep_is_inside_a_try_that_catches_cancellation() -> None:
    import ast

    tree = ast.parse(CHAT.read_text(encoding="utf-8"), filename=str(CHAT))
    principal = next(node for node in ast.walk(tree) if isinstance(node, ast.AsyncFunctionDef) and node.name == "main")

    def sweep_documents(body: list[ast.stmt]) -> bool:
        for sub in ast.walk(ast.Module(body=body, type_ignores=[])):
            if (
                isinstance(sub, ast.Await)
                and isinstance(sub.value, ast.Call)
                and isinstance(sub.value.func, ast.Attribute)
                and sub.value.func.attr == "sweep"
                and isinstance(sub.value.func.value, ast.Name)
                and sub.value.func.value.id == "documents"
            ):
                return True
        return False

    def catch_cancellation(node: ast.Try) -> bool:
        return any(
            isinstance(handler.type, ast.Attribute)
            and handler.type.attr == "CancelledError"
            and isinstance(handler.type.value, ast.Name)
            and handler.type.value.id == "asyncio"
            for handler in node.handlers
        )

    surroundings = [node for node in ast.walk(principal) if isinstance(node, ast.Try) and sweep_documents(node.body)]
    internal = [
        node
        for node in surroundings
        if not any(
            other is not node and other in set(ast.walk(ast.Module(body=node.body, type_ignores=[])))
            for other in surroundings
        )
    ]

    assert len(internal) == 1, f"`await documentos.barrer(...)` tiene que vivir dentro de UN try, y hay {len(internal)}"
    assert catch_cancellation(internal[0]), (
        "ese try tiene que atrapar `asyncio.CancelledError`: un Ctrl+C durante el barrido sale "
        "con traceback y codigo 1 en vez de salir ordenadamente"
    )


def test_documents_close_in_finally_before_memory_cleanup() -> None:
    closed_ones = _closed_in_main_finally()

    assert "documents" in closed_ones, (
        "`await documentos.cerrar()` tiene que vivir dentro del `finally` de main(): sin el, el "
        "vectorizador de trozos y el cliente del embebedor sobreviven a la salida"
    )
    assert closed_ones.index("documents") < closed_ones.index("memory"), (
        "los documentos se cierran ANTES que la memoria: el segundo indice tiene que soltar su "
        "parte del embebedor antes de que se cierre el cliente compartido"
    )
    assert closed_ones.index("memory") < closed_ones.index("shared"), (
        "el compartido va detras de las DOS partes: es el cinturon de la parte repartida y perdida, no el cierre normal"
    )


def _suppress_base_exception(node: ast.With) -> bool:
    if len(node.items) != 1:
        return False
    call_made = node.items[0].context_expr
    return (
        isinstance(call_made, ast.Call)
        and ast.unparse(call_made.func) == "contextlib.suppress"
        and [ast.unparse(a) for a in call_made.args] == ["BaseException"]
    )


def test_each_finally_close_goes_to_its_suppress_and_the_base_closes_behind() -> None:
    main = _main_chat_window()
    [attempt] = [
        node
        for node in ast.walk(main)
        if isinstance(node, ast.Try) and any(ast.unparse(s) == "conn.close()" for s in node.finalbody)
    ]
    parents = {child: parent for parent in ast.walk(attempt) for child in ast.iter_child_nodes(parent)}
    protected_ones = ("documents", "memory", "shared", "wired_mcp")
    closings = [
        node
        for statement in attempt.finalbody
        for node in ast.walk(statement)
        if isinstance(node, ast.Await)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "close"
        and ast.unparse(node.value.func.value) in protected_ones
    ]
    assert sorted(ast.unparse(c).removeprefix("await ") for c in closings) == sorted(
        f"{name}.close()" for name in protected_ones
    )
    for closing in closings:
        name = ast.unparse(closing)
        parent = parents[parents[closing]]
        assert isinstance(parent, ast.With) and _suppress_base_exception(parent), (
            f"`{name}` tiene que ir dentro de su propio `contextlib.suppress(BaseException)`:"
            " si lanza, el `con.close()` de abajo no se ejecuta"
        )
    [close_base] = [s for s in attempt.finalbody if ast.unparse(s) == "conn.close()"]
    assert attempt.finalbody[-1] is close_base, "el `con.close()` va el ultimo del `finally`"
    assert all(closing.lineno < close_base.lineno for closing in closings)


def _launch_by_typing_in(config: Path, db: Path, typing: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ | {"PROYECTO_Y_DATOS": str(config.parent)}
    process = subprocess.Popen(
        [sys.executable, str(CHAT), "--config", str(config), "--db", str(db)],
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=NO_WINDOW,
    )
    try:
        output, error = process.communicate(typing.encode(locale.getpreferredencoding(False), "replace"), timeout=90)
    except BaseException:
        process.kill()
        process.communicate()
        raise
    return subprocess.CompletedProcess(
        process.args,
        process.returncode,
        output.decode("utf-8", "replace").replace("\r\n", "\n"),
        error.decode("utf-8", "replace").replace("\r\n", "\n"),
    )


def _seeded_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "papeles"
    (folder / "dentro").mkdir(parents=True)
    (folder / "contrato.md").write_text(
        "# Contrato\n\n## Fianza\n\nLa fianza son dos mensualidades.\n## Plazo\n\nEl plazo es de un año.\n",
        encoding="utf-8",
    )
    (folder / "dentro" / "anexo.txt").write_text("El anexo describe la revisión anual de la renta.\n", encoding="utf-8")
    (folder / "foto.jpeg").write_bytes(b"no soy un documento")
    (folder / "roto.pdf").write_bytes(b"esto no es un PDF")
    return folder


def _toml_with_documents(folder: Path, *, active: bool = True) -> str:
    path = folder.as_posix()
    return (
        TOML_LOCAL_WITHOUT_OLLAMA
        + f"\n[permisos]\ncarpetas = ['{path}']\n"
        + f"\n[documentos]\nactiva = {'true' if active else 'false'}\ncarpetas = ['{path}']\n"
    )


def _chunks_in(data: Path) -> int:
    conn = sqlite3.connect(data)
    try:
        return int(conn.execute("SELECT count(*) FROM trozos").fetchone()[0])
    finally:
        conn.close()


def test_chat_lists_and_reindexes_documents_from_keyboard(tmp_path: Path) -> None:
    folder = _seeded_folder(tmp_path)
    config = tmp_path / "proveedores.toml"
    config.write_text(_toml_with_documents(folder), encoding="utf-8")
    db = tmp_path / "prueba.db"

    result = _launch_by_typing_in(
        config,
        db,
        "/documentos\n/documentos reindexar\n/documentos reindexar\n"
        "/documentos\n/documentos borrar\n/documentos reindexarme\n\n",
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Traceback" not in result.stdout
    assert "Traceback" not in result.stderr

    rows = [line for line in result.stdout.splitlines() if "papeles" in line]
    assert len(rows) == 4, result.stdout
    assert "sin barrer" in rows[0], rows[0]
    assert "0 indexados" in rows[0]
    assert "nunca en esta sesión" in rows[0]
    assert "el índice no se ha barrido en esta sesión" not in result.stdout

    assert "barriendo" in result.stdout, (
        "un barrido puede durar minutos: sin ese aviso la terminal se queda callada y no se distingue de un cuelgue"
    )
    assert result.stdout.index("barriendo") < result.stdout.index(rows[1])
    assert "barrida" in rows[1], rows[1]
    assert "3 vistos" in rows[1]
    assert "2 indexados" in rows[1]
    assert "1 con problemas" in rows[1]
    assert "0 borrados" in rows[1]
    assert "barrida" in rows[2], rows[2]
    assert "3 vistos" in rows[2], "el segundo reindexar tiene que volver a RECORRER la carpeta"
    assert "0 indexados" in rows[2], "y no reindexar nada, porque no ha cambiado ningun fichero"
    assert "barrida" in rows[3], rows[3]
    assert "2 indexados" in rows[3]
    assert "1 problemas" in rows[3]
    assert "nunca en esta sesión" not in rows[3], "la fila barrida apunta CUANDO se barrio"
    assert "no se entrega" not in result.stdout

    footer = next(line for line in result.stdout.splitlines() if line.strip().startswith("índice:"))
    assert " trozos · " in footer, footer
    assert "fragmentos" not in footer

    assert result.stdout.count("uso: /documentos") == 2
    assert len(rows) == 4

    assert _chunks_in(db) > 0, "el barrido de /documentos reindexar no escribió ningún trozo"


def test_with_documents_shutdown_command_says_it_and_session_continues(
    tmp_path: Path,
) -> None:
    folder = _seeded_folder(tmp_path)
    config = tmp_path / "proveedores.toml"
    config.write_text(_toml_with_documents(folder, active=False), encoding="utf-8")
    db = tmp_path / "prueba.db"

    result = _launch_by_typing_in(config, db, "/documentos\n/documentos reindexar\n\n")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Traceback" not in result.stderr
    assert result.stdout.count("los documentos están apagados") == 2
    assert "índice:" not in result.stdout
    assert _chunks_in(db) == 0


def test_documents_section_command_answers_with_empty_list(tmp_path: Path) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(TOML_LOCAL_WITHOUT_OLLAMA, encoding="utf-8")

    result = _launch_by_typing_in(config, tmp_path / "prueba.db", "/documentos\n\n")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Traceback" not in result.stderr
    assert "no hay ninguna carpeta en [documentos] carpetas" in result.stdout
    assert "los documentos están apagados" not in result.stdout
    assert "el índice no se ha barrido en esta sesión" not in result.stdout
    footer = next(line for line in result.stdout.splitlines() if line.strip().startswith("índice:"))
    assert "0 trozos" in footer, footer


def test_chat_with_invalid_documents_exits_with_1_and_message_without_traceback(
    tmp_path: Path,
) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(TOML_ONLY_LOCAL + "\n[documentos]\ntrozos = 11\n", encoding="utf-8")

    result = _launch_by_typing_in(config, tmp_path / "prueba.db", "")

    assert result.returncode == 1, result.stdout + result.stderr
    assert "Traceback" not in result.stderr
    assert "trozos" in result.stderr


def _foreign_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "ajenos"
    folder.mkdir()
    (folder / "nomina.md").write_text(
        "# Nomina\n\n## Salario\n\nEl salario bruto anual es de 30.000 euros.\n",
        encoding="utf-8",
    )
    (folder / "informe.txt").write_text("El informe medico confidencial no deberia salir de aqui.\n", encoding="utf-8")
    return folder


def _rows_of(data: Path, folder: Path) -> tuple[int, int]:
    conn = sqlite3.connect(data)
    try:
        root = str(folder.resolve())
        documents = int(conn.execute("SELECT count(*) FROM documentos WHERE carpeta = ?", (root,)).fetchone()[0])
        chunks = int(
            conn.execute(
                "SELECT count(*) FROM trozos t JOIN documentos d ON d.id = t.documento_id WHERE d.carpeta = ?",
                (root,),
            ).fetchone()[0]
        )
        return documents, chunks
    finally:
        conn.close()


def test_only_granted_folder_is_cleared_and_not_the_adjacent_one(tmp_path: Path) -> None:
    granted = _seeded_folder(tmp_path)
    foreign = _foreign_folder(tmp_path)
    config = tmp_path / "proveedores.toml"
    config.write_text(
        TOML_LOCAL_WITHOUT_OLLAMA
        + f"\n[permisos]\ncarpetas = ['{granted.as_posix()}']\n"
        + "\n[documentos]\ncarpetas = ["
        + f"'{granted.as_posix()}', '{foreign.as_posix()}']\n",
        encoding="utf-8",
    )
    db = tmp_path / "prueba.db"

    result = _launch_by_typing_in(config, db, "/documentos reindexar\n/documentos\n\n")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Traceback" not in result.stderr

    of_papers = [line for line in result.stdout.splitlines() if "papeles" in line]
    foreign_entities = [line for line in result.stdout.splitlines() if "ajenos" in line]
    assert len(of_papers) == 2, result.stdout
    assert len(foreign_entities) == 2, result.stdout

    assert "barrida" in of_papers[0], of_papers[0]
    assert "3 vistos" in of_papers[0]
    assert "2 indexados" in of_papers[0]
    assert "barrida" in of_papers[1], of_papers[1]
    assert "sin permiso" not in "\n".join(of_papers)

    assert all("sin permiso" in row for row in foreign_entities), foreign_entities
    assert all("vistos" not in row for row in foreign_entities), (
        "sin concesion duradera no hay barrido de esa carpeta: ni un scandir"
    )
    assert all("0 indexados" in row for row in foreign_entities), foreign_entities
    assert result.stdout.count("no se entrega") == 2

    assert _rows_of(db, granted) == (3, 4), "la concedida se indexa entera: dos documentos con texto y el .pdf ilegible"
    assert _rows_of(db, foreign) == (0, 0), (
        "de la carpeta que el usuario no concedio no puede quedar ni una fila ni un trozo en la base del asistente"
    )


def _live_conversation_in(config: Path, db: Path, *, exit_after: str) -> subprocess.Popen[str]:
    environment = os.environ | {
        "PROYECTO_Y_DATOS": str(config.parent),
        _conversation_by_path("charla_salir_tras_documentos").EXIT_AFTER: exit_after,
    }
    return subprocess.Popen(
        [sys.executable, str(CHAT), "--config", str(config), "--db", str(db)],
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=NO_WINDOW,
    )


FILES_FOR_THE_SWEEP_TO_LAST = 2000


def test_ctrl_c_during_the_sweep_exits_orderly(tmp_path: Path) -> None:
    folder = tmp_path / "muchos"
    folder.mkdir()
    for number in range(FILES_FOR_THE_SWEEP_TO_LAST):
        (folder / f"n{number:05d}.md").write_text(f"# Nota {number}\n\nTexto de la nota {number}.\n", encoding="utf-8")
    config = tmp_path / "proveedores.toml"
    config.write_text(_toml_with_documents(folder), encoding="utf-8")

    process = _live_conversation_in(config, tmp_path / "prueba.db", exit_after="3")
    try:
        assert process.stdin is not None
        process.stdin.write("/documentos reindexar\n")
        process.stdin.flush()
        try:
            code = process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=15)
            pytest.fail(
                "chat.py no sale al cancelarse con el barrido en marcha: un manejador que se "
                "traga la cancelación deja el bucle volviendo al prompt para siempre"
            )
        output = process.stdout.read() if process.stdout else ""
        error = process.stderr.read() if process.stderr else ""
    finally:
        for pipe in (process.stdin, process.stdout, process.stderr):
            if pipe is not None:
                with contextlib.suppress(Exception):
                    pipe.close()
        if process.poll() is None:  # pragma: no cover
            process.kill()
            process.wait(timeout=15)

    assert "barriendo" in output, "la prueba no mide nada si el barrido no llegó a empezar"
    assert "barrida" not in output, (
        "el barrido TERMINÓ antes de que llegara la cancelación: con eso las afirmaciones de "
        f"abajo pasan con cualquier manejador. Sube {FILES_FOR_THE_SWEEP_TO_LAST}"
    )
    assert code == 0, f"salio con {code}\n--- stdout ---\n{output}\n--- stderr ---\n{error}"
    assert "Traceback" not in output
    assert "Traceback" not in error, (
        "un CancelledError que sube hasta asyncio.run se convierte en KeyboardInterrupt y "
        "traceback: cancelar un barrido es una salida, no un fallo"
    )


def test_a_new_session_notifies_that_the_index_is_from_before(tmp_path: Path) -> None:
    granted = _seeded_folder(tmp_path)
    foreign = _foreign_folder(tmp_path)
    config = tmp_path / "proveedores.toml"
    config.write_text(
        TOML_LOCAL_WITHOUT_OLLAMA
        + f"\n[permisos]\ncarpetas = ['{granted.as_posix()}']\n"
        + "\n[documentos]\ncarpetas = ["
        + f"'{granted.as_posix()}', '{foreign.as_posix()}']\n",
        encoding="utf-8",
    )
    db = tmp_path / "prueba.db"

    first = _launch_by_typing_in(config, db, "/documentos reindexar\n\n")
    assert first.returncode == 0, first.stdout + first.stderr
    assert _chunks_in(db) > 0, "la sesion 1 tiene que dejar el indice lleno"

    second = _launch_by_typing_in(config, db, "/documentos\n/documentos reindexar\n/documentos\n\n")
    assert second.returncode == 0, second.stdout + second.stderr
    assert "Traceback" not in second.stderr

    assert "papeles" in second.stdout
    assert "ajenos" in second.stdout

    assert second.stdout.count("el índice no se ha barrido en esta sesión") == 1, second.stdout
    assert "sigue indexado con el texto viejo" in second.stdout
    assert "borrado sigue ocupando sitio" in second.stdout
    before, after = second.stdout.split("barriendo", 1)
    assert "el índice no se ha barrido en esta sesión" in before
    assert "el índice no se ha barrido en esta sesión" not in after, (
        "despues de barrer el aviso tiene que irse: si la carpeta sin permiso lo mantiene vivo, "
        "es un aviso que el usuario no puede quitar haciendo lo que el aviso le pide"
    )


def test_no_granted_folder_sweeps_anything(tmp_path: Path) -> None:
    folder = _seeded_folder(tmp_path)
    config = tmp_path / "proveedores.toml"
    config.write_text(
        TOML_LOCAL_WITHOUT_OLLAMA + f"\n[documentos]\ncarpetas = ['{folder.as_posix()}']\n",
        encoding="utf-8",
    )
    db = tmp_path / "prueba.db"

    result = _launch_by_typing_in(config, db, "/documentos reindexar\n/documentos\n\n")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Traceback" not in result.stderr
    rows = [line for line in result.stdout.splitlines() if "papeles" in line]
    assert len(rows) == 2, result.stdout
    assert all("sin permiso" in row for row in rows), rows
    assert "vistos" not in result.stdout, "sin concesion duradera no se barre: ni un `scandir` de esa carpeta"
    assert result.stdout.count("no se entrega") == 2, (
        "la fila sin permiso tiene que explicar por que sus conteos no son cero, tambien "
        "cuando la imprime el reindexado"
    )
    assert _chunks_in(db) == 0
