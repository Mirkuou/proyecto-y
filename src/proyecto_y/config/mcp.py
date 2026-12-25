"""Los servidores MCP de proveedores.toml y sus permisos."""

import math
import re
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any

from proyecto_y.config.toml_io import read_toml

# Una variable con uno de estos nombres no puede ir escrita en el archivo.
_CREDENTIAL_PATTERN = re.compile(r"TOKEN|SECRET|PASSWORD|KEY|AUTH", re.IGNORECASE)


class InvalidMcpConfig(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class McpServer:
    id: str
    command: str
    args: tuple[str, ...] = ()
    cwd: str | None = None
    leaves: bool = True
    startup_timeout: float = 30.0
    call_timeout: float = 60.0
    disabled: bool = False
    env: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class McpGrant:
    id: str
    fingerprint: str


@dataclass(frozen=True, slots=True)
class ConfigMcp:
    servers: tuple[McpServer, ...] = ()
    granted_items: tuple[McpGrant, ...] = ()
    denied_items: tuple[str, ...] = ()


def config_mcp(data: dict[str, Any]) -> tuple[ConfigMcp, tuple[str, ...]]:
    seen: set[str] = set()
    servers = []
    notices: list[str] = []
    for block in _items(data, "mcp"):
        server, server_notices = _server(block, seen)
        servers.append(server)
        notices.extend(server_notices)
        seen.add(server.id)

    granted_items = tuple(_grant(block) for block in _items(data, "mcp_concedido"))
    denied_items = tuple(_denial(block) for block in _items(data, "mcp_denegado"))

    config = ConfigMcp(servers=tuple(servers), granted_items=granted_items, denied_items=denied_items)
    return config, tuple(notices)


def _items(data: dict[str, Any], section: str) -> list[dict[str, Any]]:
    blocks = data.get(section, [])
    if not isinstance(blocks, list) or not all(isinstance(b, dict) for b in blocks):
        raise InvalidMcpConfig(f"Cada {section} se declara con [[{section}]], entre DOBLES corchetes.")
    return blocks


def _server(block: dict[str, Any], seen: set[str]) -> tuple[McpServer, list[str]]:
    id_ = block.get("id")
    if not isinstance(id_, str) or not id_:
        raise InvalidMcpConfig("Cada [[mcp]] necesita un campo id no vacio")
    if not id_.isidentifier() or not id_.isascii():
        raise InvalidMcpConfig(
            f"[[mcp]] id {id_!r} debe ser un identificador ASCII valido (letras, digitos y "
            f"guion bajo, sin empezar por digito, sin acentos ni otros caracteres no ASCII) "
            f"-- sera el prefijo {id_}__ de sus herramientas"
        )
    if "__" in id_:
        raise InvalidMcpConfig(
            f"[[mcp]] id {id_!r} no puede llevar doble guion bajo: «__» es lo que separa "
            f"el id del nombre de la herramienta en {id_}__<herramienta>, y dentro del id "
            f"haria que dos servidores distintos produjeran el mismo nombre"
        )
    if id_ in seen:
        raise InvalidMcpConfig(f"id de [[mcp]] duplicado: {id_!r}")

    command = block.get("command")
    if not isinstance(command, str) or not command:
        raise InvalidMcpConfig(f"[[mcp]] {id_!r}: command debe ser un texto no vacio")

    raw_args = block.get("args", [])
    if not isinstance(raw_args, list) or not all(isinstance(a, str) for a in raw_args):
        raise InvalidMcpConfig(f"[[mcp]] {id_!r}: args debe ser una lista de texto")
    args = tuple(raw_args)

    cwd = block.get("cwd")
    if cwd is not None:
        if not isinstance(cwd, str) or not cwd:
            raise InvalidMcpConfig(f"[[mcp]] {id_!r}: cwd debe ser un texto no vacio")
        if not PureWindowsPath(cwd).is_absolute():
            raise InvalidMcpConfig(f"[[mcp]] {id_!r}: cwd {cwd!r} debe ser una ruta absoluta")

    leaves = block.get("sale", True)
    if not isinstance(leaves, bool):
        raise InvalidMcpConfig(f"[[mcp]] {id_!r}: sale debe ser booleano")

    startup_timeout = _timeout(block, id_, "timeout_arranque", 30.0)
    call_timeout = _timeout(block, id_, "timeout_llamada", 60.0)

    disabled = block.get("desactivado", False)
    if not isinstance(disabled, bool):
        raise InvalidMcpConfig(f"[[mcp]] {id_!r}: desactivado debe ser booleano")

    env, notices = _env(block, id_)

    server = McpServer(
        id=id_,
        command=command,
        args=args,
        cwd=cwd,
        leaves=leaves,
        startup_timeout=startup_timeout,
        call_timeout=call_timeout,
        disabled=disabled,
        env=env,
    )
    return server, notices


def _timeout(block: dict[str, Any], id_: str, field_name: str, by_default: float) -> float:
    value = block.get(field_name, by_default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidMcpConfig(f"[[mcp]] {id_!r}: {field_name} debe ser un numero finito de segundos > 0")
    if not math.isfinite(value) or value <= 0:
        raise InvalidMcpConfig(f"[[mcp]] {id_!r}: {field_name} debe ser un numero finito > 0, y era {value!r}")
    return float(value)


def _env(block: dict[str, Any], id_: str) -> tuple[dict[str, str], list[str]]:
    raw_env = block.get("env", {})
    if not isinstance(raw_env, dict):
        raise InvalidMcpConfig(f"[[mcp]] {id_!r}: env debe ser una tabla (allowlist clave=valor)")
    env: dict[str, str] = {}
    notices: list[str] = []
    for key, value in raw_env.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise InvalidMcpConfig(f"[[mcp]] {id_!r}: env.{key!r} debe ser texto -> texto, y el valor era {value!r}")
        env[key] = value
        if _CREDENTIAL_PATTERN.search(key):
            notices.append(
                f"[[mcp]] {id_!r}: la variable de entorno {key!r} en env parece una "
                f"credencial (el nombre contiene TOKEN/SECRET/PASSWORD/KEY/AUTH) escrita "
                f"en claro en el TOML"
            )
    return env, notices


def _grant(block: dict[str, Any]) -> McpGrant:
    id_ = block.get("id")
    if not isinstance(id_, str) or not id_:
        raise InvalidMcpConfig("Cada [[mcp_concedido]] necesita un campo id no vacio")
    fingerprint = block.get("fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint:
        raise InvalidMcpConfig(f"[[mcp_concedido]] {id_!r}: fingerprint debe ser texto no vacio")
    return McpGrant(id=id_, fingerprint=fingerprint)


def _denial(block: dict[str, Any]) -> str:
    id_ = block.get("id")
    if not isinstance(id_, str) or not id_:
        raise InvalidMcpConfig("Cada [[mcp_denegado]] necesita un campo id no vacio")
    return id_


_NEXT_HEADER_PATTERN = re.compile(r"^[ \t]*\[{1,2}[^\[\]\n]+\]{1,2}[ \t]*(?:#.*)?[ \t\r]*$", re.MULTILINE)
_BLOCK_KNOWN_FIELD_PATTERN = re.compile(r"^[ \t]*(id|fingerprint)[ \t]*=")


def add_mcp_grant(path: Path, id_: str, fingerprint: str) -> None:
    original_data = read_toml(path) if path.exists() else {}
    current_ones = _raw_grants(original_data)
    if any(c["id"] == id_ and c["fingerprint"] == fingerprint for c in current_ones):
        return
    new_items = [c for c in current_ones if c["id"] != id_]
    new_items.append({"id": id_, "fingerprint": fingerprint})
    _rewrite_blocks(path, "mcp_concedido", original_data, new_items, _granted_block)


def retire_mcp_grant(path: Path, id_: str) -> None:
    original_data = read_toml(path) if path.exists() else {}
    current_ones = _raw_grants(original_data)
    new_items = [c for c in current_ones if c["id"] != id_]
    if new_items == current_ones:
        return
    _rewrite_blocks(path, "mcp_concedido", original_data, new_items, _granted_block)


def add_mcp_denial(path: Path, id_: str) -> None:
    original_data = read_toml(path) if path.exists() else {}
    current_ones = _raw_denials(original_data)
    if any(d["id"] == id_ for d in current_ones):
        return
    new_items = [*current_ones, {"id": id_}]
    _rewrite_blocks(path, "mcp_denegado", original_data, new_items, _denied_block)


def _raw_grants(data: dict[str, Any]) -> list[dict[str, str]]:
    blocks = data.get("mcp_concedido", [])
    if not isinstance(blocks, list) or not all(isinstance(b, dict) for b in blocks):
        raise InvalidMcpConfig(
            "[[mcp_concedido]] ya tiene un valor invalido en el fichero; no se modifica "
            "el fichero hasta que se arregle a mano"
        )
    result = []
    for block in blocks:
        id_ = block.get("id")
        fingerprint = block.get("fingerprint")
        if not isinstance(id_, str) or not id_ or not isinstance(fingerprint, str) or not fingerprint:
            raise InvalidMcpConfig(
                "[[mcp_concedido]] ya tiene un bloque invalido en el fichero (id/fingerprint); "
                "no se modifica el fichero hasta que se arregle a mano"
            )
        result.append({"id": id_, "fingerprint": fingerprint})
    return result


def _raw_denials(data: dict[str, Any]) -> list[dict[str, str]]:
    blocks = data.get("mcp_denegado", [])
    if not isinstance(blocks, list) or not all(isinstance(b, dict) for b in blocks):
        raise InvalidMcpConfig(
            "[[mcp_denegado]] ya tiene un valor invalido en el fichero; no se modifica "
            "el fichero hasta que se arregle a mano"
        )
    result = []
    for block in blocks:
        id_ = block.get("id")
        if not isinstance(id_, str) or not id_:
            raise InvalidMcpConfig(
                "[[mcp_denegado]] ya tiene un bloque invalido en el fichero (id); no se "
                "modifica el fichero hasta que se arregle a mano"
            )
        result.append({"id": id_})
    return result


def _granted_block(entry: dict[str, str]) -> str:
    return f"[[mcp_concedido]]\nid = {_toml_string(entry['id'])}\nfingerprint = {_toml_string(entry['fingerprint'])}\n"


def _denied_block(entry: dict[str, str]) -> str:
    return f"[[mcp_denegado]]\nid = {_toml_string(entry['id'])}\n"


def _toml_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _text_without_bom(path: Path) -> str:
    if not path.exists():
        return ""
    raw_value = path.read_bytes().removeprefix(b"\xef\xbb\xbf")
    return raw_value.decode("utf-8")


def _block_header_pattern(name: str) -> re.Pattern[str]:
    return re.compile(rf"^[ \t]*\[\[[ \t]*{re.escape(name)}[ \t]*\]\][ \t]*(?:#.*)?[ \t\r]*$", re.MULTILINE)


def _unrecognized_lines(body: str) -> str:
    lines = []
    for line in body.splitlines():
        if not line.strip():
            continue
        if _BLOCK_KNOWN_FIELD_PATTERN.match(line):
            continue
        lines.append(f"{line}\n")
    return "".join(lines)


def _retire_blocks(text: str, name: str) -> str:
    pattern = _block_header_pattern(name)
    result = []
    cursor = 0
    for match in pattern.finditer(text):
        if match.start() < cursor:
            continue
        result.append(text[cursor : match.start()])
        body_start = match.end()
        if body_start < len(text) and text[body_start] == "\n":
            body_start += 1
        following = _NEXT_HEADER_PATTERN.search(text, body_start)
        body_end = following.start() if following else len(text)
        result.append(_unrecognized_lines(text[body_start:body_end]))
        cursor = body_end
    result.append(text[cursor:])
    return "".join(result)


def _rewrite_blocks(
    path: Path,
    name: str,
    original_data: dict[str, Any],
    entries: list[dict[str, str]],
    render_text: Callable[[dict[str, str]], str],
) -> None:
    text = _text_without_bom(path)
    no_blocks = _retire_blocks(text, name)

    if not entries:
        new_text = no_blocks
    else:
        new_body = "".join(render_text(entry) for entry in entries)
        if no_blocks == "":
            new_text = new_body
        else:
            separator = "" if no_blocks.endswith("\n") else "\n"
            new_text = f"{no_blocks}{separator}\n{new_body}"

    _verify_mcp_rewrite(new_text, original_data, name, entries)
    path.write_text(new_text, encoding="utf-8", newline="\n")


def _verify_mcp_rewrite(
    new_text: str,
    original_data: dict[str, Any],
    name: str,
    intent: list[dict[str, str]],
) -> None:
    try:
        reparsed = tomllib.loads(new_text)
    except tomllib.TOMLDecodeError as error:
        raise InvalidMcpConfig(
            f"La reescritura de [[{name}]] no produjo TOML valido; no se modifico el fichero: {error}"
        ) from error

    if reparsed.get(name, []) != intent:
        raise InvalidMcpConfig(f"La reescritura de [[{name}]] no guardo lo esperado; no se modifico el fichero")

    other_name = "mcp_denegado" if name == "mcp_concedido" else "mcp_concedido"
    if reparsed.get(other_name, []) != original_data.get(other_name, []):
        raise InvalidMcpConfig(f"La reescritura de [[{name}]] altero [[{other_name}]]; no se modifico el fichero")

    managed_keys = (name, other_name)
    other_originals = {k: v for k, v in original_data.items() if k not in managed_keys}
    other_new = {k: v for k, v in reparsed.items() if k not in managed_keys}
    if other_originals != other_new:
        raise InvalidMcpConfig(
            f"La reescritura de [[{name}]] altero otra seccion del fichero; no se modifico el fichero"
        )
