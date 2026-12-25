import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from proyecto_y.boundary.patterns import BUILTIN_TYPES
from proyecto_y.config.toml_io import UnreadableToml, read_toml
from proyecto_y.providers.catalog import ProviderConfigError

MODES = ("observar", "activo")
ACTIONS = ("preguntar", "denegar")
CONSULTATION_CONTEXTS = ("pregunta", "reciente", "todo")
TOOL = ("si", "no")


@dataclass(frozen=True, slots=True)
class Rule:
    name: str
    if_contains: tuple[str, ...]
    provider: str


@dataclass(frozen=True, slots=True)
class Marking:
    action: str
    kind: str | None = None
    name: str | None = None
    regex: str | None = None


@dataclass(frozen=True, slots=True)
class BoundaryConfig:
    mode: str = "observar"
    rules: tuple[Rule, ...] = ()
    marked: tuple[Marking, ...] = ()
    consultant: str | None = None
    consultation_context: str = "pregunta"
    consultation_messages: int = 6
    consultation_tool: str = "no"


def boundary_config_of(path: Path) -> BoundaryConfig:
    try:
        return boundary_config(read_toml(path))
    except UnreadableToml as error:
        raise ProviderConfigError(str(error)) from error


def boundary_config(data: dict[str, Any]) -> BoundaryConfig:
    delegation = data.get("delegacion", {})
    if not isinstance(delegation, dict):
        raise ProviderConfigError("[delegacion] debe ser una tabla, con UN par de corchetes")
    mode = delegation.get("modo", "observar")
    if mode not in MODES:
        raise ProviderConfigError(f"[delegacion] modo debe ser 'observar' o 'activo', y era {mode!r}")

    consultant = delegation.get("consultor")
    if consultant is not None and (not isinstance(consultant, str) or not consultant):
        raise ProviderConfigError(f"[delegacion] consultor debe ser un texto no vacio, y era {consultant!r}")

    consultation_context = delegation.get("consulta_contexto", "pregunta")
    if consultation_context not in CONSULTATION_CONTEXTS:
        raise ProviderConfigError(
            f"[delegacion] consulta_contexto debe ser uno de {CONSULTATION_CONTEXTS}, y era {consultation_context!r}"
        )

    consultation_messages = delegation.get("consulta_mensajes", 6)
    if (
        isinstance(consultation_messages, bool)
        or not isinstance(consultation_messages, int)
        or consultation_messages < 1
    ):
        raise ProviderConfigError(
            f"[delegacion] consulta_mensajes debe ser un entero >= 1, y era {consultation_messages!r}"
        )

    consultation_tool = delegation.get("consulta_herramienta", "no")
    if consultation_tool not in TOOL:
        raise ProviderConfigError(
            f"[delegacion] consulta_herramienta debe ser 'si' o 'no', y era {consultation_tool!r}"
        )

    rules = tuple(_rule(block) for block in _items(data, "regla"))
    seen: set[str] = set()
    for rule in rules:
        if rule.name in seen:
            raise ProviderConfigError(f"Nombre de regla duplicado: {rule.name!r}")
        seen.add(rule.name)

    marked = tuple(_marking(block) for block in _items(data, "marcado"))
    return BoundaryConfig(
        mode=mode,
        rules=rules,
        marked=marked,
        consultant=consultant,
        consultation_context=consultation_context,
        consultation_messages=consultation_messages,
        consultation_tool=consultation_tool,
    )


def builtin_actions(config: BoundaryConfig) -> dict[str, str]:
    conversation_actions = dict.fromkeys(BUILTIN_TYPES, "preguntar")
    for marking in config.marked:
        if marking.kind is not None:
            conversation_actions[marking.kind] = marking.action
    return conversation_actions


def regex_marked(config: BoundaryConfig) -> list[tuple[str, re.Pattern[str], str]]:
    return [(m.name or "", re.compile(m.regex, re.IGNORECASE), m.action) for m in config.marked if m.regex is not None]


def add_marked(path: Path, kind: str) -> None:
    if kind not in BUILTIN_TYPES:
        raise ValueError(f"solo se recuerdan los tipos integrados, no {kind!r}")
    block = (
        "\n# Anadido desde el dialogo de la frontera: responder siempre en local.\n"
        "[[marcado]]\n"
        f'tipo   = "{kind}"\n'
        'accion = "denegar"\n'
    )
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(block)


def _items(data: dict[str, Any], section: str) -> list[dict[str, Any]]:
    blocks = data.get(section, [])
    if not isinstance(blocks, list) or not all(isinstance(b, dict) for b in blocks):
        raise ProviderConfigError(f"Cada {section} se declara con [[{section}]], entre DOBLES corchetes.")
    return blocks


def _rule(block: dict[str, Any]) -> Rule:
    name = block.get("nombre")
    if not isinstance(name, str) or not name:
        raise ProviderConfigError("Cada [[regla]] necesita un campo nombre no vacio")
    provider = block.get("proveedor")
    if not isinstance(provider, str) or not provider:
        raise ProviderConfigError(f"La regla {name!r} no declara proveedor")
    needles = block.get("si_contiene")
    if not isinstance(needles, list) or not needles or not all(isinstance(a, str) and a for a in needles):
        raise ProviderConfigError(f"La regla {name!r} necesita si_contiene: una lista de textos no vacios")
    return Rule(name=name, if_contains=tuple(needles), provider=provider)


def _marking(block: dict[str, Any]) -> Marking:
    action = block.get("accion", "preguntar")
    if action not in ACTIONS:
        raise ProviderConfigError(f"accion debe ser 'preguntar' o 'denegar' en [[marcado]], y era {action!r}")
    kind = block.get("tipo")
    regex = block.get("regex")
    if (kind is None) == (regex is None):
        raise ProviderConfigError("Cada [[marcado]] lleva exactamente uno de `tipo` o `regex`, no ambos ni ninguno")
    if kind is not None:
        if kind not in BUILTIN_TYPES:
            raise ProviderConfigError(
                f"tipo desconocido en [[marcado]]: {kind!r}. Integrados: {', '.join(BUILTIN_TYPES)}."
            )
        return Marking(action=action, kind=kind)
    name = block.get("nombre")
    if not isinstance(name, str) or not name:
        raise ProviderConfigError("Un [[marcado]] con regex necesita un nombre")
    if not isinstance(regex, str) or not regex:
        raise ProviderConfigError(f"La regex del marcado {name!r} debe ser un texto no vacio")
    try:
        re.compile(regex, re.IGNORECASE)
    except re.error as error:
        raise ProviderConfigError(f"La regex del marcado {name!r} no compila: {error}") from error
    return Marking(action=action, name=name, regex=regex)
