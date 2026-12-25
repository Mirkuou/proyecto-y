"""La sección [asistente] de proveedores.toml."""

from dataclasses import dataclass
from typing import Any

FIELD_LIMIT = 200
DEFAULT_NAME = "el asistente"


class InvalidAssistantConfig(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class AssistantConfig:
    name: str = DEFAULT_NAME
    tone: str = ""


def assistant_config(data: dict[str, Any]) -> AssistantConfig:
    section = data.get("asistente", {})
    if not isinstance(section, dict):
        raise InvalidAssistantConfig("[asistente] debe ser una tabla, con UN par de corchetes")
    name = _field_name(section, "nombre") or DEFAULT_NAME
    tone = _field_name(section, "tono")
    return AssistantConfig(name=name, tone=tone)


def _field_name(section: dict[str, Any], field_name: str) -> str:
    value = section.get(field_name, "")
    if not isinstance(value, str):
        raise InvalidAssistantConfig(f"[asistente] {field_name} debe ser un texto")
    if len(value) > FIELD_LIMIT:
        raise InvalidAssistantConfig(f"[asistente] {field_name} no puede pasar de {FIELD_LIMIT} caracteres")
    return value.strip()
