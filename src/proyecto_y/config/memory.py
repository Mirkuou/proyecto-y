"""La sección [memoria] de proveedores.toml."""

from dataclasses import dataclass
from typing import Any

FIELD_NAMES = frozenset({"activa", "embeddings", "fragmentos", "tope_recuerdos"})
MAX_FRAGMENTS = 10
MIN_MEMORIES_LIMIT = 400
MAX_MEMORIES_LIMIT = 8000


class InvalidMemoryConfig(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class MemoryConfig:
    active: bool = True
    embeddings: str = "bge-m3"
    fragments: int = 4
    memories_limit: int = 2000


def memory_config(data: dict[str, Any]) -> MemoryConfig:
    if "memoria" not in data:
        return MemoryConfig()
    section = data["memoria"]
    if not isinstance(section, dict):
        raise InvalidMemoryConfig("[memoria] debe ser una tabla, con UN par de corchetes")
    unknown = set(section) - FIELD_NAMES
    if unknown:
        raise InvalidMemoryConfig(
            f"[memoria] no entiende: {', '.join(sorted(unknown))}. Campos: {', '.join(sorted(FIELD_NAMES))}."
        )
    defaults = MemoryConfig()
    active = section.get("activa", defaults.active)
    if not isinstance(active, bool):
        raise InvalidMemoryConfig(f"[memoria] activa debe ser true o false; era {active!r}")
    embeddings = section.get("embeddings", defaults.embeddings)
    if not isinstance(embeddings, str) or not embeddings.strip():
        raise InvalidMemoryConfig(f"[memoria] embeddings debe ser el nombre de un modelo; era {embeddings!r}")
    return MemoryConfig(
        active=active,
        embeddings=embeddings.strip(),
        fragments=_whole(section, "fragmentos", defaults.fragments, 0, MAX_FRAGMENTS),
        memories_limit=_whole(
            section,
            "tope_recuerdos",
            defaults.memories_limit,
            MIN_MEMORIES_LIMIT,
            MAX_MEMORIES_LIMIT,
        ),
    )


def _whole(section: dict[str, Any], field_name: str, default: int, minimum: int, maximum: int) -> int:
    value = section.get(field_name, default)
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise InvalidMemoryConfig(
            f"[memoria] {field_name} debe ser un entero entre {minimum} y {maximum}; era {value!r}"
        )
    return value
