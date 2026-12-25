"""Elige proveedor por reglas: gana la primera que coincide."""

from collections.abc import Sequence
from dataclasses import dataclass

from proyecto_y.boundary.config import Rule


@dataclass(frozen=True, slots=True)
class Routed:
    provider: str | None
    trigger: str
    ties: tuple[str, ...] = ()


def route(text: str, rules: Sequence[Rule]) -> Routed:
    flat = text.lower()
    winner: Rule | None = None
    ties: list[str] = []
    for rule in rules:
        if not any(needle.lower() in flat for needle in rule.if_contains):
            continue
        if winner is None:
            winner = rule
        elif rule.provider != winner.provider:
            ties.append(rule.name)
    if winner is None:
        return Routed(provider=None, trigger="auto")
    return Routed(
        provider=winner.provider,
        trigger=f"regla:{winner.name}",
        ties=tuple(ties),
    )
