from __future__ import annotations

from typing import TYPE_CHECKING

from proyecto_y.mcp.text import visible, visible_in_block

if TYPE_CHECKING:
    from collections.abc import Sequence

    from proyecto_y.mcp.client import McpTool

SERVER_NOTICE = "Texto escrito por el servidor — el modelo lo leerá como instrucciones"
DIFF_TEXT = "Qué cambió desde tu aprobación"


def command_text(resolved_command: str) -> str:
    return visible(resolved_command)


def diff_text(diff: str) -> str:
    return visible_in_block(diff)


def destructive_text(destructive: tuple[str, ...]) -> str:
    return "⚠ declara herramientas destructivas: " + ", ".join(visible(name) for name in destructive)


def tools_text(tools: Sequence[McpTool], mark: str) -> str:
    n = len(tools)
    blocks = [_count_header(n, mark)]
    for index, h in enumerate(tools, start=1):
        name = visible(h.name)
        header = name if not h.title else f"{name} — {visible(h.title)}"
        description = visible_in_block(h.description) if h.description else "(sin descripción)"
        delimiter = _delimiter(index, n, mark, name)
        blocks.append(f"{delimiter}\n{header}\n{description}")
    return "\n\n".join(blocks)


def _count_header(n: int, mark: str) -> str:
    word = "herramienta" if n == 1 else "herramientas"
    verb = "declarada" if n == 1 else "declaradas"
    return f"{n} {word} {verb} (marca de este dialogo: {mark})"


def _delimiter(index: int, total: int, mark: str, name: str) -> str:
    return f"── herramienta {index}/{total} · {mark}: {name} ──"
