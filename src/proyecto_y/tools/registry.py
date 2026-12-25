"""Lo que debe cumplir una herramienta."""

from collections.abc import Awaitable, Iterable
from typing import Protocol, runtime_checkable

from proyecto_y.domain.streaming import CancelToken, ToolSpec
from proyecto_y.tools.files import LOCAL_ONLY_TOOLS


@runtime_checkable
class Tool(Protocol):
    def spec(self) -> ToolSpec: ...
    def run(self, arguments: dict[str, object], cancel: CancelToken) -> Awaitable[str]: ...


class Registry:
    def __init__(
        self,
        tools: list[Tool] | None = None,
        *,
        local_only_names: Iterable[str] | None = None,
        first_round_names: Iterable[str] = (),
    ) -> None:
        self._by_name = {h.spec().name: h for h in (tools or [])}
        self._local_only = LOCAL_ONLY_TOOLS if local_only_names is None else frozenset(local_only_names)
        self._first_round = frozenset(first_round_names)

    def specs(self) -> list[ToolSpec]:
        return [h.spec() for h in self._by_name.values()]

    def get(self, name: str) -> Tool | None:
        return self._by_name.get(name)

    def local_only_names(self) -> frozenset[str]:
        return self._local_only

    def first_round_names(self) -> frozenset[str]:
        return self._first_round
