from proyecto_y.domain.streaming import CancelToken, ToolSpec
from proyecto_y.tools.files import LOCAL_ONLY_TOOLS
from proyecto_y.tools.registry import Registry, Tool


class _TestTool:
    def __init__(self, name: str) -> None:
        self._name = name

    def spec(self) -> ToolSpec:
        return ToolSpec(name=self._name, description="de prueba", input_schema={"type": "object"})

    async def run(self, arguments: dict[str, object], cancel: CancelToken) -> str:
        return "ok"


class _OnlySpec:
    def spec(self) -> ToolSpec:
        return ToolSpec(name="incompleta", description="de prueba", input_schema={"type": "object"})


def test_empty_register_has_no_specs() -> None:
    assert Registry().specs() == []


def test_get_from_unknown_tool_returns_none() -> None:
    registry = Registry([_TestTool("buscar")])
    assert registry.get("otra") is None


def test_a_registered_tool_appears_in_specs_and_is_retrieved() -> None:
    tool = _TestTool("buscar")
    registry = Registry([tool])

    assert registry.specs() == [tool.spec()]
    assert registry.get("buscar") is tool


def test_the_test_tool_meets_runtime_checkable_protocol() -> None:
    assert isinstance(_TestTool("x"), Tool)


def test_something_without_execution_does_not_follow_the_protocol() -> None:
    assert not isinstance(_OnlySpec(), Tool)


def test_specs_preserve_registration_order_and_get_distinguishes_each_one() -> None:
    first = _TestTool("b")
    second = _TestTool("a")
    registry = Registry([first, second])

    assert registry.specs() == [first.spec(), second.spec()]
    assert registry.get("b") is first
    assert registry.get("a") is second


def test_by_default_the_local_set_is_only_the_one_of_files() -> None:
    assert Registry([_TestTool("buscar")]).local_only_names() == (LOCAL_ONLY_TOOLS)
    assert Registry().local_only_names() == LOCAL_ONLY_TOOLS


def test_the_local_set_is_declared_only_at_construction() -> None:
    registry = Registry(
        [_TestTool("busqueda__buscar")],
        local_only_names=["leer_fichero", "busqueda__buscar"],
    )
    assert registry.local_only_names() == frozenset({"leer_fichero", "busqueda__buscar"})


def test_local_set_only_declared_cannot_be_touched_from_outside() -> None:
    names = ["leer_fichero"]
    registry = Registry(local_only_names=names)
    names.append("busqueda__buscar")
    assert registry.local_only_names() == frozenset({"leer_fichero"})
    assert isinstance(registry.local_only_names(), frozenset)


def test_by_default_no_first_round_exists() -> None:
    assert Registry().first_round_names() == frozenset()
    assert Registry([_TestTool("buscar")]).first_round_names() == frozenset()


def test_first_round_set_is_declared_on_construction() -> None:
    registry = Registry(
        [_TestTool("recordar")],
        first_round_names={"recordar", "olvidar"},
    )
    assert registry.first_round_names() == frozenset({"recordar", "olvidar"})


def test_first_round_set_declared_cannot_be_touched_from_outside() -> None:
    names = {"recordar"}
    registry = Registry(first_round_names=names)
    names.add("olvidar")

    assert registry.first_round_names() == frozenset({"recordar"})
    assert registry.first_round_names() is not names
    assert isinstance(registry.first_round_names(), frozenset)


def test_the_two_sets_are_independent() -> None:
    registry = Registry(
        [_TestTool("recordar")],
        local_only_names=["leer_fichero"],
        first_round_names=["recordar"],
    )
    assert registry.local_only_names() == frozenset({"leer_fichero"})
    assert registry.first_round_names() == frozenset({"recordar"})
    assert Registry(first_round_names=["recordar"]).local_only_names() == (LOCAL_ONLY_TOOLS)
    assert Registry(local_only_names=["leer_fichero"]).first_round_names() == frozenset()
