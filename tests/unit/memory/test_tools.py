import asyncio

import pytest

from proyecto_y.domain.streaming import CancelToken, MemoryActionDone
from proyecto_y.memory.tools import (
    FORGET_NAME,
    MEMORY_TOOLS,
    NO_NUMBER_REASON,
    NO_TEXT_REASON,
    REMEMBER_NAME,
    UNEXPECTED_FAILURE_REASON,
    Forget,
    Remember,
    echo,
)
from proyecto_y.tools.registry import Tool

SAVED = MemoryActionDone(REMEMBER_NAME, 14, "Soy alérgico a las nueces", "")
DISABLED = MemoryActionDone(FORGET_NAME, 12, "El jefe se llama Roberto", "")


class _FakeWriter:
    def __init__(self, done_item: MemoryActionDone = SAVED) -> None:
        self.done_item = done_item
        self.remembered: list[tuple[str, int | None]] = []
        self.forgotten: list[tuple[int, int | None]] = []

    async def remember(self, text: str, conv_id: int | None) -> MemoryActionDone:
        self.remembered.append((text, conv_id))
        return self.done_item

    async def forget(self, number: int, conv_id: int | None) -> MemoryActionDone:
        self.forgotten.append((number, conv_id))
        return self.done_item


class _WriterThatBlowsUp:
    def __init__(self, error: BaseException | None = None) -> None:
        self._error = error or RuntimeError("un bug futuro cualquiera")

    async def remember(self, text: str, conv_id: int | None) -> MemoryActionDone:
        raise self._error

    async def forget(self, number: int, conv_id: int | None) -> MemoryActionDone:
        raise self._error


def test_saved_memory_echo_holds_its_number_and_text() -> None:
    assert echo(MemoryActionDone(REMEMBER_NAME, 14, "x", "")) == "Recordado (#14): «x»"


def test_disabled_memory_echo_says_forget() -> None:
    assert echo(MemoryActionDone(FORGET_NAME, 12, "x", "")) == "Olvidado (#12): «x»"


def test_the_echo_with_reason_says_it_was_not_saved() -> None:
    done_item = MemoryActionDone(REMEMBER_NAME, 12, "x", "ya lo tenía apuntado (#12)")
    assert echo(done_item) == "No recordado: ya lo tenía apuntado (#12)"


def test_the_echo_of_a_forgetting_with_reason_says_it_was_not_forgotten() -> None:
    done_item = MemoryActionDone(FORGET_NAME, 0, "", "no hay ningún recuerdo #99")
    assert echo(done_item) == "No olvidado: no hay ningún recuerdo #99"


def test_unknown_operation_echo_does_not_call_it_remember_or_forget() -> None:
    assert echo(MemoryActionDone("editar", 3, "x", "")) == "Hecho (#3): «x»"
    assert echo(MemoryActionDone("editar", 0, "", "vete a saber")) == "No hecho: vete a saber"


def test_remember_declares_its_name_and_schema() -> None:
    spec = Remember(_FakeWriter()).spec()

    assert spec.name == "recordar"
    assert spec.input_schema == {
        "type": "object",
        "properties": {"texto": {"type": "string"}},
        "required": ["texto"],
    }


def test_the_description_of_remember_limits_what_is_saved() -> None:
    description = Remember(_FakeWriter()).spec().description
    assert "usuario" in description
    assert "futuras" in description


async def test_remember_passes_text_and_turn_conversation_to_writer() -> None:
    writer = _FakeWriter()
    bound_item = Remember(writer).for_(7)

    output = await bound_item.run({"texto": "Soy alérgico a las nueces"}, CancelToken())

    assert writer.remembered == [("Soy alérgico a las nueces", 7)]
    assert output == "Recordado (#14): «Soy alérgico a las nueces»"


async def test_remember_without_binding_gives_none_to_writer() -> None:
    writer = _FakeWriter()

    await Remember(writer).run({"texto": "x"}, CancelToken())

    assert writer.remembered == [("x", None)]


async def test_remember_guard_last_event_returned_by_writer() -> None:
    bound_item = Remember(_FakeWriter()).for_(7)

    await bound_item.run({"texto": "x"}, CancelToken())

    assert bound_item.last is SAVED


async def test_remember_trims_spaces_from_text() -> None:
    writer = _FakeWriter()

    await Remember(writer).run({"texto": "  Soy alérgico  "}, CancelToken())

    assert writer.remembered == [("Soy alérgico", None)]


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param({}, id="sin_argumento"),
        pytest.param({"texto": ""}, id="vacio"),
        pytest.param({"texto": "   "}, id="solo_espacios"),
        pytest.param({"texto": "\n\t"}, id="solo_blancos"),
        pytest.param({"texto": 12}, id="numero"),
        pytest.param({"texto": None}, id="nulo"),
        pytest.param({"texto": ["x"]}, id="lista"),
    ],
)
async def test_remember_without_real_text_does_not_call_writer(
    arguments: dict[str, object],
) -> None:
    writer = _FakeWriter()
    tool = Remember(writer).for_(7)

    output = await tool.run(arguments, CancelToken())

    assert writer.remembered == []
    assert output == "No recordado: necesita un texto"
    assert tool.last == MemoryActionDone(REMEMBER_NAME, 0, "", NO_TEXT_REASON)
    assert NO_TEXT_REASON != ""


def test_forget_declares_its_name_and_schema() -> None:
    spec = Forget(_FakeWriter()).spec()

    assert spec.name == "olvidar"
    assert spec.input_schema == {
        "type": "object",
        "properties": {"numero": {"type": "integer"}},
        "required": ["numero"],
    }


def test_forget_description_states_it_is_by_number() -> None:
    assert "número" in Forget(_FakeWriter()).spec().description


async def test_forget_passes_the_number_and_conversation_of_the_turn_to_the_writer() -> None:
    writer = _FakeWriter(DISABLED)
    bound_item = Forget(writer).for_(4)

    output = await bound_item.run({"numero": 12}, CancelToken())

    assert writer.forgotten == [(12, 4)]
    assert output == "Olvidado (#12): «El jefe se llama Roberto»"
    assert bound_item.last is DISABLED


@pytest.mark.parametrize(
    "raw_value",
    [
        pytest.param("12", id="cadena"),
        pytest.param("#12", id="con_almohadilla"),
        pytest.param(" #12 ", id="con_espacios"),
    ],
)
async def test_forget_accepts_number_in_string_and_with_tilde(raw_value: str) -> None:
    writer = _FakeWriter(DISABLED)

    await Forget(writer).run({"numero": raw_value}, CancelToken())

    assert writer.forgotten == [(12, None)]


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param({}, id="sin_argumento"),
        pytest.param({"numero": "doce"}, id="palabra"),
        pytest.param({"numero": ""}, id="vacio"),
        pytest.param({"numero": "#"}, id="solo_almohadilla"),
        pytest.param({"numero": "1,5"}, id="con_coma"),
        pytest.param({"numero": 1.5}, id="decimal"),
        pytest.param({"numero": None}, id="nulo"),
        pytest.param({"numero": True}, id="booleano"),
        pytest.param({"numero": "²"}, id="superindice"),
        pytest.param({"numero": "#³"}, id="superindice_con_almohadilla"),
        pytest.param({"numero": "①"}, id="cercado"),
        pytest.param({"numero": 10**25}, id="fuera_de_64_bits"),
        pytest.param({"numero": -(10**25)}, id="fuera_de_64_bits_negativo"),
        pytest.param({"numero": "9" * 25}, id="fuera_de_64_bits_en_cadena"),
        pytest.param({"numero": "9" * 5000}, id="cadena_de_digitos_absurda"),
    ],
)
async def test_forget_without_a_real_number_does_not_call_the_writer(
    arguments: dict[str, object],
) -> None:
    writer = _FakeWriter(DISABLED)
    tool = Forget(writer).for_(4)

    output = await tool.run(arguments, CancelToken())

    assert writer.forgotten == []
    assert output == "No olvidado: necesita un número"
    assert tool.last == MemoryActionDone(FORGET_NAME, 0, "", NO_NUMBER_REASON)
    assert NO_NUMBER_REASON != ""


@pytest.mark.parametrize("number", [0, -3])
async def test_forget_passes_zero_and_negatives_to_the_writer(number: int) -> None:
    writer = _FakeWriter(DISABLED)

    await Forget(writer).for_(4).run({"numero": number}, CancelToken())

    assert writer.forgotten == [(number, 4)]


@pytest.mark.parametrize(
    ("category", "arguments", "operation", "beginning"),
    [
        pytest.param(Remember, {"texto": "x"}, REMEMBER_NAME, "No recordado: ", id="recordar"),
        pytest.param(Forget, {"numero": 12}, FORGET_NAME, "No olvidado: ", id="olvidar"),
    ],
)
async def test_writer_that_blows_up_leaves_last_with_reason_and_does_not_kill_turn(
    category: type[Remember] | type[Forget],
    arguments: dict[str, object],
    operation: str,
    beginning: str,
) -> None:
    tool = category(_WriterThatBlowsUp()).for_(7)

    output = await tool.run(arguments, CancelToken())

    reason = f"{UNEXPECTED_FAILURE_REASON}: un bug futuro cualquiera"
    assert output == f"{beginning}{reason}"
    assert tool.last == MemoryActionDone(operation, 0, "", reason)


async def test_the_exception_text_fits_within_the_reason() -> None:
    tool = Remember(_WriterThatBlowsUp(RuntimeError("x" * 500))).for_(7)

    output = await tool.run({"texto": "x"}, CancelToken())

    assert tool.last is not None
    assert tool.last.reason == f"{UNEXPECTED_FAILURE_REASON}: {'x' * 200}"
    assert output.endswith("x" * 200)
    assert "x" * 201 not in output


async def test_writer_that_blows_up_on_creating_awaitable_does_not_kill_turn() -> None:
    class _GuardianBlowsUpOnCall:
        def remember(self, text: str, conv_id: int | None) -> object:
            raise RuntimeError("un bug futuro cualquiera")

        def forget(self, number: int, conv_id: int | None) -> object:
            raise RuntimeError("un bug futuro cualquiera")

    tool = Remember(_GuardianBlowsUpOnCall()).for_(7)  # type: ignore[arg-type]

    output = await tool.run({"texto": "x"}, CancelToken())

    assert output == f"No recordado: {UNEXPECTED_FAILURE_REASON}: un bug futuro cualquiera"


async def test_cancellation_does_not_swallow() -> None:
    tool = Remember(_WriterThatBlowsUp(asyncio.CancelledError())).for_(7)

    with pytest.raises(asyncio.CancelledError):
        await tool.run({"texto": "x"}, CancelToken())


@pytest.mark.parametrize("category", [Remember, Forget])
def test_for_returns_copy_not_same_instance(
    category: type[Remember] | type[Forget],
) -> None:
    writer = _FakeWriter()
    tool = category(writer)

    bound_item = tool.for_(7)

    assert bound_item is not tool
    assert type(bound_item) is category
    assert bound_item.last is None


@pytest.mark.parametrize("category", [Remember, Forget])
async def test_the_bound_copy_does_not_inherit_the_last_from_the_original(
    category: type[Remember] | type[Forget],
) -> None:
    tool = category(_FakeWriter())
    await tool.run({}, CancelToken())
    assert tool.last is not None

    assert tool.for_(7).last is None


def test_the_two_memory_are_the_of_the_constant() -> None:
    writer = _FakeWriter()
    names = {Remember(writer).spec().name, Forget(writer).spec().name}

    assert names == frozenset({"recordar", "olvidar"})
    assert names == MEMORY_TOOLS
    assert isinstance(MEMORY_TOOLS, frozenset)


@pytest.mark.parametrize("category", [Remember, Forget])
def test_tools_following_protocol_without_inheriting_it(
    category: type[Remember] | type[Forget],
) -> None:
    assert isinstance(category(_FakeWriter()), Tool)
