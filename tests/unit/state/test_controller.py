import dataclasses
from collections.abc import Callable
from itertools import permutations
from typing import get_args

import pytest

from proyecto_y.state import (
    PRIORITY,
    TURN_ERROR,
    VOICE_ERROR_TEXT,
    Activity,
    ConfirmationKey,
    Snapshot,
    StateController,
)

ORDER = (
    Activity.AWAITING_CONFIRMATION,
    Activity.IS_LISTENING,
    Activity.SPEAKING,
    Activity.CONSULTING,
    Activity.THINKING,
    Activity.TRANSCRIBING,
    Activity.RESPONDING,
    Activity.ERROR,
    Activity.IDLE,
)

DESTINATION = "anthropic"

Done = Callable[[StateController], Snapshot]


@dataclasses.dataclass(frozen=True)
class Pair:
    name: str
    begins: Done
    ends: Done
    alone: Snapshot


DONE_ITEMS: tuple[Pair, ...] = (
    Pair(
        "escucha",
        lambda c: c.listening(True),
        lambda c: c.listening(False),
        Snapshot(Activity.IS_LISTENING),
    ),
    Pair(
        "transcripcion",
        lambda c: c.transcription(True),
        lambda c: c.transcription(False),
        Snapshot(Activity.TRANSCRIBING),
    ),
    Pair(
        "turno",
        lambda c: c.turn(True),
        lambda c: c.turn(False),
        Snapshot(Activity.RESPONDING),
    ),
    Pair(
        "razonamiento",
        lambda c: c.reasoning(True),
        lambda c: c.reasoning(False),
        Snapshot(Activity.THINKING),
    ),
    Pair(
        "consulta",
        lambda c: c.consultation(DESTINATION),
        lambda c: c.consultation(None),
        Snapshot(Activity.CONSULTING, DESTINATION),
    ),
    Pair(
        "voz",
        lambda c: c.voice(True),
        lambda c: c.voice(False),
        Snapshot(Activity.SPEAKING),
    ),
    Pair(
        "confirmacion",
        lambda c: c.confirmation("frontera", True),
        lambda c: c.confirmation("frontera", False),
        Snapshot(Activity.AWAITING_CONFIRMATION),
    ),
)

BY_NAME = {pair.name: pair for pair in DONE_ITEMS}
BY_ACTIVITY = {pair.alone.activity: pair for pair in DONE_ITEMS}
NAMES = [pair.name for pair in DONE_ITEMS]

UNTURN = {"turno", "razonamiento", "consulta"}


def test_activity_has_exactly_the_nine_states_of_spec() -> None:
    assert {a.name for a in Activity} == {
        "IDLE",
        "ERROR",
        "RESPONDING",
        "TRANSCRIBING",
        "THINKING",
        "CONSULTING",
        "SPEAKING",
        "IS_LISTENING",
        "AWAITING_CONFIRMATION",
    }
    assert len(Activity) == 9
    assert Activity.AWAITING_CONFIRMATION.value == "esperando_confirmacion"


def test_the_priority_is_that_of_decision_3() -> None:
    assert PRIORITY == ORDER


def test_the_snapshot_is_frozen_with_slots_and_no_detail_by_default() -> None:
    inst = Snapshot(Activity.SPEAKING)
    assert inst.detail == ""
    assert "__slots__" in Snapshot.__dict__
    assert not hasattr(inst, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        inst.detail = "otro"  # type: ignore[misc]


def test_confirmation_keys_are_the_three_dialogs() -> None:
    assert get_args(ConfirmationKey) == ("frontera", "permiso", "permiso_mcp")


def test_the_facts_table_covers_the_seven_activities_with_fact() -> None:
    assert set(BY_ACTIVITY) == set(Activity) - {Activity.ERROR, Activity.IDLE}
    assert len(DONE_ITEMS) == 7


def _activate(control: StateController, activity: Activity) -> Snapshot:
    if activity is Activity.ERROR:
        return control.voice_failed()
    if activity is Activity.IDLE:
        return control.current
    return BY_ACTIVITY[activity].begins(control)


def _alone(activity: Activity) -> Snapshot:
    if activity in BY_ACTIVITY:
        return BY_ACTIVITY[activity].alone
    if activity is Activity.ERROR:
        return Snapshot(Activity.ERROR, VOICE_ERROR_TEXT)
    return Snapshot(activity)


@pytest.mark.parametrize(("a", "b"), list(permutations(ORDER, 2)))
def test_of_two_activities_the_higher_priority_one_is_seen(a: Activity, b: Activity) -> None:
    control = StateController()
    first, second = (b, a) if a is Activity.ERROR else (a, b)
    _activate(control, first)
    _activate(control, second)
    assert control.current == _alone(min(a, b, key=ORDER.index))


def test_the_assistant_activates_each_activity_alone() -> None:
    for activity in ORDER:
        control = StateController()
        assert _activate(control, activity) == _alone(activity)


def test_recently_created_is_at_rest() -> None:
    assert StateController().current == Snapshot(Activity.IDLE)


@pytest.mark.parametrize("pair", DONE_ITEMS, ids=NAMES)
def test_each_fact_starts_and_ends(pair: Pair) -> None:
    control = StateController()
    assert pair.begins(control) == pair.alone
    assert pair.ends(control) == Snapshot(Activity.IDLE)


def test_the_query_carries_its_destination_and_none_ends_it() -> None:
    control = StateController()
    assert control.consultation("anthropic") == Snapshot(Activity.CONSULTING, "anthropic")
    assert control.consultation(None) == Snapshot(Activity.IDLE)


def test_the_destination_of_the_consultation_travels_as_is() -> None:
    destination = "<b>mi_servidor</b> *raro*"
    assert StateController().consultation(destination).detail == destination


def test_consultation_with_empty_target_remains_a_consultation() -> None:
    control = StateController()
    assert control.consultation("") == Snapshot(Activity.CONSULTING, "")
    assert control.consultation(None) == Snapshot(Activity.IDLE)


def test_consultation_with_empty_target_also_removes_error() -> None:
    control = StateController()
    control.voice_failed()
    assert control.consultation("") == Snapshot(Activity.CONSULTING, "")
    assert control.consultation(None) == Snapshot(Activity.IDLE)


def test_failed_voice_does_not_close_clip_in_flight() -> None:
    control = StateController()
    control.transcription(True)
    assert control.voice_failed() == Snapshot(Activity.TRANSCRIBING)
    assert control.transcription(False) == Snapshot(Activity.ERROR, "Falló la voz")


def test_failed_voice_does_not_close_turn() -> None:
    control = StateController()
    control.turn(True)
    assert control.voice_failed() == Snapshot(Activity.RESPONDING)
    assert control.turn(False) == Snapshot(Activity.ERROR, VOICE_ERROR_TEXT)


def test_failed_voice_also_silences_voice() -> None:
    control = StateController()
    control.turn(True)
    control.voice(True)
    assert control.voice_failed() == Snapshot(Activity.SPEAKING)
    assert control.voice(False) == Snapshot(Activity.RESPONDING)
    assert control.turn(False) == Snapshot(Activity.ERROR, VOICE_ERROR_TEXT)


def test_two_clips_and_an_end_continue_transcribing() -> None:
    control = StateController()
    control.transcription(True)
    control.transcription(True)
    assert control.transcription(False) == Snapshot(Activity.TRANSCRIBING)
    assert control.transcription(False) == Snapshot(Activity.IDLE)


def test_an_empty_clip_does_not_drop_below_zero() -> None:
    control = StateController()
    assert control.transcription(False) == Snapshot(Activity.IDLE)
    assert control.transcription(True) == Snapshot(Activity.TRANSCRIBING)
    assert control.transcription(False) == Snapshot(Activity.IDLE)


def test_the_end_of_a_two_clip_does_not_remove_the_error() -> None:
    control = StateController()
    control.transcription(True)
    control.transcription(True)
    control.voice_failed()
    assert control.transcription(False) == Snapshot(Activity.TRANSCRIBING)
    assert control.transcription(False) == Snapshot(Activity.ERROR, VOICE_ERROR_TEXT)


def test_two_confirmations_and_one_answer_while_the_other_waits() -> None:
    control = StateController()
    control.confirmation("frontera", True)
    control.confirmation("permiso", True)
    wait_time = Snapshot(Activity.AWAITING_CONFIRMATION)
    assert control.confirmation("frontera", False) == wait_time
    assert control.confirmation("permiso", False) == Snapshot(Activity.IDLE)


def test_closing_a_confirmation_that_was_not_thrown_neither_launches_nor_closes_the_others() -> None:
    control = StateController()
    assert control.confirmation("permiso_mcp", False) == Snapshot(Activity.IDLE)
    control.confirmation("frontera", True)
    assert control.confirmation("permiso", False) == Snapshot(Activity.AWAITING_CONFIRMATION)


def test_the_confirmation_counts_by_dialog_type() -> None:
    control = StateController()
    control.confirmation("frontera", True)
    control.confirmation("frontera", True)
    assert control.confirmation("frontera", False) == Snapshot(Activity.IDLE)


def test_a_failed_turn_sets_could_not_answer() -> None:
    control = StateController()
    control.turn(True)
    assert control.failed_turn() == Snapshot(Activity.ERROR, "No se pudo responder")
    assert TURN_ERROR == "No se pudo responder"


def test_failed_voice_sets_voice_failure() -> None:
    assert StateController().voice_failed() == Snapshot(Activity.ERROR, "Falló la voz")
    assert VOICE_ERROR_TEXT == "Falló la voz"


def test_stop_is_not_an_error() -> None:
    control = StateController()
    control.turn(True)
    assert control.turn(False) == Snapshot(Activity.IDLE)


def test_new_error_replaces_previous() -> None:
    control = StateController()
    control.voice_failed()
    assert control.failed_turn() == Snapshot(Activity.ERROR, TURN_ERROR)


def test_failed_turn_does_not_silence_voice() -> None:
    control = StateController()
    control.voice(True)
    control.turn(True)
    assert control.failed_turn() == Snapshot(Activity.SPEAKING)
    assert control.voice(False) == Snapshot(Activity.ERROR, TURN_ERROR)


@pytest.mark.parametrize("failure", ["failed_turn", "voice_failed"])
@pytest.mark.parametrize("pair", DONE_ITEMS, ids=NAMES)
def test_a_fact_that_starts_removes_the_error(pair: Pair, failure: str) -> None:
    control = StateController()
    getattr(control, failure)()
    pair.begins(control)
    pair.ends(control)
    assert control.current == Snapshot(Activity.IDLE)


@pytest.mark.parametrize("pair", DONE_ITEMS, ids=NAMES)
def test_a_fact_that_ends_does_not_remove_the_error(pair: Pair) -> None:
    control = StateController()
    control.voice_failed()
    pair.ends(control)
    assert control.current == Snapshot(Activity.ERROR, VOICE_ERROR_TEXT)


REPEATED: list[tuple[str, Callable[[StateController], object]]] = [
    (
        "escucha",
        lambda c: (c.listening(True), c.voice_failed(), c.listening(True), c.listening(False)),
    ),
    (
        "transcripcion",
        lambda c: (
            c.transcription(True),
            c.voice_failed(),
            c.transcription(True),
            c.transcription(False),
            c.transcription(False),
        ),
    ),
    (
        "turno",
        lambda c: (c.turn(True), c.voice_failed(), c.turn(True), c.turn(False)),
    ),
    (
        "razonamiento",
        lambda c: (
            c.turn(True),
            c.reasoning(True),
            c.voice_failed(),
            c.reasoning(True),
            c.reasoning(False),
            c.turn(False),
        ),
    ),
    (
        "consulta-misma",
        lambda c: (c.consultation("a"), c.voice_failed(), c.consultation("a"), c.consultation(None)),
    ),
    (
        "consulta-otra",
        lambda c: (c.consultation("a"), c.voice_failed(), c.consultation("b"), c.consultation(None)),
    ),
    (
        "consulta-vacia",
        lambda c: (c.consultation(""), c.voice_failed(), c.consultation("a"), c.consultation(None)),
    ),
    (
        "voz",
        lambda c: (c.voice(True), c.voice_failed(), c.voice(True), c.voice(False)),
    ),
    (
        "confirmacion",
        lambda c: (
            c.confirmation("frontera", True),
            c.voice_failed(),
            c.confirmation("frontera", True),
            c.confirmation("frontera", False),
        ),
    ),
]


@pytest.mark.parametrize("done_items", [h for _n, h in REPEATED], ids=[n for n, _h in REPEATED])
def test_starting_what_was_already_running_does_not_remove_the_error(
    done_items: Callable[[StateController], object],
) -> None:
    control = StateController()
    done_items(control)
    assert control.current == Snapshot(Activity.ERROR, VOICE_ERROR_TEXT)


def test_repeated_cases_cover_every_fact_that_starts() -> None:
    assert {name.split("-")[0] for name, _ in REPEATED} == set(NAMES)


def test_another_confirmation_key_starts_and_removes_error() -> None:
    control = StateController()
    control.confirmation("frontera", True)
    control.voice_failed()
    control.confirmation("permiso", True)
    control.confirmation("permiso", False)
    assert control.confirmation("frontera", False) == Snapshot(Activity.IDLE)


@pytest.mark.parametrize(
    ("of_turn", "continues"),
    [
        (lambda c: c.reasoning(True), Snapshot(Activity.THINKING)),
        (lambda c: c.consultation(DESTINATION), Snapshot(Activity.CONSULTING, DESTINATION)),
    ],
    ids=["razonamiento", "consulta"],
)
def test_a_second_turn_true_does_not_close_the_rest_of_the_turn(of_turn: Done, continues: Snapshot) -> None:
    control = StateController()
    control.turn(True)
    of_turn(control)
    assert control.turn(True) == continues


def test_request_again_pending_confirmation_does_not_discard_it() -> None:
    control = StateController()
    control.confirmation("frontera", True)
    assert control.confirmation("frontera", True) == Snapshot(Activity.AWAITING_CONFIRMATION)


@pytest.mark.parametrize("failure", ["failed_turn", "voice_failed"])
def test_switching_conversations_removes_the_error(failure: str) -> None:
    control = StateController()
    getattr(control, failure)()
    assert control.conversation_changed() == Snapshot(Activity.IDLE)


@pytest.mark.parametrize("pair", DONE_ITEMS, ids=NAMES)
def test_switch_conversation_does_not_touch_what_is_running(pair: Pair) -> None:
    control = StateController()
    pair.begins(control)
    assert control.conversation_changed() == pair.alone


def test_switch_conversation_does_not_close_either_confirmation() -> None:
    control = StateController()
    control.confirmation("frontera", True)
    control.confirmation("permiso", True)
    control.conversation_changed()
    control.confirmation("frontera", False)
    assert control.current == Snapshot(Activity.AWAITING_CONFIRMATION)


@pytest.mark.parametrize(
    ("x", "y"),
    [(x, y) for x in NAMES for y in NAMES if x != y and not (y == "turno" and x in UNTURN)],
)
def test_each_fact_touches_only_its_own_stuff(x: str, y: str) -> None:
    control = StateController()
    BY_NAME[x].begins(control)
    BY_NAME[y].begins(control)
    BY_NAME[y].ends(control)
    assert control.current == BY_NAME[x].alone


def _full_turn() -> StateController:
    control = StateController()
    for name in ("turno", "razonamiento", "consulta", "voz"):
        BY_NAME[name].begins(control)
    return control


def test_the_end_of_turn_closes_the_turns_part_and_leaves_the_voice() -> None:
    control = _full_turn()
    assert control.turn(False) == Snapshot(Activity.SPEAKING)
    assert control.voice(False) == Snapshot(Activity.IDLE)


def test_the_failed_turn_also_closes_the_turn_part_and_leaves_voice() -> None:
    control = _full_turn()
    assert control.failed_turn() == Snapshot(Activity.SPEAKING)
    assert control.voice(False) == Snapshot(Activity.ERROR, TURN_ERROR)


@pytest.mark.parametrize(
    "pair",
    [pair for pair in DONE_ITEMS if pair.name not in UNTURN],
    ids=[name for name in NAMES if name not in UNTURN],
)
def test_the_end_of_turn_does_not_close_what_is_not_of_the_turn(pair: Pair) -> None:
    control = StateController()
    control.turn(True)
    pair.begins(control)
    assert control.turn(False) == pair.alone


METHODS: list[tuple[str, Done]] = [
    *[(f"{pair.name}-empieza", pair.begins) for pair in DONE_ITEMS],
    *[(f"{pair.name}-termina", pair.ends) for pair in DONE_ITEMS],
    ("failed_turn", lambda c: c.failed_turn()),
    ("voice_failed", lambda c: c.voice_failed()),
    ("conversation_changed", lambda c: c.conversation_changed()),
]


@pytest.mark.parametrize("done", [h for _n, h in METHODS], ids=[n for n, _h in METHODS])
@pytest.mark.parametrize("full", [False, True], ids=["vacio", "lleno"])
def test_each_method_returns_the_current_snapshot(done: Done, full: bool) -> None:
    control = _full_turn() if full else StateController()
    returned = done(control)
    assert isinstance(returned, Snapshot)
    assert returned == control.current
