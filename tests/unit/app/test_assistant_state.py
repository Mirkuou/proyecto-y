import inspect
import threading
from collections.abc import Callable

import pytest
from PySide6.QtCore import QObject

from proyecto_y.app.assistant_state import NOTICES_LIMIT, StateCoordinator
from proyecto_y.state import (
    TURN_ERROR,
    VOICE_ERROR_TEXT,
    Activity,
    Snapshot,
    StateController,
)

IDLE = Snapshot(Activity.IDLE)


@pytest.fixture
def coordinator(qapp: object) -> StateCoordinator:
    return StateCoordinator()


def _listen(coordinator: StateCoordinator) -> list[Snapshot]:
    emitted: list[Snapshot] = []
    coordinator.changed.connect(emitted.append)
    return emitted


def _done_items() -> list[str]:
    return [name for name, _ in inspect.getmembers(StateController, inspect.isfunction) if not name.startswith("_")]


def test_exposes_same_facts_with_same_signatures() -> None:
    done_items = _done_items()
    assert len(done_items) == 10, done_items
    for name in done_items:
        expected = inspect.signature(getattr(StateController, name))
        assert inspect.signature(getattr(StateCoordinator, name)) == expected, name


def test_starts_at_rest_and_reads_without_signal(coordinator: StateCoordinator) -> None:
    assert coordinator.current == IDLE


def test_respects_parent(qapp: object) -> None:
    parent = QObject()
    coordinator = StateCoordinator(parent)
    assert coordinator.parent() is parent
    assert StateCoordinator().parent() is None


CASES: list[tuple[str, Callable[[StateCoordinator], object], list[Snapshot]]] = [
    (
        "listening",
        lambda c: (c.listening(True), c.listening(False)),
        [Snapshot(Activity.IS_LISTENING), IDLE],
    ),
    (
        "transcription",
        lambda c: (c.transcription(True), c.transcription(False)),
        [Snapshot(Activity.TRANSCRIBING), IDLE],
    ),
    (
        "turn",
        lambda c: (c.turn(True), c.turn(False)),
        [Snapshot(Activity.RESPONDING), IDLE],
    ),
    (
        "failed_turn",
        lambda c: (c.turn(True), c.failed_turn()),
        [Snapshot(Activity.RESPONDING), Snapshot(Activity.ERROR, TURN_ERROR)],
    ),
    (
        "reasoning",
        lambda c: (c.reasoning(True), c.reasoning(False)),
        [Snapshot(Activity.THINKING), IDLE],
    ),
    (
        "consultation",
        lambda c: (c.consultation("fuente_x"), c.consultation(None)),
        [Snapshot(Activity.CONSULTING, "fuente_x"), IDLE],
    ),
    (
        "voice",
        lambda c: (c.voice(True), c.voice(False)),
        [Snapshot(Activity.SPEAKING), IDLE],
    ),
    (
        "confirmation",
        lambda c: (c.confirmation("permiso", True), c.confirmation("permiso", False)),
        [Snapshot(Activity.AWAITING_CONFIRMATION), IDLE],
    ),
    (
        "voice_failed",
        lambda c: c.voice_failed(),
        [Snapshot(Activity.ERROR, VOICE_ERROR_TEXT)],
    ),
    (
        "conversation_changed",
        lambda c: (c.voice_failed(), c.conversation_changed()),
        [Snapshot(Activity.ERROR, VOICE_ERROR_TEXT), IDLE],
    ),
]


def test_cases_cover_all_facts() -> None:
    assert sorted(name for name, _, _ in CASES) == sorted(_done_items())


FROM_OTHER_THREAD: list[tuple[str, Callable[[StateCoordinator], object], Callable[[StateCoordinator], object]]] = [
    ("listening", lambda c: None, lambda c: c.listening(True)),
    ("transcription", lambda c: None, lambda c: c.transcription(True)),
    ("turn", lambda c: None, lambda c: c.turn(True)),
    ("failed_turn", lambda c: c.turn(True), lambda c: c.failed_turn()),
    ("reasoning", lambda c: None, lambda c: c.reasoning(True)),
    ("consultation", lambda c: None, lambda c: c.consultation("fuente_x")),
    ("voice", lambda c: None, lambda c: c.voice(True)),
    ("confirmation", lambda c: None, lambda c: c.confirmation("permiso", True)),
    ("voice_failed", lambda c: None, lambda c: c.voice_failed()),
    ("conversation_changed", lambda c: c.voice_failed(), lambda c: c.conversation_changed()),
]


def test_thread_cases_cover_all_facts() -> None:
    assert sorted(name for name, _, _ in FROM_OTHER_THREAD) == sorted(_done_items())


@pytest.mark.parametrize(
    ("prepare", "done"),
    [c[1:] for c in FROM_OTHER_THREAD],
    ids=[c[0] for c in FROM_OTHER_THREAD],
)
def test_a_fact_from_another_thread_launches_and_changes_nothing(
    coordinator: StateCoordinator,
    prepare: Callable[[StateCoordinator], object],
    done: Callable[[StateCoordinator], object],
) -> None:
    prepare(coordinator)
    before = coordinator.current
    emitted = _listen(coordinator)
    egressed: list[BaseException] = []

    def in_another_thread() -> None:
        try:
            done(coordinator)
        except BaseException as error:
            egressed.append(error)

    thread = threading.Thread(target=in_another_thread)
    thread.start()
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert len(egressed) == 1
    assert isinstance(egressed[0], RuntimeError)
    assert "hilo" in str(egressed[0])
    assert coordinator.current == before
    assert emitted == []
    done(coordinator)
    assert coordinator.current != before


@pytest.mark.parametrize(("done_items", "expected_items"), [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_each_fact_reaches_the_controller_and_is_notified(
    coordinator: StateCoordinator,
    done_items: Callable[[StateCoordinator], object],
    expected_items: list[Snapshot],
) -> None:
    emitted = _listen(coordinator)
    done_items(coordinator)
    assert emitted == expected_items
    assert coordinator.current == expected_items[-1]


def test_the_confirmation_key_arrives_as_is(coordinator: StateCoordinator) -> None:
    waiting = Snapshot(Activity.AWAITING_CONFIRMATION)
    assert coordinator.confirmation("frontera", True) == waiting
    assert coordinator.confirmation("permiso_mcp", True) == waiting
    assert coordinator.confirmation("permiso_mcp", False) == waiting
    assert coordinator.confirmation("frontera", False) == IDLE


def test_each_fact_returns_the_current_snapshot(coordinator: StateCoordinator) -> None:
    assert coordinator.voice(True) == Snapshot(Activity.SPEAKING)
    assert coordinator.voice(True) == Snapshot(Activity.SPEAKING)
    assert coordinator.listening(False) == Snapshot(Activity.SPEAKING)


def test_changed_only_exits_if_snapshot_changes(coordinator: StateCoordinator) -> None:
    emitted = _listen(coordinator)
    coordinator.voice(True)
    coordinator.voice(True)
    assert emitted == [Snapshot(Activity.SPEAKING)]
    coordinator.turn(True)
    assert emitted == [Snapshot(Activity.SPEAKING)]
    coordinator.voice(False)
    assert emitted == [Snapshot(Activity.SPEAKING), Snapshot(Activity.RESPONDING)]


def test_a_fact_that_does_not_change_anything_at_rest_does_not_notify(coordinator: StateCoordinator) -> None:
    emitted = _listen(coordinator)
    coordinator.listening(False)
    coordinator.voice(False)
    coordinator.conversation_changed()
    assert emitted == []


def test_the_detail_is_also_a_change(coordinator: StateCoordinator) -> None:
    emitted = _listen(coordinator)
    coordinator.consultation("uno")
    coordinator.consultation("dos")
    assert emitted == [
        Snapshot(Activity.CONSULTING, "uno"),
        Snapshot(Activity.CONSULTING, "dos"),
    ]


def test_without_facts_in_the_slots_currently_it_is_what_arrives(coordinator: StateCoordinator) -> None:
    seen_items: list[tuple[Snapshot, Snapshot]] = []
    coordinator.changed.connect(lambda inst: seen_items.append((inst, coordinator.current)))
    coordinator.listening(True)
    assert seen_items == [(Snapshot(Activity.IS_LISTENING), Snapshot(Activity.IS_LISTENING))]


def test_a_counted_fact_from_a_slot_reaches_all_after_the_previous_one(
    coordinator: StateCoordinator,
) -> None:
    first = _listen(coordinator)
    middle: list[Snapshot] = []
    returned_inside: list[Snapshot] = []

    def on_change(inst: Snapshot) -> None:
        middle.append(inst)
        if inst.activity is Activity.IS_LISTENING:
            returned_inside.append(coordinator.listening(False))

    coordinator.changed.connect(on_change)
    last = _listen(coordinator)
    returned_outside = coordinator.listening(True)

    expected_items = [Snapshot(Activity.IS_LISTENING), IDLE]
    assert first == expected_items
    assert middle == expected_items
    assert last == expected_items
    assert coordinator.current == IDLE
    assert returned_inside == [IDLE]
    assert returned_outside == IDLE


def test_facts_told_during_a_notice_are_grouped(
    coordinator: StateCoordinator,
) -> None:
    emitted = _listen(coordinator)

    def on_change(inst: Snapshot) -> None:
        if inst.activity is Activity.RESPONDING:
            coordinator.consultation("a")
            coordinator.consultation("b")
        elif inst.activity is Activity.CONSULTING:
            coordinator.listening(True)
            coordinator.listening(False)

    coordinator.changed.connect(on_change)
    coordinator.turn(True)
    assert emitted == [
        Snapshot(Activity.RESPONDING),
        Snapshot(Activity.CONSULTING, "b"),
    ]
    assert coordinator.current == Snapshot(Activity.CONSULTING, "b")


def test_a_single_slot_state_change_in_each_notice_fails_noisy(
    coordinator: StateCoordinator,
) -> None:
    emitted = _listen(coordinator)
    rounds: list[Snapshot] = []

    def toggle(inst: Snapshot) -> None:
        if len(rounds) >= 10 * NOTICES_LIMIT:
            return
        rounds.append(inst)
        coordinator.voice(inst.activity is not Activity.SPEAKING)

    coordinator.changed.connect(toggle)
    with pytest.raises(RuntimeError, match="no se asienta"):
        coordinator.voice(True)
    assert len(emitted) == NOTICES_LIMIT

    coordinator.changed.disconnect(toggle)
    emitted.clear()
    coordinator.listening(True)
    assert emitted == [Snapshot(Activity.IS_LISTENING)]
