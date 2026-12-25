import pytest
from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtGui import QAction, QColor, QFocusEvent, QFont, QIcon, QImage, QTextDocumentFragment
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLineEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from pytestqt.qtbot import QtBot

from proyecto_y.app.composer import (
    AUTO,
    BOX_HELP_TEXT,
    BOX_PLACEHOLDER_TEXT,
    CONSULT,
    CONVERSATION_MODE,
    CONVERSATION_MODE_HELP_TEXT,
    DICTATION_MODE,
    DICTATION_MODE_HELP_TEXT,
    LEVEL_WIDTH,
    LINES_LIMIT,
    MAX_CHIP_WIDTH,
    MICROPHONE_HELP_TEXT,
    MICROPHONE_LABEL,
    MODE_LABEL,
    MUTE_LABEL,
    NO_PROVIDER_TEXT,
    SEND_LABEL,
    STOP_LABEL,
    THINK_HELP_TEXT,
    THINK_LABEL,
    THINK_NAME,
    VOICE_NOT_CONFIGURED_TEXT,
    Composer,
    ComposerState,
    active_selector,
    button_label,
    sending_allowed,
)
from proyecto_y.app.icons import IconButton


def test_the_button_changes_role_based_on_state() -> None:
    assert button_label(ComposerState.READY) == SEND_LABEL
    assert button_label(ComposerState.SENDING) == STOP_LABEL


def test_selector_blocks_while_response_arrives() -> None:
    assert active_selector(ComposerState.READY)
    assert not active_selector(ComposerState.SENDING)


@pytest.mark.parametrize(
    ("state", "text", "has_provider", "expected"),
    [
        (ComposerState.READY, "hola", True, True),
        (ComposerState.READY, "   ", True, False),
        (ComposerState.READY, "", True, False),
        (ComposerState.READY, "hola", False, False),
        (ComposerState.SENDING, "hola", True, False),
    ],
)
def test_when_can_be_sent(state: ComposerState, text: str, has_provider: bool, expected: bool) -> None:
    assert sending_allowed(state, text, has_provider) is expected


@pytest.fixture
def composer(qtbot: QtBot) -> Composer:
    widget = Composer()
    widget.put_providers([("local", False), ("anthropic", True)])
    qtbot.addWidget(widget)
    return widget


def test_send_entry(qtbot: QtBot, composer: Composer) -> None:
    composer.selector.setCurrentIndex(composer.selector.findData("local"))
    composer.box.setPlainText("hola")
    with qtbot.waitSignal(composer.sent, timeout=1000) as captured:
        qtbot.keyClick(composer.box, Qt.Key.Key_Return)
    assert captured.args == ["hola", "local"]


def test_shift_enter_creates_line_break_and_does_not_send(qtbot: QtBot, composer: Composer) -> None:
    composer.box.setPlainText("hola")
    with qtbot.assertNotEmitted(composer.sent):
        qtbot.keyClick(composer.box, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    assert "\n" in composer.box.toPlainText()


def test_on_send_clears_box(qtbot: QtBot, composer: Composer) -> None:
    composer.box.setPlainText("hola")
    with qtbot.waitSignal(composer.sent, timeout=1000):
        qtbot.keyClick(composer.box, Qt.Key.Key_Return)
    assert composer.box.toPlainText() == ""


def test_in_sending_state_the_button_for(qtbot: QtBot, composer: Composer) -> None:
    composer.put_state(ComposerState.SENDING)
    assert composer.button.text() == STOP_LABEL
    assert not composer.selector.isEnabled()
    with qtbot.waitSignal(composer.stopped, timeout=1000):
        composer.button.click()


def test_selector_marks_remote(composer: Composer) -> None:
    labels = [composer.selector.itemText(i) for i in range(composer.selector.count())]
    assert labels == ["auto · reglas", "local", "anthropic · remoto"]


def test_reload_providers_keeps_chosen_provider(composer: Composer) -> None:
    composer.selector.setCurrentIndex(composer.selector.findData("anthropic"))
    assert composer.current_provider() == "anthropic"
    composer.put_providers([("local", False), ("anthropic", True), ("openai", True)])
    assert composer.current_provider() == "anthropic"


def test_if_the_chosen_provider_disappears_the_selector_leaves_it_unchosen(
    composer: Composer,
) -> None:
    composer.selector.setCurrentIndex(composer.selector.findData("anthropic"))
    assert composer.current_provider() == "anthropic"
    composer.put_providers([("local", False)])
    assert composer.current_provider() is None


def test_the_closed_selector_failure_last_for_a_single_refresh(composer: Composer) -> None:
    composer.selector.setCurrentIndex(composer.selector.findData("anthropic"))
    assert composer.current_provider() == "anthropic"
    composer.put_providers([("local", False)])
    assert composer.current_provider() is None

    composer.put_providers([("local", False)])
    assert composer.current_provider() == AUTO


def test_auto_is_first_option_and_chosen_by_default(qtbot: QtBot) -> None:
    composer = Composer()
    qtbot.addWidget(composer)
    composer.put_providers([("local", False), ("nube", True)])
    assert composer.selector.itemData(0) == AUTO
    assert composer.current_provider() == AUTO


def test_auto_survives_refresh_preserving_manual_selection(qtbot: QtBot) -> None:
    composer = Composer()
    qtbot.addWidget(composer)
    composer.put_providers([("local", False), ("nube", True)])
    composer.selector.setCurrentIndex(composer.selector.findData("nube"))
    composer.put_providers([("local", False), ("nube", True)])
    assert composer.current_provider() == "nube"


def test_hand_picked_auto_also_survives_refresh(qtbot: QtBot) -> None:
    composer = Composer()
    qtbot.addWidget(composer)
    composer.put_providers([("local", False), ("nube", True)])
    composer.selector.setCurrentIndex(composer.selector.findData("nube"))
    composer.selector.setCurrentIndex(composer.selector.findData(AUTO))
    composer.put_providers([("local", False), ("nube", True)])
    assert composer.current_provider() == AUTO


def test_the_entry_of_consulting_exists_only_when_there_is_a_consultant(qtbot: QtBot) -> None:
    composer = Composer()
    qtbot.addWidget(composer)

    composer.put_providers([("casa", False), ("nube", True)], consultant="nube")
    labels = [composer.selector.itemText(i) for i in range(composer.selector.count())]
    assert labels == ["auto · reglas", "local + consultar a nube", "casa", "nube · remoto"]
    assert composer.selector.itemData(1) == CONSULT

    composer.put_providers([("casa", False), ("nube", True)])
    assert composer.selector.findData(CONSULT) == -1


def test_the_choice_of_consulting_survives_a_refresh(qtbot: QtBot) -> None:
    composer = Composer()
    qtbot.addWidget(composer)
    composer.put_providers([("casa", False), ("nube", True)], consultant="nube")
    composer.selector.setCurrentIndex(composer.selector.findData(CONSULT))
    assert composer.current_provider() == CONSULT

    composer.put_providers([("casa", False), ("nube", True), ("otra", True)], consultant="nube")
    assert composer.current_provider() == CONSULT


def test_if_the_consultant_disappears_the_choice_of_consulting_fails_when_closed(qtbot: QtBot) -> None:
    composer = Composer()
    qtbot.addWidget(composer)
    composer.put_providers([("casa", False), ("nube", True)], consultant="nube")
    composer.selector.setCurrentIndex(composer.selector.findData(CONSULT))
    assert composer.current_provider() == CONSULT

    composer.put_providers([("casa", False)])
    assert composer.current_provider() is None

    composer.put_providers([("casa", False)])
    assert composer.current_provider() == AUTO


def test_tab_does_not_insert_tab_in_box(qtbot: QtBot, composer: Composer) -> None:
    composer.box.setFocus()
    qtbot.keyClick(composer.box, Qt.Key.Key_Tab)
    assert "\t" not in composer.box.toPlainText()


def test_the_initial_focus_falls_on_the_box(composer: Composer) -> None:
    assert composer.focusProxy() is composer.box


def test_widgets_have_accessible_name(composer: Composer) -> None:
    assert composer.selector.accessibleName() == "Proveedor"
    assert composer.box.accessibleName() == "Mensaje"
    assert composer.box.toolTip() == BOX_HELP_TEXT


def test_label_button_while_listening_still_sends() -> None:
    assert button_label(ComposerState.IS_LISTENING) == SEND_LABEL


def test_provider_selector_also_blocks_while_listening() -> None:
    assert not active_selector(ComposerState.IS_LISTENING)


def test_cannot_send_while_listening() -> None:
    assert sending_allowed(ComposerState.IS_LISTENING, "x", True) is False


def test_the_microphone_starts_disabled_until_voice_is_confirmed(
    composer: Composer,
) -> None:
    assert composer.microphone_button.text() == MICROPHONE_LABEL
    assert not composer.microphone_button.isEnabled()
    assert composer.microphone_button.toolTip() == VOICE_NOT_CONFIGURED_TEXT


def test_set_voice_available_enables_microphone_with_its_help(
    composer: Composer,
) -> None:
    composer.put_voice_available(True)
    assert composer.microphone_button.isEnabled()
    assert composer.microphone_button.toolTip() == MICROPHONE_HELP_TEXT


def test_click_microphone_starts_listening_and_releasing_ends_it(qtbot: QtBot, composer: Composer) -> None:
    composer.put_voice_available(True)
    with qtbot.waitSignal(composer.listening_started, timeout=1000):
        qtbot.mousePress(composer.microphone_button, Qt.MouseButton.LeftButton)
    with qtbot.waitSignal(composer.listening_finished, timeout=1000):
        qtbot.mouseRelease(composer.microphone_button, Qt.MouseButton.LeftButton)


def test_with_voice_off_microphone_disabled_with_reason_and_does_not_emit(qtbot: QtBot, composer: Composer) -> None:
    composer.put_voice_available(False, "Configura [voz]")
    assert not composer.microphone_button.isEnabled()
    assert composer.microphone_button.toolTip() == "Configura [voz]"
    with qtbot.assertNotEmitted(composer.listening_started):
        qtbot.mousePress(composer.microphone_button, Qt.MouseButton.LeftButton)
    with qtbot.assertNotEmitted(composer.listening_finished):
        qtbot.mouseRelease(composer.microphone_button, Qt.MouseButton.LeftButton)


def test_set_level_sets_the_bar_to_percentage(composer: Composer) -> None:
    composer.put_level(0.5)
    assert composer.level.value() == 50


def test_set_level_acute_out_of_range(composer: Composer) -> None:
    composer.put_level(-1.0)
    assert composer.level.value() == 0
    composer.put_level(2.0)
    assert composer.level.value() == 100


def test_the_level_bar_only_visible_while_listening(qtbot: QtBot, composer: Composer) -> None:
    composer.show()
    assert not composer.level.isVisible()
    composer.put_state(ComposerState.IS_LISTENING)
    assert composer.level.isVisible()
    composer.finish_listening()
    assert not composer.level.isVisible()


def test_the_mode_is_a_toggle_button_marked_in_conversation(qtbot: QtBot, composer: Composer) -> None:
    button = composer.mode_button
    assert isinstance(button, IconButton)
    assert button.isCheckable()
    assert button.isChecked()
    assert button.accessibleName() == MODE_LABEL == "Modo conversación"
    assert button.toolTip() == CONVERSATION_MODE_HELP_TEXT
    assert composer.current_mode() == CONVERSATION_MODE

    with qtbot.waitSignal(composer.mode_changed, timeout=1000) as captured:
        button.setChecked(False)
    assert captured.args == [DICTATION_MODE]
    assert button.toolTip() == DICTATION_MODE_HELP_TEXT

    with qtbot.assertNotEmitted(composer.mode_changed):
        composer.put_mode(CONVERSATION_MODE)
    assert button.isChecked()
    assert button.toolTip() == CONVERSATION_MODE_HELP_TEXT

    with pytest.raises(ValueError):
        composer.put_mode("x")


def test_current_mode_default_is_conversation(composer: Composer) -> None:
    assert composer.current_mode() == CONVERSATION_MODE


def test_set_mode_selects_without_emitting(qtbot: QtBot, composer: Composer) -> None:
    with qtbot.assertNotEmitted(composer.mode_changed):
        composer.put_mode(DICTATION_MODE)
    assert composer.current_mode() == DICTATION_MODE


def test_changing_mode_to_manual_emits_changed_mode(qtbot: QtBot, composer: Composer) -> None:
    with qtbot.waitSignal(composer.mode_changed, timeout=1000) as captured:
        composer.mode_button.setChecked(False)
    assert captured.args == [DICTATION_MODE]


def test_set_mode_with_unknown_value_blows_up(composer: Composer) -> None:
    with pytest.raises(ValueError):
        composer.put_mode("desconocido")


def test_the_silence_button_is_focusable_and_emits_on_change(qtbot: QtBot, composer: Composer) -> None:
    assert composer.mute_button.text() == MUTE_LABEL
    assert composer.mute_button.isCheckable()
    assert not composer.muted()
    with qtbot.waitSignal(composer.silence_changed, timeout=1000) as captured:
        composer.mute_button.setChecked(True)
    assert captured.args == [True]
    assert composer.muted() is True


def test_while_main_button_listening_it_is_disabled_and_does_not_send(qtbot: QtBot, composer: Composer) -> None:
    composer.selector.setCurrentIndex(composer.selector.findData("local"))
    composer.box.setPlainText("hola")
    composer.put_state(ComposerState.IS_LISTENING)
    assert not composer.button.isEnabled()
    with qtbot.assertNotEmitted(composer.sent):
        composer._try_to_send()

    composer.finish_listening()
    assert composer.button.isEnabled()


def test_voice_widgets_have_accessible_name(composer: Composer) -> None:
    assert composer.microphone_button.accessibleName() == "Micrófono"
    assert composer.level.accessibleName() == "Nivel de voz"
    assert composer.mode_button.accessibleName() == "Modo conversación"
    assert composer.mute_button.accessibleName() == "Silencio"


def test_listening_button_label_according_to_active_turn() -> None:
    assert button_label(ComposerState.IS_LISTENING, turn_in_progress=False) == SEND_LABEL
    assert button_label(ComposerState.IS_LISTENING, turn_in_progress=True) == STOP_LABEL


def test_from_ready_listen_send_disabled(composer: Composer) -> None:
    composer.put_state(ComposerState.IS_LISTENING)
    assert composer.button.text() == SEND_LABEL
    assert not composer.button.isEnabled()


def test_from_sending_listen_stop_available_and_click_it(qtbot: QtBot, composer: Composer) -> None:
    composer.put_state(ComposerState.SENDING)
    composer.put_state(ComposerState.IS_LISTENING)
    assert composer.button.text() == STOP_LABEL
    assert composer.button.isEnabled()
    with qtbot.waitSignal(composer.stopped, timeout=1000):
        composer.button.click()


def test_terminating_while_listening_restores_ready_if_no_turn_existed(composer: Composer) -> None:
    composer.put_state(ComposerState.IS_LISTENING)
    composer.finish_listening()
    assert composer.state() is ComposerState.READY
    assert composer.button.text() == SEND_LABEL
    assert composer.button.isEnabled()


def test_terminating_while_listening_restores_by_sending_if_turn_still_exists(qtbot: QtBot, composer: Composer) -> None:
    composer.put_state(ComposerState.SENDING)
    composer.put_state(ComposerState.IS_LISTENING)
    composer.finish_listening()
    assert composer.state() is ComposerState.SENDING
    assert composer.button.text() == STOP_LABEL
    assert composer.button.isEnabled()
    with qtbot.waitSignal(composer.stopped, timeout=1000):
        composer.button.click()


def test_listen_twice_in_row_preserves_previous_original(
    composer: Composer,
) -> None:
    composer.put_state(ComposerState.SENDING)
    composer.put_state(ComposerState.IS_LISTENING)
    composer.put_state(ComposerState.IS_LISTENING)
    composer.finish_listening()
    assert composer.state() is ComposerState.SENDING


def test_if_turn_ends_while_listening_to_end_listen_does_not_resurrect_it(
    composer: Composer,
) -> None:
    composer.put_state(ComposerState.SENDING)
    composer.put_state(ComposerState.IS_LISTENING)
    composer.put_state(ComposerState.READY)
    composer.finish_listening()
    assert composer.state() is ComposerState.READY
    assert composer.button.text() == SEND_LABEL
    assert composer.button.isEnabled()


def test_terminating_without_being_listening_does_nothing(composer: Composer) -> None:
    composer.put_state(ComposerState.SENDING)
    composer.finish_listening()
    assert composer.state() is ComposerState.SENDING
    assert composer.button.text() == STOP_LABEL
    assert composer.button.isEnabled()


def test_stop_listening_sets_level_to_zero(composer: Composer) -> None:
    composer.put_state(ComposerState.IS_LISTENING)
    composer.put_level(0.9)
    assert composer.level.value() == 90
    composer.finish_listening()
    assert composer.level.value() == 0


def test_set_mode_respects_a_signal_lock_already_set_from_outside(
    composer: Composer,
) -> None:
    composer.mode_button.blockSignals(True)
    try:
        composer.put_mode(DICTATION_MODE)
        assert composer.mode_button.signalsBlocked()
    finally:
        composer.mode_button.blockSignals(False)


def test_current_mode_follows_button(composer: Composer) -> None:
    composer.mode_button.setChecked(False)
    assert composer.current_mode() == DICTATION_MODE
    composer.mode_button.setChecked(True)
    assert composer.current_mode() == CONVERSATION_MODE


def test_silence_button_has_tooltip(composer: Composer) -> None:
    assert composer.mute_button.toolTip() == "Silenciar la lectura en voz alta"


def test_the_controls_row_is_inside_the_box(composer: Composer) -> None:
    column = composer.layout()
    assert column is not None
    assert column.count() == 2
    assert column.itemAt(0).widget() is composer.box
    row = column.itemAt(1).layout()
    assert isinstance(row, QHBoxLayout)
    widgets = [row.itemAt(i).widget() for i in range(row.count())]
    assert [w for w in widgets if w is not None] == [
        composer.provider_chip,
        composer.think_button,
        composer.level,
        composer.mode_button,
        composer.mute_button,
        composer.microphone_button,
        composer.button,
    ]


def test_disable_microphone_while_pressed_releases_it_alone(qtbot: QtBot, composer: Composer) -> None:
    composer.put_voice_available(True)
    with qtbot.waitSignal(composer.listening_started, timeout=1000):
        qtbot.mousePress(composer.microphone_button, Qt.MouseButton.LeftButton)
    assert composer.microphone_button.isDown()

    with qtbot.waitSignal(composer.listening_finished, timeout=1000):
        composer.put_voice_available(False, "x")
    assert not composer.microphone_button.isDown()

    with qtbot.assertNotEmitted(composer.listening_finished):
        qtbot.mouseRelease(composer.microphone_button, Qt.MouseButton.LeftButton)


def test_disable_whole_window_while_microphone_pressed_releases_it_too(qtbot: QtBot, composer: Composer) -> None:
    composer.put_voice_available(True)
    with qtbot.waitSignal(composer.listening_started, timeout=1000):
        qtbot.mousePress(composer.microphone_button, Qt.MouseButton.LeftButton)
    assert composer.microphone_button.isDown()

    with qtbot.waitSignal(composer.listening_finished, timeout=1000):
        composer.setEnabled(False)
    assert not composer.microphone_button.isDown()
    composer.setEnabled(True)


def test_an_end_of_turn_while_listening_does_not_step_on_the_visible(qtbot: QtBot, composer: Composer) -> None:
    composer.show()
    composer.put_state(ComposerState.SENDING)
    composer.put_state(ComposerState.IS_LISTENING)

    composer.put_state(ComposerState.READY)

    assert composer.state() is ComposerState.IS_LISTENING
    assert composer.level.isVisible()
    assert composer.button.text() == SEND_LABEL
    assert not composer.button.isEnabled()

    composer.finish_listening()

    assert composer.state() is ComposerState.READY
    assert not composer.level.isVisible()
    assert composer.button.text() == SEND_LABEL
    assert composer.button.isEnabled()


def test_start_turn_while_listening_does_not_step_on_visible(
    composer: Composer,
) -> None:
    composer.put_state(ComposerState.IS_LISTENING)

    composer.put_state(ComposerState.SENDING)

    assert composer.state() is ComposerState.IS_LISTENING
    assert composer.button.text() == STOP_LABEL
    assert composer.button.isEnabled()
    composer.finish_listening()
    assert composer.state() is ComposerState.SENDING
    assert composer.button.text() == STOP_LABEL


def test_think_button_is_off_unmarked_and_warns_of_cost(
    composer: Composer,
) -> None:
    assert isinstance(composer.think_button, QToolButton)
    assert composer.think_button.isCheckable()
    assert composer.think_button.text() == THINK_LABEL == "Pensar"
    assert composer.think_button.accessibleName() == THINK_NAME
    assert THINK_NAME == "Pensar antes de responder"
    assert not composer.think_button.isEnabled()
    assert not composer.think_button.isChecked()
    assert composer.think_button.toolTip() == THINK_HELP_TEXT
    assert THINK_HELP_TEXT == "Piensa antes de responder: tarda más"
    assert composer.think() is False


def test_available_enables_it_with_cost_help(composer: Composer) -> None:
    composer.put_reasoning_available(True, "")
    assert composer.think_button.isEnabled()
    assert composer.think_button.toolTip() == "Piensa antes de responder: tarda más"


def test_not_available_disables_it_with_the_reason_and_the_cost(composer: Composer) -> None:
    composer.put_reasoning_available(True, "")
    composer.put_reasoning_available(False, "Este modelo no sabe pensar")
    assert not composer.think_button.isEnabled()
    assert composer.think_button.toolTip() == ("Este modelo no sabe pensar\nPiensa antes de responder: tarda más")


def test_not_available_without_reason_leaves_only_help_without_empty_line(
    composer: Composer,
) -> None:
    composer.put_reasoning_available(True, "")
    composer.put_reasoning_available(False, "")
    assert not composer.think_button.isEnabled()
    assert composer.think_button.toolTip() == THINK_HELP_TEXT


@pytest.mark.parametrize(
    ("available", "marking", "expected"),
    [(True, True, True), (True, False, False), (False, True, False), (False, False, False)],
)
def test_reason_only_if_available_and_marked(
    composer: Composer, available: bool, marking: bool, expected: bool
) -> None:
    composer.put_reasoning_available(True, "")
    composer.think_button.setChecked(marking)
    composer.put_reasoning_available(available, "" if available else "x")
    assert composer.think_button.isChecked() is marking
    assert composer.think() is expected


def test_losing_availability_keeps_it_marked_and_recovers_it_upon_return(
    composer: Composer,
) -> None:
    composer.put_reasoning_available(True, "")
    composer.think_button.setChecked(True)
    assert composer.think() is True

    composer.put_reasoning_available(False, "Este modelo no sabe pensar")
    assert composer.think() is False
    assert composer.think_button.isChecked()

    composer.put_reasoning_available(True, "")
    assert composer.think() is True


def test_while_response_arrives_it_locks_like_selector(composer: Composer) -> None:
    composer.put_reasoning_available(True, "")
    composer.put_state(ComposerState.SENDING)
    assert not composer.think_button.isEnabled()
    assert not composer.selector.isEnabled()

    composer.put_state(ComposerState.READY)
    assert composer.think_button.isEnabled()


def test_an_availability_that_arrives_during_a_full_turn_does_not_enable_it(
    composer: Composer,
) -> None:
    composer.put_state(ComposerState.SENDING)
    composer.put_reasoning_available(True, "")
    assert not composer.think_button.isEnabled()

    composer.put_state(ComposerState.READY)
    assert composer.think_button.isEnabled()


def test_no_availability_returning_ready_does_not_enable_it(composer: Composer) -> None:
    composer.put_state(ComposerState.SENDING)
    composer.put_state(ComposerState.READY)
    assert not composer.think_button.isEnabled()


def test_while_listening_it_also_blocks(composer: Composer) -> None:
    composer.put_reasoning_available(True, "")
    composer.put_state(ComposerState.IS_LISTENING)
    assert not composer.think_button.isEnabled()
    composer.finish_listening()
    assert composer.think_button.isEnabled()


def test_changing_selector_to_manual_emits_changed_provider(qtbot: QtBot, composer: Composer) -> None:
    with qtbot.waitSignal(composer.provider_changed, timeout=1000):
        composer.selector.setCurrentIndex(composer.selector.findData("local"))


def test_filling_the_selector_does_not_emit_changed_provider(qtbot: QtBot, composer: Composer) -> None:
    composer.selector.setCurrentIndex(composer.selector.findData("local"))
    with qtbot.assertNotEmitted(composer.provider_changed):
        composer.put_providers([("otro", False)])
    assert composer.current_provider() is None, "falla cerrado, como siempre"


def test_filling_the_selector_respects_a_signal_lock_already_set(
    composer: Composer,
) -> None:
    composer.selector.blockSignals(True)
    composer.put_providers([("otro", False)])
    assert composer.selector.signalsBlocked()


def test_if_fill_blows_up_selector_does_not_stay_muted(qtbot: QtBot, composer: Composer) -> None:
    with pytest.raises(ValueError):
        composer.put_providers([("roto",)])  # type: ignore[list-item]

    assert not composer.selector.signalsBlocked()
    composer.put_providers([("local", False), ("otro", False)])
    with qtbot.waitSignal(composer.provider_changed, timeout=1000):
        composer.selector.setCurrentIndex(composer.selector.findData("otro"))


def test_object_names_are_those_named_by_stylesheet(composer: Composer) -> None:
    assert isinstance(composer, QFrame)
    assert composer.objectName() == "composer"
    assert composer.box.objectName() == "box"
    assert composer.provider_chip.objectName() == "providerChip"
    assert composer.think_button.objectName() == "think"
    assert composer.button.objectName() == "send"
    assert composer.level.objectName() == "level"


def _high_with_lines(composer: Composer, lines: int) -> int:
    composer.box.setPlainText("\n".join(f"línea {i}" for i in range(lines)))
    return composer.box.height()


def test_the_box_grows_from_one_line_to_eight_and_then_shifts(composer: Composer) -> None:
    composer.resize(700, 200)
    composer.show()
    box = composer.box
    always_no = Qt.ScrollBarPolicy.ScrollBarAlwaysOff

    one = _high_with_lines(composer, 1)
    assert box.verticalScrollBarPolicy() == always_no
    three = _high_with_lines(composer, 3)
    eight = _high_with_lines(composer, LINES_LIMIT)
    assert box.verticalScrollBarPolicy() == always_no
    assert box.verticalScrollBar().maximum() == 0
    twenty = _high_with_lines(composer, 20)

    assert one < three < eight
    assert twenty == eight
    assert box.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAsNeeded
    assert box.verticalScrollBar().maximum() > 0

    assert _high_with_lines(composer, 1) == one, "al vaciarse vuelve a una linea"
    assert box.verticalScrollBarPolicy() == always_no


def test_a_long_paragraph_split_into_multiple_lines(composer: Composer) -> None:
    composer.resize(700, 200)
    composer.show()
    one = _high_with_lines(composer, 1)

    composer.box.setPlainText("palabra " * 40)

    assert composer.box.document().blockCount() == 1
    assert composer.box.height() > one


def _layouted_blocks(composer: Composer) -> int:
    how_many = 0
    block = composer.box.document().begin()
    while block.isValid():
        if block.layout().lineCount() > 0:
            how_many += 1
        block = block.next()
    return how_many


def test_paste_many_long_paragraphs_only_measures_fit(composer: Composer) -> None:
    composer.resize(700, 200)
    composer.show()
    eight = _high_with_lines(composer, 20)

    composer.box.setPlainText("\n".join(["palabra " * 60] * 200))

    assert _layouted_blocks(composer) <= LINES_LIMIT + 2
    assert composer.box.height() == eight


def test_line_break_exits_document_and_not_from_widget_source(
    composer: Composer,
) -> None:
    composer.resize(700, 400)
    composer.show()
    box = composer.box
    greater = QFont(box.font())
    greater.setPointSizeF(box.font().pointSizeF() * 2)
    box.document().setDefaultFont(greater)

    _high_with_lines(composer, LINES_LIMIT)

    assert box.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    assert box.verticalScrollBar().maximum() == 0


def test_the_help_text_fits_in_one_line_and_the_tooltip_says_it_whole(
    composer: Composer,
) -> None:
    composer.resize(composer.minimumSizeHint().width(), 200)
    composer.show()
    box = composer.box
    margin = box.document().documentMargin()

    assert box.placeholderText() == BOX_PLACEHOLDER_TEXT
    width = box.viewport().fontMetrics().horizontalAdvance(box.placeholderText())
    assert width + margin <= box.viewport().width()
    assert box.toolTip() == BOX_HELP_TEXT
    assert "Shift+Enter" in BOX_HELP_TEXT


def test_the_focus_of_the_box_marks_the_composer(composer: Composer) -> None:
    assert composer.property("foco") is False

    QApplication.sendEvent(composer.box, QFocusEvent(QEvent.Type.FocusIn))
    assert composer.property("foco") is True

    QApplication.sendEvent(
        composer.box,
        QFocusEvent(QEvent.Type.FocusOut, Qt.FocusReason.PopupFocusReason),
    )
    assert composer.property("foco") is True

    QApplication.sendEvent(composer.box, QFocusEvent(QEvent.Type.FocusOut))
    assert composer.property("foco") is False


def _image(button: QToolButton) -> QImage:
    return button.icon().pixmap(QSize(16, 16), QIcon.Mode.Normal, QIcon.State.Off).toImage()


def test_send_and_stop_change_the_property_the_icon_and_the_name(composer: Composer) -> None:
    button = composer.button
    assert button.property("estado") == "enviar"
    assert button.text() == button.toolTip() == button.accessibleName() == SEND_LABEL
    arrow = _image(button)

    composer.put_state(ComposerState.SENDING)
    assert button.property("estado") == "parar"
    assert button.text() == button.toolTip() == button.accessibleName() == "Parar"
    assert _image(button) != arrow

    composer.put_state(ComposerState.READY)
    assert button.property("estado") == "enviar"
    assert button.text() == button.toolTip() == button.accessibleName() == "Enviar"
    assert _image(button) == arrow

    composer.put_state(ComposerState.SENDING)
    composer.put_state(ComposerState.IS_LISTENING)
    assert button.property("estado") == "parar"
    assert button.text() == button.toolTip() == button.accessibleName() == "Parar"


def test_switch_to_stop_renders_icon_once_with_stop_color(
    qtbot: QtBot, composer: Composer, monkeypatch: pytest.MonkeyPatch
) -> None:
    composer.setStyleSheet(
        "QToolButton#send { qproperty-iconColor: #00ff00; }"
        'QToolButton#send[estado="parar"] { qproperty-iconColor: #ff0000; }'
    )
    composer.ensurePolished()
    composer.button.ensurePolished()
    qtbot.wait(20)
    paintings: list[QIcon] = []
    put = composer.button.setIcon

    def spy(icon: QIcon) -> None:
        paintings.append(icon)
        put(icon)

    monkeypatch.setattr(composer.button, "setIcon", spy)

    composer.put_state(ComposerState.SENDING)
    qtbot.wait(20)

    assert len(paintings) == 1
    center = composer.button.icon().pixmap(QSize(16, 16)).toImage().pixelColor(8, 8)
    assert center == QColor("#ff0000")


def _actions(composer: Composer) -> list[QAction]:
    menu = composer.provider_chip.menu()
    assert menu is not None
    return menu.actions()


def _marked_items(composer: Composer) -> list[bool]:
    return [action.isChecked() for action in _actions(composer)]


def _tooltip_read(button: QToolButton) -> str:
    return QTextDocumentFragment.fromHtml(button.toolTip()).toPlainText()


def test_chip_is_combo_hidden_view(composer: Composer) -> None:
    chip = composer.provider_chip
    assert isinstance(chip, IconButton)
    assert chip.popupMode() == QToolButton.ToolButtonPopupMode.InstantPopup
    assert chip.maximumWidth() == MAX_CHIP_WIDTH
    assert not composer.selector.isVisibleTo(composer)

    labels = [composer.selector.itemText(i) for i in range(composer.selector.count())]
    assert [action.text() for action in _actions(composer)] == labels
    assert labels == ["auto · reglas", "local", "anthropic · remoto"]
    assert _marked_items(composer) == [True, False, False]
    assert chip.text() == "auto · reglas"
    assert _tooltip_read(chip) == "auto · reglas"
    assert chip.accessibleName() == "Proveedor: auto · reglas"
    assert chip.accessibleDescription() == "auto · reglas"


def test_choose_in_chip_menu_chooses_in_combo(composer: Composer) -> None:
    seen: list[str] = []
    composer.provider_changed.connect(lambda: seen.append(composer.provider_chip.accessibleName()))

    _actions(composer)[2].trigger()

    assert composer.current_provider() == "anthropic"
    assert seen == ["Proveedor: anthropic · remoto"]
    assert composer.provider_chip.text() == "anthropic · remoto"
    assert _tooltip_read(composer.provider_chip) == "anthropic · remoto"
    assert _marked_items(composer) == [False, False, True]


def test_choose_in_combo_also_repaints_chip(composer: Composer) -> None:
    composer.selector.setCurrentIndex(composer.selector.findData("local"))

    assert composer.provider_chip.text() == "local"
    assert _marked_items(composer) == [False, True, False]

    composer.selector.setCurrentIndex(-1)

    assert composer.provider_chip.text() == NO_PROVIDER_TEXT
    assert _marked_items(composer) == [False, False, False]


def test_filling_again_does_not_emit_and_the_chip_keeps_the_chosen_one(qtbot: QtBot, composer: Composer) -> None:
    _actions(composer)[2].trigger()

    with qtbot.assertNotEmitted(composer.provider_changed):
        composer.put_providers([("local", False), ("anthropic", True), ("openai", True)])

    assert composer.provider_chip.text() == "anthropic · remoto"
    assert [action.text() for action in _actions(composer)] == [
        "auto · reglas",
        "local",
        "anthropic · remoto",
        "openai · remoto",
    ]
    assert _marked_items(composer) == [False, False, True, False]

    how_many = len(composer.findChildren(QAction))
    composer.put_providers([("local", False), ("anthropic", True), ("openai", True)])
    assert len(composer.findChildren(QAction)) == how_many


def test_if_chosen_disappears_chip_says_without_provider(composer: Composer) -> None:
    _actions(composer)[2].trigger()

    composer.put_providers([("local", False)])

    assert composer.current_provider() is None
    assert composer.provider_chip.text() == NO_PROVIDER_TEXT == "Sin proveedor"
    assert composer.provider_chip.accessibleName() == "Proveedor: Sin proveedor"
    assert _marked_items(composer) == [False, False]


def test_an_ampersand_from_the_provider_literally_appears_in_the_chip_and_in_the_menu(
    composer: Composer,
) -> None:
    composer.put_providers([("i&d", False)])
    composer.selector.setCurrentIndex(composer.selector.findData("i&d"))

    assert composer.selector.itemText(1) == "i&d"
    assert composer.provider_chip.text() == "i&&d"
    assert _actions(composer)[1].text() == "i&&d"
    assert _tooltip_read(composer.provider_chip) == "i&d"
    assert composer.provider_chip.accessibleName() == "Proveedor: i&d"


def test_an_id_with_labels_exits_literally_in_the_chip_tooltip(composer: Composer) -> None:
    rare = '<img src="//host/r/x.png"><b>x</b>'
    composer.put_providers([(rare, False)])
    composer.selector.setCurrentIndex(composer.selector.findData(rare))

    assert _tooltip_read(composer.provider_chip) == rare
    assert composer.provider_chip.accessibleDescription() == rare
    assert composer.provider_chip.accessibleName() == f"Proveedor: {rare}"


def test_during_the_turn_chip_and_think_are_disabled(composer: Composer) -> None:
    composer.put_reasoning_available(True, "")

    composer.put_state(ComposerState.SENDING)
    assert not composer.provider_chip.isEnabled()
    assert not composer.think_button.isEnabled()
    assert not composer.selector.isEnabled()

    composer.put_state(ComposerState.READY)
    assert composer.provider_chip.isEnabled()
    assert composer.think_button.isEnabled()

    composer.put_state(ComposerState.IS_LISTENING)
    assert not composer.provider_chip.isEnabled()
    composer.finish_listening()
    assert composer.provider_chip.isEnabled()


@pytest.mark.parametrize(
    ("states", "for_"),
    [
        ([], False),
        ([ComposerState.SENDING], True),
        ([ComposerState.SENDING, ComposerState.IS_LISTENING], True),
        ([ComposerState.IS_LISTENING], False),
        (
            [ComposerState.SENDING, ComposerState.IS_LISTENING, ComposerState.READY],
            False,
        ),
    ],
    ids=["listo", "enviando", "barge-in", "escuchando-en-reposo", "turno-ya-acabado"],
)
def test_stop_if_there_is_a_turn_only_for_a_current_turn(
    composer: Composer, states: list[ComposerState], for_: bool
) -> None:
    for state in states:
        composer.put_state(state)
    emitted: list[None] = []
    composer.stopped.connect(lambda: emitted.append(None))

    assert composer.halt_if_turn() is for_
    assert len(emitted) == (1 if for_ else 0)


def test_the_level_bar_goes_inside_the_composer(composer: Composer) -> None:
    assert composer.level.parentWidget() is composer
    assert composer.level.maximumWidth() == LEVEL_WIDTH


def test_the_tab_moves_from_box_to_row_in_order(qtbot: QtBot) -> None:
    window = QWidget()
    qtbot.addWidget(window)
    layer = QVBoxLayout(window)
    composer = Composer()
    layer.addWidget(composer)
    behind = QLineEdit()
    layer.addWidget(behind)
    with_tab = (Qt.FocusPolicy.TabFocus, Qt.FocusPolicy.StrongFocus, Qt.FocusPolicy.WheelFocus)
    expected_ones: list[QWidget] = [
        composer.provider_chip,
        composer.think_button,
        composer.mode_button,
        composer.mute_button,
        composer.microphone_button,
        composer.button,
        behind,
    ]

    seen: list[QWidget] = []
    current = composer.box.nextInFocusChain()
    while current is not composer.box and len(seen) < len(expected_ones):
        if current.focusPolicy() in with_tab:
            seen.append(current)
        current = current.nextInFocusChain()

    assert seen == expected_ones


def test_public_signals_are_the_seven_always() -> None:
    own_items = {name for name, value in vars(Composer).items() if isinstance(value, Signal)}
    assert own_items == {
        "sent",
        "stopped",
        "listening_started",
        "listening_finished",
        "mode_changed",
        "silence_changed",
        "provider_changed",
    }
