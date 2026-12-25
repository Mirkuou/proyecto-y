from collections.abc import Iterator

import pytest
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QWidget
from pytestqt.qtbot import QtBot

from proyecto_y.app.theme_properties import (
    COLOR,
    KINDS,
    TEXT,
    WHOLE,
    color_property,
    drain_invalid,
    integer_property,
    invalid_items,
    text_property,
)


class Sample(QWidget):
    testBackground = color_property("testBackground")
    testWidth = integer_property("testWidth", 100, 2000)
    testStyle = text_property("testStyle", lambda t: t in {"a", "b"})

    def __init__(self) -> None:
        self._theme: dict[str, object] = {
            "testBackground": QColor("#ffffff"),
            "testWidth": 760,
            "testStyle": "a",
        }
        super().__init__()
        self.changes: list[str] = []

    def _theme_changed(self, name: str) -> None:
        self.changes.append(name)


TEST_TYPES = {n: KINDS.pop(n) for n in ("testBackground", "testWidth", "testStyle")}


@pytest.fixture(autouse=True)
def _without_previous_invalids() -> Iterator[None]:
    drain_invalid()
    yield
    drain_invalid()


@pytest.fixture
def sample(qtbot: QtBot) -> Sample:
    widget = Sample()
    qtbot.addWidget(widget)
    return widget


@pytest.fixture
def intact_types() -> Iterator[None]:
    copy = dict(KINDS)
    yield
    KINDS.clear()
    KINDS.update(copy)


def test_a_valid_color_changes_the_value_and_notifies_once(sample: Sample) -> None:
    sample.setProperty("testBackground", QColor("#123456"))

    assert sample.property("testBackground") == QColor("#123456")
    assert sample.changes == ["testBackground"]


def test_the_same_color_again_does_not_notify(sample: Sample) -> None:
    sample.setProperty("testBackground", QColor("#123456"))
    sample.setProperty("testBackground", QColor("#123456"))

    assert sample.changes == ["testBackground"]


def test_starting_value_again_does_not_notify(sample: Sample) -> None:
    sample.setProperty("testBackground", QColor("#ffffff"))

    assert sample.changes == []


def test_an_invalid_color_is_discarded_and_logged(sample: Sample) -> None:
    sample.setProperty("testBackground", QColor())

    assert sample.property("testBackground") == QColor("#ffffff")
    assert sample.changes == []
    assert invalid_items() == [
        "Sample: qproperty-testBackground no admite un color inválido; se conserva el valor anterior."
    ]


def test_the_same_invalid_is_recorded_only_once(sample: Sample) -> None:
    sample.setProperty("testBackground", QColor())
    sample.setProperty("testBackground", QColor())
    sample.setProperty("testWidth", 50)
    sample.setProperty("testWidth", 50)

    assert len(invalid_items()) == 2


def test_clearing_invalid_removes_them(sample: Sample) -> None:
    sample.setProperty("testBackground", QColor())

    drain_invalid()

    assert invalid_items() == []


def test_invalid_returns_a_copy(sample: Sample) -> None:
    sample.setProperty("testBackground", QColor())

    invalid_items().clear()

    assert len(invalid_items()) == 1


def test_a_bad_color_in_the_widget_qss_is_discarded_and_logged(sample: Sample) -> None:
    sample.setStyleSheet("Sample { qproperty-testBackground: nocolor; }")
    sample.ensurePolished()

    assert sample.property("testBackground") == QColor("#ffffff")
    assert sample.changes == []
    assert any("testBackground" in line for line in invalid_items())


def test_a_good_color_in_the_widget_qss_reaches_the_setter(sample: Sample) -> None:
    sample.setStyleSheet("Sample { qproperty-testBackground: #123456; }")
    sample.ensurePolished()

    assert sample.property("testBackground") == QColor("#123456")
    assert sample.changes == ["testBackground"]
    assert invalid_items() == []


def test_a_color_with_alpha_is_valid_and_preserves_alpha(sample: Sample) -> None:
    sample.setStyleSheet("Sample { qproperty-testBackground: rgba(255, 0, 0, 40); }")
    sample.ensurePolished()

    color = sample.property("testBackground")
    assert color.alpha() == 40
    assert (color.red(), color.green(), color.blue()) == (255, 0, 0)
    assert invalid_items() == []


@pytest.mark.parametrize("outside", [50, 99, 2001, 5000])
def test_an_out_of_range_integer_is_discarded_and_recorded(sample: Sample, outside: int) -> None:
    sample.setProperty("testWidth", outside)

    assert sample.property("testWidth") == 760
    assert sample.changes == []
    assert invalid_items() == [f"Sample: qproperty-testWidth no admite «{outside}»; se conserva el valor anterior."]


@pytest.mark.parametrize("border", [100, 2000])
def test_range_edges_are_valid(sample: Sample, border: int) -> None:
    sample.setProperty("testWidth", border)

    assert sample.property("testWidth") == border
    assert sample.changes == ["testWidth"]
    assert invalid_items() == []


def test_text_failing_validation_is_discarded_and_logged(sample: Sample) -> None:
    sample.setProperty("testStyle", "c")

    assert sample.property("testStyle") == "a"
    assert sample.changes == []
    annotated_ones = invalid_items()
    assert len(annotated_ones) == 1
    assert "testStyle" in annotated_ones[0]


def test_valid_text_with_spaces_is_saved_trimmed(sample: Sample) -> None:
    sample.setProperty("testStyle", "  b ")

    assert sample.property("testStyle") == "b"
    assert sample.changes == ["testStyle"]
    assert invalid_items() == []


def test_each_property_stays_in_types_with_its_class() -> None:
    assert TEST_TYPES["testBackground"].category == COLOR
    assert TEST_TYPES["testWidth"].category == WHOLE
    assert TEST_TYPES["testStyle"].category == TEXT


def test_test_properties_remain_off_the_whitelist() -> None:
    assert not {"testBackground", "testWidth", "testStyle"} & KINDS.keys()


@pytest.mark.parametrize(
    "text",
    [
        "#abc",
        "#80ff0000",
        "transparent",
        "rgba(1, 2, 3, 40)",
        "hsl(120, 50%, 50%)",
        "palette(highlight)",
    ],
)
def test_accepts_one_color_accepts_whats_qt_reads(text: str) -> None:
    assert TEST_TYPES["testBackground"].supports(text)


def test_accepts_one_color_rejects_non_color_name() -> None:
    assert not TEST_TYPES["testBackground"].supports("nocolor")


@pytest.mark.parametrize(
    ("text", "is_valid"),
    [
        ("100", True),
        ("2000", True),
        ("99", False),
        ("2001", False),
        ("ancho", False),
        ("+500", True),
        ("1_000", False),
        ("\u0661\u0660\u0660\u0660", False),
        ("\uff15\uff10\uff10", False),
        ("500.7", False),
    ],
)
def test_accepts_integer_says_same_as_setter(text: str, is_valid: bool) -> None:
    assert TEST_TYPES["testWidth"].supports(text) is is_valid


@pytest.mark.parametrize(("text", "is_valid"), [(" a ", True), ("c", False)])
def test_admits_text_says_same_as_setter(text: str, is_valid: bool) -> None:
    assert TEST_TYPES["testStyle"].supports(text) is is_valid


def test_a_property_on_an_attribute_with_another_name_raises_typeerror(
    intact_types: None,
) -> None:
    with pytest.raises(TypeError, match="fondoMal"):

        class _Bad(QWidget):
            background = color_property("fondoMal")

    assert "fondoMal" not in KINDS


def test_the_same_name_with_a_different_class_raises_typeerror(intact_types: None) -> None:
    class _First(QWidget):
        conflictX = color_property("conflictX")

    with pytest.raises(TypeError, match="conflictX"):

        class _Second(QWidget):
            conflictX = integer_property("conflictX", 0, 10)

    assert KINDS["conflictX"].category == COLOR


def test_the_same_name_with_the_same_rule_value(intact_types: None) -> None:
    class _One(QWidget):
        sharedX = color_property("sharedX")

    class _Other(QWidget):
        sharedX = color_property("sharedX")

    assert KINDS["sharedX"].category == COLOR


def test_the_same_integer_with_a_different_range_raises_typeerror(intact_types: None) -> None:
    class _Width(QWidget):
        rangeX = integer_property("rangeX", 100, 200)

    with pytest.raises(TypeError, match="rangeX"):

        class _Narrow(QWidget):
            rangeX = integer_property("rangeX", 0, 10)

    assert KINDS["rangeX"].supports("150")
    assert not KINDS["rangeX"].supports("5")


def test_the_same_integer_with_the_same_range_is_valid(intact_types: None) -> None:
    class _One(QWidget):
        sameRangeX = integer_property("sameRangeX", 0, 10)

    class _Other(QWidget):
        sameRangeX = integer_property("sameRangeX", 0, 10)

    assert KINDS["sameRangeX"].supports("5")


def test_the_same_text_with_a_different_rule_raises_typeerror(intact_types: None) -> None:
    class _One(QWidget):
        ruleX = text_property("ruleX", lambda t: t == "a")

    with pytest.raises(TypeError, match="ruleX"):

        class _Other(QWidget):
            ruleX = text_property("ruleX", lambda t: t == "b")


def test_the_same_text_with_the_same_rule_value(intact_types: None) -> None:
    def valid(text: str) -> bool:
        return text == "a"

    class _One(QWidget):
        sameRuleX = text_property("sameRuleX", valid)

    class _Other(QWidget):
        sameRuleX = text_property("sameRuleX", valid)

    assert KINDS["sameRuleX"].supports(" a ")
