from proyecto_y.boundary.config import Rule
from proyecto_y.boundary.rules import route

LONG = Rule(name="revisiones", if_contains=("revisa este codigo", "code review"), provider="anthropic")
TRANSLATE = Rule(name="traducciones", if_contains=("traduce",), provider="openai")
TRANSLATE_V2 = Rule(name="traducciones bis", if_contains=("traduce",), provider="openai")


def test_without_rules_it_goes_local() -> None:
    result = route("hola", ())
    assert result.provider is None
    assert result.trigger == "auto"
    assert result.ties == ()


def test_a_matching_rule_wins_and_is_named() -> None:
    result = route("oye, revisa este codigo un momento", (LONG, TRANSLATE))
    assert result.provider == "anthropic"
    assert result.trigger == "regla:revisiones"


def test_matches_any_of_the_needles_and_without_uppercase() -> None:
    assert route("hazme un CODE REVIEW", (LONG,)).provider == "anthropic"
    needle_in_caps = Rule(name="revisiones-cap", if_contains=("Code Review",), provider="anthropic")
    assert route("hazme un code review", (needle_in_caps,)).provider == "anthropic"


def test_the_first_declared_wins_and_a_different_destination_is_a_draw() -> None:
    result = route("traduce y revisa este codigo", (LONG, TRANSLATE))
    assert result.provider == "anthropic"
    assert result.ties == ("traducciones",)


def test_ties_are_listed_in_declaration_order() -> None:
    a = Rule(name="A", if_contains=("x",), provider="p1")
    b = Rule(name="B", if_contains=("x",), provider="p2")
    c = Rule(name="C", if_contains=("x",), provider="p3")
    result = route("x", (a, b, c))
    assert result.provider == "p1"
    assert result.ties == ("B", "C")


def test_two_rules_to_same_destination_are_not_a_tie() -> None:
    result = route("traduce esto", (TRANSLATE, TRANSLATE_V2))
    assert result.provider == "openai"
    assert result.ties == ()


def test_no_match_is_auto() -> None:
    assert route("cuentame un chiste", (LONG, TRANSLATE)).provider is None
