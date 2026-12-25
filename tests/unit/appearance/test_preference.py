import os
from pathlib import Path

import pytest

from proyecto_y.appearance import DEFAULT_THEME, Mode, Preference, preference
from proyecto_y.config.toml_io import read_toml

THEMES = {"sobrio", "alto-contraste"}


def test_without_file_default_and_no_notice() -> None:
    assert preference.interpret(None, {"sobrio"}) == (
        Preference("sobrio", Mode.SYSTEM),
        [],
    )


def test_the_default_is_sober_and_system() -> None:
    assert DEFAULT_THEME == "sobrio"
    assert Preference() == Preference("sobrio", Mode.SYSTEM)


def test_well_written_is_taken_as_is() -> None:
    data = {"tema": "alto-contraste", "modo": "oscuro"}

    assert preference.interpret(data, THEMES) == (
        Preference("alto-contraste", Mode.DARK),
        [],
    )


def test_the_missing_keys_use_the_default_value() -> None:
    assert preference.interpret({}, {"sobrio"}) == (Preference(), [])


def test_the_default_never_gives_a_contradictory_notice() -> None:
    assert preference.interpret({}, set()) == (Preference(), [])
    assert preference.interpret({"tema": "sobrio", "modo": "oscuro"}, {"mio"}) == (
        Preference("sobrio", Mode.DARK),
        [],
    )


@pytest.mark.parametrize(
    ("raw_value", "mode"),
    [("sistema", Mode.SYSTEM), ("claro", Mode.LIGHT), ("oscuro", Mode.DARK)],
)
def test_the_three_modes_are_valid(raw_value: str, mode: Mode) -> None:
    assert preference.interpret({"tema": "sobrio", "modo": raw_value}, THEMES) == (
        Preference("sobrio", mode),
        [],
    )


@pytest.mark.parametrize("theme", ["borrado", 3, ["sobrio"]], ids=["borrado", "numero", "lista"])
def test_a_nonexistent_theme_returns_to_sober_and_system_with_notice(theme: object) -> None:
    prefe, notices = preference.interpret(
        {"tema": theme, "modo": "claro"}, THEMES, origin="D:/perfil/datos/interfaz.toml"
    )

    assert prefe == Preference("sobrio", Mode.SYSTEM)
    [notice] = notices
    assert f"«{theme}»" in notice
    assert "D:/perfil/datos/interfaz.toml" in notice
    assert "sobrio" in notice


@pytest.mark.parametrize("mode", ["gris", 3, ["claro"]], ids=["gris", "numero", "lista"])
def test_nonexistent_mode_reverts_to_system_and_preserves_theme(mode: object) -> None:
    prefe, notices = preference.interpret(
        {"tema": "alto-contraste", "modo": mode}, THEMES, origin="C:/datos/interfaz.toml"
    )

    assert prefe == Preference("alto-contraste", Mode.SYSTEM)
    [notice] = notices
    assert f"«{mode}»" in notice
    assert "C:/datos/interfaz.toml" in notice


def test_bad_theme_and_mode_warn_about_both() -> None:
    prefe, notices = preference.interpret({"tema": "borrado", "modo": "gris"}, THEMES)

    assert prefe == Preference()
    assert len(notices) == 2
    assert any("«borrado»" in notice for notice in notices)
    assert any("«gris»" in notice for notice in notices)


def test_unreadable_defaults_to_with_reason() -> None:
    prefe, notices = preference.unreadable("No se puede leer x")

    assert prefe == Preference()
    assert notices == ["No se puede leer x. Se usa «sobrio» y la apariencia del sistema."]


def test_unreadable_does_not_double_down_on_a_reason_that_already_explains_it() -> None:
    _prefe, notices = preference.unreadable("x.toml no es TOML valido: algo. El fichero debe estar en UTF-8. ")

    assert notices == [
        "x.toml no es TOML valido: algo. El fichero debe estar en UTF-8. Se usa «sobrio» y la apariencia del sistema."
    ]
    assert ".." not in notices[0]


@pytest.mark.parametrize(
    "theme",
    [
        "sobrio",
        'con "comillas"',
        "con \\ barra",
        "con tildes: áéíóú ñ",
        "con\ttabulador",
        "con \x7f borrar",
        "con\nsalto",
        "con \x01 control",
    ],
)
@pytest.mark.parametrize("mode", list(Mode))
def test_write_and_read_is_round_trip(tmp_path: Path, theme: str, mode: Mode) -> None:
    path = tmp_path / "interfaz.toml"
    saved = Preference(theme, mode)

    preference.write(path, saved)

    assert preference.interpret(read_toml(path), {theme}) == (saved, [])
    raw_value = path.read_bytes()
    assert b"\r" not in raw_value
    raw_value.decode("utf-8")


def test_the_file_is_the_expected_toml(tmp_path: Path) -> None:
    path = tmp_path / "interfaz.toml"

    preference.write(path, Preference("sobrio", Mode.SYSTEM))

    assert path.read_bytes() == b'tema = "sobrio"\nmodo = "sistema"\n'


def test_write_is_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "interfaz.toml"
    preference.write(path, Preference("alto-contraste", Mode.DARK))
    before = path.read_bytes()
    changes: list[tuple[Path, Path]] = []

    def bursts(origin: str, destination: Path) -> None:
        changes.append((Path(origin), Path(destination)))
        raise OSError("disco lleno")

    monkeypatch.setattr(os, "replace", bursts)

    with pytest.raises(OSError, match="disco lleno"):
        preference.write(path, Preference("sobrio", Mode.LIGHT))

    [(temporary_path, destination)] = changes
    assert temporary_path.parent == tmp_path
    assert destination == path
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_if_write_fails_temporary_still_does_not_remain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "interfaz.toml"
    preference.write(path, Preference("alto-contraste", Mode.DARK))
    before = path.read_bytes()

    def bursts(_descriptor: int) -> None:
        raise OSError("sin espacio")

    monkeypatch.setattr(os, "fsync", bursts)

    with pytest.raises(OSError, match="sin espacio"):
        preference.write(path, Preference("sobrio", Mode.LIGHT))

    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_write_creates_folder(tmp_path: Path) -> None:
    path = tmp_path / "datos" / "nuevos" / "interfaz.toml"

    preference.write(path, Preference("sobrio", Mode.DARK))

    assert preference.interpret(read_toml(path), {"sobrio"}) == (
        Preference("sobrio", Mode.DARK),
        [],
    )
    assert [p.name for p in path.parent.iterdir()] == ["interfaz.toml"]
