import _winapi
import ntpath
from pathlib import Path, PureWindowsPath

import pytest

from proyecto_y.permissions.paths import (
    EvaluatedPath,
    RejectedPath,
    evaluate_path,
    is_inside,
    resolve_roots,
)


def test_the_null_byte_is_rejected_without_touching_the_file_system() -> None:
    rejection = evaluate_path("C:\\permitida\\fichero.txt\x00.png")
    assert isinstance(rejection, RejectedPath)
    assert rejection.reason == "byte nulo"


@pytest.mark.parametrize(
    "raw_text",
    [
        pytest.param("\\\\?\\C:\\x", id="prefijo-extendido"),
        pytest.param("\\\\.\\NUL", id="espacio-de-dispositivos"),
        pytest.param("//?/x", id="prefijo-extendido-barras"),
        pytest.param("//./x", id="espacio-de-dispositivos-barras"),
        pytest.param("\\\\servidor\\recurso", id="unc"),
        pytest.param("\\\\servidor\\recurso\\f.txt", id="unc-con-fichero"),
    ],
)
def test_device_or_network_schemas_are_rejected(raw_text: str) -> None:
    rejection = evaluate_path(raw_text)
    assert isinstance(rejection, RejectedPath)
    assert rejection.reason == "esquema de dispositivo o red"


def test_unc_is_detected_by_splitroot_and_not_by_the_manual_prefix() -> None:
    assert ntpath.splitroot("\\\\servidor\\recurso\\f.txt")[0] == "\\\\servidor\\recurso"
    assert ntpath.splitroot("C:\\a\\b")[0] == "C:"


def test_three_schemas_are_not_absolute_and_so_its_guard_comes_first() -> None:
    assert not PureWindowsPath("\\\\.\\NUL").is_absolute()
    assert not PureWindowsPath("//?/x").is_absolute()
    assert not PureWindowsPath("//./x").is_absolute()
    assert PureWindowsPath("\\\\servidor\\recurso").is_absolute()


@pytest.mark.parametrize(
    "raw_text",
    [
        pytest.param("", id="vacia"),
        pytest.param(".", id="punto"),
        pytest.param("..", id="punto-punto"),
        pytest.param("notas.txt", id="nombre-suelto"),
        pytest.param("sub\\notas.txt", id="relativa-con-carpeta"),
        pytest.param("C:x", id="relativa-a-la-unidad"),
        pytest.param("\\x", id="con-raiz-pero-sin-unidad"),
    ],
)
def test_relative_paths_are_rejected(raw_text: str) -> None:
    rejection = evaluate_path(raw_text)
    assert isinstance(rejection, RejectedPath)
    assert rejection.reason == "no es absoluta"


def test_a_path_with_root_but_without_unit_does_not_count_as_absolute() -> None:
    assert PureWindowsPath("\\x").root == "\\"
    assert not PureWindowsPath("\\x").is_absolute()


@pytest.mark.parametrize(
    "raw_text",
    [
        pytest.param("C:\\permitida\\CON", id="con"),
        pytest.param("C:\\permitida\\NUL:", id="nul-con-dos-puntos"),
        pytest.param("C:\\permitida\\COM1", id="com1"),
        pytest.param("C:\\permitida\\COM\xb9", id="com-superindice"),
        pytest.param("C:\\permitida\\LPT\xb2", id="lpt-superindice"),
        pytest.param("C:\\permitida\\fichero.txt:oculto", id="ads"),
        pytest.param("C:\\permitida\\dir::$INDEX_ALLOCATION", id="ads-index-allocation"),
        pytest.param("C:\\permitida\\nombre.", id="punto-final"),
        pytest.param("C:\\permitida\\nombre ", id="espacio-final"),
        pytest.param("C:\\permitida\\x*y", id="comodin"),
        pytest.param("C:\\permitida\\CON\\fichero.txt", id="con-intermedio"),
        pytest.param("C:\\permitida\\dir::$INDEX_ALLOCATION\\f.txt", id="ads-intermedio"),
        pytest.param("C:\\permitida\\nombre.\\fichero.txt", id="punto-final-intermedio"),
        pytest.param("C:\\permitida\\NUL.txt", id="reservado-con-extension"),
        pytest.param("C:\\permitida\\AUX.tar.gz", id="reservado-con-doble-extension"),
        pytest.param("C:\\permitida\\NUL .txt", id="reservado-con-espacio-y-extension"),
    ],
)
def test_keywords_and_alternate_flows_are_rejected(raw_text: str) -> None:
    rejection = evaluate_path(raw_text)
    assert isinstance(rejection, RejectedPath)
    assert rejection.reason == "nombre reservado o flujo alterno"


def test_null_exits_as_clean_rejection_and_never_as_traceback(tmp_path: Path) -> None:
    raw_text = str(tmp_path / "NUL:")
    with pytest.raises(OSError):
        Path(raw_text).resolve(strict=True)
    assert evaluate_path(raw_text) == RejectedPath(reason="nombre reservado o flujo alterno", raw_text=raw_text)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("notas.txt", id="normal-con-punto"),
        pytest.param("CONsola.txt", id="empieza-por-reservado"),
        pytest.param("com.txt", id="com-sin-numero"),
    ],
)
def test_legitimate_names_are_not_confused_with_keywords(tmp_path: Path, name: str) -> None:
    file = tmp_path / name
    file.write_text("hola", encoding="utf-8")
    assert isinstance(evaluate_path(str(file)), EvaluatedPath)


def test_a_path_with_normal_slashes_is_accepted(tmp_path: Path) -> None:
    file = tmp_path / "notas.txt"
    file.write_text("hola", encoding="utf-8")
    raw_text = str(file).replace("\\", "/")
    evaluated = evaluate_path(raw_text)
    assert isinstance(evaluated, EvaluatedPath)
    assert evaluated.resolved == file.resolve()


def test_a_nonexistent_path_does_not_resolve(tmp_path: Path) -> None:
    rejection = evaluate_path(str(tmp_path / "no_existe" / "tampoco.txt"))
    assert isinstance(rejection, RejectedPath)
    assert rejection.reason == "no resuelve"


def test_a_real_path_returns_the_raw_requested_and_resolved(tmp_path: Path) -> None:
    file = tmp_path / "sub" / "notas.txt"
    file.parent.mkdir()
    file.write_text("hola", encoding="utf-8")
    raw_text = str(tmp_path / "sub" / ".." / "sub" / "notas.txt")
    evaluated = evaluate_path(raw_text)
    assert isinstance(evaluated, EvaluatedPath)
    assert evaluated.raw_text == raw_text
    assert evaluated.requested == Path(raw_text)
    assert evaluated.resolved == file.resolve()


def test_the_raw_preserves_what_the_model_asked_letter_by_letter(tmp_path: Path) -> None:
    file = tmp_path / "notas.txt"
    file.write_text("hola", encoding="utf-8")
    raw_text = str(tmp_path) + "/./notas.txt"
    evaluated = evaluate_path(raw_text)
    assert isinstance(evaluated, EvaluatedPath)
    assert evaluated.raw_text == raw_text
    assert str(evaluated.requested) != raw_text


def test_the_rejection_also_preserves_the_raw() -> None:
    rejection = evaluate_path("C:\\permitida\\CON")
    assert isinstance(rejection, RejectedPath)
    assert rejection.raw_text == "C:\\permitida\\CON"


def test_junction_outside_resolves_to_destination_and_denies_inside(tmp_path: Path) -> None:
    allowed = tmp_path / "permitida"
    outside = tmp_path / "fuera"
    allowed.mkdir()
    outside.mkdir()
    (outside / "secreto.txt").write_text("dni", encoding="utf-8")
    _winapi.CreateJunction(str(outside), str(allowed / "atajo"))

    evaluated = evaluate_path(str(allowed / "atajo" / "secreto.txt"))
    assert isinstance(evaluated, EvaluatedPath)
    assert evaluated.resolved == (outside / "secreto.txt").resolve()
    assert not is_inside(evaluated.resolved, (allowed.resolve(),))
    assert is_inside(evaluated.resolved, (outside.resolve(),))


def test_sibling_with_same_prefix_stays_out() -> None:
    assert not is_inside(Path("C:\\permitida_secreta\\robado.txt"), (Path("C:\\permitida"),))


def test_uppercase_and_mixed_bars_remain_inside() -> None:
    assert is_inside(Path("C:/Permitida/sub\\notas.txt"), (Path("c:\\permitida"),))


def test_pathlib_compares_windows_case_insensitively() -> None:
    assert PureWindowsPath("C:/Foo/x").is_relative_to("c:/foo")


def test_distinct_units_do_not_raise_valueerror_like_commonpath_does() -> None:
    with pytest.raises(ValueError):
        ntpath.commonpath(["C:\\permitida", "D:\\otra"])
    assert not is_inside(Path("D:\\otra\\x.txt"), (Path("C:\\permitida"),))


def test_a_relative_solved_failure_is_closed() -> None:
    assert not is_inside(Path("relativa\\x.txt"), (Path("C:\\permitida"),))


def test_multiple_roots_are_sufficient_with_one() -> None:
    roots = (Path("C:\\uno"), Path("D:\\dos"))
    assert is_inside(Path("D:\\dos\\x.txt"), roots)
    assert not is_inside(Path("E:\\tres\\x.txt"), roots)


def test_no_roots_nothing_exists_inside() -> None:
    assert not is_inside(Path("C:\\permitida\\x.txt"), ())


def test_resolve_roots_resolves_existing_and_discards_others(tmp_path: Path) -> None:
    good = tmp_path / "buena"
    good.mkdir()
    bad = tmp_path / "fantasma"

    roots, discarded_items = resolve_roots([str(good), str(bad)])

    assert roots == (good.resolve(),)
    assert discarded_items == (str(bad),)


def test_resolve_roots_discards_hostile_and_relative_paths_too() -> None:
    raw_items = ["\\\\servidor\\recurso", "C:\\permitida\\CON", "documentos"]
    roots, discarded_items = resolve_roots(raw_items)
    assert roots == ()
    assert discarded_items == tuple(raw_items)


def test_a_relative_root_is_not_converted_to_cwd_grant(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "documentos").mkdir()
    monkeypatch.chdir(tmp_path)
    roots, discarded_items = resolve_roots(["documentos"])
    assert roots == ()
    assert discarded_items == ("documentos",)


def test_resolve_roots_accepts_a_file_as_root(tmp_path: Path) -> None:
    file = tmp_path / "notas.txt"
    file.write_text("hola", encoding="utf-8")
    roots, discarded_items = resolve_roots([str(file)])
    assert roots == (file.resolve(),)
    assert discarded_items == ()


def test_resolve_roots_no_entries_returns_empty() -> None:
    assert resolve_roots([]) == ((), ())
