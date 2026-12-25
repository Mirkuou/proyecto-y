import os
import stat
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from proyecto_y.appearance import (
    FileNotAllowed,
    FileTooLarge,
    Theme,
    Variant,
    catalog,
    discover,
    error_reason,
    measure_without_following,
    read_header,
    read_qss,
    read_without_following,
    with_header,
)

HEADER = "/* tema: Sobrio · version: 1 */\nQWidget { color: #000000; }\n"
IN_THE_CLOUD = 0x00400000
TAG_CLOUD = 0x9000001A
TAG_LINK = 0xA000000C


def _theme(root: Path, ident: str, **files: str) -> Path:
    folder = root / ident
    folder.mkdir(parents=True)
    for name, text in files.items():
        (folder / f"{name}.qss").write_text(text, encoding="utf-8")
    return folder


def _builtin(tmp_path: Path) -> Path:
    builtin_root = tmp_path / "serie"
    _theme(builtin_root, "sobrio", claro=HEADER)
    return builtin_root


def _own_items(themes: list[Theme]) -> list[Theme]:
    return [theme for theme in themes if not theme.builtin]


def _no_curly_bars(notice: str) -> bool:
    return "\\\\" not in notice


def test_builtin_first_sober_in_front_and_user_behind(tmp_path: Path) -> None:
    builtin_root, user = tmp_path / "serie", tmp_path / "usuario"
    _theme(builtin_root, "sobrio", claro=HEADER, oscuro=HEADER)
    _theme(builtin_root, "alto-contraste", claro="QWidget {}\n")
    _theme(user, "mio", oscuro="QWidget {}\n")

    themes, notices = discover(builtin_root, user)

    assert [t.id for t in themes] == ["sobrio", "alto-contraste", "mio"]
    assert [t.builtin for t in themes] == [True, True, False]
    assert notices == []


def test_the_default_is_the_first_of_builtin() -> None:
    assert catalog.BUILTIN_ORDER[0] == catalog.DEFAULT_THEME == "sobrio"


def test_the_user_names_go_case_insensitive(tmp_path: Path) -> None:
    user = tmp_path / "usuario"
    for ident in ("Zeta", "alfa", "Beta"):
        _theme(user, ident, claro="QWidget {}\n")

    themes, _notices = discover(_builtin(tmp_path), user)

    assert [t.id for t in themes] == ["sobrio", "alfa", "Beta", "Zeta"]


def test_without_builtin_folder_notify_missing_sobrio(tmp_path: Path) -> None:
    user = tmp_path / "usuario"
    _theme(user, "mio", claro="QWidget {}\n")
    builtin_root = tmp_path / "no-hay-serie"

    themes, notices = discover(builtin_root, user)

    assert [t.id for t in themes] == ["mio"]
    [notice] = notices
    assert "«sobrio»" in notice
    assert str(builtin_root) in notice


def test_a_series_without_a_sobrio_notifies_even_if_it_has_others(tmp_path: Path) -> None:
    builtin_root = tmp_path / "serie"
    _theme(builtin_root, "alto-contraste", claro="QWidget {}\n")

    themes, notices = discover(builtin_root, tmp_path / "usuario")

    assert [t.id for t in themes] == ["alto-contraste"]
    [notice] = notices
    assert "«sobrio»" in notice


def test_with_header_name_and_version_come_from_it(tmp_path: Path) -> None:
    [theme], _notices = discover(_builtin(tmp_path), tmp_path / "usuario")

    assert (theme.name, theme.version) == ("Sobrio", 1)


def test_no_header_name_is_id_and_no_version_exists(tmp_path: Path) -> None:
    _theme(tmp_path / "usuario", "mio", claro="QWidget { color: #111111; }\n")

    themes, _notices = discover(_builtin(tmp_path), tmp_path / "usuario")

    [theme] = _own_items(themes)
    assert (theme.name, theme.version) == ("mio", None)


def test_a_header_without_version_gives_name_and_null_version(tmp_path: Path) -> None:
    _theme(tmp_path / "usuario", "mio", claro="/* tema: Mi tema */\nQWidget {}\n")

    themes, _notices = discover(_builtin(tmp_path), tmp_path / "usuario")

    [theme] = _own_items(themes)
    assert (theme.name, theme.version) == ("Mi tema", None)


def test_an_non_header_comment_does_not_provide_name(tmp_path: Path) -> None:
    _theme(tmp_path / "usuario", "mio", claro="/* colores de mi casa */\nQWidget {}\n")

    themes, _notices = discover(_builtin(tmp_path), tmp_path / "usuario")

    [theme] = _own_items(themes)
    assert (theme.name, theme.version) == ("mio", None)


def test_header_read_from_light(tmp_path: Path) -> None:
    _theme(
        tmp_path / "usuario",
        "mio",
        claro="/* tema: El claro · version: 2 */\n",
        oscuro="/* tema: El oscuro · version: 3 */\n",
    )

    themes, _notices = discover(_builtin(tmp_path), tmp_path / "usuario")

    [theme] = _own_items(themes)
    assert (theme.name, theme.version) == ("El claro", 2)


def test_no_light_header_read_from_dark(tmp_path: Path) -> None:
    _theme(tmp_path / "usuario", "mio", oscuro="/* tema: El oscuro · version: 3 */\n")

    themes, _notices = discover(_builtin(tmp_path), tmp_path / "usuario")

    [theme] = _own_items(themes)
    assert (theme.name, theme.version) == ("El oscuro", 3)


def test_a_huge_version_does_not_blow_up_and_the_name_is_the_id(tmp_path: Path) -> None:
    _theme(tmp_path / "usuario", "mio", claro=f"/* tema: Enorme · version: {'9' * 5000} */\n")

    themes, notices = discover(_builtin(tmp_path), tmp_path / "usuario")

    [theme] = _own_items(themes)
    assert (theme.name, theme.version) == ("mio", None)
    assert notices == []


def test_read_header_requires_saying_theme() -> None:
    assert read_header("/* tema: Sobrio · version: 1 */\nQWidget {}") == ("Sobrio", 1)
    assert read_header("/* tema: Mi tema */") == ("Mi tema", None)
    assert read_header("/* colores de mi casa */\n") is None
    assert read_header("QWidget {}\n/* tema: Tarde */\n") is None


def test_version_has_one_to_nine_ascii_digits() -> None:
    assert read_header("/* tema: X · version: 999999999 */") == ("X", 999_999_999)
    assert read_header("/* tema: X · version: 1234567890 */") is None
    assert read_header("/* tema: X · version: \u0661 */") is None
    assert read_header(f"/* tema: X · version: {'7' * 5000} */") is None


def test_an_empty_name_is_not_a_header() -> None:
    assert read_header("/* tema:    */") is None
    assert read_header("/* tema:  · version: 2 */") is None


def test_header_case_insensitive_accepts_tilde_version() -> None:
    assert read_header("/* TEMA: Sobrio · VERSION: 2 */") == ("Sobrio", 2)
    assert read_header("/* Tema: Sobrio · versión: 3 */") == ("Sobrio", 3)
    assert read_header("/* tema: Sobrio · VERSIÓN: 4 */") == ("Sobrio", 4)


def test_header_searched_only_at_start() -> None:
    near = " " * 400 + "/* tema: Cerca */\n"
    far = "\n" * (catalog.HEADER_LENGTH + 1) + "/* tema: Lejos */\n"

    assert read_header(near) == ("Cerca", None)
    assert read_header(far) is None
    assert with_header(far, "Copia", 1) == f"/* tema: Copia · version: 1 */\n{far}"


_HOSTILE_HEADER_SCRIPT = """
import sys, time
from pathlib import Path
from proyecto_y.appearance import with_header, discover, read_header

root = Path(sys.argv[1])
n = 100_000
hostiles = [
    "/* tema:" + " " * n,
    "/* tema:" + " " * n + "x",
    "/* tema:" + " \\t" * (n // 2),
    "/* tema: a" + " " * n,
]
for index, text in enumerate(hostiles):
    folder = root / "usuario" / f"hostil{index}"
    folder.mkdir(parents=True)
    (folder / "claro.qss").write_text(text, encoding="utf-8")
(root / "serie").mkdir()
begins = time.perf_counter()
for text in hostiles:
    read_header(text)
    with_header(text, "Copia", 1)
discover(root / "serie", root / "usuario")
print(time.perf_counter() - begins)
"""


@pytest.mark.timeout(60)
def test_a_hostile_header_does_not_hang_the_catalog(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-B", "-c", _HOSTILE_HEADER_SCRIPT, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert float(result.stdout.strip()) < 1.0


def test_with_header_replaces_the_one_that_existed() -> None:
    new = with_header(HEADER, "Sobrio (copia)", 1)

    assert read_header(new) == ("Sobrio (copia)", 1)
    assert new == "/* tema: Sobrio (copia) · version: 1 */\nQWidget { color: #000000; }\n"


def test_with_header_precedes_if_there_was_none() -> None:
    text = "QWidget { color: #111111; }\n"

    new = with_header(text, "Mío", None)

    assert read_header(new) == ("Mío", None)
    assert new == "/* tema: Mío */\n" + text


@pytest.mark.parametrize(
    ("name", "read_text"),
    [
        ("Mi·tema (copia)", "Mi tema (copia)"),
        ("a*/ b", "a / b"),
        ("una\nlinea\r\nrota", "una linea rota"),
    ],
)
def test_with_header_sanitizes_name_so_it_always_can_be_reread(name: str, read_text: str) -> None:
    text = "QWidget { color: #111111; }\n"

    new = with_header(text, name, 7)

    assert read_header(new) == (read_text, 7)
    assert new.count("*/") == 1
    assert new.endswith("\n" + text)


@pytest.mark.parametrize(("name", "version"), [("***", 1), (" · ", None), ("Bien", -1), ("Bien", 10**9)])
def test_with_header_rejects_what_cannot_be_reread(name: str, version: int | None) -> None:
    with pytest.raises(ValueError):
        with_header("QWidget {}\n", name, version)


def test_an_user_id_equal_to_a_builtin_series_does_not_supersede_it(tmp_path: Path) -> None:
    builtin_root, user = _builtin(tmp_path), tmp_path / "usuario"
    _theme(user, "sobrio", claro="/* tema: Impostor */\n")

    themes, notices = discover(builtin_root, user)

    [theme] = themes
    assert theme.builtin
    assert theme.name == "Sobrio"
    assert theme.file(Variant.LIGHT) == builtin_root / "sobrio" / "claro.qss"
    [notice] = notices
    assert "sobrio" in notice
    assert "de serie y no se usa" in notice


def test_collision_does_not_distinguish_uppercase(tmp_path: Path) -> None:
    user = tmp_path / "usuario"
    _theme(user, "Sobrio", claro="/* tema: Impostor */\n")

    themes, notices = discover(_builtin(tmp_path), user)

    assert [(t.id, t.builtin) for t in themes] == [("sobrio", True)]
    [notice] = notices
    assert "«Sobrio»" in notice


def test_an_ilegible_builtin_theme_continues_reserving_its_id(tmp_path: Path) -> None:
    builtin_root, user = tmp_path / "serie", tmp_path / "usuario"
    broken = builtin_root / "sobrio"
    broken.mkdir(parents=True)
    (broken / "claro.qss").write_bytes(b"\xff\xfe\x00")
    _theme(builtin_root, "alto-contraste", claro="QWidget {}\n")
    _theme(user, "sobrio", claro="/* tema: Impostor */\n")

    themes, notices = discover(builtin_root, user)

    assert [t.id for t in themes] == ["alto-contraste"]
    assert len(notices) == 3
    assert any("«sobrio»" in notice and "UTF-8" in notice for notice in notices)
    assert any("Tu tema «sobrio»" in notice for notice in notices)


def test_any_unreadable_builtin_folder_reserves_its_id(tmp_path: Path) -> None:
    builtin_root, user = _builtin(tmp_path), tmp_path / "usuario"
    broken = builtin_root / "tercero"
    broken.mkdir()
    (broken / "claro.qss").write_bytes(b"\xff\xfe\x00")
    _theme(user, "Tercero", claro="/* tema: Impostor */\n")

    themes, notices = discover(builtin_root, user)

    assert [t.id for t in themes] == ["sobrio"]
    assert len(notices) == 2
    assert any("Tu tema «Tercero»" in notice for notice in notices)


def test_without_builtin_folder_builtin_ids_remain_reserved(tmp_path: Path) -> None:
    user = tmp_path / "usuario"
    _theme(user, "sobrio", claro="/* tema: Impostor */\n")
    _theme(user, "mio", claro="QWidget {}\n")

    themes, notices = discover(tmp_path / "no-hay-serie", user)

    assert [t.id for t in themes] == ["mio"]
    assert len(notices) == 2
    assert any("Tu tema «sobrio»" in notice for notice in notices)


def test_a_copy_of_a_builtin_theme_is_not_a_collision(tmp_path: Path) -> None:
    user = tmp_path / "usuario"
    _theme(user, "sobrio-copia", claro=HEADER)

    themes, notices = discover(_builtin(tmp_path), user)

    assert [(t.id, t.builtin) for t in themes] == [("sobrio", True), ("sobrio-copia", False)]
    assert notices == []


def test_a_single_file_serves_for_both_variants(tmp_path: Path) -> None:
    user = tmp_path / "usuario"
    _theme(user, "mio", oscuro="QWidget {}\n")

    themes, _notices = discover(_builtin(tmp_path), user)

    [theme] = _own_items(themes)
    unique = user / "mio" / "oscuro.qss"
    assert theme.file(Variant.LIGHT) == theme.file(Variant.DARK) == unique


def test_with_both_files_each_variant_takes_its_own(tmp_path: Path) -> None:
    builtin_root = tmp_path / "serie"
    _theme(builtin_root, "sobrio", claro=HEADER, oscuro=HEADER)

    [theme], _notices = discover(builtin_root, tmp_path / "usuario")

    assert theme.file(Variant.LIGHT) == builtin_root / "sobrio" / "claro.qss"
    assert theme.file(Variant.DARK) == builtin_root / "sobrio" / "oscuro.qss"


def test_bom_and_crlf_are_read_correctly(tmp_path: Path) -> None:
    folder = tmp_path / "usuario" / "mio"
    folder.mkdir(parents=True)
    file = folder / "claro.qss"
    file.write_bytes(b"\xef\xbb\xbf" + HEADER.replace("\n", "\r\n").encode("utf-8"))

    themes, notices = discover(_builtin(tmp_path), tmp_path / "usuario")

    [theme] = _own_items(themes)
    assert theme.name == "Sobrio"
    assert notices == []
    text = read_qss(file)
    assert not text.startswith("\ufeff")
    assert "\r" not in text
    assert text == HEADER


def test_a_huge_qss_is_discovered_by_its_start(tmp_path: Path) -> None:
    folder = tmp_path / "usuario" / "enorme"
    folder.mkdir(parents=True)
    filler = b"QWidget { color: #000000; }\n" * (4 * 1024 * 1024 // 28)
    (folder / "claro.qss").write_bytes("/* tema: Enorme · version: 3 */\n".encode() + filler + b"\xff")

    begins = time.perf_counter()
    themes, notices = discover(_builtin(tmp_path), tmp_path / "usuario")
    took = time.perf_counter() - begins

    [theme] = _own_items(themes)
    assert (theme.id, theme.name, theme.version) == ("enorme", "Enorme", 3)
    assert notices == []
    assert took < 1.0


def test_a_split_character_at_the_end_of_the_start_is_not_an_error(tmp_path: Path) -> None:
    folder = tmp_path / "usuario" / "partido"
    folder.mkdir(parents=True)
    header = b"/* tema: Partido */\n"
    filler = b"/" * (catalog.HEADER_BYTES - len(header) - 1)
    content = header + filler + "á".encode() + b"\n"
    assert content[: catalog.HEADER_BYTES].endswith(b"\xc3")
    (folder / "claro.qss").write_bytes(content)

    themes, notices = discover(_builtin(tmp_path), tmp_path / "usuario")

    [theme] = _own_items(themes)
    assert theme.name == "Partido"
    assert notices == []


def test_a_qss_that_is_not_utf_8_does_not_list_the_theme_and_says_it_in_spanish(tmp_path: Path) -> None:
    user = tmp_path / "usuario"
    broken = user / "roto"
    broken.mkdir(parents=True)
    (broken / "claro.qss").write_bytes(b"\xff\xfe\x00")

    themes, notices = discover(_builtin(tmp_path), user)

    assert [t.id for t in themes] == ["sobrio"]
    [notice] = notices
    assert "«roto»" in notice
    assert "no está en UTF-8" in notice
    assert "codec" not in notice
    assert _no_curly_bars(notice)


def test_the_user_folder_that_does_not_exist_does_not_notify(tmp_path: Path) -> None:
    themes, notices = discover(_builtin(tmp_path), tmp_path / "no-existe")

    assert [t.id for t in themes] == ["sobrio"]
    assert notices == []


def test_a_folder_without_qss_does_not_set_theme_and_notifies_with_its_path(tmp_path: Path) -> None:
    user = tmp_path / "usuario"
    is_empty = user / "vacia"
    is_empty.mkdir(parents=True)
    (is_empty / "notas.txt").write_text("no es un tema", encoding="utf-8")

    themes, notices = discover(_builtin(tmp_path), user)

    assert _own_items(themes) == []
    [notice] = notices
    assert str(is_empty) in notice
    assert "claro.qss" in notice


def test_the_empty_user_folder_does_not_notify(tmp_path: Path) -> None:
    user = tmp_path / "usuario"
    user.mkdir()

    themes, notices = discover(_builtin(tmp_path), user)

    assert _own_items(themes) == []
    assert notices == []


def test_a_loose_file_in_the_themes_folder_is_neither_a_theme_nor_notifies(tmp_path: Path) -> None:
    user = tmp_path / "usuario"
    _theme(user, "mio", claro="QWidget {}\n")
    (user / "suelto.qss").write_text("QWidget {}\n", encoding="utf-8")
    (user / "LEEME.txt").write_text("mis temas", encoding="utf-8")

    themes, notices = discover(_builtin(tmp_path), user)

    assert [t.id for t in _own_items(themes)] == ["mio"]
    assert notices == []


def test_with_a_single_file_the_theme_is_listed(tmp_path: Path) -> None:
    _theme(tmp_path / "usuario", "solo-claro", claro="QWidget {}\n")

    themes, notices = discover(_builtin(tmp_path), tmp_path / "usuario")

    assert [t.id for t in _own_items(themes)] == ["solo-claro"]
    assert notices == []


def test_an_ilegible_theme_folder_notifies_and_continues(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    builtin_root, user = _builtin(tmp_path), tmp_path / "usuario"
    _theme(user, "mio", claro="QWidget {}\n")
    original = os.scandir

    def scandir(path: Any) -> Any:
        if Path(path) == user:
            raise PermissionError(13, "Acceso denegado", str(path))
        return original(path)

    monkeypatch.setattr(os, "scandir", scandir)

    themes, notices = discover(builtin_root, user)

    assert [t.id for t in themes] == ["sobrio"]
    [notice] = notices
    assert str(user) in notice
    assert "Acceso denegado" in notice
    assert _no_curly_bars(notice)


class _FailingInput:
    def __init__(self, entry: os.DirEntry[str]) -> None:
        self.name = entry.name
        self.path = entry.path

    def stat(self, *_args: object, **_kwargs: object) -> os.stat_result:
        raise PermissionError(13, "Acceso denegado", self.path)


class _Listing:
    def __init__(self, entries: list[Any]) -> None:
        self._entries = entries

    def __enter__(self) -> Iterator[Any]:
        return iter(self._entries)

    def __exit__(self, *_args: object) -> None:
        return None


def test_an_input_that_cannot_be_viewed_does_not_knock_down_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builtin_root, user = _builtin(tmp_path), tmp_path / "usuario"
    for ident in ("antes", "mala", "despues"):
        _theme(user, ident, claro="QWidget {}\n")
    original = os.scandir

    def scandir(path: Any) -> Any:
        with original(path) as listing:
            entries: list[Any] = list(listing)
        if Path(path) == user:
            entries = [_FailingInput(e) if e.name == "mala" else e for e in entries]
        return _Listing(entries)

    monkeypatch.setattr(os, "scandir", scandir)

    themes, notices = discover(builtin_root, user)

    assert [t.id for t in _own_items(themes)] == ["antes", "despues"]
    [notice] = notices
    assert "mala" in notice
    assert _no_curly_bars(notice)


class _CloudEntry:
    def __init__(self, entry: os.DirEntry[str]) -> None:
        self.name = entry.name
        self.path = entry.path
        self._entry = entry

    def stat(self, *, follow_symlinks: bool = True) -> Any:
        measure = self._entry.stat(follow_symlinks=follow_symlinks)
        return SimpleNamespace(
            st_mode=measure.st_mode,
            st_file_attributes=measure.st_file_attributes | IN_THE_CLOUD,
            st_reparse_tag=TAG_CLOUD,
        )


def test_cloud_theme_folders_are_not_traversed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    builtin_root, user = _builtin(tmp_path), tmp_path / "usuario"
    for ident in ("mio", "remota"):
        _theme(user, ident, claro="QWidget {}\n")
    original = os.scandir

    def scandir(path: Any) -> Any:
        with original(path) as listing:
            entries: list[Any] = list(listing)
        if Path(path) == user:
            entries = [_CloudEntry(e) if e.name == "remota" else e for e in entries]
        return _Listing(entries)

    monkeypatch.setattr(os, "scandir", scandir)

    themes, notices = discover(builtin_root, user)

    assert [t.id for t in _own_items(themes)] == ["mio"]
    [notice] = notices
    assert "«remota»" in notice
    assert "nube" in notice


def _stat_that_fails_in(culprit: Path) -> Callable[..., Any]:
    original = os.stat

    def stat_(path: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(path).parent == culprit:
            raise PermissionError(13, "Acceso denegado", str(path))
        return original(path, *args, **kwargs)

    return stat_


def test_an_unviewable_theme_folder_notifies_and_continues(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    builtin_root, user = _builtin(tmp_path), tmp_path / "usuario"
    closed = _theme(user, "cerrada", claro="QWidget {}\n")
    monkeypatch.setattr(os, "stat", _stat_that_fails_in(closed))

    themes, notices = discover(builtin_root, user)

    assert [t.id for t in themes] == ["sobrio"]
    [notice] = notices
    assert "«cerrada»" in notice
    assert _no_curly_bars(notice)


def test_an_id_not_written_in_utf8_is_discarded_with_notice(tmp_path: Path) -> None:
    user = tmp_path / "usuario"
    _theme(user, "mal\udc80", claro="QWidget {}\n")
    _theme(user, "mio", claro="QWidget {}\n")

    themes, notices = discover(_builtin(tmp_path), user)

    assert [t.id for t in _own_items(themes)] == ["mio"]
    [notice] = notices
    assert "mal\\udc80" in notice
    notice.encode("utf-8")


def _outside(tmp_path: Path) -> Path:
    return _theme(tmp_path / "fuera", "ajeno", claro="/* tema: Ajeno */\n")


def test_an_union_in_the_themes_folder_is_not_followed(tmp_path: Path, join: Callable[[Path, Path], Path]) -> None:
    user = tmp_path / "usuario"
    _theme(user, "mio", claro="QWidget {}\n")
    join(_outside(tmp_path), user / "union")

    themes, notices = discover(_builtin(tmp_path), user)

    assert [t.id for t in _own_items(themes)] == ["mio"]
    [notice] = notices
    assert "«union»" in notice
    assert "enlace o una unión" in notice


def test_the_theme_folder_that_is_a_union_is_not_traversed(tmp_path: Path, join: Callable[[Path, Path], Path]) -> None:
    user = join(_outside(tmp_path).parent, tmp_path / "usuario")

    themes, notices = discover(_builtin(tmp_path), user)

    assert _own_items(themes) == []
    [notice] = notices
    assert str(user) in notice
    assert "enlace o una unión" in notice


def test_a_qss_that_is_a_union_leaves_the_theme_outside(tmp_path: Path, join: Callable[[Path, Path], Path]) -> None:
    user = tmp_path / "usuario"
    mine = _theme(user, "mio", oscuro="QWidget {}\n")
    join(_outside(tmp_path), mine / "claro.qss")

    themes, notices = discover(_builtin(tmp_path), user)

    assert _own_items(themes) == []
    [notice] = notices
    assert "«mio»" in notice
    assert "enlace o una unión" in notice


def _stat_context(culprit: Path, **changes: int) -> Callable[..., Any]:
    original = os.stat

    def stat_(path: Any, *args: Any, **kwargs: Any) -> Any:
        measure = original(path, *args, **kwargs)
        if Path(path) != culprit:
            return measure
        return SimpleNamespace(
            st_mode=measure.st_mode,
            st_file_attributes=changes.get("attributes", measure.st_file_attributes),
            st_reparse_tag=changes.get("tag", measure.st_reparse_tag),
        )

    return stat_


def test_a_cloud_qss_without_download_does_not_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    user = tmp_path / "usuario"
    mine = _theme(user, "mio", claro="QWidget {}\n")
    light = mine / "claro.qss"
    attributes = os.stat(light).st_file_attributes | stat.FILE_ATTRIBUTE_REPARSE_POINT | IN_THE_CLOUD
    monkeypatch.setattr(os, "stat", _stat_context(light, attributes=attributes, tag=TAG_CLOUD))
    read_items: list[Path] = []
    original = Path.read_bytes

    def read_bytes(self: Path) -> bytes:
        read_items.append(self)
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)

    themes, notices = discover(_builtin(tmp_path), user)

    assert _own_items(themes) == []
    [notice] = notices
    assert "«mio»" in notice
    assert "nube" in notice
    assert light not in read_items


def test_an_already_downloaded_onedrive_qss_is_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    user = tmp_path / "usuario"
    mine = _theme(user, "mio", claro="/* tema: Mio */\n")
    light = mine / "claro.qss"
    fixed = 0x00080000
    attributes = os.stat(light).st_file_attributes | stat.FILE_ATTRIBUTE_REPARSE_POINT | fixed
    monkeypatch.setattr(os, "stat", _stat_context(light, attributes=attributes, tag=TAG_CLOUD))

    themes, notices = discover(_builtin(tmp_path), user)

    assert [t.name for t in _own_items(themes)] == ["Mio"]
    assert notices == []


@pytest.mark.parametrize(
    "changes",
    [{"tag": TAG_LINK}, {"attributes": IN_THE_CLOUD}],
    ids=["link", "nube"],
)
def test_read_qss_follows_no_links_or_opens_cloud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changes: dict[str, int]
) -> None:
    file = tmp_path / "claro.qss"
    file.write_text("QWidget {}\n", encoding="utf-8")
    monkeypatch.setattr(os, "stat", _stat_context(file, **changes))
    opened = _spy_openings(monkeypatch)

    with pytest.raises(OSError, match=r"no se sigue|nube"):
        read_qss(file)

    assert opened == []


def test_read_qss_follows_no_union_in_file_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, join: Callable[[Path, Path], Path]
) -> None:
    bridge = join(_outside(tmp_path), tmp_path / "puente")
    file = bridge / "claro.qss"
    assert file.is_file()
    opened = _spy_openings(monkeypatch)

    with pytest.raises(OSError, match="no se sigue"):
        read_qss(file)

    assert opened == []


class _Open:
    def __init__(self, open_it: Any, requested_items: list[int]) -> None:
        self._open = open_it
        self._requested_items = requested_items

    def __enter__(self) -> "_Open":
        return self

    def __exit__(self, *_error: object) -> None:
        self._open.close()

    def read(self, how_much: int = -1) -> bytes:
        self._requested_items.append(how_much)
        return bytes(self._open.read(how_much))


def _spy_openings(monkeypatch: pytest.MonkeyPatch, requested_items: list[int] | None = None) -> list[Path]:
    opened: list[Path] = []
    original = Path.open

    def open_(self: Path, *args: Any, **kwargs: Any) -> Any:
        opened.append(self)
        return _Open(original(self, *args, **kwargs), requested_items if requested_items is not None else [])

    monkeypatch.setattr(Path, "open", open_)
    return opened


def test_read_qss_with_limit_reads_as_much_as_one_more(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file = tmp_path / "claro.qss"
    file.write_bytes(b"/*" + b"x" * 5_000_000 + b"*/")
    requested_items: list[int] = []
    _spy_openings(monkeypatch, requested_items)

    with pytest.raises(FileTooLarge):
        read_qss(file, 10)

    assert requested_items
    assert all(0 <= how_much <= 11 for how_much in requested_items), requested_items


@pytest.mark.parametrize(("extra", "fits"), [(0, True), (1, False)])
def test_read_with_limit_allows_exactly_the_limit(tmp_path: Path, extra: int, fits: bool) -> None:
    file = tmp_path / "claro.qss"
    file.write_bytes(b"x" * (10 + extra))

    if fits:
        assert read_qss(file, 10) == "x" * 10
        assert read_without_following(file, 10) == b"x" * 10
    else:
        with pytest.raises(FileTooLarge, match="10 bytes"):
            read_qss(file, 10)
        with pytest.raises(FileTooLarge):
            read_without_following(file, 10)
    assert read_qss(file) == "x" * (10 + extra)


def test_the_too_big_is_an_oserror() -> None:
    assert issubclass(FileTooLarge, OSError)


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (FileNotFoundError(2, "No existe", "C:/x"), "No existe"),
        (OSError("sin strerror"), "sin strerror"),
    ],
)
def test_error_reason_does_not_include_path(error: OSError, reason: str) -> None:
    assert error_reason(error) == reason


def test_the_reparse_constants_are_the_document_constants() -> None:
    from proyecto_y.documents import sweeper

    assert catalog.SUBSTITUTE_NAME == sweeper.SUBSTITUTE_NAME
    assert catalog.CLOUD_ATTRIBUTES == sweeper.CLOUD_ATTRIBUTES


def test_measure_without_following_a_nonexistent_path_gives_none(tmp_path: Path) -> None:
    assert measure_without_following(tmp_path / "no-existe") is None


def test_measure_without_following_a_normal_folder_gives_its_measure(tmp_path: Path) -> None:
    measure = measure_without_following(tmp_path)

    assert measure is not None
    assert stat.S_ISDIR(measure.st_mode)


def test_measure_without_following_a_union_launches_without_following_it(
    tmp_path: Path, join: Callable[[Path, Path], Path]
) -> None:
    union = join(_outside(tmp_path), tmp_path / "union")

    with pytest.raises(FileNotAllowed, match="enlace o una unión"):
        measure_without_following(union)


def test_measure_without_following_something_in_the_cloud_launches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "nube"
    folder.mkdir()
    monkeypatch.setattr(os, "stat", _stat_context(folder, attributes=IN_THE_CLOUD))

    with pytest.raises(FileNotAllowed, match="nube"):
        measure_without_following(folder)


def test_the_unauthorized_exception_is_oserror() -> None:
    assert issubclass(FileNotAllowed, OSError)
