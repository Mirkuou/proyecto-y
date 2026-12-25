import subprocess
import tomllib
from pathlib import Path

import pytest

from proyecto_y.config.documents import (
    DEFAULT_EXTENSIONS,
    MAX_CHUNKS,
    MAX_MB_LIMIT,
    MIN_MB_LIMIT,
    DocumentsConfig,
    InvalidDocumentsConfig,
    documents_config,
    write_folders,
)
from proyecto_y.config.toml_io import UnreadableToml
from proyecto_y.permissions.paths import EvaluatedPath, evaluate_path


def test_section_da_returns_defaults() -> None:
    config = documents_config({})
    assert config == DocumentsConfig(
        active=True,
        chunks=3,
        folders=(),
        extensions=DEFAULT_EXTENSIONS,
        mb_limit=10,
    )


def test_the_defaults_are_those_of_spec() -> None:
    assert (MAX_CHUNKS, MIN_MB_LIMIT, MAX_MB_LIMIT) == (10, 1, 100)
    assert DEFAULT_EXTENSIONS == (
        ".md",
        ".txt",
        ".rst",
        ".pdf",
        ".py",
        ".toml",
        ".csv",
    )
    assert ".json" not in DEFAULT_EXTENSIONS


def test_full_section_is_read(tmp_path: Path) -> None:
    folder = tmp_path / "papeles"
    folder.mkdir()
    config = documents_config(
        {
            "documentos": {
                "activa": True,
                "trozos": 7,
                "carpetas": [str(folder)],
                "extensiones": [".md", ".pdf"],
                "tope_mb": 25,
            }
        }
    )
    assert config == DocumentsConfig(
        active=True,
        chunks=7,
        folders=(folder.resolve(),),
        extensions=(".md", ".pdf"),
        mb_limit=25,
    )


def test_partial_section_keeps_all_other_defaults() -> None:
    config = documents_config({"documentos": {"trozos": 0}})
    assert config == DocumentsConfig(
        active=True,
        chunks=0,
        folders=(),
        extensions=DEFAULT_EXTENSIONS,
        mb_limit=10,
    )


def test_section_as_list_notifies_of_brackets() -> None:
    with pytest.raises(InvalidDocumentsConfig, match="tabla"):
        documents_config({"documentos": [{"activa": True}]})


def test_unknown_key_failure_not_mentioning_it() -> None:
    with pytest.raises(InvalidDocumentsConfig, match="rara") as excinfo:
        documents_config({"documentos": {"rara": 1}})
    assert "tope_mb" in str(excinfo.value)


def test_unknown_key_failure_also_with_shutdown_section() -> None:
    with pytest.raises(InvalidDocumentsConfig, match="carpetass"):
        documents_config({"documentos": {"activa": False, "carpetass": []}})


def test_activate_non_boolean_fails() -> None:
    with pytest.raises(InvalidDocumentsConfig, match="activa"):
        documents_config({"documentos": {"activa": "si"}})


@pytest.mark.parametrize("chunks", [-1, MAX_CHUNKS + 1, True, 3.5])
def test_chunks_out_of_range_or_mistyped_fails(chunks: object) -> None:
    with pytest.raises(InvalidDocumentsConfig, match="trozos"):
        documents_config({"documentos": {"trozos": chunks}})


def test_chunks_inclusive_limits_accepted() -> None:
    assert documents_config({"documentos": {"trozos": 0}}).chunks == 0
    assert documents_config({"documentos": {"trozos": MAX_CHUNKS}}).chunks == MAX_CHUNKS


@pytest.mark.parametrize("mb_limit", [MIN_MB_LIMIT - 1, MAX_MB_LIMIT + 1, True, 12.5])
def test_mb_limit_exceeded_or_mistyped_fails(mb_limit: object) -> None:
    with pytest.raises(InvalidDocumentsConfig, match="tope_mb"):
        documents_config({"documentos": {"tope_mb": mb_limit}})


def test_mb_limits_inclusive_are_accepted() -> None:
    assert documents_config({"documentos": {"tope_mb": MIN_MB_LIMIT}}).mb_limit == MIN_MB_LIMIT
    assert documents_config({"documentos": {"tope_mb": MAX_MB_LIMIT}}).mb_limit == MAX_MB_LIMIT


def test_non_list_folders_fail() -> None:
    with pytest.raises(InvalidDocumentsConfig, match="lista") as excinfo:
        documents_config({"documentos": {"carpetas": "C:\\papeles"}})
    assert "carpetas" in str(excinfo.value)
    assert "C:" in str(excinfo.value), "el aviso ensena el valor, como hace _entero"


def test_non_textual_folder_fails() -> None:
    with pytest.raises(InvalidDocumentsConfig, match="carpetas"):
        documents_config({"documentos": {"carpetas": [7]}})


def test_empty_folder_fails() -> None:
    with pytest.raises(InvalidDocumentsConfig, match="vac") as excinfo:
        documents_config({"documentos": {"carpetas": [""]}})
    assert "carpetas" in str(excinfo.value)


def test_relative_folder_fails() -> None:
    with pytest.raises(InvalidDocumentsConfig, match="absoluta") as excinfo:
        documents_config({"documentos": {"carpetas": ["papeles\\mios"]}})
    assert "papeles" in str(excinfo.value)


@pytest.mark.parametrize(
    "folder",
    [
        "C:\\papeles\\con\x00nulo",
        "C:\\papeles\\con\x1bescape",
        "C:\\papeles\\con\rretorno",
    ],
)
def test_folder_with_control_characters_fails(folder: str) -> None:
    with pytest.raises(InvalidDocumentsConfig, match="carpetas"):
        documents_config({"documentos": {"carpetas": [folder]}})


@pytest.mark.parametrize(
    "folder",
    [
        "C:\\pape\u0085les",
        "C:\\pape\u202eles",
        "C:\\pape\u200bles",
        "C:\\pape\ufeffles",
        "C:\\pape\u2028les",
        "C:\\pape\u2029les",
        "C:\\pape\ud800les",
    ],
)
def test_folder_with_invisible_characters_fails(folder: str) -> None:
    with pytest.raises(InvalidDocumentsConfig, match="carpetas"):
        documents_config({"documentos": {"carpetas": [folder]}})


@pytest.mark.parametrize(
    "folder",
    [
        "C:\\papeles\\NUL",
        "C:\\papeles\\CON\\dentro",
        "C:\\papeles\\notas.txt:oculto",
    ],
)
def test_folder_with_reserved_name_or_alternate_flow_fails(folder: str) -> None:
    with pytest.raises(InvalidDocumentsConfig, match="carpetas"):
        documents_config({"documentos": {"carpetas": [folder]}})


@pytest.mark.parametrize(
    "folder",
    ["\\\\?\\C:\\papeles", "\\\\.\\NUL", "\\\\servidor\\recurso"],
)
def test_device_or_network_folder_fails(folder: str) -> None:
    with pytest.raises(InvalidDocumentsConfig, match="carpetas"):
        documents_config({"documentos": {"carpetas": [folder]}})


def test_folders_are_resolved(tmp_path: Path) -> None:
    folder = tmp_path / "papeles"
    folder.mkdir()
    written = f"{tmp_path}/papeles/."
    config = documents_config({"documentos": {"carpetas": [written]}})
    assert config.folders == (folder.resolve(),)
    assert config.folders[0].is_absolute()


def _junction(link: Path, destination: Path) -> bool:
    return (
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(destination)],
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        ).returncode
        == 0
    )


def test_saves_resolved_and_not_written(tmp_path: Path) -> None:
    real = tmp_path / "Papeles_Reales"
    real.mkdir()
    link = tmp_path / "atajo"
    if not _junction(link, real):
        pytest.skip("este sistema no deja crear junctions")
    config = documents_config({"documentos": {"carpetas": [str(link)]}})
    assert str(config.folders[0]) == str(real.resolve())
    assert str(config.folders[0]) != str(link)


def test_saves_disk_graphics_and_not_toml_graphics(tmp_path: Path) -> None:
    folder = tmp_path / "Papeles_Reales"
    folder.mkdir()
    config = documents_config({"documentos": {"carpetas": [str(folder).upper()]}})
    assert str(config.folders[0]) == str(folder.resolve())


def test_folders_are_truncated(tmp_path: Path) -> None:
    folder = tmp_path / "papeles"
    folder.mkdir()
    config = documents_config({"documentos": {"carpetas": [f"  {folder}  "]}})
    assert config.folders == (folder.resolve(),)


def test_folders_are_deduplicated_preserving_order(tmp_path: Path) -> None:
    written_items = [tmp_path / name for name in ("zeta", "alfa", "manzana", "beta")]
    for folder in written_items:
        folder.mkdir()
    config = documents_config(
        {
            "documentos": {
                "carpetas": [
                    *(str(folder) for folder in written_items),
                    str(written_items[0]).replace("\\", "/"),
                ]
            }
        }
    )
    assert config.folders == tuple(folder.resolve() for folder in written_items)


def test_folder_inside_another_is_discarded(tmp_path: Path) -> None:
    parent = tmp_path / "todo"
    parent.mkdir()
    child = parent / "sub"
    child.mkdir()
    apart = tmp_path / "aparte"
    apart.mkdir()
    for written_items in ([parent, child, apart], [child, parent, apart]):
        config = documents_config({"documentos": {"carpetas": [str(folder) for folder in written_items]}})
        assert config.folders == (parent.resolve(), apart.resolve())

    config = documents_config({"documentos": {"carpetas": ["C:\\fantasma\\todo", "C:\\fantasma\\todo2"]}})
    assert config.folders == (Path("C:\\fantasma\\todo"), Path("C:\\fantasma\\todo2"))


def test_nesting_also_appears_in_those_that_do_not_exist() -> None:
    config = documents_config({"documentos": {"carpetas": ["C:\\fantasma\\todo\\sub", "C:\\fantasma\\todo"]}})
    assert config.folders == (Path("C:\\fantasma\\todo"),)


def test_a_nonexistent_folder_is_absolutely_preserved(tmp_path: Path) -> None:
    phantom = tmp_path / "disco_externo" / "papeles"
    config = documents_config({"documentos": {"carpetas": [str(phantom)]}})
    assert len(config.folders) == 1
    assert config.folders[0].is_absolute()
    assert config.folders[0].name == "papeles"


def test_nonexistent_folder_without_double_dots_still_valid() -> None:
    config = documents_config({"documentos": {"carpetas": ["C:\\papeles\\no_existe"]}})
    assert config.folders == (Path("C:\\papeles\\no_existe"),)


def test_a_full_drive_and_a_very_long_path_pass_the_parse() -> None:
    assert documents_config({"documentos": {"carpetas": ["C:\\"]}}).folders == (Path("C:\\"),)
    long = "C:\\" + "\\".join(["carpeta_con_nombre_larguisimo"] * 12)
    assert len(long) > 260
    assert documents_config({"documentos": {"carpetas": [long]}}).folders == (Path(long),)


def test_path_to_file_arrives_as_valid_folder(tmp_path: Path) -> None:
    file = tmp_path / "notas.txt"
    file.write_text("hola", encoding="utf-8")
    config = documents_config({"documentos": {"carpetas": [str(file)]}})
    assert config.folders == (file.resolve(),)


def test_a_folder_name_with_two_dots_inside_still_works(tmp_path: Path) -> None:
    folder = tmp_path / "copias..viejas"
    folder.mkdir()
    config = documents_config({"documentos": {"carpetas": [str(folder)]}})
    assert config.folders == (folder.resolve(),)


@pytest.mark.parametrize(
    "folder",
    [
        "C:\\papeles\\..\\..\\..\\Windows\\System32",
        "C:/papeles/../Windows",
        "C:\\papeles\\..",
        "C:\\Windows\\..\\Windows",
    ],
)
def test_folder_with_two_dots_fails(folder: str) -> None:
    with pytest.raises(InvalidDocumentsConfig, match="carpetas") as excinfo:
        documents_config({"documentos": {"carpetas": [folder]}})
    assert ".." in str(excinfo.value)


def test_two_dots_are_rejected_before_resolving_because_resolve_does_not_catch_it() -> None:
    gap = "C:\\papeles\\..\\..\\..\\Windows\\System32"
    assert not Path("C:\\papeles").exists(), "la prueba necesita que C:\\papeles no exista"
    evaluated = evaluate_path(gap)
    assert isinstance(evaluated, EvaluatedPath), "ya no resuelve: revisar _tiene_dos_puntos"
    assert evaluated.resolved == Path("C:\\Windows\\System32")
    with pytest.raises(InvalidDocumentsConfig, match="carpetas"):
        documents_config({"documentos": {"carpetas": [gap]}})


def test_extensions_normalized_to_lowercase_and_dot() -> None:
    config = documents_config({"documentos": {"extensiones": ["MD", ".TXT", "  Pdf  "]}})
    assert config.extensions == (".md", ".txt", ".pdf")


def test_extensions_that_are_not_list_fail() -> None:
    with pytest.raises(InvalidDocumentsConfig, match="lista") as excinfo:
        documents_config({"documentos": {"extensiones": ".md"}})
    assert "extensiones" in str(excinfo.value)
    assert ".md" in str(excinfo.value), "el aviso ensena el valor, como hace _entero"


def test_non_textual_extension_fails() -> None:
    with pytest.raises(InvalidDocumentsConfig, match="extensiones"):
        documents_config({"documentos": {"extensiones": [7]}})


@pytest.mark.parametrize("extension", ["", "   ", "."])
def test_empty_extension_fails(extension: str) -> None:
    with pytest.raises(InvalidDocumentsConfig, match="extensiones"):
        documents_config({"documentos": {"extensiones": [extension]}})


def test_extensions_are_deduplicated_while_preserving_order() -> None:
    config = documents_config({"documentos": {"extensiones": [".md", "MD", ".txt", ".Md"]}})
    assert config.extensions == (".md", ".txt")


@pytest.mark.parametrize(
    "extension",
    ["*", ".m*", "?", ".m?", ".md/.txt", ".md\\.txt", ". md", ".m d", ".md\ttab"],
)
def test_extension_with_wildcard_or_space_separator_fails(extension: str) -> None:
    with pytest.raises(InvalidDocumentsConfig, match="extensiones") as excinfo:
        documents_config({"documentos": {"extensiones": [extension]}})
    assert repr(extension) in str(excinfo.value)


def test_empty_extension_list_is_allowed() -> None:
    assert documents_config({"documentos": {"extensiones": []}}).extensions == ()


def test_active_false_preserves_valid_items(tmp_path: Path) -> None:
    folder = tmp_path / "papeles"
    folder.mkdir()
    config = documents_config(
        {
            "documentos": {
                "activa": False,
                "trozos": 7,
                "carpetas": [str(folder)],
                "extensiones": ["MD"],
                "tope_mb": 25,
            }
        }
    )
    assert config == DocumentsConfig(
        active=False,
        chunks=7,
        folders=(folder.resolve(),),
        extensions=(".md",),
        mb_limit=25,
    )


def test_active_false_discards_invalid_without_launching(tmp_path: Path) -> None:
    folder = tmp_path / "papeles"
    folder.mkdir()
    config = documents_config(
        {
            "documentos": {
                "activa": False,
                "trozos": 999,
                "carpetas": ["papeles\\relativa", str(folder), "C:\\papeles\\NUL"],
                "extensiones": [""],
                "tope_mb": 0,
            }
        }
    )
    assert config.folders == (folder.resolve(),)
    assert (config.chunks, config.mb_limit) == (3, 10)
    assert config.extensions == DEFAULT_EXTENSIONS


def test_active_true_continues_launching_despite_shutdown_forgets() -> None:
    with pytest.raises(InvalidDocumentsConfig, match="carpetas"):
        documents_config({"documentos": {"activa": True, "carpetas": ["papeles\\relativa"]}})


def _written(tmp_path: Path, content: str, folders: list[str]) -> str:
    file = tmp_path / "proveedores.toml"
    file.write_bytes(content.encode("utf-8"))
    write_folders(file, folders)
    return file.read_bytes().decode("utf-8")


def _rejects(tmp_path: Path, content: str, folders: list[str], chunk: str) -> None:
    file = tmp_path / "proveedores.toml"
    raw_value = content.encode("utf-8")
    file.write_bytes(raw_value)

    with pytest.raises(InvalidDocumentsConfig, match=chunk):
        write_folders(file, folders)

    assert file.read_bytes() == raw_value


def test_write_regenerates_only_that_assignment(tmp_path: Path) -> None:
    output = _written(
        tmp_path,
        '[[proveedor]]\nid = "local"\n\n'
        "[documentos]\n# una nota del usuario\ntrozos = 5\n"
        'carpetas = ["C:/viejo"]\ntope_mb = 7\n\n'
        "[memoria]\nactiva = true\n",
        ["C:/uno", "D:/dos"],
    )

    data = tomllib.loads(output)
    assert data["documentos"]["carpetas"] == ["C:/uno", "D:/dos"]
    assert (data["documentos"]["trozos"], data["documentos"]["tope_mb"]) == (5, 7)
    assert data["memoria"] == {"activa": True}
    assert data["proveedor"][0]["id"] == "local"
    assert "# una nota del usuario" in output


def test_empty_list_leaves_assignment_empty_and_does_not_delete_field(tmp_path: Path) -> None:
    output = _written(tmp_path, '[documentos]\ncarpetas = ["C:/viejo"]\n', [])

    assert tomllib.loads(output)["documentos"]["carpetas"] == []


def test_without_file_only_section_written(tmp_path: Path) -> None:
    file = tmp_path / "proveedores.toml"

    write_folders(file, ["C:/uno"])

    assert file.read_text(encoding="utf-8") == '[documentos]\ncarpetas = ["C:/uno"]\n'


def test_without_section_append_to_end_without_touching_top(tmp_path: Path) -> None:
    output = _written(tmp_path, '[[proveedor]]\nid = "local"\n', ["C:/uno"])

    assert output == '[[proveedor]]\nid = "local"\n\n[documentos]\ncarpetas = ["C:/uno"]\n'


def test_a_file_without_a_final_line_break_does_not_attach_the_section_to_the_last_line(
    tmp_path: Path,
) -> None:
    output = _written(tmp_path, '[[proveedor]]\nid = "local"', ["C:/uno"])

    assert tomllib.loads(output)["documentos"]["carpetas"] == ["C:/uno"]
    assert output.startswith('[[proveedor]]\nid = "local"\n\n[documentos]')


def test_the_utf8_bom_does_not_leak_in_the_rewrite(tmp_path: Path) -> None:
    output = _written(tmp_path, "\ufeff[documentos]\ntope_mb = 7\n", ["C:/uno"])

    assert "\ufeff" not in output
    assert tomllib.loads(output)["documentos"] == {"carpetas": ["C:/uno"], "tope_mb": 7}


def test_the_crlf_of_the_rest_of_the_file_are_preserved(tmp_path: Path) -> None:
    file = tmp_path / "proveedores.toml"
    file.write_bytes(b'[[proveedor]]\r\nid = "local"\r\n\r\n[documentos]\r\ntope_mb = 7\r\n')

    write_folders(file, ["C:/uno"])

    assert file.read_bytes() == (
        b'[[proveedor]]\r\nid = "local"\r\n\r\n[documentos]\ncarpetas = ["C:/uno"]\ntope_mb = 7\n'
    )


def test_a_header_with_spaces_and_comment_is_recognized(tmp_path: Path) -> None:
    output = _written(tmp_path, "  [ documentos ]   # mis carpetas\ntope_mb = 7\n", ["C:/uno"])

    assert tomllib.loads(output)["documentos"] == {"carpetas": ["C:/uno"], "tope_mb": 7}
    assert output.count("[documentos]") == 1


def test_a_multiline_array_written_by_hand_is_regenerated_whole(tmp_path: Path) -> None:
    output = _written(
        tmp_path,
        '[documentos]\ncarpetas = [\n  "C:/viejo",\n  "D:/otra",\n]\ntope_mb = 7\n',
        ["C:/uno"],
    )

    assert tomllib.loads(output)["documentos"] == {"carpetas": ["C:/uno"], "tope_mb": 7}
    assert "C:/viejo" not in output


def test_a_non_table_document_is_rejected_without_touching_the_file(
    tmp_path: Path,
) -> None:
    _rejects(tmp_path, "[[documentos]]\ntrozos = 3\n", ["C:/uno"], "no es una tabla")


def test_already_invalid_folders_are_rejected_without_touching_the_file(tmp_path: Path) -> None:
    _rejects(tmp_path, '[documentos]\ncarpetas = "C:/x"\n', ["C:/uno"], "valor inv")
    _rejects(tmp_path, "[documentos]\ncarpetas = [1, 2]\n", ["C:/uno"], "valor inv")


def test_a_path_that_does_not_fit_in_a_toml_string_fails_to_be_written(
    tmp_path: Path,
) -> None:
    _rejects(tmp_path, "[documentos]\n", ["C:/a\nb"], "no produjo TOML v")


def test_does_not_write_if_rewrite_would_alter_another_section(tmp_path: Path) -> None:
    _rejects(
        tmp_path,
        '[asistente]\nnombre = """\n[documentos]\nalgo\n"""\n',
        ["C:/uno"],
        "otra secci",
    )


def test_does_not_write_if_rewrite_would_lose_a_key(tmp_path: Path) -> None:
    _rejects(
        tmp_path,
        '[documentos]\ncarpetas = ["C:/x"]  # ojo [aqui\ntope_mb = 7\n',
        ["C:/uno"],
        "tope_mb",
    )
    _rejects(
        tmp_path,
        '[documentos]\nnota = """\ncarpetas = ["C:/viejo"]\n"""\ntope_mb = 7\n',
        ["C:/uno"],
        "nota",
    )


def test_an_online_document_is_not_duplicated_silently(tmp_path: Path) -> None:
    _rejects(tmp_path, "documentos = { trozos = 5 }\n", ["C:/uno"], "no produjo TOML v")


def test_a_windows_path_with_inverted_bars_escapes_and_returns(
    tmp_path: Path,
) -> None:
    written = _written(tmp_path, "", [r"C:\Users\yo\papeles"])

    assert written == '[documentos]\ncarpetas = ["C:\\\\Users\\\\yo\\\\papeles"]\n'
    assert tomllib.loads(written)["documentos"]["carpetas"] == [r"C:\Users\yo\papeles"]
    _rejects(tmp_path, "", ["C:\\a\nb"], "no produjo TOML v")


def test_click_add_folder_three_times_does_not_bloat_file(tmp_path: Path) -> None:
    base = "[documentos]\ntope_mb = 7\n\nnota = 1\n\n[memoria]\nactiva = true\n"
    file = tmp_path / "proveedores.toml"
    file.write_bytes(base.encode("utf-8"))

    pasts = []
    for _ in range(3):
        write_folders(file, ["C:/papeles"])
        pasts.append(file.read_bytes())

    assert pasts[0] == pasts[1] == pasts[2]
    text = pasts[2].decode("utf-8")
    assert text == ('[documentos]\ncarpetas = ["C:/papeles"]\ntope_mb = 7\nnota = 1\n\n[memoria]\nactiva = true\n')
    assert sum(1 for line in text.splitlines() if not line.strip()) == 1
    assert "\n\n[memoria]" in text, "la seccion de abajo perdio su linea en blanco"


def test_documents_inside_a_multiline_string_are_not_written_halfway(
    tmp_path: Path,
) -> None:
    inside = 'nota = """\n[documentos]\ncarpetas = ["C:/uno"]\n"""\n'
    _rejects(tmp_path, inside, ["C:/uno"], "no guard")
    _rejects(tmp_path, inside, ["C:/dos"], "alter")


def test_a_toml_already_broken_on_disk_is_said_with_the_file_name(
    tmp_path: Path,
) -> None:
    file = tmp_path / "proveedores.toml"
    file.write_text('[[proveedor\nid = "x"\n', encoding="utf-8")

    with pytest.raises(UnreadableToml, match=r"proveedores\.toml"):
        write_folders(file, ["C:/uno"])
