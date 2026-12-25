import _winapi
import ast
import asyncio
import ctypes
import os
import sqlite3
from collections.abc import Iterable
from pathlib import Path

import pytest

from proyecto_y.config.permissions import PermissionsConfig
from proyecto_y.domain.streaming import CancelToken
from proyecto_y.permissions.guardian import (
    Guardian,
    PermissionConfirmer,
    PermissionDecision,
    PermissionRequest,
    PermissionResponse,
    Verdict,
)
from proyecto_y.storage.db import _MIGRATIONS, open_db
from proyecto_y.storage.repositories import ActionsRepository, ConversationRepository
from proyecto_y.tools import files as file_module
from proyecto_y.tools.files import (
    BYTES_LIMIT,
    BYTES_MARKER,
    ENTRIES_LIMIT,
    LINES_LIMIT,
    LINES_MARKER,
    LIST_NAME,
    NO_PATH_RESULT,
    READ_NAME,
    DoneAction,
    ListFolder,
    ReadFile,
)
from proyecto_y.tools.registry import Tool


class FakeConfirmer:
    def __init__(self, response: PermissionResponse) -> None:
        self.response = response
        self.requests: list[tuple[int, PermissionRequest]] = []

    async def __call__(self, conv_id: int, request: PermissionRequest) -> PermissionResponse:
        self.requests.append((conv_id, request))
        return self.response


class Workshop:
    def __init__(self, root: Path, conn: sqlite3.Connection) -> None:
        self.root = root
        self.profile = root / "perfil"
        self.appdata = self.profile / "AppData" / "Roaming"
        self.local = self.profile / "AppData" / "Local"
        self.work = root / "trabajo"
        self.outside = root / "fuera"
        for folder in (self.profile, self.appdata, self.local, self.work, self.outside):
            folder.mkdir(parents=True, exist_ok=True)
        self.conn = conn
        self.conv = ConversationRepository(conn).create("charla")
        self.conversation_actions = ActionsRepository(conn)

    def file(self, relative: str, content: str = "hola") -> Path:
        destination = self.root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8", newline="")
        return destination

    def bytes(self, relative: str, content: bytes) -> Path:
        destination = self.root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        return destination

    def folder(self, relative: str) -> Path:
        destination = self.root / relative
        destination.mkdir(parents=True, exist_ok=True)
        return destination

    def guardian(
        self,
        *,
        folders: Iterable[Path | str] = (),
        cancel: Iterable[Path | str] = (),
        confirmer: PermissionConfirmer | None = None,
        seconds: float = 5.0,
    ) -> Guardian:
        return Guardian(
            PermissionsConfig(
                folders=tuple(str(c) for c in folders),
                denied_folders=(),
                override_protected=tuple(str(a) for a in cancel),
            ),
            confirmer=confirmer,
            seconds=seconds,
        )

    def read(self, **kwargs: object) -> ReadFile:
        guardian = self.guardian(**kwargs)  # type: ignore[arg-type]
        return ReadFile(guardian, self.conversation_actions).for_(self.conv)

    def list_(self, **kwargs: object) -> ListFolder:
        guardian = self.guardian(**kwargs)  # type: ignore[arg-type]
        return ListFolder(guardian, self.conversation_actions).for_(self.conv)

    def rows(self) -> list[sqlite3.Row]:
        return self.conversation_actions.last_items()

    def row(self) -> sqlite3.Row:
        rows = self.rows()
        assert len(rows) == 1, f"se esperaba UNA fila por intento, hay {len(rows)}"
        return rows[0]


@pytest.fixture
def workshop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Workshop:
    created = Workshop(tmp_path, open_db(tmp_path / "acciones.db"))
    monkeypatch.setenv("USERPROFILE", str(created.profile))
    monkeypatch.setenv("APPDATA", str(created.appdata))
    monkeypatch.setenv("LOCALAPPDATA", str(created.local))
    return created


def _always_allow() -> FakeConfirmer:
    return FakeConfirmer(PermissionResponse(PermissionDecision.ALWAYS))


def _allow_once() -> FakeConfirmer:
    return FakeConfirmer(PermissionResponse(PermissionDecision.ONE_TIME))


async def _run(tool: Tool, path: Path | str) -> str:
    return await tool.run({"ruta": str(path)}, CancelToken())


def _body(output: str) -> str:
    return output.split("---\n", 1)[1]


SOURCE = Path(file_module.__file__).read_text(encoding="utf-8")
TREE = ast.parse(SOURCE, filename=file_module.__file__)


def _categories() -> dict[str, ast.ClassDef]:
    return {n.name: n for n in ast.walk(TREE) if isinstance(n, ast.ClassDef)}


def _methods(category: ast.ClassDef) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    return {n.name: n for n in category.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)}


def _calls(node: ast.AST, names: tuple[str, ...]) -> list[tuple[int, str]]:
    found_items: list[tuple[int, str]] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and child.func.attr in names:
            found_items.append((child.lineno, child.func.attr))
    return sorted(found_items)


def _subclasses() -> list[ast.ClassDef]:
    return [
        category
        for category in _categories().values()
        if any(isinstance(base, ast.Name) and base.id == "_FilesTool" for base in category.bases)
    ]


def _constants(category: ast.ClassDef) -> dict[str, object]:
    values: dict[str, object] = {}
    for node in category.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values[target.id] = node.value.value
    return values


CHECK_RESULTS = frozenset(
    {
        "leido",
        "listado",
        "denegado_duro",
        "denegado_protegido",
        "denegado",
        "una_vez",
        "recordado",
        "timeout",
        "rechazado",
    }
)


def test_nine_results_remain_those_of_schema() -> None:
    sql = "\n".join(_MIGRATIONS)
    for value in CHECK_RESULTS:
        assert f"'{value}'" in sql, value


def test_each_subclass_declares_how_it_is_recorded_and_how_it_is_denied() -> None:
    for category in _subclasses():
        constants = _constants(category)
        success = constants.get("_SUCCESS")
        negated = constants.get("_NEGATED")
        assert isinstance(success, str) and success in CHECK_RESULTS, category.name
        assert isinstance(negated, str) and negated.strip(), category.name


def test_no_subclass_redefines_the_authorized_path() -> None:
    subclasses = _subclasses()
    assert {c.name for c in subclasses} == {"ReadFile", "ListFolder"}
    for category in subclasses:
        methods = set(_methods(category))
        assert methods & {"run", "_authorize", "_register", "para"} == set(), category.name
        assert "_act" in methods, category.name


def test_act_only_invoked_after_verdict_check() -> None:
    base = _categories()["_FilesTool"]
    run = _methods(base)["run"]
    steps = _calls(run, ("_authorize", "_act"))
    assert [name for _, name in steps] == ["_authorize", "_act"]
    guards = [
        node
        for node in ast.walk(run)
        if isinstance(node, ast.If)
        and any(isinstance(child, ast.Attribute) and child.attr == "granted" for child in ast.walk(node.test))
    ]
    assert len(guards) == 1
    assert steps[0][0] < guards[0].lineno < steps[1][0]
    assert _calls(TREE, ("_act",)) == [steps[1]]


async def test_a_denial_does_not_reach_to_touch_the_disk(workshop: Workshop) -> None:
    secret = workshop.file("fuera/secreto.txt", "dni 12345678Z")

    class Spy(ReadFile):
        touched = False

        def _act(self, resolved: Path) -> tuple[str, str]:
            type(self).touched = True
            return super()._act(resolved)

    guardian = workshop.guardian(folders=[workshop.work])
    tool = Spy(guardian, workshop.conversation_actions).for_(workshop.conv)
    output = await _run(tool, secret)

    assert Spy.touched is False
    assert "dni" not in output


async def test_registering_to_the_turn_notifies_the_guardian(workshop: Workshop) -> None:
    turns: list[int] = []

    class SpyGuardian(Guardian):
        def new_turn(self, conv_id: int) -> None:
            turns.append(conv_id)
            super().new_turn(conv_id)

    guardian = SpyGuardian(PermissionsConfig((), (), ()))
    tool = ReadFile(guardian, workshop.conversation_actions)
    assert turns == []

    bound_item = tool.for_(9)

    assert turns == [9]
    assert bound_item is not tool


def test_read_description_is_conservative_and_requests_absolute_path() -> None:
    spec = ReadFile(Guardian(PermissionsConfig((), (), ()))).spec()
    assert spec.name == READ_NAME
    assert "absoluta" in spec.description
    assert spec.input_schema["properties"]["ruta"]["type"] == "string"
    assert spec.input_schema["required"] == ["ruta"]


async def test_an_allowed_read_returns_with_header_and_content(workshop: Workshop) -> None:
    notes = workshop.file("trabajo/notas.txt", "hola\nmundo\n")
    tool = workshop.read(folders=[workshop.work])

    output = await _run(tool, notes)

    assert str(notes.resolve()) in output
    assert f"tamaño: {notes.stat().st_size} bytes" in output
    assert "recortado: no" in output
    assert _body(output) == "hola\nmundo\n"
    row = workshop.row()
    assert (row["herramienta"], row["resultado"], row["fuente"]) == (
        READ_NAME,
        "leido",
        "permitida",
    )
    assert row["conv_id"] == workshop.conv


async def test_the_row_carries_the_requested_and_resolved_when_they_diverge(workshop: Workshop) -> None:
    real = workshop.folder("trabajo/real")
    notes = workshop.file("trabajo/real/notas.txt", "hola")
    _winapi.CreateJunction(str(real), str(workshop.work / "atajo"))
    requested = workshop.work / "atajo" / "notas.txt"
    tool = workshop.read(folders=[workshop.work])

    output = await _run(tool, requested)

    row = workshop.row()
    assert row["ruta_pedida"] == str(requested)
    assert row["ruta_resuelta"] == str(notes.resolve())
    assert str(notes.resolve()) in output


async def test_opens_resolved_path_and_not_requested_path(workshop: Workshop, monkeypatch: pytest.MonkeyPatch) -> None:
    real = workshop.folder("trabajo/real")
    notes = workshop.file("trabajo/real/notas.txt", "hola")
    _winapi.CreateJunction(str(real), str(workshop.work / "atajo"))
    requested = workshop.work / "atajo" / "notas.txt"
    tool = workshop.read(folders=[workshop.work])
    open_it: list[str] = []
    original = open

    def spy(file, *args, **kwargs):  # type: ignore[no-untyped-def]
        open_it.append(str(file))
        return original(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", spy)
    await _run(tool, requested)

    assert str(notes.resolve()) in open_it
    assert str(requested) not in open_it


async def test_the_size_exits_the_already_open_descriptor(workshop: Workshop, monkeypatch: pytest.MonkeyPatch) -> None:
    notes = workshop.file("trabajo/notas.txt", "hola")
    target = str(notes.resolve())
    tool = workshop.read(folders=[workshop.work])
    open_it: list[int] = []
    measured: list[int] = []
    open_original, stat_original, fstat_original = open, os.stat, os.fstat

    def spy_open(file, *args, **kwargs):  # type: ignore[no-untyped-def]
        handler = open_original(file, *args, **kwargs)
        if str(file) == target:
            open_it.append(handler.fileno())
        return handler

    def forbidden(path, *args, **kwargs):  # type: ignore[no-untyped-def]
        if open_it and str(path) == target:
            raise AssertionError(f"el tamano se pregunto por la ruta: {path!r}")
        return stat_original(path, *args, **kwargs)

    def spy_fstat(descriptor, *args, **kwargs):  # type: ignore[no-untyped-def]
        measured.append(descriptor)
        return fstat_original(descriptor, *args, **kwargs)

    monkeypatch.setattr("builtins.open", spy_open)
    monkeypatch.setattr(os, "stat", forbidden)
    monkeypatch.setattr(os, "fstat", spy_fstat)
    output = await _run(tool, notes)

    assert "tamaño: 4 bytes" in output
    assert open_it, "no se llego a abrir el fichero"
    assert open_it[0] in measured, "el tamano no salio del descriptor abierto"


@pytest.mark.parametrize(("leftovers", "kb"), [(500, "5.9"), (2777, "32.5")])
async def test_line_limit_trims_by_half_with_two_digits(workshop: Workshop, leftovers: int, kb: str) -> None:
    lines = [f"linea {i:05d}" for i in range(LINES_LIMIT + leftovers)]
    length = workshop.file("trabajo/largo.txt", "\n".join(lines))
    tool = workshop.read(folders=[workshop.work])

    output = await _run(tool, length)

    assert "recortado: sí" in output
    body = _body(output).split("\n")
    half = LINES_LIMIT // 2
    assert body[:half] == lines[:half]
    assert body[half + 1 :] == lines[-half:]
    omitted_items = lines[half:-half]
    assert len(omitted_items) == leftovers
    assert body[half] == LINES_MARKER.format(lines=leftovers, kb=kb)
    assert f"{leftovers} líneas" in body[half]
    assert f"{kb} KB" in body[half]
    assert kb == f"{len('\n'.join(omitted_items).encode('utf-8')) / 1024:.1f}"


async def test_a_single_omitted_line_is_said_in_singular(workshop: Workshop) -> None:
    lines = [f"linea {i:05d}" for i in range(LINES_LIMIT + 1)]
    exact_fit = workshop.file("trabajo/justo.txt", "\n".join(lines))
    tool = workshop.read(folders=[workshop.work])

    output = await _run(tool, exact_fit)

    body = _body(output).split("\n")
    marker = body[LINES_LIMIT // 2]
    assert "se omitió 1 línea" in marker
    assert "líneas" not in marker


@pytest.mark.parametrize(("blocks", "kb"), [(400, "144.0"), (700, "444.0")])
async def test_the_byte_limit_truncates_at_end_and_states_remaining_amount(
    workshop: Workshop, blocks: int, kb: str
) -> None:
    line = b"x" * 1023 + b"\n"
    fat = workshop.bytes("trabajo/gordo.txt", line * blocks)
    size = fat.stat().st_size
    assert size == blocks * 1024
    tool = workshop.read(folders=[workshop.work])

    output = await _run(tool, fat)

    assert "recortado: sí" in output
    body = _body(output).split("\n")
    displayed = body[:-1]
    assert len(displayed) == BYTES_LIMIT // 1024
    omitted = size - len("\n".join(displayed).encode("utf-8"))
    assert body[-1] == BYTES_MARKER.format(kb=kb)
    assert f"{kb} KB" in body[-1]
    assert kb == f"{omitted / 1024:.1f}"


async def test_a_file_exactly_at_the_limit_is_not_marked_trimmed(workshop: Workshop) -> None:
    exact = workshop.bytes("trabajo/exacto.txt", b"a" * BYTES_LIMIT)
    tool = workshop.read(folders=[workshop.work])

    output = await _run(tool, exact)

    assert "recortado: no" in output
    assert len(_body(output)) == BYTES_LIMIT


async def test_a_byte_exceeding_the_limit_is_already_trimmed(workshop: Workshop) -> None:
    one_more = workshop.bytes("trabajo/uno_mas.txt", b"a" * (BYTES_LIMIT + 1))
    tool = workshop.read(folders=[workshop.work])

    output = await _run(tool, one_more)

    assert "recortado: sí" in output
    assert "quedan menos de 0.1 KB sin leer" in _body(output)
    assert "0.0 KB" not in output


async def test_binary_returns_card_and_no_byte(workshop: Workshop) -> None:
    binary = workshop.bytes("trabajo/foto.png", b"\x89PNG\r\n\x1a\n\x00\x00secreto")
    tool = workshop.read(folders=[workshop.work])

    output = await _run(tool, binary)

    assert "binario: no se muestran bytes" in output
    assert "foto.png" in output
    assert f"tamaño: {binary.stat().st_size} bytes" in output
    assert "secreto" not in output
    assert workshop.row()["resultado"] == "leido"


async def test_binary_smell_only_checks_first_8_kb(workshop: Workshop) -> None:
    window = 8 * 1024
    tardy = workshop.bytes("trabajo/tardio.log", b"a" * window + b"\x00" + b"final")
    tool = workshop.read(folders=[workshop.work])

    output = await _run(tool, tardy)

    assert "binario: no se muestran bytes" not in output
    assert _body(output).startswith("a" * 100)
    soon = workshop.bytes("trabajo/pronto.bin", b"a" * (window - 1) + b"\x00" + b"final")
    assert "binario: no se muestran bytes" in await _run(tool, soon)


async def test_a_file_with_bom_loses_the_bom(workshop: Workshop) -> None:
    conbom = workshop.bytes("trabajo/bom.txt", "hola".encode("utf-8-sig"))
    tool = workshop.read(folders=[workshop.work])

    output = await _run(tool, conbom)

    assert _body(output) == "hola"
    assert "codificación: utf-8-sig" in output


async def test_a_cp_1252_file_is_read_without_mojibake(workshop: Workshop) -> None:
    old = workshop.bytes("trabajo/viejo.txt", "año, café".encode("cp1252"))
    tool = workshop.read(folders=[workshop.work])

    output = await _run(tool, old)

    assert _body(output) == "año, café"
    assert "codificación: cp1252" in output


async def test_what_does_not_decode_in_any_of_the_three_is_binary(workshop: Workshop) -> None:
    rare = workshop.bytes("trabajo/raro.dat", b"\x81\x8d\x8f\x90\x9d")
    tool = workshop.read(folders=[workshop.work])

    output = await _run(tool, rare)

    assert "binario: no se muestran bytes" in output


async def test_an_multibyte_match_against_the_limit_does_not_corrupt_the_file(workshop: Workshop) -> None:
    content = "a" + "ñ" * BYTES_LIMIT
    match = workshop.file("trabajo/partido.txt", content)
    tool = workshop.read(folders=[workshop.work])

    output = await _run(tool, match)

    assert "codificación: utf-8" in output
    assert _body(output).startswith("a" + "ñ" * 10)


async def test_a_file_that_disappears_after_authorization_does_not_blow_up(workshop: Workshop) -> None:
    notes = workshop.file("trabajo/notas.txt", "hola")

    class GuardianThatDeletes(Guardian):
        async def authorize(self, raw_text: str, **kwargs: object) -> Verdict:
            verdict = await super().authorize(raw_text, **kwargs)  # type: ignore[arg-type]
            Path(verdict.resolved).unlink()
            return verdict

    guardian = GuardianThatDeletes(PermissionsConfig((str(workshop.work),), (), ()))
    tool = ReadFile(guardian, workshop.conversation_actions).for_(workshop.conv)
    output = await _run(tool, notes)

    assert output.startswith("no se pudo leer")
    row = workshop.row()
    assert row["resultado"] == "leido"
    assert "no se pudo leer" in row["detalle"]


async def test_reading_a_folder_is_a_readable_error(workshop: Workshop) -> None:
    tool = workshop.read(folders=[workshop.work])

    output = await _run(tool, workshop.work)

    assert output.startswith("no se pudo leer")


async def test_no_path_no_attempt_or_row(workshop: Workshop) -> None:
    tool = workshop.read(folders=[workshop.work])

    output = await tool.run({}, CancelToken())

    assert output == NO_PATH_RESULT
    assert workshop.rows() == []


async def test_t_1_inside_allowed_folder_not_read_even_when_asked(
    workshop: Workshop,
) -> None:
    key = workshop.file("perfil/AppData/Roaming/Microsoft/Protect/S-1-5/masterkey", "secreto")
    confirmer = _always_allow()
    tool = workshop.read(folders=[workshop.appdata], confirmer=confirmer)

    output = await _run(tool, key)

    assert "protegido siempre" in output
    assert "secreto" not in output
    assert confirmer.requests == []
    row = workshop.row()
    assert (row["resultado"], row["fuente"]) == ("denegado_duro", "denegada_dura")


async def test_t2_inside_allowed_folder_sends_to_toml(workshop: Workshop) -> None:
    environment = workshop.file("trabajo/.env", "TOKEN=abracadabra")
    confirmer = _always_allow()
    tool = workshop.read(folders=[workshop.work], confirmer=confirmer)

    output = await _run(tool, environment)

    assert "anular_protegidos" in output
    assert "abracadabra" not in output
    assert confirmer.requests == []
    row = workshop.row()
    assert (row["resultado"], row["fuente"]) == ("denegado_protegido", "denegada_protegida")


async def test_outside_allowed_folders_without_authorizer(workshop: Workshop) -> None:
    foreign = workshop.file("fuera/ajeno.txt", "secreto")
    tool = workshop.read(folders=[workshop.work], confirmer=None)

    output = await _run(tool, foreign)

    assert "secreto" not in output
    row = workshop.row()
    assert (row["resultado"], row["fuente"]) == ("denegado", "denegada")


async def test_the_three_reasons_are_three_different_texts(workshop: Workshop) -> None:
    key = workshop.file("perfil/AppData/Roaming/Microsoft/Protect/masterkey")
    environment = workshop.file("trabajo/.env")
    foreign = workshop.file("fuera/ajeno.txt")
    tool = workshop.read(folders=[workshop.work, workshop.appdata], confirmer=None)

    texts = {await _run(tool, path) for path in (key, environment, foreign)}

    assert len(texts) == 3
    assert len(workshop.rows()) == 3


async def test_a_hostile_path_exits_rejected_and_its_row_has_no_resolved(
    workshop: Workshop,
) -> None:
    tool = workshop.read(folders=[workshop.work])

    output = await _run(tool, "trabajo\\relativa.txt")

    assert output.startswith("no se leyó")
    row = workshop.row()
    assert (row["resultado"], row["fuente"]) == ("rechazado", "rechazada")
    assert row["ruta_resuelta"] == ""


async def test_a_once_permission_is_recorded_as_such(workshop: Workshop) -> None:
    foreign = workshop.file("fuera/ajeno.txt", "hola")
    tool = workshop.read(folders=[workshop.work], confirmer=_allow_once())

    output = await _run(tool, foreign)

    assert _body(output) == "hola"
    row = workshop.row()
    assert (row["resultado"], row["fuente"]) == ("una_vez", "una_vez")


async def test_a_recorded_permission_is_noted_as_recorded(workshop: Workshop) -> None:
    foreign = workshop.file("fuera/ajeno.txt", "hola")
    tool = workshop.read(folders=[workshop.work], confirmer=_always_allow())

    await _run(tool, foreign)

    row = workshop.row()
    assert (row["resultado"], row["fuente"]) == ("recordado", "recordada")


async def test_an_expired_deadline_leaves_its_own_row(workshop: Workshop) -> None:
    async def sleepy(conv_id: int, request: PermissionRequest) -> PermissionResponse:
        await asyncio.sleep(10)
        return PermissionResponse(PermissionDecision.ALWAYS)

    foreign = workshop.file("fuera/ajeno.txt", "secreto")
    tool = workshop.read(folders=[workshop.work], confirmer=sleepy, seconds=0.01)

    output = await _run(tool, foreign)

    assert "secreto" not in output
    row = workshop.row()
    assert (row["resultado"], row["fuente"]) == ("timeout", "timeout")


async def test_without_action_repo_reading_continues(workshop: Workshop) -> None:
    notes = workshop.file("trabajo/notas.txt", "hola")
    guardian = workshop.guardian(folders=[workshop.work])
    tool = ReadFile(guardian).for_(workshop.conv)

    output = await _run(tool, notes)

    assert _body(output) == "hola"
    assert workshop.rows() == []


def test_list_description_requests_absolute_path() -> None:
    spec = ListFolder(Guardian(PermissionsConfig((), (), ()))).spec()
    assert spec.name == LIST_NAME
    assert "absoluta" in spec.description
    assert spec.input_schema["required"] == ["ruta"]


async def test_a_listing_orders_by_name_and_says_type_and_size(workshop: Workshop) -> None:
    workshop.file("trabajo/b.txt", "12345")
    workshop.folder("trabajo/a_carpeta")
    workshop.file("trabajo/c.txt", "1")
    tool = workshop.list_(folders=[workshop.work])

    output = await _run(tool, workshop.work)

    lines = [f for f in _body(output).split("\n") if f]
    assert [f.split()[1] for f in lines] == ["a_carpeta", "b.txt", "c.txt"]
    assert lines[0].startswith("carpeta")
    assert lines[1].startswith("fichero")
    assert "5 bytes" in lines[1]
    row = workshop.row()
    assert (row["herramienta"], row["resultado"]) == (LIST_NAME, "listado")
    assert "3 entradas" in row["detalle"]


async def test_list_does_not_enter_subfolders(workshop: Workshop) -> None:
    workshop.file("trabajo/visible.txt", "12345")
    workshop.file("trabajo/dentro/escondido.txt", "x")
    workshop.file("trabajo/dentro/.env", "SECRETO=1")
    tool = workshop.list_(folders=[workshop.work])

    output = await _run(tool, workshop.work)

    lines = [f for f in _body(output).split("\n") if f]
    assert [f.split()[1] for f in lines] == ["dentro", "visible.txt"]
    assert lines[0].startswith("carpeta")
    assert "escondido.txt" not in output
    assert ".env" not in output
    assert "entradas: 2" in output
    assert "protegida" not in output
    assert workshop.row()["detalle"] == "2 entradas"


async def test_list_has_limit_and_states_how_many_omitted(workshop: Workshop) -> None:
    for i in range(150):
        workshop.file(f"trabajo/f{i:04d}.txt", "x")
    tool = workshop.list_(folders=[workshop.work])

    output = await _run(tool, workshop.work)

    lines = [f for f in _body(output).split("\n") if f]
    assert len(lines) == 101
    assert lines[-1] == "... y 50 entradas más"
    assert "entradas: 150" in output
    assert "f0000.txt" in lines[0]
    assert "f0099.txt" in lines[99]
    assert "f0100.txt" not in output
    assert ENTRIES_LIMIT == 100


async def test_protected_names_are_omitted_with_count(workshop: Workshop) -> None:
    workshop.file("trabajo/.env", "TOKEN=x")
    workshop.file("trabajo/key4.db", "x")
    workshop.file("trabajo/notas.txt", "x")
    tool = workshop.list_(folders=[workshop.work])

    output = await _run(tool, workshop.work)

    assert ".env" not in output
    assert "key4.db" not in output
    assert "notas.txt" in output
    assert "2 entradas protegidas no listadas" in output


async def test_a_template_is_not_a_secret_and_if_listed_it_works(workshop: Workshop) -> None:
    workshop.file("trabajo/.env.example", "TOKEN=")
    tool = workshop.list_(folders=[workshop.work])

    output = await _run(tool, workshop.work)

    assert ".env.example" in output
    assert "protegidas" not in output


async def test_hidden_and_system_items_are_marked_instead_of_being_hidden(
    workshop: Workshop,
) -> None:
    hidden = workshop.file("trabajo/escondido.txt", "x")
    workshop.file("trabajo/normal.txt", "x")
    hidden_system = 0x2 | 0x4
    ok = ctypes.windll.kernel32.SetFileAttributesW(str(hidden), hidden_system)
    assert ok, "no se pudo marcar el fichero como oculto"
    tool = workshop.list_(folders=[workshop.work])

    output = await _run(tool, workshop.work)

    lines = {f.split()[1]: f for f in _body(output).split("\n") if f}
    assert "[oculto]" in lines["escondido.txt"]
    assert "[sistema]" in lines["escondido.txt"]
    assert "[oculto]" not in lines["normal.txt"]


async def test_listing_non_folder_is_readable_error(workshop: Workshop) -> None:
    notes = workshop.file("trabajo/notas.txt", "hola")
    tool = workshop.list_(folders=[workshop.work])

    output = await _run(tool, notes)

    assert output.startswith("no se pudo listar")


async def test_listing_outside_allowed_leaves_its_row(workshop: Workshop) -> None:
    tool = workshop.list_(folders=[workshop.work], confirmer=None)

    output = await _run(tool, workshop.outside)

    assert output.startswith("no se listó")
    row = workshop.row()
    assert (row["herramienta"], row["resultado"]) == (LIST_NAME, "denegado")


async def test_an_allowed_read_leaves_resolved_path_and_detail_at_last(
    workshop: Workshop,
) -> None:
    notes = workshop.file("trabajo/notas.txt", "hola\nmundo\n")
    tool = workshop.read(folders=[workshop.work])
    assert tool.last is None, "sin intento todavia no hay desenlace"

    await _run(tool, notes)

    assert tool.last == DoneAction(
        path=str(notes.resolve()),
        detail=f"{notes.stat().st_size} bytes",
        reason="",
    )


async def test_an_allowed_listing_leaves_the_entry_count_in_last(
    workshop: Workshop,
) -> None:
    workshop.file("trabajo/a.txt", "x")
    workshop.file("trabajo/b.txt", "x")
    tool = workshop.list_(folders=[workshop.work])

    await _run(tool, workshop.work)

    assert tool.last == DoneAction(path=str(workshop.work.resolve()), detail="2 entradas", reason="")


async def test_a_denied_read_leaves_the_requested_and_reason_in_last(
    workshop: Workshop,
) -> None:
    tool = workshop.read(folders=[workshop.work])

    output = await _run(tool, "trabajo\\relativa.txt")

    assert tool.last is not None
    assert (tool.last.path, tool.last.detail) == ("trabajo\\relativa.txt", "")
    assert tool.last.reason and tool.last.reason in output


async def test_a_denied_listing_does_not_leave_detail_in_last(workshop: Workshop) -> None:
    tool = workshop.list_(folders=[workshop.work], confirmer=None)

    await _run(tool, workshop.outside)

    assert tool.last is not None
    assert tool.last.detail == ""
    assert tool.last.reason != ""


async def test_last_is_from_bound_copy_and_not_filtered_between_turns(
    workshop: Workshop,
) -> None:
    notes = workshop.file("trabajo/notas.txt", "hola")
    shared = ReadFile(workshop.guardian(folders=[workshop.work]), workshop.conversation_actions)
    bound_item = shared.for_(workshop.conv)

    await _run(bound_item, notes)

    assert shared.last is None
    assert bound_item.last is not None


async def test_for_does_not_copy_last_of_shared(workshop: Workshop) -> None:
    notes = workshop.file("trabajo/notas.txt", "hola")
    shared = ReadFile(workshop.guardian(folders=[workshop.work]), workshop.conversation_actions)
    await _run(shared, notes)
    assert shared.last is not None

    bound_item = shared.for_(workshop.conv)

    assert bound_item.last is None


async def test_last_does_not_inherit_previous_attempt_without_path(workshop: Workshop) -> None:
    notes = workshop.file("trabajo/notas.txt", "hola")
    tool = workshop.read(folders=[workshop.work])
    await _run(tool, notes)
    assert tool.last is not None

    output = await tool.run({}, CancelToken())

    assert output == NO_PATH_RESULT
    assert tool.last is None


async def test_a_path_with_dots_resolves_to_the_canonical_in_last(workshop: Workshop) -> None:
    sub = workshop.folder("trabajo/sub")
    notes = workshop.file("trabajo/notas.txt", "hola")
    requested = sub / ".." / "notas.txt"
    tool = workshop.read(folders=[workshop.work])

    await _run(tool, requested)

    assert tool.last is not None
    assert str(requested) != str(notes.resolve()), "la prueba no dice nada si ya coinciden"
    assert tool.last.path == str(notes.resolve())


async def test_a_granted_read_that_fails_on_disk_sets_reason_in_last(
    workshop: Workshop,
) -> None:
    tool = workshop.read(folders=[workshop.work])

    output = await _run(tool, workshop.work)

    assert output.startswith("no se pudo leer")
    assert tool.last is not None
    assert tool.last.detail == ""
    assert tool.last.reason != ""
    assert tool.last.reason in output


async def test_an_granted_listing_that_fails_on_disk_leaves_reason_in_last(
    workshop: Workshop,
) -> None:
    notes = workshop.file("trabajo/notas.txt", "hola")
    tool = workshop.list_(folders=[workshop.work])

    output = await _run(tool, notes)

    assert output.startswith("no se pudo listar")
    assert tool.last is not None
    assert tool.last.detail == ""
    assert tool.last.reason != ""


async def test_the_file_that_disappears_after_authorizing_also_leaves_reason(
    workshop: Workshop,
) -> None:
    notes = workshop.file("trabajo/notas.txt", "hola")

    class GuardianThatDeletes(Guardian):
        async def authorize(self, raw_text: str, **kwargs: object) -> Verdict:
            verdict = await super().authorize(raw_text, **kwargs)  # type: ignore[arg-type]
            Path(verdict.resolved).unlink()
            return verdict

    guardian = GuardianThatDeletes(PermissionsConfig((str(workshop.work),), (), ()))
    tool = ReadFile(guardian, workshop.conversation_actions).for_(workshop.conv)

    await _run(tool, notes)

    row = workshop.row()
    assert row["resultado"] == "leido"
    assert tool.last is not None
    assert tool.last.reason != ""
