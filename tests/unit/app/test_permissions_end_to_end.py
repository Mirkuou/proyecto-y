import ast
import json
from collections.abc import AsyncIterator, Iterator, Sequence
from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot

import proyecto_y
from proyecto_y.app.bridge import Engine
from proyecto_y.boundary.config import BoundaryConfig, boundary_config
from proyecto_y.boundary.policy import ConfirmationResponse, UserDecision
from proyecto_y.config.permissions import PermissionsConfig, permissions_config
from proyecto_y.config.toml_io import read_toml
from proyecto_y.domain.messages import Message, ToolResultPart
from proyecto_y.domain.streaming import CancelToken, StreamEvent, ToolSpec
from proyecto_y.permissions.guardian import PermissionDecision, PermissionRequest, PermissionResponse
from proyecto_y.providers.catalog import ProviderCatalog
from proyecto_y.providers.estimation import estimate_tokens
from proyecto_y.providers.fake import FakeProvider
from proyecto_y.tools.files import READ_NAME

ONLY_LOCAL = """
[[proveedor]]
id            = "local"
tipo          = "ollama"
modelo        = "qwen3.5:9b"
context_limit = 32768
"""

DNI = "12345678Z"


@pytest.fixture
def engine(tmp_path: Path, qapp: object) -> Iterator[Engine]:
    config = tmp_path / "proveedores.toml"
    config.write_text(ONLY_LOCAL, encoding="utf-8")
    m = Engine(tmp_path / "t.db", config)
    m.start_up()
    yield m
    m.shut_down()


class _ToolProvider:
    def __init__(
        self,
        *,
        tool_name: str,
        arguments: str,
        final_text: str = "listo",
        name: str = "casa",
        is_remote: bool = False,
    ) -> None:
        self.name = name
        self.model = "fake-1"
        self.supports_tools = True
        self.supports_images = True
        self.context_limit = 8192
        self.is_remote = is_remote
        self.first = FakeProvider(name=name, tool_call=("t1", tool_name, arguments))
        self.following = FakeProvider(name=name, deltas=[final_text])
        self.calls = 0

    def count_tokens(self, messages: Sequence[Message]) -> int:
        return estimate_tokens(messages)

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        cancel: CancelToken,
    ) -> AsyncIterator[StreamEvent]:
        self.calls += 1
        double = self.first if self.calls == 1 else self.following
        async for event in double.stream(messages, tools=tools, cancel=cancel):
            yield event


def _install(
    engine: Engine,
    home: _ToolProvider,
    *,
    cloud: FakeProvider | None = None,
    config: BoundaryConfig | None = None,
    permissions: PermissionsConfig | None = None,
) -> None:
    providers: dict[str, object] = {"casa": home}
    if cloud is not None:
        providers["nube"] = cloud
    catalog = ProviderCatalog(providers)  # type: ignore[arg-type]
    engine._on_engine(
        lambda: engine.services.use_catalog(catalog, config or BoundaryConfig(), permissions or PermissionsConfig())
    )


def _reader(file: Path, **kwargs: object) -> _ToolProvider:
    return _ToolProvider(
        tool_name=READ_NAME,
        arguments=json.dumps({"ruta": str(file)}),
        **kwargs,  # type: ignore[arg-type]
    )


def _results(engine: Engine, conv: int) -> list[str]:
    last = engine.history(conv)[-1]
    return [p.content for p in last.content if isinstance(p, ToolResultPart)]


def _disk_permissions(engine: Engine) -> PermissionsConfig:
    return permissions_config(read_toml(engine.config_path()))


def test_the_premiere_question_remembers_in_the_toml_and_the_second_read_already_does_not_ask(
    qtbot: QtBot, engine: Engine, tmp_path: Path
) -> None:
    folder = tmp_path / "cuaderno"
    folder.mkdir()
    file = folder / "notas.txt"
    file.write_text("la lista de la compra", encoding="utf-8")
    home = _reader(file)
    _install(engine, home)
    conv = engine.create_conversation("estreno")

    requested_items: list[PermissionRequest] = []
    engine.requested_permission.connect(lambda _c, s: requested_items.append(s))

    with qtbot.waitSignal(engine.requested_permission, timeout=5000) as captured:
        engine.send(conv, "lee mis notas", None)
    conv_id, request = captured.args
    assert conv_id == conv
    assert request.tool == READ_NAME
    assert Path(request.folder) == folder
    assert request.files == (file.name,)
    assert request.always_grantable is True, "una carpeta normal SI se puede conceder"

    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        engine.answer_permission(conv, PermissionResponse(PermissionDecision.ALWAYS))

    rows = engine.action_rows()
    assert len(rows) == 1
    assert rows[0]["resultado"] == "recordado"
    assert rows[0]["fuente"] == "recordada"
    assert rows[0]["ruta_pedida"] == str(file)
    assert any("la lista de la compra" in text for text in _results(engine, conv))

    assert str(folder) in _disk_permissions(engine).folders

    home.calls = 0
    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        engine.send(conv, "léelas otra vez", None)

    assert len(requested_items) == 1, "la segunda lectura no vuelve a preguntar"
    rows = engine.action_rows()
    assert len(rows) == 2
    assert rows[0]["resultado"] == "leido", "la mas reciente primero"
    assert rows[0]["fuente"] == "permitida"


def test_a_credentials_store_inside_an_allowed_folder_neither_asks(
    qtbot: QtBot, engine: Engine, tmp_path: Path
) -> None:
    folder = tmp_path / "permitida"
    folder.mkdir()
    credential = folder / "Login Data"
    credential.write_bytes(b"no deberia leerse jamas")
    home = _reader(credential)
    _install(engine, home, permissions=PermissionsConfig(folders=(str(folder),)))
    conv = engine.create_conversation("credenciales")

    requested_items: list[PermissionRequest] = []
    engine.requested_permission.connect(lambda _c, s: requested_items.append(s))

    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        engine.send(conv, "lee las contraseñas del navegador", None)

    assert requested_items == [], "T1 no pregunta: no hay clic que pueda abrirlo"
    rows = engine.action_rows()
    assert len(rows) == 1
    assert rows[0]["resultado"] == "denegado_duro"
    assert rows[0]["fuente"] == "denegada_dura"

    texts = _results(engine, conv)
    assert len(texts) == 1
    assert "protegido siempre" in texts[0]
    assert "no puede leerse ni dando permiso" in texts[0]
    assert "fuera de las carpetas permitidas" not in texts[0]
    assert "no deberia leerse jamas" not in texts[0], "ni un byte del fichero"


def test_after_denying_same_path_does_not_ask_again_in_same_chat(qtbot: QtBot, engine: Engine, tmp_path: Path) -> None:
    folder = tmp_path / "privado"
    folder.mkdir()
    file = folder / "diario.txt"
    file.write_text("cosas mias", encoding="utf-8")
    home = _reader(file)
    _install(engine, home)
    conv = engine.create_conversation("back-off")

    requested_items: list[PermissionRequest] = []
    engine.requested_permission.connect(lambda _c, s: requested_items.append(s))

    with qtbot.waitSignal(engine.requested_permission, timeout=5000):
        engine.send(conv, "lee mi diario", None)
    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        engine.answer_permission(conv, PermissionResponse(PermissionDecision.DENY))

    assert engine.action_rows()[0]["resultado"] == "denegado"

    home.calls = 0
    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        engine.send(conv, "venga, léelo", None)

    assert len(requested_items) == 1, "la misma ruta ya no se repregunta en esta sesión"
    rows = engine.action_rows()
    assert len(rows) == 2
    assert rows[0]["resultado"] == "denegado"
    assert "ya lo denegaste en esta sesión" in str(rows[0]["detalle"])
    assert "cosas mias" not in "".join(_results(engine, conv))
    assert _disk_permissions(engine).denied_folders == (), "sin la casilla no se escribe el TOML"


def test_dni_read_from_disk_that_model_cites_jumps_boundary(qtbot: QtBot, engine: Engine, tmp_path: Path) -> None:
    folder = tmp_path / "papeles"
    folder.mkdir()
    file = folder / "ficha.txt"
    file.write_text(f"titular: Marco\ndni: {DNI}\n", encoding="utf-8")
    home = _reader(file, final_text=f"la ficha dice que el dni es {DNI}")
    cloud = FakeProvider(name="nube", is_remote=True, deltas=["recibido"])
    _install(
        engine,
        home,
        cloud=cloud,
        config=boundary_config({"delegacion": {"modo": "activo"}}),
        permissions=PermissionsConfig(folders=(str(folder),)),
    )
    conv = engine.create_conversation("cadena")

    requested_items: list[PermissionRequest] = []
    engine.requested_permission.connect(lambda _c, s: requested_items.append(s))
    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        engine.send(conv, "lee la ficha", "casa")

    assert requested_items == []
    assert engine.action_rows()[0]["resultado"] == "leido"
    assert DNI in engine.history(conv)[-1].plain_text(), "el modelo cito lo leido"

    home.calls = 0
    with qtbot.waitSignal(engine.requested_confirmation, timeout=5000) as captured:
        engine.send(conv, "resume esto", "nube")
    _conv_id, request = captured.args
    assert request.destination == "nube"
    assert [m.kind for m in request.marks] == ["dni"]
    assert cloud.calls == 0, "nada sale mientras se pregunta"

    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        engine.answer_confirmation(conv, ConfirmationResponse(UserDecision.SEND))

    row = engine.boundary_rows()[0]
    assert row["decision"] == "enviado"
    assert "dni" in str(row["marcas"])
    assert row["destino"] == "nube"

    assert cloud.calls == 1
    assert cloud.last_messages is not None
    assert any(DNI in m.plain_text() for m in cloud.last_messages)
    assert not [p for m in cloud.last_messages for p in m.content if isinstance(p, ToolResultPart)], (
        "las partes de herramienta no viajan a un turno posterior"
    )


def test_chat_block_is_rendered_from_parts_that_survived_a_real_turn(
    qtbot: QtBot, engine: Engine, tmp_path: Path
) -> None:
    from proyecto_y.app import render

    folder = tmp_path / "diario"
    folder.mkdir()
    file = folder / "hoy.txt"
    file.write_text("doce bytes!", encoding="utf-8", newline="")
    _install(engine, _reader(file), permissions=PermissionsConfig(folders=(str(folder),)))
    conv = engine.create_conversation("bloque")

    with qtbot.waitSignal(engine.is_finished, timeout=5000):
        engine.send(conv, "lee lo de hoy", None)

    parts = engine.history(conv)[-1].content
    block = render.files_block_markdown(parts, False, 0)

    assert block.startswith("📄 Leyó ")
    assert render.as_literal_text(str(file)) in block
    assert str(file) not in block
    assert "11 bytes" in block
    assert "[ver detalle](toggle:0)" in block
    assert "⇗" not in block and "$" not in block, "nada salio: ni egreso ni coste"

    expanded = render.files_block_markdown(parts, True, 0)
    assert "doce bytes!" in expanded, "el detalle es lo que vio el modelo"


def test_stop_during_permission_dialog_denies_and_ends_turn_cleanly(
    qtbot: QtBot, engine: Engine, tmp_path: Path
) -> None:
    folder = tmp_path / "lento"
    folder.mkdir()
    file = folder / "algo.txt"
    file.write_text("da igual", encoding="utf-8")
    _install(engine, _reader(file))
    conv = engine.create_conversation("parar")

    expired: list[int] = []
    engine.expired_permission.connect(expired.append)

    with qtbot.waitSignal(engine.requested_permission, timeout=5000):
        engine.send(conv, "lee eso", None)

    with qtbot.waitSignals([engine.expired_permission, engine.cancelled], timeout=5000):
        engine.halt(conv_id=conv)

    assert expired == [conv]
    rows = engine.action_rows()
    assert len(rows) == 1
    assert rows[0]["resultado"] == "denegado"
    assert rows[0]["fuente"] == "denegada"
    assert "se canceló el turno" in str(rows[0]["detalle"])
    qtbot.waitUntil(lambda: engine.busy() is False, timeout=3000)


def test_no_one_responds_to_permission_and_expired_deadline_leaves_own_row(
    qtbot: QtBot, engine: Engine, tmp_path: Path
) -> None:
    folder = tmp_path / "sin_respuesta"
    folder.mkdir()
    file = folder / "x.txt"
    file.write_text("nadie me leera", encoding="utf-8")
    _install(engine, _reader(file))
    engine._on_engine(lambda: setattr(engine.services._guardian, "_seconds", 0.2))
    conv = engine.create_conversation("plazo")

    expired: list[int] = []
    engine.expired_permission.connect(expired.append)

    with qtbot.waitSignals([engine.expired_permission, engine.is_finished], timeout=5000):
        engine.send(conv, "lee eso", None)

    assert expired == [conv]
    rows = engine.action_rows()
    assert len(rows) == 1
    assert rows[0]["resultado"] == "timeout"
    assert rows[0]["fuente"] == "timeout", "un plazo vencido no es una decision del usuario"
    texts = _results(engine, conv)
    assert any("no hubo respuesta al permiso a tiempo" in t for t in texts)
    assert "nadie me leera" not in "".join(texts)


SOURCE_ROOT = Path(proyecto_y.__file__).parent

_DISK_VERBS: frozenset[str] = frozenset({"open", "read_text", "read_bytes", "write_text", "write_bytes", "scandir"})

_MEMORY_OPENINGS: frozenset[str] = frozenset({"wave.open"})

_OWNERS: frozenset[tuple[str, str]] = frozenset(
    {
        ("tools/files.py", "open"),
        ("tools/files.py", "scandir"),
        ("config/toml_io.py", "read_bytes"),
        ("config/permissions.py", "read_bytes"),
        ("config/permissions.py", "write_text"),
        ("config/mcp.py", "read_bytes"),
        ("config/mcp.py", "write_text"),
        ("config/paths.py", "read_text"),
        ("config/paths.py", "write_text"),
        ("appearance/catalog.py", "open"),
        ("appearance/catalog.py", "scandir"),
        ("appearance/preference.py", "open"),
        ("boundary/config.py", "open"),
        ("voice/models.py", "open"),
        ("events/folders.py", "scandir"),
        ("events/folders.py", "CreateFileW"),
        ("documents/extraction.py", "read_bytes"),
        ("config/documents.py", "read_bytes"),
        ("config/documents.py", "write_text"),
        ("documents/sweeper.py", "open"),
        ("documents/sweeper.py", "scandir"),
        ("documents/tools.py", "open"),
        ("app/icons.py", "read_text"),
        ("app/theme.py", "write_text"),
        ("app/theme.py", "write_bytes"),
    }
)


def _called_name(func: ast.expr) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        base = _called_name(func.value)
        return f"{base}.{func.attr}" if base else func.attr
    return ""


def _is_opening(node: ast.Call) -> str:
    call = _called_name(node.func)
    if not call:
        return ""
    if call in _MEMORY_OPENINGS:
        return ""
    if call.rsplit(".", 1)[-1] == "CreateFileW":
        return "CreateFileW"
    verb = call.rsplit(".", 1)[-1]
    if verb not in _DISK_VERBS:
        return ""
    if verb == "open" and "." in call and not node.args:
        return ""
    return verb


def _inventory() -> set[tuple[str, str]]:
    found_items: set[tuple[str, str]] = set()
    for file in sorted(SOURCE_ROOT.rglob("*.py")):
        module = file.relative_to(SOURCE_ROOT).as_posix()
        tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                verb = _is_opening(node)
                if verb:
                    found_items.add((module, verb))
    return found_items


def test_no_foreign_module_opens_files_on_its_own() -> None:
    found_items = _inventory()
    left_over = sorted(found_items - _OWNERS)
    missing = sorted(_OWNERS - found_items)
    assert not left_over, "aperturas de fichero sin dueno declarado (¿pasan por el Guardian?):\n  " + "\n  ".join(
        f"{m}: {v}" for m, v in left_over
    )
    assert not missing, "el inventario declara aperturas que ya no existen; actualiza _DUENOS:\n  " + "\n  ".join(
        f"{m}: {v}" for m, v in missing
    )


def test_storage_db_opens_the_database() -> None:
    owners = {
        file.relative_to(SOURCE_ROOT).as_posix()
        for file in sorted(SOURCE_ROOT.rglob("*.py"))
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"), filename=str(file)))
        if isinstance(node, ast.Call) and _called_name(node.func).endswith("sqlite3.connect")
    }
    assert owners == {"storage/db.py"}


def test_only_config_interprets_the_toml() -> None:
    importers = {
        file.relative_to(SOURCE_ROOT).as_posix()
        for file in sorted(SOURCE_ROOT.rglob("*.py"))
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"), filename=str(file)))
        if (isinstance(node, ast.Import) and any(a.name == "tomllib" for a in node.names))
        or (isinstance(node, ast.ImportFrom) and node.module == "tomllib")
    }
    assert all(module.startswith("config/") for module in importers), importers
    assert importers, "si tomllib desaparece de config/, este guardian ya no guarda nada"


def test_inventory_would_see_new_opening(tmp_path: Path) -> None:
    culprit = tmp_path / "culprit.py"
    culprit.write_text(
        "import io\n"
        "import wave\n"
        "\n"
        "\n"
        "def f(path, dialog, _k32, memory, data):\n"
        "    dialog.open()\n"
        "    a = open(path, 'rb')\n"
        "    b = path.read_text(encoding='utf-8')\n"
        "    c = path.open('a', encoding='utf-8')\n"
        "    d = wave.open(memory, 'wb')\n"
        "    e = wave.open(io.BytesIO(data))\n"
        "    g = _k32.CreateFileW(path, 0x80000000, 0, None, 3, 128, None)\n"
        "    return a, b, c, d, e, g\n",
        encoding="utf-8",
    )
    tree = ast.parse(culprit.read_text(encoding="utf-8"))
    verbs = sorted(verb for node in ast.walk(tree) if isinstance(node, ast.Call) and (verb := _is_opening(node)))
    assert verbs == ["CreateFileW", "open", "open", "read_text"], (
        "el .open() sin argumentos y wave.open(...) en memoria no cuentan, y la apertura por ctypes si"
    )
