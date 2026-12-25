import asyncio
import json
import ntpath
import os
import re
import subprocess
import sys
from collections.abc import AsyncIterator, Iterator, Sequence
from pathlib import Path

import pytest
from PySide6.QtCore import QUrl
from pytestqt.qtbot import QtBot

from proyecto_y.app.bridge import Engine
from proyecto_y.app.composer import CONSULT
from proyecto_y.app.main_window import MainWindow
from proyecto_y.boundary.config import BoundaryConfig
from proyecto_y.config.permissions import add_folder, permissions_config
from proyecto_y.config.toml_io import read_toml
from proyecto_y.documents.tools import READ_NAME, SEARCH_NAME
from proyecto_y.domain.messages import MemoryPart, Message, TextPart, ToolResultPart
from proyecto_y.domain.streaming import CancelToken, StreamEvent, ToolSpec
from proyecto_y.memory.tools import REMEMBER_NAME
from proyecto_y.providers.catalog import ProviderCatalog
from proyecto_y.providers.embeddings import EmbeddingsError
from proyecto_y.providers.estimation import estimate_tokens
from proyecto_y.providers.fake import FakeEmbedder, FakeProvider

DEADLINE_SUBPROCESS = 90.0

DEADLINE_WATCHER_MS = 25_000

DOCUMENTS_FRAME = "resultado de documentos:trozos"
SEARCH_FRAME = "resultado de documentos:buscar"

NO_DOCUMENTS = """
[[proveedor]]
id            = "local"
tipo          = "ollama"
modelo        = "qwen3.5:9b"
context_limit = 32768
"""


def _toml(*folders: Path, chunks: int = 3, memory: bool = True) -> str:
    items = ", ".join(f'"{c.as_posix()}"' for c in folders)
    return (
        NO_DOCUMENTS
        + f"\n[memoria]\nactiva = {str(memory).lower()}\n"
        + f"\n[documentos]\nactiva = true\ncarpetas = [{items}]\ntrozos = {chunks}\n"
    )


class _Embedders:
    def __init__(self, *, fail: EmbeddingsError | None = None) -> None:
        self.fail = fail
        self.requested_items: list[tuple[str, str]] = []
        self.done_items: list[FakeEmbedder] = []

    def __call__(self, model: str, base_url: str) -> FakeEmbedder:
        self.requested_items.append((model, base_url))
        done = FakeEmbedder(fail=self.fail)
        done.model = model
        self.done_items.append(done)
        return done


def _folder_with(tmp_path: Path, tool_name: str, **files: str) -> Path:
    folder = tmp_path / tool_name
    folder.mkdir(parents=True, exist_ok=True)
    for file, text in files.items():
        destination = folder / file.replace("__", "/")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text, encoding="utf-8")
    return folder


CONTRACT = (
    "# Contrato de alquiler\n"
    "\n"
    "## Fianza\n"
    "\n"
    "La fianza pactada del piso de la calle Mayor son dos mensualidades,\n"
    "que se devuelven al terminar el arrendamiento.\n"
    "\n"
    "## Plazo\n"
    "\n"
    "El arrendamiento dura tres años prorrogables.\n"
)

SALARY = "# Nómina\n\nEl salario bruto anual pactado son cuarenta mil euros,\nrepartidos en catorce pagas.\n"


def _pdf_without_text_layer(pages: Sequence[str]) -> bytes:
    import io

    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, NameObject

    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        stream = DecodedStreamObject()
        lines = "\n".join(f"({line}) Tj T*" for line in text.splitlines())
        stream.set_data(f"BT /F1 12 Tf 14 TL 72 720 Td\n{lines}\nET".encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def _of_engine(
    tmp_path: Path,
    toml: str,
    *,
    granted_folders: Sequence[Path],
    embedders: _Embedders | None = None,
) -> Engine:
    config = tmp_path / "proveedores.toml"
    config.write_text(toml, encoding="utf-8")
    for folder in granted_folders:
        add_folder(config, str(folder.resolve()))
    return Engine(tmp_path / "t.db", config, embedder_factory=embedders or _Embedders())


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

    @property
    def last_messages(self) -> Sequence[Message] | None:
        return self.following.last_messages or self.first.last_messages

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
    home: object,
    *,
    cloud: FakeProvider | None = None,
    config: BoundaryConfig | None = None,
    real_local: bool = True,
) -> None:
    permissions = permissions_config(read_toml(engine.config_path()))

    def inside() -> None:
        providers: dict[str, object] = {}
        if real_local:
            current = engine.services.catalog
            assert current is not None, "Servicios no llego a construir el catalogo del TOML"
            providers["local"] = current.get("local")
        providers["casa"] = home
        if cloud is not None:
            providers["nube"] = cloud
        engine.services.use_catalog(
            ProviderCatalog(providers),  # type: ignore[arg-type]
            config,
            permissions,
        )
        engine.services.start_memory()

    engine._on_engine(inside)
    _up_to_date(engine)


def _up_to_date(engine: Engine) -> None:
    async def inside() -> None:
        await engine.services.start_documents()
        await asyncio.gather(*engine.services._documents_tasks)
        documents = engine.services.documents
        if documents is not None:
            documents._index.wake()

    engine._on_engine_async(inside, 60.0)


def _window(qtbot: QtBot, engine: Engine) -> MainWindow:
    window = MainWindow(engine)
    qtbot.addWidget(window)
    return window


def _new(window: MainWindow) -> int:
    window.items.new_button.click()
    conv = window.items.active_conversation()
    assert conv is not None
    return conv


def _turn(qtbot: QtBot, engine: Engine, window: MainWindow, text: str, destination: str = "casa") -> None:
    with qtbot.waitSignal(engine.is_finished, timeout=15000):
        window.composer.sent.emit(text, destination)


def _part_of_memory(engine: Engine, conv: int) -> MemoryPart | None:
    last = engine.history(conv)[-1]
    return next((p for p in last.content if isinstance(p, MemoryPart)), None)


def _received_by(provider: object) -> str:
    messages = getattr(provider, "last_messages", None)
    assert messages is not None, "el proveedor no llego a recibir nada"
    return "\n".join(m.plain_text() for m in messages)


def _tool_results(provider: object) -> str:
    messages = getattr(provider, "last_messages", None)
    assert messages is not None, "el proveedor no llego a recibir nada"
    return "\n".join(
        part.content for message in messages for part in message.content if isinstance(part, ToolResultPart)
    )


def _actions(engine: Engine, conv: int) -> list[tuple[object, ...]]:
    return engine._on_engine(
        lambda: [
            tuple(row)
            for row in engine.services._conn.execute(
                "SELECT herramienta, ruta_pedida, resultado, fuente"
                " FROM acciones_locales WHERE conv_id = ? ORDER BY id",
                (conv,),
            ).fetchall()
        ]
    )


def _chunks_in_base(engine: Engine) -> int:
    return engine._on_engine(lambda: int(engine.services._conn.execute("SELECT COUNT(*) FROM trozos").fetchone()[0]))


def _vectors_in_base(engine: Engine) -> int:
    return engine._on_engine(
        lambda: int(engine.services._conn.execute("SELECT COUNT(*) FROM vec_trozos").fetchone()[0])
    )


def _row(engine: Engine, folder: Path) -> dict[str, object]:
    key = ntpath.normcase(str(folder.resolve()))
    [row] = [f for f in engine.documents_folders() if ntpath.normcase(str(f["carpeta"])) == key]
    return row


@pytest.fixture
def roles(tmp_path: Path) -> Path:
    return _folder_with(tmp_path, "papeles", **{"contrato.md": CONTRACT, "nomina.md": SALARY})


@pytest.fixture
def engine(tmp_path: Path, roles: Path, qapp: object) -> Iterator[Engine]:
    m = _of_engine(tmp_path, _toml(roles), granted_folders=[roles])
    m.start_up()
    yield m
    m.shut_down()


def test_a_question_about_a_document_bring_it_to_the_turn_and_counts_it(
    qtbot: QtBot, engine: Engine, roles: Path
) -> None:
    _install(engine, FakeProvider(name="casa", deltas=["son dos mensualidades"]))
    window = _window(qtbot, engine)
    conv = _new(window)
    used: list[MemoryPart] = []
    engine.used_memory.connect(lambda _conv, part: used.append(part))

    _turn(qtbot, engine, window, "¿cuánto es la fianza del piso de la calle Mayor?")

    assert used, "el turno no emitio memoria_usada"
    documents = used[-1].documents
    assert len(documents) >= 1
    assert all(d.file == "contrato.md" for d in documents), documents
    assert any("fianza" in d.excerpt.lower() for d in documents), documents
    assert {d.section for d in documents} >= {"Fianza"}, documents

    part = _part_of_memory(engine, conv)
    assert part is not None
    assert part.documents == documents
    last = engine.history(conv)[-1]
    assert isinstance(last.content[0], MemoryPart)
    assert isinstance(last.content[-1], TextPart)

    assert DOCUMENTS_FRAME in _received_by(engine.services.catalog.get("casa"))  # type: ignore[union-attr]

    text = window.chat.toPlainText()
    assert "🧠" in text
    assert "1 documento" in text
    [collapse] = re.findall(r'href="(plegar:\d+)"', window.chat.toHtml())
    window.chat.anchorClicked.emit(QUrl(collapse))

    assert f'href="abrir:{documents[0].document_id}"' in window.chat.toHtml()
    assert str(roles) not in window.chat.toHtml(), (
        "el ancla lleva el id de la base y NUNCA la ruta: con la ruta en el href, el modelo "
        "-- que escribe el markdown de sus respuestas -- tendria una herramienta de abrir "
        "ficheros arbitrarios que nadie le dio"
    )


def test_with_zero_chunks_neither_searched_nor_counted(qtbot: QtBot, tmp_path: Path, roles: Path, qapp: object) -> None:
    engine = _of_engine(tmp_path, _toml(roles, chunks=0), granted_folders=[roles])
    engine.start_up()
    try:
        _install(engine, FakeProvider(name="casa", deltas=["ni idea"]))
        window = _window(qtbot, engine)
        conv = _new(window)

        _turn(qtbot, engine, window, "¿cuánto es la fianza?")

        part = _part_of_memory(engine, conv)
        assert part is not None
        assert part.documents == ()
        assert DOCUMENTS_FRAME not in _received_by(engine.services.catalog.get("casa"))  # type: ignore[union-attr]
        assert _chunks_in_base(engine) > 0
    finally:
        engine.shut_down()


def test_search_documents_leaves_echo_in_chat_and_trace_at_boundary(qtbot: QtBot, engine: Engine) -> None:
    home = _ToolProvider(tool_name=SEARCH_NAME, arguments=json.dumps({"consulta": "fianza"}, ensure_ascii=False))
    _install(engine, home)
    window = _window(qtbot, engine)
    conv = _new(window)

    _turn(qtbot, engine, window, "busca en mis papeles lo de la fianza")

    assert home.calls == 2, "el doble no llego a la vuelta de despues de la herramienta"
    result = _tool_results(home)
    assert SEARCH_FRAME in result
    assert "fianza" in result.lower()
    text = window.chat.toPlainText()
    assert "📚" in text
    assert "Buscó" in text
    assert _actions(engine, conv) == []


def test_read_document_only_reads_inside_indexed_folders(qtbot: QtBot, engine: Engine, tmp_path: Path) -> None:
    outside = tmp_path / "fuera_de_todo.md"
    outside.write_text("la clave del wifi es zanahoria", encoding="utf-8")
    home = _ToolProvider(tool_name=READ_NAME, arguments=json.dumps({"ruta": str(outside)}, ensure_ascii=False))
    _install(engine, home)
    window = _window(qtbot, engine)
    conv = _new(window)

    _turn(qtbot, engine, window, "léeme ese fichero")

    result = _tool_results(home)
    assert "zanahoria" not in result, "el texto de un fichero de FUERA de las carpetas indexadas llego al modelo"
    assert "leer_fichero" in result, "la negativa tiene que decir por donde se pide eso"
    [(tool, requested, result_row, source)] = _actions(engine, conv)
    assert tool == READ_NAME
    assert requested == str(outside)
    assert result_row == "denegado"
    assert source == "documentos"


def test_in_a_turn_with_chunks_the_model_does_not_remember(qtbot: QtBot, engine: Engine) -> None:
    home = FakeProvider(name="casa", deltas=["vale"])
    _install(engine, home)
    window = _window(qtbot, engine)
    conv = _new(window)

    _turn(qtbot, engine, window, "¿cuánto es la fianza del piso de la calle Mayor?")

    part = _part_of_memory(engine, conv)
    assert part is not None and part.documents, "sin trozos esta prueba no mide nada"
    offered = {spec.name for spec in (home.last_tools or ())}
    assert REMEMBER_NAME not in offered
    assert {SEARCH_NAME, READ_NAME} <= offered


def test_no_chunks_in_the_turn_to_remember_offers_again(qtbot: QtBot, tmp_path: Path, qapp: object) -> None:
    is_empty = _folder_with(tmp_path, "vacia")
    engine = _of_engine(tmp_path, _toml(is_empty), granted_folders=[is_empty])
    engine.start_up()
    try:
        home = FakeProvider(name="casa", deltas=["vale"])
        _install(engine, home)
        window = _window(qtbot, engine)
        conv = _new(window)

        _turn(qtbot, engine, window, "¿cuánto es la fianza?")

        part = _part_of_memory(engine, conv)
        assert part is not None and part.documents == ()
        assert REMEMBER_NAME in {spec.name for spec in (home.last_tools or ())}
    finally:
        engine.shut_down()


def test_in_a_private_chunks_enter_and_memory_does_not_enter(qtbot: QtBot, engine: Engine) -> None:
    _install(engine, FakeProvider(name="casa", deltas=["vale"]))
    window = _window(qtbot, engine)
    engine.add_memory("Vivo en la calle Mayor")
    public = _new(window)
    _turn(qtbot, engine, window, "la fianza del piso me preocupa mucho")
    assert engine.memory_state()["fragments"] >= 1
    in_public_one = _part_of_memory(engine, public)
    assert in_public_one is not None
    assert [r.text for r in in_public_one.memories] == ["Vivo en la calle Mayor"], (
        "el control positivo: en una conversacion normal ese recuerdo SI entra"
    )

    private = _new(window)
    engine.mark_private(private, True)

    _turn(qtbot, engine, window, "¿cuánto es la fianza del piso de la calle Mayor?")

    part = _part_of_memory(engine, private)
    assert part is not None
    assert part.documents, "en una privada los documentos SI entran"
    assert part.memories == ()
    assert part.fragments == ()
    assert private != public


def test_no_document_frame_travels_to_remote(qtbot: QtBot, engine: Engine) -> None:
    cloud = FakeProvider(name="nube", deltas=["desde fuera"], is_remote=True)
    home = FakeProvider(name="casa", deltas=["desde casa"])
    _install(engine, home, cloud=cloud)
    window = _window(qtbot, engine)
    _new(window)

    _turn(qtbot, engine, window, "¿cuánto es la fianza del piso de la calle Mayor?")
    assert DOCUMENTS_FRAME in _received_by(home), "con destino local el bloque SI se compone"

    _turn(qtbot, engine, window, "¿cuánto es la fianza del piso de la calle Mayor?", "nube")

    received = _received_by(cloud)
    assert DOCUMENTS_FRAME not in received
    assert "mensualidades" not in received


def test_not_even_with_full_context_consultation(qtbot: QtBot, engine: Engine) -> None:
    cloud = FakeProvider(name="nube", deltas=["42"], is_remote=True)
    home = FakeProvider(name="casa", deltas=["te pregunto"])
    _install(
        engine,
        home,
        cloud=cloud,
        config=BoundaryConfig(consultant="nube", consultation_context="todo"),
        real_local=False,
    )
    window = _window(qtbot, engine)
    conv = _new(window)
    _turn(qtbot, engine, window, "¿cuánto es la fianza del piso de la calle Mayor?")
    part = _part_of_memory(engine, conv)
    assert part is not None and part.documents, "sin trozos en el turno no se mide nada"

    _turn(qtbot, engine, window, "pregúntale tú por la fianza", destination=CONSULT)

    received = _received_by(cloud)
    assert DOCUMENTS_FRAME not in received
    assert "mensualidades" not in received
    assert cloud.last_messages is not None
    assert len(cloud.last_messages) > 1


@pytest.mark.parametrize("subfolder", ["", "subcarpeta"])
def test_a_new_file_is_indexed_without_reopening(qtbot: QtBot, engine: Engine, roles: Path, subfolder: str) -> None:
    _install(engine, FakeProvider(name="casa", deltas=["vale"]))
    before = _chunks_in_base(engine)

    destination = roles / subfolder if subfolder else roles
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "recibo.md").write_text(
        "# Recibo\n\nEl recibo del gas de noviembre son ochenta euros.\n", encoding="utf-8"
    )

    qtbot.waitUntil(lambda: _chunks_in_base(engine) > before, timeout=DEADLINE_WATCHER_MS)

    paths = engine._on_engine(
        lambda: [row[0] for row in engine.services._conn.execute("SELECT ruta FROM documentos").fetchall()]
    )
    expected = f"{subfolder}/recibo.md" if subfolder else "recibo.md"
    assert expected in paths, paths


def test_a_deleted_file_removes_from_index_without_leaving_orphan_vectors(
    qtbot: QtBot, engine: Engine, roles: Path
) -> None:
    _install(engine, FakeProvider(name="casa", deltas=["vale"]))
    qtbot.waitUntil(lambda: engine.documents_state()["pending_ones"] == 0, timeout=15000)
    chunks_before = _chunks_in_base(engine)
    vectors_before = _vectors_in_base(engine)
    assert chunks_before >= 2 and vectors_before == chunks_before

    (roles / "nomina.md").unlink()
    engine.reindex_folder(roles)
    qtbot.waitUntil(lambda: _chunks_in_base(engine) < chunks_before, timeout=15000)

    assert _vectors_in_base(engine) == _chunks_in_base(engine), (
        "quedaron vectores sin trozo en vec_trozos: vec0 no tiene cascada y hay que borrarlos "
        "a mano en la misma transaccion"
    )
    paths = engine._on_engine(
        lambda: [row[0] for row in engine.services._conn.execute("SELECT ruta FROM documentos").fetchall()]
    )
    assert "nomina.md" not in paths


def test_remove_a_folder_removes_its_documents_from_index(qtbot: QtBot, engine: Engine, roles: Path) -> None:
    _install(engine, FakeProvider(name="casa", deltas=["vale"]))
    assert _chunks_in_base(engine) > 0

    engine.remove_folder(str(roles))

    qtbot.waitUntil(lambda: _chunks_in_base(engine) == 0, timeout=15000)
    assert _vectors_in_base(engine) == 0
    assert engine.documents_folders() == []


def test_a_scanned_pdf_is_marked_and_does_not_return_even_a_single_chunk(
    qtbot: QtBot, tmp_path: Path, qapp: object
) -> None:
    folder = _folder_with(tmp_path, "escaneos", **{"legible.md": SALARY})
    (folder / "escaneado.pdf").write_bytes(_pdf_without_text_layer(["", ""]))
    engine = _of_engine(tmp_path, _toml(folder), granted_folders=[folder])
    engine.start_up()
    try:
        _install(engine, FakeProvider(name="casa", deltas=["vale"]))

        states = engine._on_engine(
            lambda: dict(engine.services._conn.execute("SELECT ruta, estado FROM documentos").fetchall())
        )
        assert states["escaneado.pdf"] == "sin_texto", states
        assert states["legible.md"] == "indexado", states
        row = _row(engine, folder)
        assert int(row["problemas"]) == 1  # type: ignore[arg-type]
        assert int(row["indexados"]) == 1  # type: ignore[arg-type]

        chunks = engine._on_engine(
            lambda: engine.services._conn.execute(
                "SELECT COUNT(*) FROM trozos t JOIN documentos d ON d.id = t.documento_id"
                " WHERE d.ruta = 'escaneado.pdf'"
            ).fetchone()[0]
        )
        assert chunks == 0
    finally:
        engine.shut_down()


def test_with_embedder_down_search_by_text_and_line_says_it(
    qtbot: QtBot, tmp_path: Path, roles: Path, qapp: object
) -> None:
    embedders = _Embedders(fail=EmbeddingsError("ollama no responde"))
    engine = _of_engine(tmp_path, _toml(roles), granted_folders=[roles], embedders=embedders)
    engine.start_up()
    try:
        _install(engine, FakeProvider(name="casa", deltas=["vale"]))
        window = _window(qtbot, engine)
        conv = _new(window)

        _turn(qtbot, engine, window, "¿cuánto es la fianza del piso de la calle Mayor?")

        part = _part_of_memory(engine, conv)
        assert part is not None
        assert part.documents, "sin vectores se busca por FTS5, no se deja de buscar"
        assert part.no_vectors is True
        assert "sin vectores este turno" in window.chat.toPlainText()
        assert int(engine.documents_state()["pending_ones"]) > 0  # type: ignore[arg-type]
    finally:
        engine.shut_down()


_CLOSE_SCRIPT = (
    "import gc, sys\n"
    "from pathlib import Path\n"
    "from PySide6.QtWidgets import QApplication\n"
    "from proyecto_y.app.bridge import Engine\n"
    "from proyecto_y.app.main_window import MainWindow\n"
    "from proyecto_y.providers.fake import FakeEmbedder\n"
    "from proyecto_y.providers.ollama import OllamaProvider\n"
    "async def _unknown_value(self):\n"
    "    return None\n"
    "OllamaProvider.can_reason = _unknown_value\n"
    "app = QApplication([])\n"
    "engine = Engine(\n"
    "    Path(sys.argv[1]),\n"
    "    Path(sys.argv[2]),\n"
    "    embedder_factory=lambda model, base_url: FakeEmbedder(),\n"
    ")\n"
    "engine.start_up()\n"
    "window = MainWindow(engine)\n"
    "engine.create_conversation('c')\n"
    "import time\n"
    "boundary_limit = time.monotonic() + 45\n"
    "while time.monotonic() < boundary_limit:\n"
    "    app.processEvents()\n"
    "    rows = engine.documents_folders()\n"
    "    if rows and rows[0]['estado'] == 'barrida':\n"
    "        break\n"
    "    time.sleep(0.05)\n"
    "rows = engine.documents_folders()\n"
    "print('carpetas', len(rows), rows[0]['estado'])\n"
    "print('vigiladas', len(engine.services._watch.watched_items))\n"
    "window.close()\n"
    "engine.shut_down()\n"
    "app.processEvents()\n"
    "del window\n"
    "gc.collect()\n"
    "print('fin')\n"
)


def test_close_the_window_does_not_leave_a_task_or_a_thread_of_documents(tmp_path: Path, roles: Path) -> None:
    config = tmp_path / "proveedores.toml"
    config.write_text(_toml(roles), encoding="utf-8")
    add_folder(config, str(roles.resolve()))

    result = subprocess.run(
        [sys.executable, "-c", _CLOSE_SCRIPT, str(tmp_path / "t.db"), str(config)],
        capture_output=True,
        text=True,
        check=False,
        timeout=DEADLINE_SUBPROCESS,
        creationflags=subprocess.CREATE_NO_WINDOW,
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == "carpetas 1 barrida", result.stdout
    assert lines[1] == "vigiladas 1", (
        f"sin un FolderWatcher vivo, «el apagado los detiene» se estaria probando con cero hilos: {result.stdout}"
    )
    assert lines[-1] == "fin", result.stdout
    assert "Task was destroyed" not in result.stderr
    assert "Task exception was never retrieved" not in result.stderr
    assert result.stderr == ""


def test_about_a_base_of_4_to_any_turn_responds(qtbot: QtBot, tmp_path: Path, qapp: object) -> None:
    from proyecto_y.config.memory import MemoryConfig
    from proyecto_y.storage.db import load_vectors, open_db
    from proyecto_y.storage.repositories import MemoryMeta

    conn = open_db(tmp_path / "t.db")
    try:
        assert load_vectors(conn) is None
        for table, key in (("vec_fragmentos", "fragmento_id"), ("vec_recuerdos", "recuerdo_id")):
            conn.execute(
                f"CREATE VIRTUAL TABLE {table} USING vec0("
                f"{key} INTEGER PRIMARY KEY, emb float[16] distance_metric=cosine)"
            )
        meta = MemoryMeta(conn)
        meta.set("dims", str(FakeEmbedder().dims))
        meta.set("modelo", MemoryConfig().embeddings)
        meta.set("backfill", "1")
    finally:
        conn.close()
    engine = _of_engine(tmp_path, NO_DOCUMENTS, granted_folders=[])
    engine.start_up()
    try:
        _install(engine, FakeProvider(name="casa", deltas=["hola"]))
        window = _window(qtbot, engine)
        conv = _new(window)
        failures: list[object] = []
        finished: list[int] = []
        engine.failure.connect(lambda _conv, error: failures.append(error))
        engine.is_finished.connect(lambda conv_id, _end: finished.append(conv_id))

        window.composer.sent.emit("buenas", "casa")
        qtbot.waitUntil(lambda: bool(failures or finished), timeout=15000)

        assert failures == []
        assert finished == [conv]
        assert engine.history(conv)[-1].plain_text() == "hola"
    finally:
        engine.shut_down()
