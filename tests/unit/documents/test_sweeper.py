import ast
import builtins
import ctypes
import hashlib
import os
import pathlib
import sqlite3
import stat
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pytest

from proyecto_y.config.documents import DocumentsConfig
from proyecto_y.documents import sweeper as sweep_module
from proyecto_y.documents.extraction import Failure, extract
from proyecto_y.documents.sweeper import (
    BUDGET_MB,
    EXCLUDED_FOLDERS,
    HASH_BLOCK,
    MIN_COST_MB,
    FolderState,
    Sweeper,
    _batches,
    _Candidate,
    _queue,
    _SeenText,
)
from proyecto_y.domain.documents import Document, DocumentState
from proyecto_y.events import folders
from proyecto_y.storage.db import load_vectors, open_db
from proyecto_y.storage.repositories import (
    ChunksRepository,
    DocumentsRepository,
    MemoryMeta,
    VectorsRepository,
)

MB = 1024 * 1024

MTIME = 1_700_000_000_000_000_000

DIMS = 4


class AllAllowed:
    def reason_not_to_read(self, raw_text: str) -> str:
        return ""

    def reason_not_to_sweep(self, raw_text: str) -> str:
        return ""


class FakeIndex:
    def __init__(self) -> None:
        self.awakenings = 0

    def wake(self) -> None:
        self.awakenings += 1


@dataclass
class Table:
    conn: sqlite3.Connection
    root: Path
    documents: DocumentsRepository
    chunks: ChunksRepository
    vectors: VectorsRepository
    index: FakeIndex = field(default_factory=FakeIndex)

    def sweeper(self, permission: object | None = None, **settings: object) -> Sweeper:
        config = DocumentsConfig(**settings)  # type: ignore[arg-type]
        return Sweeper(
            self.documents,
            self.chunks,
            self.vectors.for_("trozos"),
            config,
            self.index,
            permission=AllAllowed() if permission is None else permission,  # type: ignore[arg-type]
        )

    @property
    def key(self) -> str:
        return str(self.root.resolve())

    def row(self, path: str) -> Document | None:
        return next((d for d in self.documents.by_folder(self.key) if d.path == path), None)

    def paths(self) -> list[str]:
        return [d.path for d in self.documents.by_folder(self.key)]

    def texts(self, path: str) -> list[str]:
        document = self.row(path)
        assert document is not None, f"no hay documento para {path!r}"
        return [
            f["texto"]
            for f in self.conn.execute(
                "SELECT texto FROM trozos WHERE documento_id = ? ORDER BY orden",
                (document.id,),
            )
        ]

    def ids_of_chunks(self) -> list[int]:
        return [f[0] for f in self.conn.execute("SELECT id FROM trozos ORDER BY id")]

    def ids_with_vector(self) -> list[int]:
        return [f[0] for f in self.conn.execute("SELECT trozo_id FROM vec_trozos ORDER BY trozo_id")]

    def vectorize_everything(self) -> None:
        self.vectors.prepare(DIMS)
        ids = self.ids_of_chunks()
        self.vectors.for_("trozos").insert([(i, [float(i), 0.0, 0.0, 0.0]) for i in ids])
        self.chunks.mark_vectorized(ids)


@pytest.fixture
def table(tmp_path: Path) -> Iterator[Table]:
    conn = open_db(tmp_path / "base" / "a.db")
    load_vectors(conn)
    root = tmp_path / "papeles"
    root.mkdir()
    try:
        yield Table(
            conn=conn,
            root=root,
            documents=DocumentsRepository(conn),
            chunks=ChunksRepository(conn),
            vectors=VectorsRepository(conn, MemoryMeta(conn)),
        )
    finally:
        conn.close()


def write(path: Path, text: str, *, mtime_ns: int = MTIME) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    os.utime(path, ns=(mtime_ns, mtime_ns))


def hide(path: Path) -> None:
    if not ctypes.windll.kernel32.SetFileAttributesW(str(path), stat.FILE_ATTRIBUTE_HIDDEN):
        pytest.skip("este sistema no deja marcar el atributo de oculto")


def link_folder(link: Path, destination: Path) -> None:
    import _winapi

    _winapi.CreateJunction(str(destination), str(link))


@dataclass
class Spy:
    openings: list[str] = field(default_factory=list)
    resolutions: list[str] = field(default_factory=list)


def spy_openings(monkeypatch: pytest.MonkeyPatch, *watched_items: Path) -> Spy:
    spy = Spy()
    assert watched_items, "un espia sin nada que vigilar no afirma nada"

    def inside(candidate: object) -> bool:
        try:
            path = Path(candidate)  # type: ignore[arg-type]
            return any(path == v or path.is_relative_to(v) for v in watched_items)
        except (TypeError, ValueError, OSError):
            return False

    plain_open = pathlib.Path.open
    read_original = pathlib.Path.read_bytes
    open_original = builtins.open
    resolve_original = pathlib.Path.resolve

    def open_(self: Path, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        if inside(self):
            spy.openings.append(str(self))
        return plain_open(self, *args, **kwargs)  # type: ignore[arg-type]

    def read(self: Path) -> bytes:
        if inside(self):
            spy.openings.append(str(self))
        return read_original(self)

    def open_loose(file: object, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        if inside(file):
            spy.openings.append(str(file))
        return open_original(file, *args, **kwargs)  # type: ignore[arg-type]

    def resolve(self: Path, strict: bool = False) -> Path:
        if inside(self):
            spy.resolutions.append(str(self))
        return resolve_original(self, strict=strict)

    monkeypatch.setattr(pathlib.Path, "open", open_)
    monkeypatch.setattr(pathlib.Path, "read_bytes", read)
    monkeypatch.setattr(builtins, "open", open_loose)
    monkeypatch.setattr(pathlib.Path, "resolve", resolve)
    return spy


def document(path: str, *, size: int, mtime_ns: int, hash_: str = "aa") -> Document:
    return Document(
        id=1,
        folder="C:/papeles",
        path=path,
        size=size,
        mtime_ns=mtime_ns,
        hash=hash_,
        pages=None,
        state=DocumentState.INDEXED,
        reason="",
        indexed_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


async def test_the_traversal_goes_into_subfolders_and_skips_hidden_and_the_closed_list(
    table: Table,
) -> None:
    write(table.root / "a.md", "arriba del todo.")
    write(table.root / "sub" / "hondo" / "b.md", "y aqui abajo.")
    for excluded in EXCLUDED_FOLDERS:
        write(table.root / excluded / "c.md", "esto no cuenta.")
    write(table.root / "oculto.md", "tampoco.")
    hide(table.root / "oculto.md")
    write(table.root / "escondida" / "d.md", "ni esto.")
    hide(table.root / "escondida")

    result = await table.sweeper().sweep(table.root)

    assert result.state is FolderState.SWEPT
    assert table.paths() == ["a.md", "sub/hondo/b.md"]
    assert result.seen == 2


async def test_extract_and_chunk_run_in_executor_not_in_loop(table: Table, monkeypatch: pytest.MonkeyPatch) -> None:
    loop = threading.get_ident()
    threads: dict[str, int] = {}
    extract_real = sweep_module.extract
    chunk_real = sweep_module.chunk_text_of

    def spy_extract(path: Path, mb_limit: int) -> object:
        threads["extraer"] = threading.get_ident()
        return extract_real(path, mb_limit)

    def spy_chunk(extracted: object, name: str) -> object:
        threads["trocear"] = threading.get_ident()
        return chunk_real(extracted, name)  # type: ignore[arg-type]

    monkeypatch.setattr(sweep_module, "extract", spy_extract)
    monkeypatch.setattr(sweep_module, "chunk_text_of", spy_chunk)
    write(table.root / "notas.md", "# Notas\n\nla fianza del piso.\n")

    await table.sweeper().sweep(table.root)

    assert table.paths() == ["notas.md"], "sin fichero indexado esto no mide nada"
    assert threads.keys() == {"extraer", "trocear"}, threads
    assert threads["extraer"] != loop, "extraer corrio en el bucle del turno"
    assert threads["trocear"] != loop, "trocear corrio en el bucle del turno"


async def test_the_saved_path_is_relative_to_the_folder_and_with_normal_bars(
    table: Table,
) -> None:
    write(table.root / "sub" / "b.md", "texto.")

    await table.sweeper().sweep(table.root)

    assert table.paths() == ["sub/b.md"]
    assert "\\" not in table.paths()[0]


async def test_only_the_configured_extensions_enter(table: Table) -> None:
    write(table.root / "a.md", "si.")
    write(table.root / "b.TXT", "tambien, la extension se compara en minusculas.")
    write(table.root / "c.exe", "no.")
    write(table.root / "sinextension", "no.")

    await table.sweeper(extensions=(".md", ".txt")).sweep(table.root)

    assert table.paths() == ["a.md", "b.TXT"]


async def test_a_new_file_is_indexed_with_its_chunks(table: Table) -> None:
    write(table.root / "a.md", "# Fianza\n\nSon dos mensualidades.")

    result = await table.sweeper().sweep(table.root)

    row = table.row("a.md")
    assert row is not None
    assert row.state is DocumentState.INDEXED
    assert row.pages is None
    assert table.texts("a.md") == ["# Fianza\n\nSon dos mensualidades."]
    assert (result.enqueued, result.indexed_items) == (1, 1)


async def test_an_empty_file_remains_indexed_with_zero_chunks(table: Table) -> None:
    write(table.root / "vacio.md", "   \n\n  \t ")

    await table.sweeper().sweep(table.root)

    row = table.row("vacio.md")
    assert row is not None and row.state is DocumentState.INDEXED
    assert table.texts("vacio.md") == []


async def test_no_sweep_changes_opens_no_file(table: Table, monkeypatch: pytest.MonkeyPatch) -> None:
    for number in range(5):
        write(table.root / f"{number}.md", f"documento numero {number}.")
    await table.sweeper().sweep(table.root)

    spy = spy_openings(monkeypatch, table.root)
    awakenings = table.index.awakenings
    result = await table.sweeper().sweep(table.root)

    assert spy.openings == []
    assert (result.seen, result.enqueued) == (5, 0)
    assert table.index.awakenings == awakenings, "y no hay nada que vectorizar"


async def test_a_file_of_the_same_size_with_different_content_is_reindexed(table: Table) -> None:
    write(table.root / "a.md", "uno.", mtime_ns=MTIME)
    await table.sweeper().sweep(table.root)

    write(table.root / "a.md", "dos.", mtime_ns=MTIME + 10_000_000_000)
    await table.sweeper().sweep(table.root)

    assert table.texts("a.md") == ["dos."]


async def test_the_mtime_touched_with_the_same_content_only_updates_the_signature(
    table: Table,
) -> None:
    write(table.root / "a.md", "el mismo texto de siempre.", mtime_ns=MTIME)
    await table.sweeper().sweep(table.root)
    before = table.row("a.md")
    assert before is not None
    ids_before = table.ids_of_chunks()

    write(table.root / "a.md", "el mismo texto de siempre.", mtime_ns=MTIME + 60_000_000_000)
    awakenings = table.index.awakenings
    result = await table.sweeper().sweep(table.root)

    assert table.index.awakenings == awakenings, (
        "refrescar la firma no deja ni un trozo pendiente: una restauracion de copia, "
        "que toca el mtime de media carpeta, haria un despertar en vacio por fichero"
    )

    after = table.row("a.md")
    assert after is not None
    assert after.mtime_ns == MTIME + 60_000_000_000, "la firma si se refresca"
    assert after.hash == before.hash
    assert after.indexed_at == before.indexed_at, "indexado_en es cuando cambio el CONTENIDO"
    assert table.ids_of_chunks() == ids_before, "no se ha vuelto a trocear"
    assert (result.enqueued, result.indexed_items) == (1, 0)


async def test_the_previous_state_survives_a_mtime_touch(table: Table) -> None:
    write(table.root / "roto.pdf", "esto no es un PDF")
    await table.sweeper().sweep(table.root)
    before = table.row("roto.pdf")
    assert before is not None and before.state is DocumentState.UNREADABLE

    os.utime(table.root / "roto.pdf", ns=(MTIME + 60_000_000_000,) * 2)
    await table.sweeper().sweep(table.root)

    after = table.row("roto.pdf")
    assert after is not None
    assert (after.state, after.reason) == (before.state, before.reason)


async def test_change_at_end_of_large_file_is_visible(table: Table) -> None:
    filler = "Parrafo de relleno que ocupa sitio. " * (HASH_BLOCK // 36 + 1)
    write(table.root / "largo.md", filler + "FINAL VIEJO.", mtime_ns=MTIME)
    await table.sweeper().sweep(table.root)
    assert "FINAL VIEJO." in table.texts("largo.md")[-1]

    write(table.root / "largo.md", filler + "FINAL NUEVO.", mtime_ns=MTIME + 10_000_000_000)
    await table.sweeper().sweep(table.root)

    assert "FINAL NUEVO." in table.texts("largo.md")[-1]
    row = table.row("largo.md")
    assert row is not None and row.size > HASH_BLOCK, "el fichero pasa del bloque de lectura"


async def test_the_fingerprint_is_blake2b_of_the_whole_file(table: Table) -> None:
    write(table.root / "a.md", "un texto cualquiera.")

    await table.sweeper().sweep(table.root)

    expected = hashlib.blake2b((table.root / "a.md").read_bytes(), digest_size=sweep_module.DIGEST_BYTES).hexdigest()
    row = table.row("a.md")
    assert row is not None and row.hash == expected


async def test_distinct_hash_reindexes_and_keeps_old_chunks_and_vectors(
    table: Table,
) -> None:
    write(table.root / "a.md", "# Uno\n\nversion vieja.\n\n# Dos\n\ncon dos secciones.")
    await table.sweeper().sweep(table.root)
    table.vectorize_everything()
    assert len(table.ids_of_chunks()) == 2
    assert table.ids_with_vector() == table.ids_of_chunks()

    write(table.root / "a.md", "version nueva, de una pieza.", mtime_ns=MTIME + 10_000_000_000)
    await table.sweeper().sweep(table.root)

    assert table.texts("a.md") == ["version nueva, de una pieza."]
    assert table.chunks.count() == (1, 1), "los dos viejos se han ido y el nuevo esta pendiente"
    assert table.ids_with_vector() == [], "y sus vectores con ellos, en la misma transaccion"


async def test_full_reindex_runs_in_single_transaction(table: Table, monkeypatch: pytest.MonkeyPatch) -> None:
    write(table.root / "a.md", "version vieja.", mtime_ns=MTIME)
    await table.sweeper().sweep(table.root)
    table.vectorize_everything()
    old = table.ids_of_chunks()

    def blow_up(*_args: object, **_kwargs: object) -> list[int]:
        raise sqlite3.OperationalError("disk I/O error de mentira")

    monkeypatch.setattr(ChunksRepository, "add_batch", blow_up)
    write(table.root / "a.md", "version nueva, distinta.", mtime_ns=MTIME + 10_000_000_000)
    result = await table.sweeper().index(table.root, "a.md")

    assert result.state is None and result.error is True
    assert "OperationalError" in result.reason
    assert table.ids_of_chunks() == old, "no se ha borrado nada"
    assert table.ids_with_vector() == old, "ni un vector huerfano ni uno perdido"
    assert table.texts("a.md") == ["version vieja."]


async def test_an_unexpected_failure_outside_a_file_does_not_stop_the_sweep(
    table: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(table.root / "1_revienta.md", "este revienta.")
    write(table.root / "2_bueno.md", "y este no.")
    real = sweep_module.chunk_text_of

    def chunk_bursting(extracted: object, name: str) -> object:
        if name.startswith("1_"):
            raise AssertionError("el troceado no avanzo, de mentira")
        return real(extracted, name)  # type: ignore[arg-type]

    monkeypatch.setattr(sweep_module, "chunk_text_of", chunk_bursting)
    result = await table.sweeper().sweep(table.root)

    assert table.paths() == ["2_bueno.md"], "el que revento no deja fila, y el otro si"
    assert len(result.errors) == 1
    assert "AssertionError" in result.errors[0] and "1_revienta.md" in result.errors[0]
    assert result.indexed_items == 1


async def test_a_disappeared_file_is_deleted_from_the_index_with_its_chunks_and_vectors(
    table: Table,
) -> None:
    write(table.root / "queda.md", "este se queda.")
    write(table.root / "sub" / "se_va.md", "este no.")
    await table.sweeper().sweep(table.root)
    table.vectorize_everything()
    assert len(table.ids_with_vector()) == 2

    (table.root / "sub" / "se_va.md").unlink()
    (table.root / "sub").rmdir()
    result = await table.sweeper().sweep(table.root)

    assert table.paths() == ["queda.md"]
    assert result.deleted_items == 1
    assert len(table.ids_with_vector()) == 1, "el vector del que se fue tambien"
    assert table.ids_with_vector() == table.ids_of_chunks()


async def test_index_a_file_that_is_already_gone_removes_it_from_the_index(table: Table) -> None:
    write(table.root / "a.md", "aqui estaba.")
    await table.sweeper().sweep(table.root)
    table.vectorize_everything()
    assert table.ids_with_vector()

    (table.root / "a.md").unlink()
    result = await table.sweeper().index(table.root, "a.md")

    assert result.deletion is True and result.state is None
    assert table.paths() == []
    assert table.ids_of_chunks() == [] and table.ids_with_vector() == []


async def test_a_file_that_loses_an_accepted_extension_is_removed_from_the_index(
    table: Table,
) -> None:
    write(table.root / "a.md", "texto.")
    write(table.root / "b.txt", "mas texto.")
    await table.sweeper(extensions=(".md", ".txt")).sweep(table.root)
    assert table.paths() == ["a.md", "b.txt"]

    await table.sweeper(extensions=(".md",)).sweep(table.root)

    assert table.paths() == ["a.md"]


MOVED = MTIME + 90_000_000_000


def _move_on_extract(monkeypatch: pytest.MonkeyPatch, file: Path, text: str, *, always: bool = False) -> None:
    real = sweep_module.extract
    rounds = 0

    def extract_by_moving(path: Path, mb_limit: int) -> object:
        nonlocal rounds
        rounds += 1
        if always or rounds == 1:
            write(file, text, mtime_ns=MOVED + rounds * 1_000_000_000)
        return real(path, mb_limit)

    monkeypatch.setattr(sweep_module, "extract", extract_by_moving)


async def test_a_file_that_changes_while_being_indexed_yields_no_partial_results(
    table: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(table.root / "a.md", "version vieja.", mtime_ns=MTIME)
    await table.sweeper().sweep(table.root)
    old = table.ids_of_chunks()

    write(table.root / "a.md", "version de en medio.", mtime_ns=MTIME + 10_000_000_000)
    _move_on_extract(monkeypatch, table.root / "a.md", "version de verdad, la ultima.")
    result = await table.sweeper().index(table.root, "a.md")

    assert result.requeue is True and result.state is None
    assert table.ids_of_chunks() == old, "ni un trozo de la version que se movio"
    assert table.texts("a.md") == ["version vieja."]
    row = table.row("a.md")
    assert row is not None and row.mtime_ns == MTIME, "ni una firma que tape el cambio"


async def test_the_sweep_requeues_what_moved_and_indexes_it_in_the_second_round(
    table: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(table.root / "a.md", "version de en medio.", mtime_ns=MTIME)
    _move_on_extract(monkeypatch, table.root / "a.md", "version de verdad, la ultima.")

    result = await table.sweeper().sweep(table.root)

    row = table.row("a.md")
    assert row is not None
    assert table.texts("a.md") == ["version de verdad, la ultima."]
    assert (row.mtime_ns, row.size) == (
        MOVED + 1_000_000_000,
        (table.root / "a.md").stat().st_size,
    )
    assert result.requeued == 0, "se reencolo, y la segunda vuelta lo cerro"
    assert result.indexed_items == 1


async def test_a_file_that_keeps_moving_stops_being_indexed_and_counted(
    table: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(table.root / "a.md", "el usuario esta escribiendo.", mtime_ns=MTIME)
    _move_on_extract(monkeypatch, table.root / "a.md", "y sigue escribiendo.", always=True)

    result = await table.sweeper().sweep(table.root)

    assert result.requeued == 1 and result.indexed_items == 0
    assert table.paths() == [], "ni una fila a medias"
    assert table.index.awakenings == 0


async def test_extraction_failure_saved_as_state_and_sweep_continues(
    table: Table,
) -> None:
    write(table.root / "1_roto.pdf", "esto no es un PDF ni de lejos")
    write(table.root / "2_bueno.md", "y este esta perfectamente.")

    result = await table.sweeper().sweep(table.root)

    broken = table.row("1_roto.pdf")
    good = table.row("2_bueno.md")
    assert broken is not None and broken.state is DocumentState.UNREADABLE and broken.reason
    assert good is not None and good.state is DocumentState.INDEXED
    assert (result.indexed_items, result.failed_items) == (1, 1)


async def test_a_file_above_the_limit_does_not_open(table: Table, monkeypatch: pytest.MonkeyPatch) -> None:
    write(table.root / "enorme.md", "x" * (2 * 1024 * 1024))
    write(table.root / "normal.md", "cabe de sobra.")

    spy = spy_openings(monkeypatch, table.root)
    await table.sweeper(mb_limit=1).sweep(table.root)

    huge = table.row("enorme.md")
    assert huge is not None and huge.state is DocumentState.TOO_LARGE
    assert huge.reason and huge.hash == sweep_module.UNREAD_HASH
    assert [a for a in spy.openings if "enorme" in a] == []
    assert [a for a in spy.openings if "normal" in a], "el que si cabe se lee"


async def test_what_remains_too_large_is_not_rechecked(table: Table) -> None:
    write(table.root / "enorme.md", "x" * (2 * 1024 * 1024), mtime_ns=MTIME)
    await table.sweeper(mb_limit=1).sweep(table.root)
    before = table.row("enorme.md")
    assert before is not None

    os.utime(table.root / "enorme.md", ns=(MTIME + 60_000_000_000,) * 2)
    result = await table.sweeper(mb_limit=1).sweep(table.root)

    after = table.row("enorme.md")
    assert after is not None
    assert after.state is DocumentState.TOO_LARGE
    assert after.indexed_at == before.indexed_at
    assert result.indexed_items == 0


async def test_nonexistent_folder_sets_state_and_does_not_break(table: Table) -> None:
    result = await table.sweeper().sweep(table.root / "no" / "esta")

    assert result.state is FolderState.DOES_NOT_EXIST
    assert result.reason and result.seen == 0


async def test_a_folder_that_turns_out_to_be_a_file_sets_state(table: Table) -> None:
    write(table.root / "no_soy_carpeta.md", "hola.")

    result = await table.sweeper().sweep(table.root / "no_soy_carpeta.md")

    assert result.state is FolderState.NOT_A_FOLDER


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (PermissionError(13, "Acceso denegado"), FolderState.NO_PERMISSION),
        (FileNotFoundError(2, "No se encuentra"), FolderState.DOES_NOT_EXIST),
        (NotADirectoryError(20, "No es un directorio"), FolderState.NOT_A_FOLDER),
        (OSError(1117, "Error de dispositivo de E/S"), FolderState.UNREADABLE),
    ],
)
async def test_list_root_failure_sets_state_and_does_not_break(
    table: Table, monkeypatch: pytest.MonkeyPatch, failure: OSError, expected: FolderState
) -> None:
    def deny(folder: Path) -> list[os.DirEntry[str]]:
        raise failure

    monkeypatch.setattr(sweep_module, "_list", deny)
    result = await table.sweeper().sweep(table.root)

    assert result.state is expected
    assert result.reason.startswith("no se pudo leer: ")
    assert failure.strerror is not None and failure.strerror in result.reason


async def test_an_unreadable_subfolder_is_counted_and_the_rest_is_indexed(
    table: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(table.root / "a.md", "este si.")
    write(table.root / "negada" / "b.md", "este no se llega a ver.")
    real = sweep_module._list

    def deny_one(folder: Path) -> list[os.DirEntry[str]]:
        if folder.name == "negada":
            raise PermissionError(13, "Acceso denegado")
        return real(folder)

    monkeypatch.setattr(sweep_module, "_list", deny_one)
    result = await table.sweeper().sweep(table.root)

    assert result.state is FolderState.SWEPT
    assert result.unreadable_folders == 1
    assert table.paths() == ["a.md"]


async def test_the_folder_is_re_evaluated_and_what_is_saved_is_the_resolved_one(table: Table) -> None:
    write(table.root / "a.md", "texto.")

    result = await table.sweeper().sweep(Path(str(table.root).upper()))

    assert result.folder == table.root.resolve()
    assert table.paths() == ["a.md"], "y es la que la tabla usa de clave"


async def test_the_traversal_does_not_enter_a_junction(table: Table, tmp_path: Path) -> None:
    outside = tmp_path / "fuera"
    write(outside / "secreto.md", "esto es de otra carpeta.")
    write(table.root / "a.md", "esto si es mio.")
    link_folder(table.root / "atajo", outside)

    result = await table.sweeper().sweep(table.root)

    assert table.paths() == ["a.md"]
    assert result.seen == 1


async def test_indexing_does_not_read_a_file_reached_via_a_junction(
    table: Table, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "fuera"
    write(outside / "secreto.md", "esto es de otra carpeta.")
    link_folder(table.root / "atajo", outside)

    spy = spy_openings(monkeypatch, table.root, outside)
    result = await table.sweeper().index(table.root, "atajo/secreto.md")

    assert result.state is None and "fuera de la carpeta" in result.reason
    assert spy.openings == []
    assert table.paths() == []


@pytest.mark.parametrize(
    "path",
    [
        "..\\fuera.md",
        "../fuera.md",
        "sub/../../fuera.md",
        "C:\\Windows\\win.ini",
        "\\\\?\\C:\\Windows\\win.ini",
        "",
        "a\x00.md",
        "sub\\..\\a.md",
        ".\\a.md",
    ],
)
async def test_indexing_rejects_a_path_that_is_not_the_plain_name_of_a_file(
    table: Table, path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(table.root.parent / "fuera.md", "de fuera.")
    write(table.root / "a.md", "de dentro.")

    spy = spy_openings(monkeypatch, table.root, table.root.parent / "fuera.md", Path(r"C:\Windows\win.ini"))
    result = await table.sweeper().index(table.root, path)

    assert result.state is None and result.reason
    assert spy.openings == []
    assert table.paths() == []


async def test_indexing_rejects_a_junction_to_another_location_in_the_same_folder(
    table: Table,
) -> None:
    write(table.root / "real" / "b.md", "un solo fichero.")
    link_folder(table.root / "atajo", table.root / "real")
    await table.sweeper().sweep(table.root)
    assert table.paths() == ["real/b.md"]

    result = await table.sweeper().index(table.root, "atajo/b.md")

    assert result.state is None and "enlace" in result.reason
    assert table.paths() == ["real/b.md"], "sigue habiendo un documento, no dos"


def test_queue_exits_in_ascending_size_order_with_changes_at_front() -> None:
    seen = [
        _SeenText("grande_nuevo.md", 900, MTIME),
        _SeenText("pequeno_nuevo.md", 100, MTIME),
        _SeenText("grande_cambiado.md", 800, MTIME + 1),
        _SeenText("pequeno_cambiado.md", 200, MTIME + 1),
        _SeenText("intacto.md", 50, MTIME),
    ]
    previous_ones = {
        "grande_cambiado.md": document("grande_cambiado.md", size=800, mtime_ns=MTIME),
        "pequeno_cambiado.md": document("pequeno_cambiado.md", size=200, mtime_ns=MTIME),
        "intacto.md": document("intacto.md", size=50, mtime_ns=MTIME),
    }

    queue = _queue(seen, previous_ones)

    assert [c.path for c in queue] == [
        "pequeno_cambiado.md",
        "grande_cambiado.md",
        "pequeno_nuevo.md",
        "grande_nuevo.md",
    ], "los cambiados delante, y dentro de cada grupo de menor a mayor"
    assert [c.changed for c in queue] == [True, True, False, False]


def test_the_queue_excludes_unchanged_signature_changes() -> None:
    seen = [_SeenText("a.md", 10, MTIME), _SeenText("b.md", 10, MTIME)]
    previous_ones = {
        "a.md": document("a.md", size=10, mtime_ns=MTIME),
        "b.md": document("b.md", size=10, mtime_ns=MTIME + 1),
    }

    assert [c.path for c in _queue(seen, previous_ones)] == ["b.md"]


def test_batches_fit_in_budget_and_none_exit_empty(table: Table) -> None:
    budget = BUDGET_MB * MB
    floor = MIN_COST_MB * MB
    cost = table.sweeper(mb_limit=100)._cost
    queue = [_Candidate(f"{i}.md", 10, True) for i in range(40)]
    queue.append(_Candidate("gigante.md", 96 * MB, False))

    batches = list(_batches(queue, cost))

    assert all(batch for batch in batches), "ninguna tanda vacia"
    assert [c.path for batch in batches for c in batch] == [c.path for c in queue], "y en su orden"
    assert batches[-1] == [queue[-1]], "el que no cabe con nadie va solo"
    for batch in batches:
        assert sum(cost(c.size) for c in batch) <= budget or len(batch) == 1
    assert len(batches[0]) == budget // floor, "el suelo por fichero es lo que manda aqui"


def test_the_cost_of_a_file_has_floor_ceiling_and_does_not_count_what_is_not_read(
    table: Table,
) -> None:
    cost = table.sweeper(mb_limit=10)._cost

    assert cost(2_000) == MIN_COST_MB * MB, "suelo: un .md de 2 KB cuesta un hilo, no 2 KB"
    assert cost(5 * MB) == 5 * MB, "entre el suelo y el techo, lo que ocupa"
    assert cost(11 * MB) == MIN_COST_MB * MB, "por encima del tope no se lee: cuesta el suelo"
    assert table.sweeper(mb_limit=100)._cost(80 * MB) == BUDGET_MB * MB, "techo"

    def fit(mb_limit: int, size: int) -> int:
        own_one = table.sweeper(mb_limit=mb_limit)._cost
        queue = [_Candidate(f"{i}.md", size, True) for i in range(64)]
        return len(next(iter(_batches(queue, own_one))))

    assert fit(10, 10 * MB) == 3, "con el tope por defecto caben tres grandes"
    assert fit(100, 100 * MB) == 1, "con el tope al maximo, uno solo"
    assert fit(10, 2_000) == 16, "y dieciseis pequenos"


IO_REPARSE_TAG_CLOUD = 0x9000001A


class _FalseEntry:
    def __init__(self, path: Path, *, tag: int, attributes: int) -> None:
        self._path = path
        self.name = path.name
        self.path = str(path)
        self._tag = tag
        self._attributes = attributes

    def is_dir(self, *, follow_symlinks: bool = True) -> bool:
        return self._path.is_dir()

    def stat(self, *, follow_symlinks: bool = True) -> os.stat_result:
        real = os.stat(self._path, follow_symlinks=False)
        return os.stat_result(
            tuple(real)[:10],
            {"st_file_attributes": self._attributes, "st_reparse_tag": self._tag},
        )


def test_the_cloud_constants_are_the_same_as_those_of_3d() -> None:
    assert sweep_module.CLOUD_ATTRIBUTES == folders.CLOUD_ATTRIBUTES


async def test_an_onedrive_file_not_downloaded_is_visible_but_cannot_be_opened(
    table: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(table.root / "nube.md", "esto vive en OneDrive.")
    write(table.root / "local.md", "y esto en el disco.")
    first = await table.sweeper().sweep(table.root)
    assert sorted(table.paths()) == ["local.md", "nube.md"] and first.indexed_items == 2

    assert ctypes.windll.kernel32.SetFileAttributesW(str(table.root / "nube.md"), sweep_module.CLOUD_ATTRIBUTES | 0x80)
    write(table.root / "local.md", "y esto cambio.", mtime_ns=MTIME + 10_000_000_000)
    spy = spy_openings(monkeypatch, table.root)
    result = await table.sweeper().sweep(table.root)

    assert [a for a in spy.openings if "nube" in a] == [], "no se abre"
    assert sorted(table.paths()) == ["local.md", "nube.md"], "pero sigue en el indice"
    assert (result.seen, result.in_the_cloud) == (2, 1)
    assert table.texts("nube.md") == ["esto vive en OneDrive."], "con sus trozos de cuando estaba"


async def test_being_in_the_cloud_is_not_the_same_as_being_unindexed(table: Table) -> None:
    write(table.root / "indexado_y_luego_en_la_nube.md", "esto ya esta en el indice.")
    await table.sweeper().sweep(table.root)
    write(table.root / "nunca_indexado.md", "esto no llego a entrar.")
    for name in ("indexado_y_luego_en_la_nube.md", "nunca_indexado.md"):
        assert ctypes.windll.kernel32.SetFileAttributesW(str(table.root / name), sweep_module.CLOUD_ATTRIBUTES | 0x80)

    result = await table.sweeper().sweep(table.root)

    assert result.in_the_cloud == 2, "los dos se vieron y ninguno se abrio"
    assert result.out_of_date_in_cloud == 1, "pero solo a uno le falta el indice"
    assert table.paths() == ["indexado_y_luego_en_la_nube.md"]
    assert table.texts("indexado_y_luego_en_la_nube.md") == ["esto ya esta en el indice."]


async def test_a_cloud_file_never_indexed_or_enqueued(table: Table) -> None:
    write(table.root / "nube.md", "esto vive en OneDrive.")
    assert ctypes.windll.kernel32.SetFileAttributesW(str(table.root / "nube.md"), sweep_module.CLOUD_ATTRIBUTES | 0x80)

    result = await table.sweeper().sweep(table.root)

    assert (result.seen, result.in_the_cloud) == (1, 1)
    assert result.enqueued == 0, "visto, contado, y ni encolado"
    assert table.paths() == []


async def test_indexing_does_not_download_a_file_that_is_in_the_cloud(
    table: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(table.root / "nube.md", "esto vive en OneDrive.")
    assert ctypes.windll.kernel32.SetFileAttributesW(str(table.root / "nube.md"), sweep_module.CLOUD_ATTRIBUTES | 0x80)
    evaluated: list[str] = []
    real = sweep_module.evaluate_path

    def evaluate_counting(raw_text: str) -> object:
        evaluated.append(raw_text)
        return real(raw_text)

    monkeypatch.setattr(sweep_module, "evaluate_path", evaluate_counting)
    spy = spy_openings(monkeypatch, table.root / "nube.md")

    result = await table.sweeper().index(table.root, "nube.md")

    assert result.state is None and "nube" in result.reason
    assert spy.openings == [] and table.paths() == []
    assert spy.resolutions == [], "ni un `resolve` sobre un marcador"
    assert [c for c in evaluated if "nube" in c] == [], "ni un `evaluar_ruta`"
    assert evaluated == [str(table.root)], "solo la carpeta, que es lo legitimo"


async def test_a_file_with_a_reparse_point_that_is_not_a_link_if_indexed(
    table: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(table.root / "descargado.md", "esto ya esta en el disco.")
    real = sweep_module._list

    def with_cloud_tag(folder: Path) -> list[object]:
        return [
            _FalseEntry(
                Path(entry.path),
                tag=IO_REPARSE_TAG_CLOUD,
                attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT | 0x20,
            )
            for entry in real(folder)
        ]

    monkeypatch.setattr(sweep_module, "_list", with_cloud_tag)
    result = await table.sweeper().sweep(table.root)

    assert IO_REPARSE_TAG_CLOUD & sweep_module.SUBSTITUTE_NAME == 0, "no es un nombre sustituto"
    assert table.paths() == ["descargado.md"]
    assert result.indexed_items == 1


def test_link_tags_have_bit_and_cloud_tags_do_not() -> None:
    substitute = sweep_module.SUBSTITUTE_NAME
    assert 0xA0000003 & substitute, "IO_REPARSE_TAG_MOUNT_POINT (junction)"
    assert 0xA000000C & substitute, "IO_REPARSE_TAG_SYMLINK"
    assert not 0x9000001A & substitute, "IO_REPARSE_TAG_CLOUD"
    assert not 0x9000101A & substitute, "IO_REPARSE_TAG_CLOUD_1"


async def test_reindex_preserves_document_id(table: Table) -> None:
    write(table.root / "a.md", "version vieja.", mtime_ns=MTIME)
    write(table.root / "b.md", "otro fichero.", mtime_ns=MTIME)
    await table.sweeper().sweep(table.root)
    before = table.row("a.md")
    assert before is not None

    write(table.root / "a.md", "version nueva, distinta.", mtime_ns=MTIME + 10_000_000_000)
    await table.sweeper().sweep(table.root)

    after = table.row("a.md")
    assert after is not None
    assert after.id == before.id, "el documento es el mismo, aunque su contenido no"
    assert table.texts("a.md") == ["version nueva, distinta."]


async def test_the_anchor_of_a_deleted_document_never_opens_another_file(table: Table, tmp_path: Path) -> None:
    write(table.root / "a_corto.md", "uno.")
    write(table.root / "b_medio.md", "dos.")
    write(table.root / "impuestos.md", "lo que el usuario preguntó.")
    await table.sweeper().sweep(table.root)
    row = table.row("impuestos.md")
    assert row is not None
    anchor = row.id

    (table.root / "impuestos.md").unlink()
    await table.sweeper().sweep(table.root)
    assert table.documents.absolute_path(anchor) is None, "ya no esta: honesto"

    another = tmp_path / "trabajo"
    another.mkdir()
    write(another / "acta_del_comite.md", "acta del comité de empresa, confidencial.")
    await table.sweeper().sweep(another)

    assert table.documents.absolute_path(anchor) is None, "y sigue sin abrir nada de otra carpeta"


@pytest.mark.parametrize(
    ("path", "hint"),
    [
        ("programa.exe", "extensiones"),
        (".git/config.md", "no recorre"),
        ("node_modules/paquete.md", "no recorre"),
        ("__pycache__/cosa.md", "no recorre"),
        ("oculto.md", "oculto"),
        ("escondida/dentro.md", "oculta"),
        ("escondida/mas/hondo/dentro.md", "oculta"),
    ],
)
async def test_indexing_does_not_allow_what_the_traversal_would_not_have_looked_at(
    table: Table, path: str, hint: str
) -> None:
    write(table.root / path, "contenido cualquiera.")
    if path == "oculto.md":
        hide(table.root / path)
    if path.startswith("escondida/"):
        hide(table.root / "escondida")

    result = await table.sweeper().index(table.root, path)

    assert result.state is None, f"{path} no deberia indexarse"
    assert hint in result.reason, result.reason
    assert table.paths() == []


async def test_what_indexer_accepts_is_what_sweeper_sees(table: Table) -> None:
    write(table.root / "bueno.md", "este si.")
    write(table.root / "programa.exe", "este no.")
    write(table.root / ".git" / "config.md", "este tampoco.")

    for path in ("bueno.md", "programa.exe", ".git/config.md"):
        await table.sweeper().index(table.root, path)
    hot = table.paths()
    result = await table.sweeper().sweep(table.root)

    assert hot == ["bueno.md"]
    assert table.paths() == ["bueno.md"], "y el barrido no deshace lo que la vigilancia hizo"
    assert result.deleted_items == 0


async def test_indexing_saves_the_path_with_normal_bars(table: Table) -> None:
    write(table.root / "sub" / "b.md", "texto.")

    result = await table.sweeper().index(table.root, "sub\\b.md")

    assert result.state is DocumentState.INDEXED
    assert table.paths() == ["sub/b.md"]


def _by_batch(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    monkeypatch.setattr(sweep_module, "BUDGET_MB", MIN_COST_MB)
    seen: list[str] = []
    real = sweep_module.extract

    def extract_by_pointing(path: Path, mb_limit: int) -> object:
        seen.append(path.name)
        return real(path, mb_limit)

    monkeypatch.setattr(sweep_module, "extract", extract_by_pointing)
    return seen


async def test_the_batches_are_traversed_in_queue_order(table: Table, monkeypatch: pytest.MonkeyPatch) -> None:
    write(table.root / "grande.md", "g" * 4000, mtime_ns=MTIME)
    write(table.root / "mediano.md", "m" * 2000, mtime_ns=MTIME)
    write(table.root / "cambiado.md", "c" * 9000, mtime_ns=MTIME)
    await table.sweeper().sweep(table.root)
    write(table.root / "cambiado.md", "C" * 9000, mtime_ns=MTIME + 10_000_000_000)
    write(table.root / "nuevo_pequeno.md", "n" * 100, mtime_ns=MTIME)

    order = _by_batch(monkeypatch)
    await table.sweeper().sweep(table.root)

    assert order == ["cambiado.md", "nuevo_pequeno.md"], (
        "el cambiado delante aunque sea el mas grande, y despues los nuevos de menor a mayor"
    )


class _Abort(BaseException):
    pass


async def test_a_real_failure_that_is_not_an_exception_does_not_leave_sisters_writing_behind(
    table: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(table.root / "0_revienta.md", "este aborta.")
    for number in range(1, 4):
        write(table.root / f"{number}_lento.md", f"este tarda un poco, {number}.")
    real = sweep_module.extract

    def extract_while_aborting(path: Path, mb_limit: int) -> object:
        if path.name.startswith("0_"):
            raise _Abort("algo que no es Exception")
        time.sleep(0.05)
        return real(path, mb_limit)

    monkeypatch.setattr(sweep_module, "extract", extract_while_aborting)
    result = await table.sweeper().sweep(table.root)

    assert sorted(table.paths()) == ["1_lento.md", "2_lento.md", "3_lento.md"]
    assert len(result.errors) == 1 and "_Abort" in result.errors[0]
    assert result.indexed_items == 3


async def test_sweep_errors_are_bounded(table: Table, monkeypatch: pytest.MonkeyPatch) -> None:
    for number in range(sweep_module._MAX_ERRORS + 3):
        write(table.root / f"{number}.md", "texto.")

    def chunk_bursting(extracted: object, name: str) -> object:
        raise AssertionError("de mentira")

    monkeypatch.setattr(sweep_module, "chunk_text_of", chunk_bursting)
    result = await table.sweeper().sweep(table.root)

    assert len(result.errors) == sweep_module._MAX_ERRORS
    assert table.paths() == [], "y ninguno dejo fila"


async def test_a_file_that_disappears_halfway_through_reading_is_removed_from_the_index(
    table: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(table.root / "a.md", "version vieja.", mtime_ns=MTIME)
    write(table.root / "b.md", "este se queda.", mtime_ns=MTIME)
    await table.sweeper().sweep(table.root)
    table.vectorize_everything()
    assert len(table.ids_with_vector()) == 2

    write(table.root / "a.md", "version nueva.", mtime_ns=MTIME + 10_000_000_000)
    real = sweep_module.extract

    def extract_and_delete(path: Path, mb_limit: int) -> object:
        extracted = real(path, mb_limit)
        if path.name == "a.md" and path.exists():
            path.unlink()
        return extracted

    monkeypatch.setattr(sweep_module, "extract", extract_and_delete)
    result = await table.sweeper().sweep(table.root)

    assert table.paths() == ["b.md"]
    assert result.deleted_items == 1
    assert table.ids_with_vector() == table.ids_of_chunks(), "ni un vector huerfano"


async def test_index_a_path_whose_parent_turned_out_to_be_a_file_does_not_blow_up(
    table: Table,
) -> None:
    write(table.root / "era_carpeta", "ahora soy un fichero.")

    result = await table.sweeper().index(table.root, "era_carpeta/dentro.md")

    assert result.state is None and result.error is False
    assert "ya no está en la carpeta" in result.reason


async def test_size_limit_is_same_in_sweep_and_extraction(
    table: Table,
) -> None:
    write(table.root / "justo.md", "j" * MB)
    write(table.root / "pasado.md", "p" * (MB + 1))

    await table.sweeper(mb_limit=1).sweep(table.root)

    exact_fit, past = table.row("justo.md"), table.row("pasado.md")
    assert exact_fit is not None and exact_fit.state is DocumentState.INDEXED
    assert past is not None and past.state is DocumentState.TOO_LARGE
    assert exact_fit.hash != sweep_module.UNREAD_HASH, "se leyo, asi que tiene huella de verdad"
    assert past.hash == sweep_module.UNREAD_HASH, "y este ni se abrio"
    assert not isinstance(extract(table.root / "justo.md", 1), Failure)
    assert isinstance(extract(table.root / "pasado.md", 1), Failure)


async def test_an_index_that_blows_up_on_wake_does_not_undo_the_indexing(
    table: Table,
) -> None:
    class BrokenIndex:
        def wake(self) -> None:
            raise RuntimeError("el indice se cayo")

    write(table.root / "a.md", "texto de prueba.")
    sweeper = Sweeper(
        table.documents,
        table.chunks,
        table.vectors.for_("trozos"),
        DocumentsConfig(),
        BrokenIndex(),
        permission=AllAllowed(),
    )

    result = await sweeper.sweep(table.root)

    assert result.errors == (), "el fichero quedo indexado: no es un error del barrido"
    assert result.indexed_items == 1
    row = table.row("a.md")
    assert row is not None and row.state is DocumentState.INDEXED
    assert table.texts("a.md") == ["texto de prueba."]


async def test_the_sweep_wakes_up_the_index_when_done_working(table: Table) -> None:
    write(table.root / "a.md", "uno.")
    write(table.root / "b.md", "dos.")

    await table.sweeper().sweep(table.root)

    assert table.index.awakenings == 2, "uno por fichero escrito"


def _with_transaction(tree: ast.AST) -> list[ast.With | ast.AsyncWith]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.With | ast.AsyncWith)
        and any(
            isinstance(item.context_expr, ast.Call)
            and isinstance(item.context_expr.func, ast.Attribute)
            and item.context_expr.func.attr == "transaction"
            for item in node.items
        )
    ]


def _has_await(node: ast.With | ast.AsyncWith) -> bool:
    wait_time = ast.Await | ast.AsyncFor | ast.AsyncWith
    return any(isinstance(child, wait_time) for child in ast.walk(node))


def test_no_transaction_of_the_sweep_has_an_await_inside() -> None:
    tree = ast.parse(Path(sweep_module.__file__).read_text(encoding="utf-8"))

    transactions = _with_transaction(tree)

    assert len(transactions) >= 4, "si no quedan transacciones, esto ya no guarda nada"
    for node in transactions:
        assert not _has_await(node), f"await dentro de la transaccion de la linea {node.lineno}"


def test_sweep_transactions_live_in_sync_methods() -> None:
    tree = ast.parse(Path(sweep_module.__file__).read_text(encoding="utf-8"))

    asyncs = [
        node.name for node in ast.walk(tree) if isinstance(node, ast.AsyncFunctionDef) and _with_transaction(node)
    ]

    assert asyncs == [], f"estas abren una transaccion desde un async def: {asyncs}"


def _receiver(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _receiver(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def test_every_sweep_transaction_opens_with_a_direct_with() -> None:
    tree = ast.parse(Path(sweep_module.__file__).read_text(encoding="utf-8"))
    contexts = {id(item.context_expr) for node in _with_transaction(tree) for item in node.items}

    looses = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _receiver(node.func).endswith(".transaction") and id(node) not in contexts
    ]

    assert looses == [], f"transacciones abiertas fuera de un `with` directo: lineas {looses}"


def test_only_repositories_are_called_inside_the_transaction() -> None:
    tree = ast.parse(Path(sweep_module.__file__).read_text(encoding="utf-8"))
    allowed = ("self._documents.", "self._chunks.", "self._vectors.")

    foreign_items = [
        (node.lineno, _receiver(node.func))
        for block in _with_transaction(tree)
        for node in ast.walk(block)
        if isinstance(node, ast.Call)
        and not _receiver(node.func).startswith(allowed)
        and not _receiver(node.func).endswith(".transaction")
    ]

    assert foreign_items == [], f"esto no son escrituras y esta dentro del candado: {foreign_items}"


def test_the_detector_would_see_three_escape_methods() -> None:
    culprit = ast.parse(
        "import contextlib\n"
        "@contextlib.contextmanager\n"
        "def _envuelta(repo):\n"
        "    with repo.transaction():\n"
        "        yield\n"
        "def a(repo, stack):\n"
        "    with _envuelta(repo):\n"
        "        repo.write()\n"
        "def b(repo, stack):\n"
        "    stack.enter_context(repo.transaction())\n"
        "def c(repo):\n"
        "    guard = repo.transaction()\n"
        "    guard.__enter__()\n"
    )
    contexts = {id(item.context_expr) for node in _with_transaction(culprit) for item in node.items}

    looses = sorted(
        node.lineno
        for node in ast.walk(culprit)
        if isinstance(node, ast.Call) and _receiver(node.func).endswith(".transaction") and id(node) not in contexts
    )

    assert looses == [10, 12], "el ExitStack y el __enter__ a mano; la envuelta si es un `with`"


def test_the_detector_would_see_foreign_work_inside_the_transaction() -> None:
    culprit = ast.parse(
        "def f(self, trozos):\n"
        "    with self._chunks.transaction():\n"
        "        self._documents.alta(trozos)\n"
        "        self._index.wake()\n"
    )
    allowed = ("self._documents.", "self._chunks.", "self._vectors.")

    foreign_items = [
        _receiver(node.func)
        for block in _with_transaction(culprit)
        for node in ast.walk(block)
        if isinstance(node, ast.Call)
        and not _receiver(node.func).startswith(allowed)
        and not _receiver(node.func).endswith(".transaction")
    ]

    assert foreign_items == ["self._index.wake"]


def test_the_detector_would_see_an_await_inside_a_transaction() -> None:
    culprit = ast.parse(
        "async def f(repo, trabajo):\n"
        "    with repo.transaction():\n"
        "        await trabajo()\n"
        "\n"
        "async def g(repo, trabajo):\n"
        "    with repo.transaction():\n"
        "        repo.escribir(trabajo)\n"
        "\n"
        "async def h(repo, trabajo):\n"
        "    async with repo.transaction():\n"
        "        repo.escribir(trabajo)\n"
    )

    transactions = _with_transaction(culprit)

    assert len(transactions) == 3, "las tres, la asincrona incluida"
    assert [_has_await(node) for node in transactions] == [True, False, True]
