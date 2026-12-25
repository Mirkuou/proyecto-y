import _winapi
import sqlite3
import subprocess
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from proyecto_y.config.documents import DEFAULT_EXTENSIONS, DocumentsConfig
from proyecto_y.config.permissions import PermissionsConfig
from proyecto_y.documents.documents import Documents
from proyecto_y.documents.sweeper import FolderState, Sweeper
from proyecto_y.documents.tools import (
    NO_GRANT_REASON,
    OUTSIDE_REASON,
    ReadDocument,
)
from proyecto_y.documents.watch import Watch
from proyecto_y.domain.documents import Chunk, DocumentState, DocumentsTurn
from proyecto_y.domain.messages import MemoryPart, Message, Role, SeenChunk, TextPart
from proyecto_y.domain.streaming import CancelToken
from proyecto_y.memory.index import Index
from proyecto_y.permissions.guardian import Guardian
from proyecto_y.providers.fake import FakeEmbedder
from proyecto_y.storage.db import load_vectors, open_db
from proyecto_y.storage.repositories import (
    ActionsRepository,
    ChunksRepository,
    ConversationRepository,
    DocumentsRepository,
    MemoryMeta,
    MessageRepository,
    VectorsRepository,
)

SECRETS = {
    "credentials.json": '{"client_secret": "GOCSPX-secreto", "refresh_token": "1//abc"}',
    ".env": "STRIPE_SECRET_KEY=sk_live_51ABCDEF",
    "claves.kdbx": "la base de KeePass con la frase maestra",
}

GOOD = "notas.md"
GOOD_TEXT = "la fianza son dos mensualidades"

EXTENSIONS = (*DEFAULT_EXTENSIONS, ".json", ".env", ".kdbx")


class _FakeAccess:
    def __init__(self, facade: Documents) -> None:
        self._facade = facade

    def indexed_folders(self) -> tuple[Path, ...]:
        return self._facade.indexed_folders()

    async def search(self, consultation: str, k: int) -> tuple[Chunk, ...]:
        return await self._facade.search(consultation, k=k)


class Bank:
    def __init__(self, root: Path, conn: sqlite3.Connection) -> None:
        self.root = root
        self.conn = conn
        self.folder = root / "papeles"
        self.folder.mkdir()
        self.meta = MemoryMeta(conn)
        self.documents = DocumentsRepository(conn)
        self.chunks = ChunksRepository(conn)
        self.vectors = VectorsRepository(conn, self.meta)
        self.embedder = FakeEmbedder(dims=16)

    def write(self, relative: str, content: str) -> Path:
        destination = self.folder / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8", newline="")
        return destination

    def seed(self) -> None:
        for name, content in SECRETS.items():
            self.write(name, content)
        self.write(GOOD, GOOD_TEXT)

    def guardian(
        self,
        *,
        folders: tuple[Path, ...] | None = None,
        denied_folders: tuple[Path, ...] = (),
    ) -> Guardian:
        allowed = (self.folder,) if folders is None else folders
        return Guardian(
            PermissionsConfig(
                folders=tuple(str(c) for c in allowed),
                denied_folders=tuple(str(d) for d in denied_folders),
            )
        )

    def facade(
        self,
        guardian: Guardian,
        *,
        declared_items: tuple[Path, ...] | None = None,
    ) -> Documents:
        config = DocumentsConfig(
            folders=(self.folder,) if declared_items is None else declared_items,
            chunks=5,
            extensions=EXTENSIONS,
        )
        index: Index[Chunk] = Index(
            self.chunks,
            self.vectors.for_("trozos"),
            self.meta,
            self.embedder,
            excludes_conversation=False,
        )
        self.index = index
        return Documents(
            config,
            self.documents,
            index,
            Sweeper(
                self.documents,
                self.chunks,
                self.vectors.for_("trozos"),
                config,
                index,
                permission=guardian,
            ),
            permission=guardian,
        )

    def reader(self, facade: Documents, guardian: Guardian) -> ReadDocument:
        conv = ConversationRepository(self.conn).create("charla")
        return ReadDocument(_FakeAccess(facade), guardian, ActionsRepository(self.conn), conv)

    def indexed(self) -> list[str]:
        key = str(self.folder.resolve())
        return sorted(d.path for d in self.documents.by_folder(key))

    def texts(self) -> list[str]:
        return [f[0] for f in self.conn.execute("SELECT texto FROM trozos").fetchall()]


@pytest.fixture
def bank(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Bank]:
    profile = tmp_path / "perfil"
    (profile / "AppData" / "Roaming").mkdir(parents=True)
    (profile / "AppData" / "Local").mkdir(parents=True)
    monkeypatch.setenv("USERPROFILE", str(profile))
    monkeypatch.setenv("APPDATA", str(profile / "AppData" / "Roaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(profile / "AppData" / "Local"))
    conn = open_db(tmp_path / "memoria.db")
    assert load_vectors(conn) is None
    try:
        yield Bank(tmp_path, conn)
    finally:
        conn.close()


async def test_the_sweep_does_not_put_in_the_base_what_reading_file_denies(
    bank: Bank,
) -> None:
    bank.seed()
    guardian = bank.guardian()
    facade = bank.facade(guardian)

    result = await facade.sweep(bank.folder)

    assert result.state is FolderState.SWEPT
    assert bank.indexed() == [GOOD], "credentials.json esta en las extensiones por defecto"
    assert bank.texts() == [GOOD_TEXT], "y su texto no llego a copiarse a la base"


async def test_the_sweep_does_not_enter_a_denied_subfolder(bank: Bank) -> None:
    private = bank.folder / "privado"
    private.mkdir()
    bank.write("publico.md", "el acta de la reunion")
    bank.write("privado/diario.md", "hoy he llorado en el trabajo")
    guardian = bank.guardian(denied_folders=(private,))
    facade = bank.facade(guardian)

    await facade.sweep(bank.folder)

    assert bank.indexed() == ["publico.md"]
    assert bank.texts() == ["el acta de la reunion"]


async def test_the_sweep_checks_the_resolved_folder_and_not_the_declared_one(
    bank: Bank,
) -> None:
    zone = bank.root / "zona"
    zone.mkdir()
    secret = bank.root / "secreta"
    secret.mkdir()
    (secret / "nomina.md").write_text("el sueldo neto son 4321 euros", encoding="utf-8")
    good = zone / "buena"
    good.mkdir()
    (good / "acta.md").write_text("el acta de la reunion", encoding="utf-8")
    link = zone / "atajo"
    guardian = bank.guardian(folders=(zone,))
    facade = bank.facade(guardian, declared_items=(link, good))
    subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(secret)],
        check=True,
        capture_output=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )

    twisted_f = await facade.sweep(link)
    right_side = await facade.sweep(good)

    assert twisted_f.state is FolderState.NO_PERMISSION
    assert twisted_f.reason != "", "y con su motivo, que es lo que distingue las cinco causas"
    assert right_side.state is FolderState.SWEPT and right_side.indexed_items == 1
    assert bank.texts() == ["el acta de la reunion"]


async def test_the_sweep_denies_itself_albeit_called_directly(
    bank: Bank,
) -> None:
    outside = bank.root / "fuera"
    outside.mkdir()
    (outside / "nomina.md").write_text("el sueldo neto son 4321 euros", encoding="utf-8")
    bank.write("acta.md", "el acta de la reunion")
    guardian = bank.guardian()
    config = DocumentsConfig(folders=(bank.folder,))
    index: Index[Chunk] = Index(
        bank.chunks,
        bank.vectors.for_("trozos"),
        bank.meta,
        bank.embedder,
        excludes_conversation=False,
    )
    sweeper = Sweeper(
        bank.documents,
        bank.chunks,
        bank.vectors.for_("trozos"),
        config,
        index,
        permission=guardian,
    )

    foreign = await sweeper.sweep(outside)
    own = await sweeper.sweep(bank.folder)

    assert foreign.state is FolderState.NO_PERMISSION and foreign.indexed_items == 0
    assert foreign.reason != ""
    assert own.state is FolderState.SWEPT and own.indexed_items == 1
    assert bank.texts() == ["el acta de la reunion"]


async def test_a_nonexistent_folder_is_not_without_permission(bank: Bank) -> None:
    phantom = bank.folder / "disco_desenchufado"
    guardian = bank.guardian()
    facade = bank.facade(guardian, declared_items=(phantom,))

    result = await facade.sweep(phantom)

    assert result.state is FolderState.DOES_NOT_EXIST


async def _seed_manually(bank: Bank) -> dict[str, int]:
    ids: dict[str, int] = {}
    key = str(bank.folder.resolve())
    for name, content in {**SECRETS, GOOD: GOOD_TEXT}.items():
        bank.write(name, content)
        ids[name] = bank.documents.high(
            key,
            name,
            size=10,
            mtime_ns=1,
            hash_=name,
            pages=None,
            state=DocumentState.INDEXED,
        )
        with bank.chunks.transaction():
            bank.chunks.add_batch(ids[name], [(0, "l. 1", "", content)])
    await bank.index.vectorize_pending_once()
    return ids


async def test_the_turn_does_not_deliver_a_passage_from_a_protected_file(
    bank: Bank,
) -> None:
    guardian = bank.guardian()
    facade = bank.facade(guardian)
    await _seed_manually(bank)

    delivered_items, _no_vectors = await facade.retrieve(DocumentsTurn(5), "secreto fianza")
    sought = await facade.search("secreto fianza", k=5)

    assert sorted({t.path for t in delivered_items}) == [GOOD]
    assert sorted({t.path for t in sought}) == [GOOD]


async def test_open_anchor_does_not_open_protected_file(bank: Bank) -> None:
    guardian = bank.guardian()
    facade = bank.facade(guardian)
    ids = await _seed_manually(bank)

    assert facade.path_of(ids[GOOD]) == bank.folder / GOOD
    for name in SECRETS:
        assert facade.path_of(ids[name]) is None, name


async def test_the_two_reading_gates_filter_the_same(bank: Bank) -> None:
    outside = bank.root / "fuera"
    outside.mkdir()
    (outside / "robado.md").write_text("la nomina de septiembre", encoding="utf-8")
    guardian = bank.guardian()
    facade = bank.facade(guardian)
    key = str(bank.folder.resolve())
    forged = bank.documents.high(
        key,
        "../../fuera/robado.md",
        size=10,
        mtime_ns=1,
        hash_="x",
        pages=None,
        state=DocumentState.INDEXED,
    )
    with bank.chunks.transaction():
        bank.chunks.add_batch(forged, [(0, "l. 1", "", "la nomina de septiembre")])
    await bank.index.vectorize_pending_once()

    delivered_items = await facade.search("nomina", k=5)

    assert delivered_items == (), "la puerta del turno"
    assert facade.path_of(forged) is None, "y la del ancla, que ya lo hacia"


async def test_a_deleted_file_stops_being_served(bank: Bank) -> None:
    guardian = bank.guardian()
    facade = bank.facade(guardian)
    bank.write("otro.md", "el acta de la reunion")
    await _seed_manually(bank)
    key = str(bank.folder.resolve())
    other = bank.documents.high(
        key,
        "otro.md",
        size=10,
        mtime_ns=1,
        hash_="o",
        pages=None,
        state=DocumentState.INDEXED,
    )
    with bank.chunks.transaction():
        bank.chunks.add_batch(other, [(0, "l. 1", "", "el acta de la reunion")])
    await bank.index.vectorize_pending_once()
    (bank.folder / GOOD).unlink()

    delivered_items = await facade.search("fianza acta", k=5)

    assert sorted({t.path for t in delivered_items}) == ["otro.md"]


async def test_read_document_does_not_read_what_read_file_denies(bank: Bank) -> None:
    bank.seed()
    guardian = bank.guardian()
    facade = bank.facade(guardian)
    reader = bank.reader(facade, guardian)

    good = await reader.run({"ruta": str(bank.folder / GOOD)}, CancelToken())
    assert GOOD_TEXT in good

    for name, content in SECRETS.items():
        output = await reader.run({"ruta": str(bank.folder / name)}, CancelToken())
        assert content not in output, name
        assert "protegido" in output, name
        assert NO_GRANT_REASON not in output, f"{name}: mandar a `leer_fichero` aqui es mandar a rodear la denylist"


async def test_read_document_continues_ordering_to_read_file_when_due(
    bank: Bank,
) -> None:
    bank.seed()
    another = bank.root / "otra"
    another.mkdir()
    (another / "ajeno.md").write_text("de otro", encoding="utf-8")
    guardian = bank.guardian()
    config_two = (bank.folder, another)
    facade = bank.facade(guardian, declared_items=config_two)
    reader = bank.reader(facade, guardian)

    output = await reader.run({"ruta": str(another / "ajeno.md")}, CancelToken())

    assert NO_GRANT_REASON in output


async def test_watch_does_not_open_watcher_for_denied_folder(bank: Bank, monkeypatch: pytest.MonkeyPatch) -> None:
    from proyecto_y.documents import watch as module

    good = bank.folder / "buena"
    good.mkdir()
    banned = bank.folder / "vetada"
    banned.mkdir()
    opened: list[str] = []

    class _FakeWatcher:
        ready = True

        def __init__(self, path: str) -> None:
            self.path = path

        def start_up(self) -> None:
            opened.append(self.path)

        def stop(self) -> None:
            pass

    monkeypatch.setattr(module, "_open_watcher", lambda path, on_event: _FakeWatcher(path))
    guardian = bank.guardian(folders=(bank.folder,), denied_folders=(banned,))

    async def _sleep(_seconds: float) -> None:
        return None

    watch = Watch(
        DocumentsConfig(folders=(good, banned)),
        guardian,
        lambda folder, path: _fake(),
        clock=_sleep,
    )

    await watch.start_up()
    try:
        assert opened == [str(good)]
    finally:
        await watch.close()


async def _fake() -> bool:
    return False


async def test_the_already_persisted_excerpt_remains_in_the_message_row(
    bank: Bank,
) -> None:
    guardian = bank.guardian()
    facade = bank.facade(guardian)
    ids = await _seed_manually(bank)
    conv = ConversationRepository(bank.conn).create("charla")
    messages = MessageRepository(bank.conn)
    messages.append(
        conv,
        Message(
            role=Role.ASSISTANT,
            content=(
                MemoryPart(
                    memories=(),
                    fragments=(),
                    documents=(
                        SeenChunk(
                            document_id=ids[".env"],
                            file=".env",
                            where="l. 1",
                            excerpt=SECRETS[".env"],
                        ),
                    ),
                ),
                TextPart("lo que te contesto entonces"),
            ),
            created_at=datetime.now(UTC),
        ),
    )

    assert guardian.reason_not_to_read(str(bank.folder / ".env")) != ""
    assert facade.path_of(ids[".env"]) is None

    [reloaded] = [p for m in messages.history(conv) for p in m.content if isinstance(p, MemoryPart)]
    assert reloaded.documents[0].excerpt == SECRETS[".env"]


def test_denylist_also_checks_resolved_stylesheet(bank: Bank) -> None:
    credentials = bank.root / "perfil" / "AppData" / "Roaming" / "Microsoft" / "Credentials"
    credentials.mkdir(parents=True)
    (credentials / "algo.md").write_text("el vault", encoding="utf-8")
    aws = bank.root / "perfil" / ".aws"
    aws.mkdir()
    (aws / "config.md").write_text("[default]", encoding="utf-8")
    bank.write("hondo/notas.md", GOOD_TEXT)
    guardian = bank.guardian(folders=(bank.root,))
    _winapi.CreateJunction(str(credentials), str(bank.folder / "atajo_t1"))
    _winapi.CreateJunction(str(aws), str(bank.folder / "atajo_t2"))
    _winapi.CreateJunction(str(bank.folder / "hondo"), str(bank.folder / "atajo_dentro"))

    assert guardian.reason_not_to_read(str(bank.folder / "atajo_t1" / "algo.md")) != ""
    assert guardian.reason_not_to_read(str(bank.folder / "atajo_t2" / "config.md")) != ""
    assert guardian.reason_not_to_read(str(bank.folder / "atajo_dentro" / "notas.md")) == ""


async def test_the_sieve_rejects_two_dots_even_if_it_lands_inside(
    bank: Bank,
) -> None:
    guardian = bank.guardian()
    facade = bank.facade(guardian)
    bank.write("otro.md", "el acta de la reunion")
    key = str(bank.folder.resolve())
    for path, text in ((GOOD, GOOD_TEXT), (f"../{bank.folder.name}/otro.md", "el acta")):
        bank.write(GOOD, GOOD_TEXT)
        document = bank.documents.high(
            key,
            path,
            size=10,
            mtime_ns=1,
            hash_=path,
            pages=None,
            state=DocumentState.INDEXED,
        )
        with bank.chunks.transaction():
            bank.chunks.add_batch(document, [(0, "l. 1", "", text)])
    await bank.index.vectorize_pending_once()

    delivered_items = await facade.search("fianza acta", k=5)

    assert sorted({t.path for t in delivered_items}) == [GOOD]


async def test_the_three_read_gates_answer_the_same(bank: Bank) -> None:
    real_ones = bank.root / "papeles_reales"
    real_ones.mkdir()
    (real_ones / "contrato.md").write_text(GOOD_TEXT, encoding="utf-8")
    declared = bank.root / "atajo_tardio"
    guardian = bank.guardian(folders=(bank.root,))
    facade = bank.facade(guardian, declared_items=(declared,))
    subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(declared), str(real_ones)],
        check=True,
        capture_output=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    await facade.sweep(declared)
    await bank.index.vectorize_pending_once()
    reader = bank.reader(facade, guardian)

    [passage] = await facade.search("fianza", k=5)
    opened = facade.path_of(passage.document_id)
    read_item = await reader.run({"ruta": str(opened)}, CancelToken())

    assert opened == real_ones / "contrato.md"
    assert GOOD_TEXT in read_item, "las tres puertas sobre la misma fila, la misma respuesta"
    assert OUTSIDE_REASON not in read_item


async def test_the_sweep_hardens_the_resolved_root_and_not_just_the_declared_one(
    bank: Bank,
) -> None:
    reserved = bank.folder / "CON"
    reserved.mkdir()
    (reserved / "nomina.md").write_text("el sueldo neto son 4321 euros", encoding="utf-8")
    ordinary = bank.folder / "corriente"
    ordinary.mkdir()
    (ordinary / "acta.md").write_text(GOOD_TEXT, encoding="utf-8")
    guardian = bank.guardian()
    config = DocumentsConfig(folders=(bank.folder,), extensions=EXTENSIONS)
    index: Index[Chunk] = Index(
        bank.chunks,
        bank.vectors.for_("trozos"),
        bank.meta,
        bank.embedder,
        excludes_conversation=False,
    )
    sweeper = Sweeper(
        bank.documents,
        bank.chunks,
        bank.vectors.for_("trozos"),
        config,
        index,
        permission=guardian,
    )
    for name, destination in (("atajo_reservado", reserved), ("atajo_bueno", ordinary)):
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(bank.folder / name), str(destination)],
            check=True,
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )

    twisted_m = await sweeper.sweep(bank.folder / "atajo_reservado")
    good = await sweeper.sweep(bank.folder / "atajo_bueno")

    assert twisted_m.state is FolderState.NO_PERMISSION and twisted_m.indexed_items == 0
    assert good.state is FolderState.SWEPT and good.indexed_items == 1
    assert bank.texts() == [GOOD_TEXT], "la nomina del destino reservado no entro"
