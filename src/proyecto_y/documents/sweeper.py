"""Recorre una carpeta y actualiza lo que cambió en el índice."""

import asyncio
import contextlib
import hashlib
import ntpath
import os
import stat
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PureWindowsPath
from typing import Protocol

from proyecto_y.config.documents import DocumentsConfig
from proyecto_y.documents.chunking import NewChunk, chunk_text_of
from proyecto_y.documents.extraction import MAX_REASON, Failure, extract
from proyecto_y.documents.watch import ReadPermission
from proyecto_y.domain.documents import Document, DocumentState
from proyecto_y.mcp.text import bound, visible
from proyecto_y.permissions.paths import (
    UNRESOLVED_REASON,
    EvaluatedPath,
    evaluate_path,
    is_inside,
)
from proyecto_y.storage.repositories import (
    ChunksRepository,
    DocumentsRepository,
    VectorsView,
)

_MB = 1024 * 1024

SUBSTITUTE_NAME = 0x20000000

CLOUD_ATTRIBUTES = 0x00001000 | 0x00040000 | 0x00400000

BUDGET_MB = 32

MIN_COST_MB = 2

HASH_BLOCK = 64 * 1024

DIGEST_BYTES = 32

UNREAD_HASH = ""

EXCLUDED_FOLDERS = frozenset(
    {".git", "node_modules", ".venv", "__pycache__", "$recycle.bin", "system volume information"}
)

_MAX_ERRORS = 5


class FolderState(StrEnum):
    SWEPT = "barrida"
    DOES_NOT_EXIST = "no existe"
    NOT_A_FOLDER = "no es una carpeta"
    NO_PERMISSION = "sin permiso"
    UNREADABLE = "no se pudo leer"
    REJECTED = "rechazada"


@dataclass(frozen=True, slots=True)
class SweepResult:
    folder: Path
    state: FolderState
    reason: str = ""
    seen: int = 0
    enqueued: int = 0
    indexed_items: int = 0
    failed_items: int = 0
    deleted_items: int = 0
    requeued: int = 0
    unreadable_folders: int = 0
    in_the_cloud: int = 0
    out_of_date_in_cloud: int = 0
    errors: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class IndexedResult:
    state: DocumentState | None = None
    reason: str = ""
    requeue: bool = False
    deletion: bool = False
    error: bool = False
    read_text: bool = False


class DocumentsIndex(Protocol):
    def wake(self) -> None: ...


@dataclass(frozen=True, slots=True)
class _SeenText:
    path: str
    size: int
    mtime_ns: int
    in_the_cloud: bool = False


@dataclass(frozen=True, slots=True)
class _Candidate:
    path: str
    size: int
    changed: bool


@dataclass(frozen=True, slots=True)
class _Root:
    path: Path | None
    state: FolderState
    reason: str = ""


class Sweeper:
    def __init__(
        self,
        documents: DocumentsRepository,
        chunks: ChunksRepository,
        vectors: VectorsView,
        config: DocumentsConfig,
        index: DocumentsIndex,
        *,
        permission: ReadPermission,
    ) -> None:
        self._documents = documents
        self._chunks = chunks
        self._vectors = vectors
        self._config = config
        self._index = index
        self._permission = permission
        self._extensions = frozenset(config.extensions)
        self._bytes_limit = config.mb_limit * _MB

    async def sweep(self, folder: Path) -> SweepResult:
        root = _resolve(folder)
        if root.path is None:
            return SweepResult(folder, root.state, root.reason)
        reason = self._permission.reason_not_to_read(str(root.path))
        if reason:
            return SweepResult(root.path, FolderState.NO_PERMISSION, reason)
        try:
            seen, unreadable_folders = await asyncio.to_thread(_traverse, root.path, self._extensions)
        except OSError as error:
            return SweepResult(root.path, _state_of(error), _reason("no se pudo leer: ", error))
        key = str(root.path)
        previous_ones = {document.path: document for document in self._documents.by_folder(key)}
        deleted_items = self._delete_missing(previous_ones, {seen_text.path for seen_text in seen})
        queue = _queue(seen, previous_ones)
        done_items: dict[str, IndexedResult] = dict(await self._index_queue(root.path, queue, previous_ones))
        moved = {path for path, done in done_items.items() if done.requeue}
        if moved:
            second = await self._index_queue(root.path, [c for c in queue if c.path in moved], previous_ones)
            done_items.update(second)
        final_ones = list(done_items.values())
        return SweepResult(
            folder=root.path,
            state=FolderState.SWEPT,
            seen=len(seen),
            enqueued=len(queue),
            indexed_items=sum(1 for h in final_ones if h.read_text and h.state is DocumentState.INDEXED),
            failed_items=sum(1 for h in final_ones if h.state is not None and h.state is not DocumentState.INDEXED),
            deleted_items=deleted_items + sum(1 for h in final_ones if h.deletion),
            requeued=sum(1 for h in final_ones if h.requeue),
            unreadable_folders=unreadable_folders,
            in_the_cloud=sum(1 for seen_text in seen if seen_text.in_the_cloud),
            out_of_date_in_cloud=sum(1 for seen_text in seen if _out_of_date(seen_text, previous_ones)),
            errors=tuple(h.reason for h in final_ones if h.error)[:_MAX_ERRORS],
        )

    async def index(self, folder: Path, path: str) -> IndexedResult:
        root = _resolve(folder)
        if root.path is None:
            return IndexedResult(reason=f"«{root.state}»: {root.reason}")
        key = str(root.path)
        previous_ones = {document.path: document for document in self._documents.by_folder(key)}
        return await self._index_file(root.path, path, previous_ones.get(path))

    def _delete_missing(self, previous_ones: Mapping[str, Document], seen: set[str]) -> int:
        gone = [document for path, document in previous_ones.items() if path not in seen]
        if not gone:
            return 0
        with self._chunks.transaction():
            ids = [chunk_id for document in gone for chunk_id in self._documents.delete(document.id)]
            self._vectors.delete(ids)
        return len(gone)

    async def _index_queue(
        self, root: Path, queue: Sequence[_Candidate], previous_ones: Mapping[str, Document]
    ) -> list[tuple[str, IndexedResult]]:
        done_items: list[tuple[str, IndexedResult]] = []
        for batch in _batches(queue, self._cost):
            results = await asyncio.gather(
                *(self._index_file(root, c.path, previous_ones.get(c.path)) for c in batch),
                return_exceptions=True,
            )
            for candidate, result in zip(batch, results, strict=True):
                if isinstance(result, asyncio.CancelledError):
                    raise result
                if isinstance(result, BaseException):
                    done_items.append((candidate.path, _blown_up(candidate.path, result)))
                else:
                    done_items.append((candidate.path, result))
        return done_items

    def _cost(self, size: int) -> int:
        reading = 0 if size > self._bytes_limit else size
        return min(max(reading, MIN_COST_MB * _MB), BUDGET_MB * _MB)

    async def _index_file(self, root: Path, path: str, previous_one: Document | None) -> IndexedResult:
        try:
            return await self._step(root, path, previous_one)
        except Exception as error:
            return _blown_up(path, error)

    async def _step(self, root: Path, path: str, previous_one: Document | None) -> IndexedResult:
        inside, reason = _lexicon(root, path)
        if inside is None:
            return IndexedResult(reason=reason)
        absolute, path = inside.absolute, inside.path
        measure = _measure(absolute)
        if measure is None or measure.st_reparse_tag & SUBSTITUTE_NAME:
            reason = "ya no está en la carpeta" if measure is None else "es un enlace, y el barrido no los sigue"
            if previous_one is None:
                return IndexedResult(reason=reason)
            self._delete(previous_one)
            return IndexedResult(reason=reason, deletion=True)
        outside = _filtered(root, path, measure, self._extensions, self._permission)
        if outside:
            if previous_one is None:
                return IndexedResult(reason=outside)
            self._delete(previous_one)
            return IndexedResult(reason=outside, deletion=True)
        if measure.st_file_attributes & CLOUD_ATTRIBUTES:
            return IndexedResult(reason="está en la nube, sin descargar")
        signature = (measure.st_size, measure.st_mtime_ns)
        if previous_one is not None and (previous_one.size, previous_one.mtime_ns) == signature:
            return IndexedResult(reason="sin cambios")
        confined, reason = _confine(root, absolute)
        if confined is None:
            return IndexedResult(reason=reason)
        key = str(root)
        if measure.st_size > self._bytes_limit:
            fingerprint = UNREAD_HASH
        else:
            fingerprint = await asyncio.to_thread(_fingerprint, confined)
        if previous_one is not None and previous_one.hash == fingerprint:
            self._signature_only(key, path, measure, previous_one)
            return IndexedResult(state=previous_one.state, reason="misma huella")
        extracted = await asyncio.to_thread(extract, confined, self._config.mb_limit)
        chunks: list[NewChunk] = []
        if isinstance(extracted, Failure):
            state, reason, pages = extracted.state, extracted.reason, None
        else:
            chunking = await asyncio.to_thread(chunk_text_of, extracted, _name(path))
            if isinstance(chunking, Failure):
                state, reason, pages = chunking.state, chunking.reason, extracted.pages
            else:
                state, reason, pages = DocumentState.INDEXED, "", extracted.pages
                chunks = chunking
        final = _measure(confined)
        if final is None or (final.st_size, final.st_mtime_ns) != signature:
            return IndexedResult(reason="cambió mientras se indexaba", requeue=True)
        self._write(
            key,
            path,
            measure=measure,
            fingerprint=fingerprint,
            previous_one=previous_one,
            pages=pages,
            state=state,
            reason=reason,
            chunks=chunks,
        )
        return IndexedResult(state=state, reason=reason, read_text=True)

    def _delete(self, previous_one: Document) -> None:
        with self._chunks.transaction():
            self._vectors.delete(self._documents.delete(previous_one.id))

    def _signature_only(self, folder: str, path: str, measure: os.stat_result, previous_one: Document) -> None:
        with self._chunks.transaction():
            self._documents.high(
                folder,
                path,
                size=measure.st_size,
                mtime_ns=measure.st_mtime_ns,
                hash_=previous_one.hash,
                pages=previous_one.pages,
                state=previous_one.state,
                reason=previous_one.reason,
            )

    def _write(
        self,
        folder: str,
        path: str,
        *,
        measure: os.stat_result,
        fingerprint: str,
        previous_one: Document | None,
        pages: int | None,
        state: DocumentState,
        reason: str,
        chunks: list[NewChunk],
    ) -> None:
        with self._chunks.transaction():
            if previous_one is not None:
                self._vectors.delete(self._chunks.delete_from_document(previous_one.id))
            document_id = self._documents.high(
                folder,
                path,
                size=measure.st_size,
                mtime_ns=measure.st_mtime_ns,
                hash_=fingerprint,
                pages=pages,
                state=state,
                reason=reason,
            )
            if chunks:
                self._chunks.add_batch(document_id, chunks)
        with contextlib.suppress(Exception):
            self._index.wake()


def _queue(seen: Sequence[_SeenText], previous_ones: Mapping[str, Document]) -> list[_Candidate]:
    candidates: list[_Candidate] = []
    for seen_text in seen:
        if seen_text.in_the_cloud:
            continue
        previous_one = previous_ones.get(seen_text.path)
        if previous_one is not None and (previous_one.size, previous_one.mtime_ns) == (
            seen_text.size,
            seen_text.mtime_ns,
        ):
            continue
        candidates.append(_Candidate(seen_text.path, seen_text.size, previous_one is not None))
    return sorted(candidates, key=lambda c: (not c.changed, c.size, c.path))


def _batches(queue: Sequence[_Candidate], cost: Callable[[int], int]) -> Iterator[list[_Candidate]]:
    batch: list[_Candidate] = []
    spent = 0
    for candidate in queue:
        spending = cost(candidate.size)
        if batch and spent + spending > BUDGET_MB * _MB:
            yield batch
            batch, spent = [], 0
        batch.append(candidate)
        spent += spending
    if batch:
        yield batch


def _out_of_date(seen_text: _SeenText, previous_ones: Mapping[str, Document]) -> bool:
    if not seen_text.in_the_cloud:
        return False
    previous_one = previous_ones.get(seen_text.path)
    return previous_one is None or (previous_one.size, previous_one.mtime_ns) != (seen_text.size, seen_text.mtime_ns)


def _blown_up(path: str, error: BaseException) -> IndexedResult:
    raw_value = f"«{visible(path)}»: {type(error).__name__}: {visible(str(error))}"
    return IndexedResult(reason=bound(raw_value, MAX_REASON), error=True)


def _resolve(folder: Path) -> _Root:
    evaluated = evaluate_path(str(folder))
    if not isinstance(evaluated, EvaluatedPath):
        if evaluated.reason == UNRESOLVED_REASON:
            return _Root(None, FolderState.DOES_NOT_EXIST, "no se encuentra en el disco")
        return _Root(None, FolderState.REJECTED, f"no vale como carpeta ({evaluated.reason})")
    if not evaluated.resolved.is_dir():
        return _Root(None, FolderState.NOT_A_FOLDER, "existe, pero no es una carpeta")
    return _Root(evaluated.resolved, FolderState.SWEPT)


@dataclass(frozen=True, slots=True)
class _Inside:
    absolute: Path
    path: str


def _lexicon(root: Path, path: str) -> tuple[_Inside | None, str]:
    if not path or "\x00" in path:
        return None, "no es un nombre de fichero"
    parts = path.replace("/", "\\").split("\\")
    if ntpath.splitroot(path)[0] or ".." in parts or "." in parts:
        return None, "no es una ruta de dentro de la carpeta"
    absolute = Path(ntpath.normpath(ntpath.join(str(root), path)))
    if not PureWindowsPath(absolute).is_relative_to(root):
        return None, "sale de la carpeta"
    return _Inside(absolute, "/".join(parts)), ""


def _filtered(
    root: Path,
    path: str,
    measure: os.stat_result,
    extensions: frozenset[str],
    permission: ReadPermission,
) -> str:
    parts = path.split("/")
    if ntpath.splitext(parts[-1])[1].lower() not in extensions:
        return "no tiene una de las extensiones configuradas"
    if any(part.lower() in EXCLUDED_FOLDERS for part in parts[:-1]):
        return "está en una carpeta que el barrido no recorre"
    if measure.st_file_attributes & stat.FILE_ATTRIBUTE_HIDDEN:
        return "está oculto"
    folder = root
    for part in parts[:-1]:
        folder = folder / part
        ancestor = _measure(folder)
        if ancestor is not None and ancestor.st_file_attributes & stat.FILE_ATTRIBUTE_HIDDEN:
            return "está en una carpeta oculta"
    return permission.reason_not_to_read(str(root.joinpath(*parts)))


def _confine(root: Path, absolute: Path) -> tuple[Path | None, str]:
    evaluated = evaluate_path(str(absolute))
    if not isinstance(evaluated, EvaluatedPath):
        return None, f"no se puede leer ({evaluated.reason})"
    if not is_inside(evaluated.resolved, [root]):
        return None, "lleva fuera de la carpeta"
    if evaluated.resolved != absolute:
        return None, "es un enlace, y el barrido no los sigue"
    return evaluated.resolved, ""


def _traverse(root: Path, extensions: frozenset[str]) -> tuple[list[_SeenText], int]:
    seen: list[_SeenText] = []
    unreadable = 0
    pending_ones: list[tuple[Path, str]] = [(root, "")]
    while pending_ones:
        folder, prefix = pending_ones.pop()
        try:
            entries = _list(folder)
        except OSError:
            if folder == root:
                raise
            unreadable += 1
            continue
        for entry in sorted(entries, key=lambda e: e.name):
            try:
                measure = entry.stat(follow_symlinks=False)
                is_folder = entry.is_dir(follow_symlinks=False)
            except OSError:
                continue
            if measure.st_file_attributes & stat.FILE_ATTRIBUTE_HIDDEN:
                continue
            if measure.st_reparse_tag & SUBSTITUTE_NAME:
                continue
            if is_folder:
                if entry.name.lower() not in EXCLUDED_FOLDERS:
                    pending_ones.append((Path(entry.path), f"{prefix}{entry.name}/"))
                continue
            if ntpath.splitext(entry.name)[1].lower() not in extensions:
                continue
            seen.append(
                _SeenText(
                    f"{prefix}{entry.name}",
                    measure.st_size,
                    measure.st_mtime_ns,
                    in_the_cloud=bool(measure.st_file_attributes & CLOUD_ATTRIBUTES),
                )
            )
    return seen, unreadable


def _list(folder: Path) -> list[os.DirEntry[str]]:
    with os.scandir(folder) as entries:
        return list(entries)


def _measure(absolute: Path) -> os.stat_result | None:
    try:
        return os.stat(absolute, follow_symlinks=False)
    except FileNotFoundError:
        return None


def _fingerprint(absolute: Path) -> str:
    fingerprint = hashlib.blake2b(digest_size=DIGEST_BYTES)
    with absolute.open("rb") as file:
        while block := file.read(HASH_BLOCK):
            fingerprint.update(block)
    return fingerprint.hexdigest()


def _name(path: str) -> str:
    return path.rsplit("/", 1)[-1]


def _state_of(error: OSError) -> FolderState:
    if isinstance(error, PermissionError):
        return FolderState.NO_PERMISSION
    if isinstance(error, NotADirectoryError):
        return FolderState.NOT_A_FOLDER
    if isinstance(error, FileNotFoundError):
        return FolderState.DOES_NOT_EXIST
    return FolderState.UNREADABLE


def _reason(explanation: str, error: OSError) -> str:
    raw_value = error.strerror or str(error)
    return bound(f"{explanation}{visible(raw_value) or type(error).__name__}", MAX_REASON)
