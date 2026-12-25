import ast
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from proyecto_y.config.documents import DocumentsConfig
from proyecto_y.documents.documents import Documents
from proyecto_y.documents.sweeper import Sweeper
from proyecto_y.memory.index import Index
from proyecto_y.orchestration import documents as module
from proyecto_y.orchestration.documents import DocumentsSource
from proyecto_y.providers.fake import FakeEmbedder
from proyecto_y.storage.db import open_db
from proyecto_y.storage.repositories import (
    ChunksRepository,
    DocumentsRepository,
    MemoryMeta,
    VectorsRepository,
)


class _AllGranted:
    def reason_not_to_read(self, raw_text: str) -> str:
        return ""

    def reason_not_to_sweep(self, raw_text: str) -> str:
        return ""


@pytest.fixture
def documents(tmp_path: Path) -> Iterator[Documents]:
    conn: sqlite3.Connection = open_db(tmp_path / "memoria.db")
    meta = MemoryMeta(conn)
    repo = DocumentsRepository(conn)
    chunks = ChunksRepository(conn)
    vectors = VectorsRepository(conn, meta)
    config = DocumentsConfig()
    index = Index(chunks, vectors.for_("trozos"), meta, FakeEmbedder(), excludes_conversation=False)
    try:
        yield Documents(
            config,
            repo,
            index,
            Sweeper(repo, chunks, vectors.for_("trozos"), config, index, permission=_AllGranted()),
            permission=_AllGranted(),
        )
    finally:
        conn.close()


def test_the_facade_complies_document_source(documents: Documents) -> None:
    assert isinstance(documents, DocumentsSource)


def test_the_protocol_does_not_care_about_documents_or_memory() -> None:
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module)

    assert not [m for m in imported if m.startswith("proyecto_y.documents") or m.startswith("proyecto_y.memory")]
