import ast
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from proyecto_y.config.memory import MemoryConfig
from proyecto_y.memory.index import Index
from proyecto_y.memory.memory import Memory
from proyecto_y.orchestration import memory as module
from proyecto_y.orchestration.memory import MemorySource
from proyecto_y.providers.fake import FakeEmbedder
from proyecto_y.storage.db import open_db
from proyecto_y.storage.repositories import (
    ConversationRepository,
    FragmentsRepository,
    MemoriesRepository,
    MemoryMeta,
    MessageRepository,
    VectorsRepository,
)


@pytest.fixture
def memory(tmp_path: Path) -> Iterator[Memory]:
    conn: sqlite3.Connection = open_db(tmp_path / "memoria.db")
    meta = MemoryMeta(conn)
    fragments = FragmentsRepository(conn)
    vectors = VectorsRepository(conn, meta)
    try:
        yield Memory(
            MemoryConfig(),
            ConversationRepository(conn),
            MessageRepository(conn),
            MemoriesRepository(conn),
            fragments,
            Index(fragments, vectors.for_("fragmentos"), meta, FakeEmbedder()),
            meta,
        )
    finally:
        conn.close()


def test_the_facade_complies_memory_source(memory: Memory) -> None:
    assert isinstance(memory, MemorySource)


def test_the_protocol_does_not_care_about_memory() -> None:
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module)

    assert not [m for m in imported if m.startswith("proyecto_y.memory")]
