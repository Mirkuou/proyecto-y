"""Abre la base SQLite y la actualiza."""

import sqlite3
from collections.abc import Sequence
from pathlib import Path

_MEMORY_MIGRATION = """
    CREATE TABLE IF NOT EXISTS recuerdos (
        id          INTEGER PRIMARY KEY,
        texto       TEXT    NOT NULL,
        origen      TEXT    NOT NULL CHECK (origen IN ('usuario', 'asistente')),
        conv_id     INTEGER REFERENCES conversaciones(id) ON DELETE SET NULL,
        mensaje_id  INTEGER,
        creado      TEXT    NOT NULL,
        actualizado TEXT    NOT NULL,
        activa      INTEGER NOT NULL DEFAULT 1
    );
    CREATE TABLE IF NOT EXISTS fragmentos (
        id          INTEGER PRIMARY KEY,
        conv_id     INTEGER NOT NULL REFERENCES conversaciones(id) ON DELETE CASCADE,
        mensaje_id  INTEGER NOT NULL UNIQUE,
        texto       TEXT    NOT NULL,
        momento     TEXT    NOT NULL,
        vectorizado INTEGER NOT NULL DEFAULT 0
    );
    CREATE INDEX IF NOT EXISTS idx_fragmentos_conv ON fragmentos(conv_id, mensaje_id);
    CREATE INDEX IF NOT EXISTS idx_fragmentos_pend ON fragmentos(vectorizado, id);
    CREATE VIRTUAL TABLE IF NOT EXISTS fragmentos_fts USING fts5(
        texto, content='fragmentos', content_rowid='id',
        tokenize="unicode61 remove_diacritics 2"
    );
    CREATE TRIGGER IF NOT EXISTS fragmentos_ai AFTER INSERT ON fragmentos BEGIN
        INSERT INTO fragmentos_fts(rowid, texto) VALUES (new.id, new.texto);
    END;
    CREATE TRIGGER IF NOT EXISTS fragmentos_ad AFTER DELETE ON fragmentos BEGIN
        INSERT INTO fragmentos_fts(fragmentos_fts, rowid, texto)
            VALUES ('delete', old.id, old.texto);
    END;
    CREATE TRIGGER IF NOT EXISTS fragmentos_au AFTER UPDATE OF texto ON fragmentos BEGIN
        INSERT INTO fragmentos_fts(fragmentos_fts, rowid, texto)
            VALUES ('delete', old.id, old.texto);
        INSERT INTO fragmentos_fts(rowid, texto) VALUES (new.id, new.texto);
    END;
    CREATE TABLE IF NOT EXISTS memoria_meta (clave TEXT PRIMARY KEY, valor TEXT NOT NULL);
    """

_DOCUMENTS_MIGRATION = """
    CREATE TABLE IF NOT EXISTS documentos (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        carpeta      TEXT    NOT NULL,
        ruta         TEXT    NOT NULL,
        tamano       INTEGER NOT NULL,
        mtime_ns     INTEGER NOT NULL,
        hash         TEXT    NOT NULL,
        paginas      INTEGER,
        estado       TEXT    NOT NULL CHECK (estado IN
            ('indexado','sin_texto','demasiado_grande','ilegible','pendiente')),
        motivo       TEXT    NOT NULL DEFAULT '',
        indexado_en  TEXT    NOT NULL,
        UNIQUE (carpeta, ruta)
    );
    CREATE TABLE IF NOT EXISTS trozos (
        id           INTEGER PRIMARY KEY,
        documento_id INTEGER NOT NULL REFERENCES documentos(id) ON DELETE CASCADE,
        orden        INTEGER NOT NULL,
        donde        TEXT    NOT NULL,
        seccion      TEXT    NOT NULL DEFAULT '',
        texto        TEXT    NOT NULL,
        vectorizado  INTEGER NOT NULL DEFAULT 0,
        UNIQUE (documento_id, orden)
    );
    CREATE INDEX IF NOT EXISTS idx_trozos_pend ON trozos(vectorizado, id);
    CREATE VIRTUAL TABLE IF NOT EXISTS trozos_fts USING fts5(
        texto, content='trozos', content_rowid='id',
        tokenize="unicode61 remove_diacritics 2"
    );
    CREATE TRIGGER IF NOT EXISTS trozos_ai AFTER INSERT ON trozos BEGIN
        INSERT INTO trozos_fts(rowid, texto) VALUES (new.id, new.texto);
    END;
    CREATE TRIGGER IF NOT EXISTS trozos_ad AFTER DELETE ON trozos BEGIN
        INSERT INTO trozos_fts(trozos_fts, rowid, texto)
            VALUES ('delete', old.id, old.texto);
    END;
    CREATE TRIGGER IF NOT EXISTS trozos_au AFTER UPDATE OF texto ON trozos BEGIN
        INSERT INTO trozos_fts(trozos_fts, rowid, texto)
            VALUES ('delete', old.id, old.texto);
        INSERT INTO trozos_fts(rowid, texto) VALUES (new.id, new.texto);
    END;
    """

_MIGRATIONS: Sequence[str] = (
    """
    CREATE TABLE conversaciones (
        id        INTEGER PRIMARY KEY,
        titulo    TEXT NOT NULL,
        creada_en TEXT NOT NULL
    );

    CREATE TABLE mensajes (
        id        INTEGER PRIMARY KEY,
        conv_id   INTEGER NOT NULL REFERENCES conversaciones(id) ON DELETE CASCADE,
        rol       TEXT NOT NULL,
        contenido TEXT NOT NULL,
        proveedor TEXT,
        estado    TEXT NOT NULL CHECK (estado IN ('completo','truncado','fallido')),
        creado_en TEXT NOT NULL
    );
    CREATE INDEX idx_mensajes_conv ON mensajes(conv_id, id);

    CREATE TABLE salidas_externas (
        id             INTEGER PRIMARY KEY,
        conv_id        INTEGER NOT NULL REFERENCES conversaciones(id) ON DELETE CASCADE,
        proveedor      TEXT NOT NULL,
        modelo         TEXT NOT NULL,
        tokens_entrada INTEGER NOT NULL,
        tokens_salida  INTEGER NOT NULL,
        coste_usd      REAL,
        resumen        TEXT NOT NULL,
        enviado_en     TEXT NOT NULL
    );
    CREATE INDEX idx_salidas_conv ON salidas_externas(conv_id, id);
    """,
    """
    -- Cinturon, no version esperada: por la via obvia esta tabla no deberia
    -- existir nunca aqui (nadie mas la crea ni la deja a medias), pero si
    -- quedara un escombro de un intento anterior, un CREATE TABLE sin
    -- IF EXISTS dejaria el arranque roto para siempre y sin un cliente
    -- SQLite a mano no habria forma de arreglarlo.
    DROP TABLE IF EXISTS salidas_externas_v2;
    CREATE TABLE salidas_externas_v2 (
        id             INTEGER PRIMARY KEY,
        conv_id        INTEGER REFERENCES conversaciones(id) ON DELETE SET NULL,
        proveedor      TEXT NOT NULL,
        modelo         TEXT NOT NULL,
        tokens_entrada INTEGER NOT NULL,
        tokens_salida  INTEGER NOT NULL,
        coste_usd      REAL,
        resumen        TEXT NOT NULL,
        enviado_en     TEXT NOT NULL
    );
    INSERT INTO salidas_externas_v2
        SELECT id, conv_id, proveedor, modelo, tokens_entrada, tokens_salida,
               coste_usd, resumen, enviado_en
        FROM salidas_externas;
    DROP TABLE salidas_externas;
    ALTER TABLE salidas_externas_v2 RENAME TO salidas_externas;
    CREATE INDEX idx_salidas_conv ON salidas_externas(conv_id, id);
    """,
    """
    CREATE TABLE IF NOT EXISTS decisiones_frontera (
        id         INTEGER PRIMARY KEY,
        conv_id    INTEGER REFERENCES conversaciones(id) ON DELETE SET NULL,
        destino    TEXT NOT NULL,
        disparador TEXT NOT NULL,
        marcas     TEXT NOT NULL,
        decision   TEXT NOT NULL CHECK (decision IN
            ('enviado','local','cancelado','denegado','observado','timeout')),
        modo       TEXT NOT NULL,
        extracto   TEXT NOT NULL,
        creado_en  TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_frontera_conv ON decisiones_frontera(conv_id, id);
    """,
    """
    CREATE TABLE IF NOT EXISTS acciones_locales (
        id            INTEGER PRIMARY KEY,
        conv_id       INTEGER REFERENCES conversaciones(id) ON DELETE SET NULL,
        herramienta   TEXT NOT NULL,
        ruta_pedida   TEXT NOT NULL,
        ruta_resuelta TEXT NOT NULL,
        resultado     TEXT NOT NULL CHECK (resultado IN
            ('leido','listado','denegado_duro','denegado_protegido','denegado',
             'una_vez','recordado','timeout','rechazado')),
        fuente        TEXT NOT NULL,
        detalle       TEXT NOT NULL,
        creado_en     TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_acciones_conv ON acciones_locales(conv_id, id);
    """,
    """
    CREATE TABLE IF NOT EXISTS acciones_mcp (
        id            INTEGER PRIMARY KEY,
        conv_id       INTEGER REFERENCES conversaciones(id) ON DELETE SET NULL,
        servidor      TEXT NOT NULL,
        herramienta   TEXT NOT NULL,
        argumentos_resumen TEXT NOT NULL,
        resultado     TEXT NOT NULL CHECK (resultado IN
            ('ok','error_servidor','denegado','denegado_frontera',
             'una_vez','recordado','timeout','caducado')),
        fuente        TEXT NOT NULL,
        detalle       TEXT NOT NULL,
        creado_en     TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_acciones_mcp_conv ON acciones_mcp(conv_id, id);
    """,
    """
    CREATE TABLE IF NOT EXISTS eventos (
        id            INTEGER PRIMARY KEY,
        conv_id       INTEGER REFERENCES conversaciones(id) ON DELETE SET NULL,
        tipo          TEXT NOT NULL CHECK (tipo IN ('recordatorio','carpeta','usb','energia')),
        disparador    TEXT NOT NULL,
        texto         TEXT NOT NULL,
        estado        TEXT NOT NULL CHECK (estado IN
            ('armado','disparado','cancelado','perdido','silenciado')),
        creado_en     TEXT NOT NULL,
        proximo_en    TEXT,
        ultimo_disparo TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_eventos_estado ON eventos(estado, proximo_en);
    CREATE TABLE IF NOT EXISTS disparos (
        id            INTEGER PRIMARY KEY,
        evento_id     INTEGER NOT NULL REFERENCES eventos(id) ON DELETE CASCADE,
        momento       TEXT NOT NULL,
        entregado_como TEXT NOT NULL CHECK (entregado_como IN
            ('toast','chat','terminal','perdido','diferido')),
        detalle       TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_disparos_evento ON disparos(evento_id, id);
    """,
    _MEMORY_MIGRATION,
    _DOCUMENTS_MIGRATION,
)

SCHEMA_VERSION = len(_MIGRATIONS)


def _add_private(conn: sqlite3.Connection) -> None:
    columns = {row[1] for row in conn.execute("PRAGMA table_info(conversaciones)").fetchall()}
    if "privada" not in columns:
        conn.execute("ALTER TABLE conversaciones ADD COLUMN privada INTEGER NOT NULL DEFAULT 0")


def _hook_index() -> int:
    return _MIGRATIONS.index(_MEMORY_MIGRATION)


class SchemaTooNew(Exception):
    pass


def open_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    migrated_something = _migrate(conn)
    if migrated_something:
        violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise RuntimeError(
                f"Tras migrar quedan {len(violations)} fila(s) violando una clave ajena. "
                "O el guion de migracion tiene un error, o la base ya las traia (algo la "
                "escribio con foreign_keys apagado). Se comprueba DESPUES del COMMIT, asi "
                "que esto no revierte nada y un segundo arranque no volvera a mirarlo: el "
                "paso 10 del procedimiento de SQLite va antes del COMMIT y aqui no puede, "
                "porque executescript() confirma lo pendiente."
            )
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _migrate(conn: sqlite3.Connection) -> bool:
    current = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if current > len(_MIGRATIONS):
        raise SchemaTooNew(
            f"La base esta en la version {current} y este programa solo conoce "
            f"hasta la {len(_MIGRATIONS)}. Actualiza el programa: escribir en "
            "un esquema que no entiende podria corromper el historial."
        )
    index_hook = _hook_index()
    migrated_something = False
    for index in range(current, len(_MIGRATIONS)):
        conn.executescript("BEGIN IMMEDIATE;" + _MIGRATIONS[index])
        if index == index_hook:
            _add_private(conn)
        conn.execute(f"PRAGMA user_version = {index + 1}")
        conn.execute("COMMIT")
        migrated_something = True
    return migrated_something


def load_vectors(conn: sqlite3.Connection) -> str | None:
    try:
        import sqlite_vec

        conn.enable_load_extension(True)
        try:
            sqlite_vec.load(conn)
        finally:
            conn.enable_load_extension(False)
    except Exception as error:
        return f"no se pudo cargar sqlite-vec: {error}"
    return None


def available_vectors(conn: sqlite3.Connection) -> bool:
    try:
        conn.execute("SELECT vec_version()")
    except sqlite3.OperationalError:
        return False
    return True
