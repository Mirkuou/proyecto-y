"""Lee y escribe las tablas."""

import contextlib
import sqlite3
import struct
import unicodedata
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path

from proyecto_y.domain.documents import Chunk, Document, DocumentState
from proyecto_y.domain.events import (
    DeliveredAs,
    Event,
    EventState,
    EventType,
    Firing,
    trigger_from_json,
    trigger_to_json,
)
from proyecto_y.domain.memory import Fragment, MemoryItem
from proyecto_y.domain.messages import (
    ContentPart,
    EventPart,
    ImagePart,
    MemoryPart,
    Message,
    MessageStatus,
    ReasoningPart,
    Role,
    TextPart,
    ToolResultPart,
    ToolUsePart,
)
from proyecto_y.domain.serialization import parts_from_json, parts_to_json
from proyecto_y.storage.db import available_vectors

NO_READABLE_ACTIVITY = datetime(1970, 1, 1, 12, 0, tzinfo=UTC)

FIRST_MOMENT = datetime(1, 1, 2, tzinfo=UTC)
LAST_MOMENT = datetime(9999, 12, 30, tzinfo=UTC)


def _utc_moment(text: object) -> datetime | None:
    if not isinstance(text, str):
        return None
    try:
        moment = datetime.fromisoformat(text)
        moment = moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)
    except (ValueError, OverflowError):
        return None
    if not FIRST_MOMENT <= moment <= LAST_MOMENT:
        return None
    return moment


class ConversationRepository:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def create(self, title: str) -> int:
        cur = self._conn.execute(
            "INSERT INTO conversaciones (titulo, creada_en) VALUES (?, ?)",
            (title, datetime.now(UTC).isoformat()),
        )
        identifier = cur.lastrowid
        if identifier is None:
            raise RuntimeError("SQLite no devolvio lastrowid tras el INSERT")
        return identifier

    def list_all(self) -> list[tuple[int, str]]:
        rows = self._conn.execute("SELECT id, titulo FROM conversaciones ORDER BY id DESC").fetchall()
        return [(f["id"], f["titulo"]) for f in rows]

    def list_with_activity(self) -> list[tuple[int, str, datetime]]:
        rows = self._conn.execute(
            "SELECT c.id, c.titulo, c.creada_en,"
            " (SELECT m.creado_en FROM mensajes m WHERE m.conv_id = c.id"
            " ORDER BY m.id DESC LIMIT 1) AS ultimo"
            " FROM conversaciones c"
        ).fetchall()
        output = [
            (
                int(f["id"]),
                str(f["titulo"]),
                _utc_moment(f["ultimo"]) or _utc_moment(f["creada_en"]) or NO_READABLE_ACTIVITY,
            )
            for f in rows
        ]
        output.sort(key=lambda row: (row[2], row[0]), reverse=True)
        return output

    def rename(self, conv_id: int, title: str) -> None:
        self._conn.execute("UPDATE conversaciones SET titulo = ? WHERE id = ?", (title, conv_id))

    def delete(self, conv_id: int) -> None:
        self._conn.execute("DELETE FROM conversaciones WHERE id = ?", (conv_id,))

    def mark_private(self, conv_id: int, private: bool) -> None:
        self._conn.execute("UPDATE conversaciones SET privada = ? WHERE id = ?", (int(private), conv_id))

    def is_private(self, conv_id: int) -> bool:
        row = self._conn.execute("SELECT privada FROM conversaciones WHERE id = ?", (conv_id,)).fetchone()
        return False if row is None else bool(row["privada"])

    def private_items(self) -> frozenset[int]:
        rows = self._conn.execute("SELECT id FROM conversaciones WHERE privada = 1").fetchall()
        return frozenset(f["id"] for f in rows)

    def title(self, conv_id: int) -> str | None:
        row = self._conn.execute("SELECT titulo FROM conversaciones WHERE id = ?", (conv_id,)).fetchone()
        return None if row is None else str(row["titulo"])


class MessageRepository:
    DEFAULT_LIMIT = 500

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def append(self, conv_id: int, message: Message) -> int:
        cur = self._conn.execute(
            "INSERT INTO mensajes (conv_id, rol, contenido, proveedor, estado, creado_en) VALUES (?, ?, ?, ?, ?, ?)",
            (
                conv_id,
                str(message.role),
                parts_to_json(message.content),
                message.provider,
                str(message.status),
                message.created_at.isoformat(),
            ),
        )
        identifier = cur.lastrowid
        if identifier is None:
            raise RuntimeError("SQLite no devolvio lastrowid tras el INSERT")
        return identifier

    def history(self, conv_id: int, boundary_limit: int = DEFAULT_LIMIT) -> list[Message]:
        return [message for _, message in self.history_with_ids(conv_id, boundary_limit)]

    def history_with_ids(self, conv_id: int, boundary_limit: int = DEFAULT_LIMIT) -> list[tuple[int, Message]]:
        rows = self._conn.execute(
            "SELECT id, rol, contenido, proveedor, estado, creado_en FROM mensajes"
            " WHERE conv_id = ? ORDER BY id DESC LIMIT ?",
            (conv_id, boundary_limit),
        ).fetchall()
        return [(int(f["id"]), self._a_message(f)) for f in reversed(rows)]

    @staticmethod
    def _a_message(row: sqlite3.Row) -> Message:
        try:
            return Message(
                role=Role(row["rol"]),
                content=parts_from_json(row["contenido"]),
                created_at=datetime.fromisoformat(row["creado_en"]),
                status=MessageStatus(row["estado"]),
                provider=row["proveedor"],
            )
        except ValueError as error:
            return Message(
                role=Role.ASSISTANT,
                content=(TextPart(f"[mensaje {row['id']} ilegible: {error}]"),),
                created_at=datetime.now(UTC),
                status=MessageStatus.FAILED_ITEM,
                provider=row["proveedor"],
            )


class AuditRepository:
    MAX_SUMMARY = 200

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def record(
        self,
        conv_id: int,
        provider: str,
        model: str,
        sent_items: list[Message],
        *,
        input_tokens: int,
        output_tokens: int,
        usd_cost: float | None,
        estimated_value: bool = False,
        summary: str | None = None,
    ) -> None:
        if summary is None:
            summary = self._summarize(sent_items)
            if estimated_value:
                summary += " (estimado)"
        else:
            summary = summary[: self.MAX_SUMMARY]
        self._conn.execute(
            "INSERT INTO salidas_externas (conv_id, proveedor, modelo, tokens_entrada,"
            " tokens_salida, coste_usd, resumen, enviado_en) VALUES (?,?,?,?,?,?,?,?)",
            (
                conv_id,
                provider,
                model,
                input_tokens,
                output_tokens,
                usd_cost,
                summary,
                datetime.now(UTC).isoformat(),
            ),
        )

    def for_conversation(self, conv_id: int) -> list[sqlite3.Row]:
        return self._conn.execute("SELECT * FROM salidas_externas WHERE conv_id = ? ORDER BY id", (conv_id,)).fetchall()

    def total_cost(self, conv_id: int | None = None, since: datetime | None = None) -> float:
        clauses: list[str] = []
        parameters: list[object] = []
        if conv_id is not None:
            clauses.append("conv_id = ?")
            parameters.append(conv_id)
        if since is not None:
            clauses.append("enviado_en >= ?")
            parameters.append(since.isoformat())
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        row = self._conn.execute(f"SELECT SUM(coste_usd) AS t FROM salidas_externas{where}", parameters).fetchone()
        return float(row["t"] or 0.0)

    @classmethod
    def _summarize(cls, messages: list[Message]) -> str:
        text = " ".join(m.plain_text() for m in messages).strip()
        if len(text) > cls.MAX_SUMMARY:
            text = text[: cls.MAX_SUMMARY] + "..."

        accounts: dict[str, int] = {}
        for message in messages:
            for part in message.content:
                key = cls._name(part)
                accounts[key] = accounts.get(key, 0) + 1

        detail = ", ".join(f"{n} {name}" for name, n in sorted(accounts.items()))
        return f"{text} | {detail}"

    @staticmethod
    def _name(part: ContentPart) -> str:
        match part:
            case TextPart():
                return "texto"
            case ImagePart():
                return "imagen"
            case ToolUsePart():
                return "uso_herramienta"
            case ToolResultPart():
                return "resultado_herramienta"
            case MemoryPart():
                return "memoria"
            case EventPart():
                return "evento"
            case ReasoningPart():
                return "razonamiento"


class BoundaryRepository:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def record(
        self,
        conv_id: int | None,
        *,
        destination: str,
        trigger: str,
        marks: str,
        decision: str,
        mode: str,
        excerpt: str = "",
    ) -> None:
        self._conn.execute(
            "INSERT INTO decisiones_frontera"
            " (conv_id, destino, disparador, marcas, decision, modo, extracto, creado_en)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (
                conv_id,
                destination,
                trigger,
                marks,
                decision,
                mode,
                excerpt,
                datetime.now(UTC).isoformat(),
            ),
        )

    def last_items(self, boundary_limit: int = 200) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT df.id, df.conv_id, c.titulo, df.destino, df.disparador, df.marcas,"
            " df.decision, df.modo, df.extracto, df.creado_en"
            " FROM decisiones_frontera df"
            " LEFT JOIN conversaciones c ON c.id = df.conv_id"
            " ORDER BY df.id DESC LIMIT ?",
            (boundary_limit,),
        ).fetchall()


class ActionsRepository:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def record(
        self,
        conv_id: int | None,
        *,
        tool: str,
        requested_path: str,
        resolved_path: str,
        result: str,
        source: str,
        detail: str = "",
    ) -> None:
        self._conn.execute(
            "INSERT INTO acciones_locales"
            " (conv_id, herramienta, ruta_pedida, ruta_resuelta, resultado, fuente,"
            " detalle, creado_en) VALUES (?,?,?,?,?,?,?,?)",
            (
                conv_id,
                tool,
                requested_path,
                resolved_path,
                result,
                source,
                detail,
                datetime.now(UTC).isoformat(),
            ),
        )

    def last_items(self, boundary_limit: int = 200) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT al.id, al.conv_id, c.titulo, al.herramienta, al.ruta_pedida,"
            " al.ruta_resuelta, al.resultado, al.fuente, al.detalle, al.creado_en"
            " FROM acciones_locales al"
            " LEFT JOIN conversaciones c ON c.id = al.conv_id"
            " ORDER BY al.id DESC LIMIT ?",
            (boundary_limit,),
        ).fetchall()


class McpActionsRepository:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def record(
        self,
        conv_id: int | None,
        *,
        server: str,
        tool: str,
        arguments_summary: str,
        result: str,
        source: str,
        detail: str = "",
    ) -> None:
        self._conn.execute(
            "INSERT INTO acciones_mcp"
            " (conv_id, servidor, herramienta, argumentos_resumen, resultado, fuente,"
            " detalle, creado_en) VALUES (?,?,?,?,?,?,?,?)",
            (
                conv_id,
                server,
                tool,
                arguments_summary,
                result,
                source,
                detail,
                datetime.now(UTC).isoformat(),
            ),
        )

    def last_items(self, boundary_limit: int = 200) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT am.id, am.conv_id, c.titulo, am.servidor, am.herramienta,"
            " am.argumentos_resumen, am.resultado, am.fuente, am.detalle, am.creado_en"
            " FROM acciones_mcp am"
            " LEFT JOIN conversaciones c ON c.id = am.conv_id"
            " ORDER BY am.id DESC LIMIT ?",
            (boundary_limit,),
        ).fetchall()


_EVENT_COLUMNS = "id, conv_id, tipo, disparador, texto, estado, creado_en, proximo_en, ultimo_disparo"


def _utc_text(moment: datetime, field_name: str) -> str:
    if moment.tzinfo is None:
        raise ValueError(f"`{field_name}` tiene que traer zona horaria; llego un datetime naive")
    return moment.astimezone(UTC).isoformat()


def _optional_utc_text(moment: datetime | None, field_name: str) -> str | None:
    return None if moment is None else _utc_text(moment, field_name)


class EventsRepository:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def create(self, event: Event) -> int:
        cur = self._conn.execute(
            "INSERT INTO eventos (conv_id, tipo, disparador, texto, estado, creado_en,"
            " proximo_en, ultimo_disparo) VALUES (?,?,?,?,?,?,?,?)",
            (
                event.conv_id,
                str(event.kind),
                trigger_to_json(event.trigger),
                event.text,
                str(event.state),
                _utc_text(event.created_at, "creado_en"),
                _optional_utc_text(event.next_in, "proximo_en"),
                _optional_utc_text(event.last_firing, "ultimo_disparo"),
            ),
        )
        identifier = cur.lastrowid
        if identifier is None:
            raise RuntimeError("SQLite no devolvio lastrowid tras el INSERT")
        return identifier

    def get(self, id_: int) -> Event | None:
        row = self._conn.execute(f"SELECT {_EVENT_COLUMNS} FROM eventos WHERE id = ?", (id_,)).fetchone()
        if row is None:
            return None
        return self._a_event_or_none(row)

    def armed_items(self) -> list[Event]:
        rows = self._conn.execute(
            f"SELECT {_EVENT_COLUMNS} FROM eventos WHERE estado = ? ORDER BY (proximo_en IS NULL), proximo_en, id",
            (str(EventState.ARMED),),
        ).fetchall()
        return self._readable(rows)

    def live_items(self) -> list[Event]:
        rows = self._conn.execute(
            f"SELECT {_EVENT_COLUMNS} FROM eventos WHERE estado IN (?, ?)"
            " ORDER BY (proximo_en IS NULL), proximo_en, id",
            (str(EventState.ARMED), str(EventState.MUTED)),
        ).fetchall()
        return self._readable(rows)

    def list_(self, boundary_limit: int = 200) -> list[Event]:
        rows = self._conn.execute(
            f"SELECT {_EVENT_COLUMNS} FROM eventos ORDER BY id DESC LIMIT ?", (boundary_limit,)
        ).fetchall()
        return self._readable(rows)

    def unreadable(self) -> list[int]:
        rows = self._conn.execute(f"SELECT {_EVENT_COLUMNS} FROM eventos ORDER BY id").fetchall()
        return [int(row["id"]) for row in rows if self._a_event_or_none(row) is None]

    def change_state(self, id_: int, state: EventState) -> None:
        self._conn.execute("UPDATE eventos SET estado = ? WHERE id = ?", (str(state), id_))

    def schedule(self, id_: int, *, next_in: datetime | None, last_firing: datetime | None) -> None:
        self._conn.execute(
            "UPDATE eventos SET proximo_en = ?, ultimo_disparo = ? WHERE id = ?",
            (
                _optional_utc_text(next_in, "proximo_en"),
                _optional_utc_text(last_firing, "ultimo_disparo"),
                id_,
            ),
        )

    def record_firing(
        self,
        event_id: int,
        *,
        delivered_as: DeliveredAs,
        detail: str,
        moment: datetime | None = None,
    ) -> int:
        cur = self._conn.execute(
            "INSERT INTO disparos (evento_id, momento, entregado_como, detalle) VALUES (?,?,?,?)",
            (
                event_id,
                _utc_text(datetime.now(UTC) if moment is None else moment, "momento"),
                str(delivered_as),
                detail,
            ),
        )
        identifier = cur.lastrowid
        if identifier is None:
            raise RuntimeError("SQLite no devolvio lastrowid tras el INSERT")
        return identifier

    def firings(self, event_id: int, boundary_limit: int = 200) -> list[Firing]:
        rows = self._conn.execute(
            "SELECT id, evento_id, momento, entregado_como, detalle FROM"
            " (SELECT id, evento_id, momento, entregado_como, detalle FROM disparos"
            "  WHERE evento_id = ? ORDER BY id DESC LIMIT ?)"
            " ORDER BY id",
            (event_id, boundary_limit),
        ).fetchall()
        return [
            Firing(
                id=f["id"],
                event_id=f["evento_id"],
                moment=datetime.fromisoformat(f["momento"]),
                delivered_as=DeliveredAs(f["entregado_como"]),
                detail=f["detalle"],
            )
            for f in rows
        ]

    def last_rows(self, boundary_limit: int = 200) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT e.id, e.conv_id, e.creado_en, c.titulo, e.tipo, e.texto, e.estado,"
            " e.proximo_en, e.ultimo_disparo"
            " FROM eventos e"
            " LEFT JOIN conversaciones c ON c.id = e.conv_id"
            " ORDER BY e.id DESC LIMIT ?",
            (boundary_limit,),
        ).fetchall()

    @staticmethod
    def _readable(rows: list[sqlite3.Row]) -> list[Event]:
        events = (EventsRepository._a_event_or_none(row) for row in rows)
        return [event for event in events if event is not None]

    @staticmethod
    def _a_event_or_none(row: sqlite3.Row) -> Event | None:
        try:
            return EventsRepository._a_event(row)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _a_event(row: sqlite3.Row) -> Event:
        kind = EventType(row["tipo"])
        return Event(
            id=row["id"],
            conv_id=row["conv_id"],
            kind=kind,
            trigger=trigger_from_json(kind, row["disparador"]),
            text=row["texto"],
            state=EventState(row["estado"]),
            created_at=datetime.fromisoformat(row["creado_en"]),
            next_in=(datetime.fromisoformat(row["proximo_en"]) if row["proximo_en"] is not None else None),
            last_firing=(datetime.fromisoformat(row["ultimo_disparo"]) if row["ultimo_disparo"] is not None else None),
        )


class MemoriesRepository:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def create(self, text: str, origin: str, conv_id: int | None, message_id: int | None) -> int:
        now = datetime.now(UTC).isoformat()
        cur = self._conn.execute(
            "INSERT INTO recuerdos (texto, origen, conv_id, mensaje_id, creado, actualizado) VALUES (?, ?, ?, ?, ?, ?)",
            (text, origin, conv_id, message_id, now, now),
        )
        assert cur.lastrowid is not None
        return cur.lastrowid

    def edit(self, memory_id: int, text: str) -> None:
        self._conn.execute(
            "UPDATE recuerdos SET texto = ?, actualizado = ? WHERE id = ?",
            (text, datetime.now(UTC).isoformat(), memory_id),
        )

    def activate(self, memory_id: int, active: bool) -> None:
        self._conn.execute(
            "UPDATE recuerdos SET activa = ?, actualizado = ? WHERE id = ?",
            (int(active), datetime.now(UTC).isoformat(), memory_id),
        )

    def delete(self, memory_id: int) -> None:
        self._conn.execute("DELETE FROM recuerdos WHERE id = ?", (memory_id,))

    def by_id(self, memory_id: int) -> MemoryItem | None:
        row = self._conn.execute("SELECT * FROM recuerdos WHERE id = ?", (memory_id,)).fetchone()
        return None if row is None else self._a_memory(row)

    def list_(self, *, only_active: bool = False) -> list[MemoryItem]:
        filter_ = " WHERE activa = 1" if only_active else ""
        rows = self._conn.execute(f"SELECT * FROM recuerdos{filter_} ORDER BY id").fetchall()
        return [self._a_memory(f) for f in rows]

    @staticmethod
    def _a_memory(row: sqlite3.Row) -> MemoryItem:
        return MemoryItem(
            id=row["id"],
            text=row["texto"],
            origin=row["origen"],
            conv_id=row["conv_id"],
            message_id=row["mensaje_id"],
            created=datetime.fromisoformat(row["creado"]),
            updated=datetime.fromisoformat(row["actualizado"]),
            active=bool(row["activa"]),
        )


class FragmentsRepository:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    @contextlib.contextmanager
    def transaction(self) -> Iterator[None]:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise
        self._conn.execute("COMMIT")

    def add(self, conv_id: int, message_id: int, text: str, moment: datetime) -> int | None:
        text = unicodedata.normalize("NFC", text)
        try:
            cur = self._conn.execute(
                "INSERT INTO fragmentos (conv_id, mensaje_id, texto, momento) VALUES (?, ?, ?, ?)",
                (conv_id, message_id, text, moment.astimezone(UTC).isoformat()),
            )
        except sqlite3.IntegrityError as error:
            if "UNIQUE" not in str(error):
                raise
            return None
        return cur.lastrowid

    def pending_ones(self, boundary_limit: int = 16) -> list[Fragment]:
        return self._fragments("WHERE f.vectorizado = 0 ORDER BY f.id LIMIT ?", (boundary_limit,))

    def by_ids(self, ids: Sequence[int]) -> list[Fragment]:
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        return self._fragments(f"WHERE f.id IN ({marks})", tuple(ids))

    def mark_vectorized(self, ids: Sequence[int]) -> None:
        self._conn.executemany("UPDATE fragmentos SET vectorizado = 1 WHERE id = ?", [(i,) for i in ids])

    def requeue_all(self) -> None:
        self._conn.execute("UPDATE fragmentos SET vectorizado = 0")

    def delete_conversation(self, conv_id: int) -> list[int]:
        rows = self._conn.execute("SELECT id FROM fragmentos WHERE conv_id = ?", (conv_id,))
        ids = [f["id"] for f in rows]
        self._conn.execute("DELETE FROM fragmentos WHERE conv_id = ?", (conv_id,))
        return ids

    def conversation_ids(self, conv_id: int) -> list[int]:
        rows = self._conn.execute("SELECT id FROM fragmentos WHERE conv_id = ?", (conv_id,))
        return [f["id"] for f in rows]

    def indexed_messages(self, conv_id: int) -> frozenset[int]:
        return frozenset(
            f["mensaje_id"]
            for f in self._conn.execute("SELECT mensaje_id FROM fragmentos WHERE conv_id = ?", (conv_id,))
        )

    def count(self) -> tuple[int, int]:
        row = self._conn.execute("SELECT COUNT(*), COALESCE(SUM(vectorizado = 0), 0) FROM fragmentos").fetchone()
        return int(row[0]), int(row[1])

    def search_fts(self, consultation: str, *, exclude_conv: int | None, exclude_from: int | None, k: int) -> list[int]:
        if not consultation:
            return []
        rows = self._conn.execute(
            "SELECT f.id FROM fragmentos_fts x JOIN fragmentos f ON f.id = x.rowid"
            " WHERE fragmentos_fts MATCH ? AND (f.conv_id != ? OR f.mensaje_id < ?)"
            " ORDER BY x.rank LIMIT ?",
            (
                consultation,
                -1 if exclude_conv is None else exclude_conv,
                0 if exclude_from is None else exclude_from,
                k,
            ),
        ).fetchall()
        return [f["id"] for f in rows]

    def _fragments(self, queue: str, parameters: tuple[object, ...]) -> list[Fragment]:
        rows = self._conn.execute(
            "SELECT f.id, f.conv_id, f.mensaje_id, f.texto, f.momento, c.titulo"
            f" FROM fragmentos f JOIN conversaciones c ON c.id = f.conv_id {queue}",
            parameters,
        ).fetchall()
        return [
            Fragment(
                id=f["id"],
                conv_id=f["conv_id"],
                title=f["titulo"],
                message_id=f["mensaje_id"],
                text=f["texto"],
                moment=datetime.fromisoformat(f["momento"]),
            )
            for f in rows
        ]


class DocumentsRepository:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def high(
        self,
        folder: str,
        path: str,
        *,
        size: int,
        mtime_ns: int,
        hash_: str,
        pages: int | None,
        state: DocumentState,
        reason: str = "",
    ) -> int:
        row = self._conn.execute(
            "INSERT INTO documentos"
            " (carpeta, ruta, tamano, mtime_ns, hash, paginas, estado, motivo, indexado_en)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT (carpeta, ruta) DO UPDATE SET"
            " tamano = excluded.tamano, mtime_ns = excluded.mtime_ns, hash = excluded.hash,"
            " paginas = excluded.paginas, estado = excluded.estado, motivo = excluded.motivo,"
            " indexado_en = CASE WHEN documentos.hash = excluded.hash"
            " THEN documentos.indexado_en ELSE excluded.indexado_en END"
            " RETURNING id",
            (
                folder,
                path,
                size,
                mtime_ns,
                hash_,
                pages,
                state,
                reason,
                _utc_text(datetime.now(UTC), "indexado_en"),
            ),
        ).fetchone()
        return int(row["id"])

    def signature(self, folder: str, path: str) -> tuple[int, int, str] | None:
        row = self._conn.execute(
            "SELECT tamano, mtime_ns, hash FROM documentos WHERE carpeta = ? AND ruta = ?",
            (folder, path),
        ).fetchone()
        if row is None:
            return None
        return (int(row["tamano"]), int(row["mtime_ns"]), str(row["hash"]))

    def by_folder(self, folder: str) -> list[Document]:
        return self._documents("WHERE carpeta = ? ORDER BY ruta", (folder,))

    def by_id(self, document_id: int) -> Document | None:
        documents = self._documents("WHERE id = ?", (document_id,))
        return documents[0] if documents else None

    def absolute_path(self, document_id: int) -> Path | None:
        document = self.by_id(document_id)
        return None if document is None else Path(document.folder) / document.path

    def delete(self, document_id: int) -> list[int]:
        ids = [int(f["id"]) for f in self._conn.execute("SELECT id FROM trozos WHERE documento_id = ?", (document_id,))]
        self._conn.execute("DELETE FROM documentos WHERE id = ?", (document_id,))
        return ids

    def delete_folder(self, folder: str) -> list[int]:
        ids = [
            int(f["id"])
            for f in self._conn.execute(
                "SELECT t.id FROM trozos t JOIN documentos d ON d.id = t.documento_id WHERE d.carpeta = ?",
                (folder,),
            )
        ]
        self._conn.execute("DELETE FROM documentos WHERE carpeta = ?", (folder,))
        return ids

    def count_by_state(self, folder: str) -> dict[str, int]:
        rows = self._conn.execute(
            "SELECT estado, COUNT(*) FROM documentos WHERE carpeta = ? GROUP BY estado",
            (folder,),
        ).fetchall()
        return {str(f[0]): int(f[1]) for f in rows}

    def _documents(self, queue: str, parameters: tuple[object, ...]) -> list[Document]:
        rows = self._conn.execute(
            "SELECT id, carpeta, ruta, tamano, mtime_ns, hash, paginas, estado, motivo,"
            f" indexado_en FROM documentos {queue}",
            parameters,
        ).fetchall()
        return [
            Document(
                id=f["id"],
                folder=f["carpeta"],
                path=f["ruta"],
                size=f["tamano"],
                mtime_ns=f["mtime_ns"],
                hash=f["hash"],
                pages=f["paginas"],
                state=DocumentState(f["estado"]),
                reason=f["motivo"],
                indexed_at=datetime.fromisoformat(f["indexado_en"]),
            )
            for f in rows
        ]


class ChunksRepository:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    @contextlib.contextmanager
    def transaction(self) -> Iterator[None]:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise
        self._conn.execute("COMMIT")

    def add_batch(self, document_id: int, chunks: Sequence[tuple[int, str, str, str]]) -> list[int]:
        ids: list[int] = []
        for order, where, section, text in chunks:
            cur = self._conn.execute(
                "INSERT INTO trozos (documento_id, orden, donde, seccion, texto) VALUES (?, ?, ?, ?, ?)",
                (document_id, order, where, section, unicodedata.normalize("NFC", text)),
            )
            assert cur.lastrowid is not None
            ids.append(cur.lastrowid)
        return ids

    def delete_from_document(self, document_id: int) -> list[int]:
        ids = [int(f["id"]) for f in self._conn.execute("SELECT id FROM trozos WHERE documento_id = ?", (document_id,))]
        self._conn.execute("DELETE FROM trozos WHERE documento_id = ?", (document_id,))
        return ids

    def pending_ones(self, boundary_limit: int = 16) -> list[Chunk]:
        return self._chunks("WHERE t.vectorizado = 0 ORDER BY t.id LIMIT ?", (boundary_limit,))

    def by_ids(self, ids: Sequence[int]) -> list[Chunk]:
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        return self._chunks(f"WHERE t.id IN ({marks})", tuple(ids))

    def mark_vectorized(self, ids: Sequence[int]) -> None:
        self._conn.executemany("UPDATE trozos SET vectorizado = 1 WHERE id = ?", [(i,) for i in ids])

    def requeue_all(self) -> None:
        self._conn.execute("UPDATE trozos SET vectorizado = 0")

    def count(self) -> tuple[int, int]:
        row = self._conn.execute("SELECT COUNT(*), COALESCE(SUM(vectorizado = 0), 0) FROM trozos").fetchone()
        return int(row[0]), int(row[1])

    def search_fts(self, consultation: str, *, k: int) -> list[int]:
        if not consultation:
            return []
        rows = self._conn.execute(
            "SELECT t.id FROM trozos_fts x JOIN trozos t ON t.id = x.rowid"
            " WHERE trozos_fts MATCH ? ORDER BY x.rank LIMIT ?",
            (consultation, k),
        ).fetchall()
        return [int(f["id"]) for f in rows]

    def _chunks(self, queue: str, parameters: tuple[object, ...]) -> list[Chunk]:
        rows = self._conn.execute(
            "SELECT t.id, t.documento_id, t.orden, t.donde, t.seccion, t.texto,"
            " d.carpeta, d.ruta, d.indexado_en"
            f" FROM trozos t JOIN documentos d ON d.id = t.documento_id {queue}",
            parameters,
        ).fetchall()
        return [
            Chunk(
                id=f["id"],
                document_id=f["documento_id"],
                order=f["orden"],
                where=f["donde"],
                section=f["seccion"],
                text=f["texto"],
                folder=f["carpeta"],
                path=f["ruta"],
                indexed_at=datetime.fromisoformat(f["indexado_en"]),
            )
            for f in rows
        ]


_INDEX_TABLES = {
    "fragmentos": ("vec_fragmentos", "fragmento_id", "fragmentos"),
    "trozos": ("vec_trozos", "trozo_id", "trozos"),
}


class VectorsRepository:
    def __init__(self, conn: sqlite3.Connection, meta: "MemoryMeta") -> None:
        self._conn = conn
        self._meta = meta

    @property
    def available(self) -> bool:
        return available_vectors(self._conn)

    def dims(self) -> int | None:
        value = self._meta.get("dims")
        return None if value is None else int(value)

    def prepare(self, dims: int) -> None:
        if not self.available:
            return
        if self.dims() not in (None, dims):
            self.reset()
        elif self.dims() is None:
            self._conn.execute("DROP TABLE IF EXISTS vec_fragmentos")
            self._conn.execute("DROP TABLE IF EXISTS vec_recuerdos")
            self._conn.execute("DROP TABLE IF EXISTS vec_trozos")
        self._conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS vec_fragmentos USING vec0("
            f"fragmento_id INTEGER PRIMARY KEY, emb float[{int(dims)}] distance_metric=cosine)"
        )
        self._conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS vec_recuerdos USING vec0("
            f"recuerdo_id INTEGER PRIMARY KEY, emb float[{int(dims)}] distance_metric=cosine)"
        )
        self._conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS vec_trozos USING vec0("
            f"trozo_id INTEGER PRIMARY KEY, emb float[{int(dims)}] distance_metric=cosine)"
        )
        self._meta.set("dims", str(int(dims)))

    def complete_tables(self) -> None:
        if not self.available:
            return
        dims = self.dims()
        if dims is None:
            return
        present = {
            str(row[0])
            for row in self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
                " AND name IN ('vec_fragmentos', 'vec_recuerdos', 'vec_trozos')"
            )
        }
        if len(present) == 3:
            return
        for table, _key, origin in _INDEX_TABLES.values():
            if table not in present:
                self._conn.execute(f"UPDATE {origin} SET vectorizado = 0")
        self.prepare(dims)

    def reset(self) -> None:
        for _table, _key, origin in _INDEX_TABLES.values():
            self._conn.execute(f"UPDATE {origin} SET vectorizado = 0")
        if self.available:
            self._conn.execute("DROP TABLE IF EXISTS vec_fragmentos")
            self._conn.execute("DROP TABLE IF EXISTS vec_recuerdos")
            self._conn.execute("DROP TABLE IF EXISTS vec_trozos")
        self._meta.delete("dims")

    def for_(self, source: str) -> "VectorsView":
        entry = _INDEX_TABLES.get(source)
        if entry is None:
            raise ValueError(f"fuente de vectores desconocida: {source!r}; las del indice son {sorted(_INDEX_TABLES)}")
        table, key, _origin = entry
        return VectorsView(self, table, key)

    def insert_fragments(self, pairs: Sequence[tuple[int, Sequence[float]]]) -> None:
        self._insert("vec_fragmentos", "fragmento_id", pairs)

    def delete_fragments(self, ids: Sequence[int]) -> None:
        self._delete("vec_fragmentos", "fragmento_id", ids)

    def insert_memory(self, memory_id: int, vector: Sequence[float]) -> None:
        if self.available and self.dims() is not None:
            self._conn.execute("SAVEPOINT reemplazar_recuerdo")
            try:
                self._conn.execute("DELETE FROM vec_recuerdos WHERE recuerdo_id = ?", (memory_id,))
                self._conn.execute(
                    "INSERT INTO vec_recuerdos(recuerdo_id, emb) VALUES (?, ?)",
                    (memory_id, _serialize(vector)),
                )
            except BaseException:
                self._conn.execute("ROLLBACK TO reemplazar_recuerdo")
                raise
            finally:
                self._conn.execute("RELEASE reemplazar_recuerdo")

    def delete_memory(self, memory_id: int) -> None:
        if self.available and self.dims() is not None:
            self._conn.execute("DELETE FROM vec_recuerdos WHERE recuerdo_id = ?", (memory_id,))

    def distances(self, vector: Sequence[float], ids: Sequence[int]) -> dict[int, float]:
        return self._distances("vec_fragmentos", "fragmento_id", vector, ids)

    def fragments_knn(self, vector: Sequence[float], k: int) -> list[tuple[int, float]]:
        return self._knn("vec_fragmentos", "fragmento_id", vector, k)

    def memories_knn(self, vector: Sequence[float], k: int) -> list[tuple[int, float]]:
        return self._knn("vec_recuerdos", "recuerdo_id", vector, k)

    def _insert(self, table: str, key: str, pairs: Sequence[tuple[int, Sequence[float]]]) -> None:
        if not self.available or self.dims() is None:
            return
        # sqlite-vec no admite INSERT OR REPLACE.
        self._conn.executemany(f"DELETE FROM {table} WHERE {key} = ?", [(i,) for i, _ in pairs])
        self._conn.executemany(
            f"INSERT INTO {table}({key}, emb) VALUES (?, ?)",
            [(i, _serialize(v)) for i, v in pairs],
        )

    def _delete(self, table: str, key: str, ids: Sequence[int]) -> None:
        if self.available and self.dims() is not None:
            self._conn.executemany(f"DELETE FROM {table} WHERE {key} = ?", [(i,) for i in ids])

    def _distances(self, table: str, key: str, vector: Sequence[float], ids: Sequence[int]) -> dict[int, float]:
        if not self.available or self.dims() is None or not ids:
            return {}
        marks = ",".join("?" * len(ids))
        rows = self._conn.execute(
            f"SELECT {key}, vec_distance_cosine(emb, ?) FROM {table} WHERE {key} IN ({marks})",
            (_serialize(vector), *ids),
        ).fetchall()
        return {int(f[0]): float(f[1]) for f in rows}

    def _knn(self, table: str, key: str, vector: Sequence[float], k: int) -> list[tuple[int, float]]:
        if not self.available or self.dims() is None or k <= 0:
            return []
        rows = self._conn.execute(
            f"SELECT {key}, distance FROM {table} WHERE emb MATCH ? AND k = ? ORDER BY distance",
            (_serialize(vector), k),
        ).fetchall()
        return [(int(f[0]), float(f[1])) for f in rows]


class VectorsView:
    def __init__(self, repo: VectorsRepository, table: str, key: str) -> None:
        self._repo = repo
        self._table = table
        self._key = key

    @property
    def available(self) -> bool:
        return self._repo.available

    @property
    def store(self) -> VectorsRepository:
        return self._repo

    def dims(self) -> int | None:
        return self._repo.dims()

    def knn(self, vector: Sequence[float], k: int) -> list[tuple[int, float]]:
        return self._repo._knn(self._table, self._key, vector, k)

    def insert(self, pairs: Sequence[tuple[int, Sequence[float]]]) -> None:
        self._repo._insert(self._table, self._key, pairs)

    def delete(self, ids: Sequence[int]) -> None:
        self._repo._delete(self._table, self._key, ids)

    def distances(self, vector: Sequence[float], ids: Sequence[int]) -> dict[int, float]:
        return self._repo._distances(self._table, self._key, vector, ids)


def _serialize(vector: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


class MemoryMeta:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def get(self, key: str) -> str | None:
        row = self._conn.execute("SELECT valor FROM memoria_meta WHERE clave = ?", (key,)).fetchone()
        return None if row is None else str(row["valor"])

    def set(self, key: str, value: str) -> None:
        self._conn.execute("INSERT OR REPLACE INTO memoria_meta(clave, valor) VALUES (?, ?)", (key, value))

    def delete(self, key: str) -> None:
        self._conn.execute("DELETE FROM memoria_meta WHERE clave = ?", (key,))
