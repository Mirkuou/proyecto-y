"""Convierte los datos del núcleo en texto para la pantalla."""

import json
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, NamedTuple

from proyecto_y.domain.documents import READ_OPERATION, SEARCH_OPERATION
from proyecto_y.domain.errors import InternalFailure, ProviderError
from proyecto_y.domain.memory import USER_ORIGIN
from proyecto_y.domain.messages import (
    ContentPart,
    EventPart,
    MemoryPart,
    Message,
    MessageStatus,
    ReasoningPart,
    Role,
    SeenChunk,
    TextPart,
    ToolResultPart,
    ToolUsePart,
)
from proyecto_y.domain.streaming import (
    DENIED_REASON,
    SPEAK_ACTION,
    TRANSCRIBE_ACTION,
    ConsultationDone,
    FiredEvent,
    VoiceDone,
)
from proyecto_y.events.text import neutralize
from proyecto_y.mcp.text import bound, visible, visible_in_block

TITLE_LIMIT = 40
PROVISIONAL_TITLE = "Conversación nueva"
TRUNCATED_MARK = r"*\[respuesta cortada antes de terminar\]*"
FAILED_MARK = r"*\[fallo del proveedor: esto no es una respuesta\]*"

ROLE_NAMES: dict[Role, str] = {
    Role.USER: "tú",
    Role.ASSISTANT: "asistente",
    Role.SYSTEM: "sistema",
}

_STATE_MARKS: dict[MessageStatus, str] = {
    MessageStatus.TRUNCADO: TRUNCATED_MARK,
    MessageStatus.FAILED_ITEM: FAILED_MARK,
}


class Header(NamedTuple):
    who: str
    detail: str


def header(message: Message, now: datetime | None = None) -> Header:
    who = WHO_FIRED if is_firing(message) else ROLE_NAMES.get(message.role, str(message.role))
    parts: list[str] = []
    if message.provider and message.provider.strip():
        parts.append(message.provider)
    created_local = message.created_at.astimezone()
    now_local = (now or datetime.now(UTC)).astimezone()
    fmt = "%H:%M" if created_local.date() == now_local.date() else "%d/%m/%y %H:%M"
    parts.append(created_local.strftime(fmt))
    return Header(who[:1].upper() + who[1:], SEPARATOR.join(parts))


def _close_fences(text: str) -> str:
    if sum(1 for line in text.splitlines() if line.lstrip().startswith("```")) % 2:
        return text + "\n```"
    return text


def with_state_mark(text: str, state: MessageStatus) -> str:
    mark = _STATE_MARKS.get(state)
    if mark is None:
        return text
    text = _close_fences(text)
    return f"{text}\n\n{mark}" if text else mark


def foreign_text(message: Message) -> str:
    return with_state_mark(message.plain_text(), message.status)


def body_markdown(
    message: Message,
    expanded_consultation: bool = False,
    message_index: int = -1,
    undone: frozenset[tuple[str, int]] = frozenset(),
    *,
    open_collapsible: bool = False,
) -> str:
    text = foreign_text(message)
    blocks = (
        collapsible_block_markdown(message.content, open_collapsible, message_index),
        consultation_block_markdown(message.content, expanded_consultation, message_index),
        files_block_markdown(message.content, expanded_consultation, message_index),
        document_actions_block_markdown(message.content),
        events_block_markdown(message.content, expanded_consultation, message_index),
        memory_actions_block_markdown(message.content, undone),
        firing_block_markdown(message.content),
    )
    block = "\n\n".join(b for b in blocks if b)
    if not block:
        return text
    return f"{block}\n\n{text}" if text else block


def body_in_parts(
    message: Message,
    expanded_consultation: bool = False,
    message_index: int = -1,
    undone: frozenset[tuple[str, int]] = frozenset(),
    *,
    open_collapsible: bool = False,
) -> tuple[str, str]:
    complete = body_markdown(
        message,
        expanded_consultation,
        message_index,
        undone,
        open_collapsible=open_collapsible,
    )
    collapsible = collapsible_block_markdown(message.content, open_collapsible, message_index)
    head = collapsible.partition("\n\n")[0]
    if not head or not complete.startswith(head):
        return "", complete
    return head, complete[len(head) :].removeprefix("\n\n")


CONSULT_NAME = "consultar"

EXPAND_SCHEME = "toggle"

SCRIPT = "—"

EGRESS_LABEL = "⇗ Salió del equipo"
DENIED_LABEL = DENIED_REASON
NO_RESPONSE_LABEL = "sin respuesta útil"
SEPARATOR = " · "

EXPAND_TEXT = "ver detalle"
COLLAPSE_TEXT = "ocultar"

OUTGOING_ARROW = "→"
RETURN_ARROW = "←"

RESPONSE_LINES_LIMIT = 24
EXTREME_LINES = 10


def format_figure(n: int) -> str:
    if n < 1000:
        return str(n)
    if n < 10000:
        return f"{n / 1000:.1f}k".replace(".", ",")
    return f"{round(n / 1000)}k"


MIN_COST = 0.0001


def _format_cost(cost: float) -> str:
    if not math.isfinite(cost):
        return f"{SCRIPT} $"
    if 0 < cost < MIN_COST:
        cost = MIN_COST
    whole, _, decimal = f"{cost:.4f}".rstrip("0").partition(".")
    return f"{whole},{decimal.ljust(2, '0')} $"


def _egress_prefix(label: str, destination: str, icon: str = "") -> str:
    prefix = f"{icon} " if icon else ""
    return f"{prefix}{label} {OUTGOING_ARROW} {destination or SCRIPT}"


def consultation_line(
    destination: str,
    input_tokens: int | None,
    output_tokens: int | None,
    usd_cost: float | None,
    denied: bool,
    reason: str,
    left: bool = False,
    session_spending: float | None = None,
    *,
    neutralize: bool = False,
) -> str:
    if neutralize:
        reason = as_literal_text(visible(reason))
    if denied and not left:
        parts = [_egress_prefix(DENIED_LABEL, destination)]
        if reason:
            parts.append(reason)
        return SEPARATOR.join(parts)
    parts = [_egress_prefix(EGRESS_LABEL, destination)]
    if input_tokens is None or output_tokens is None:
        parts.append(f"{SCRIPT} tokens")
    else:
        parts.append(f"{format_figure(input_tokens + output_tokens)} tokens")
    if usd_cost is not None:
        parts.append(_format_cost(usd_cost))
    if session_spending is not None:
        parts.append(f"sesión {_format_cost(session_spending)}")
    if reason:
        parts.append(f"{NO_RESPONSE_LABEL}: {reason}" if denied else f"nota: {reason}")
    return SEPARATOR.join(parts)


def line_from_done(
    done_item: ConsultationDone, session_spending: float | None = None, *, neutralize: bool = False
) -> str:
    return consultation_line(
        done_item.destination,
        done_item.input_tokens,
        done_item.output_tokens,
        done_item.usd_cost,
        done_item.denied,
        done_item.reason,
        done_item.left,
        session_spending,
        neutralize=neutralize,
    )


def voice_line(done_item: VoiceDone, session_spending: float | None = None) -> str:
    icon = _VOICE_ICON.get(done_item.action)
    if icon is None:
        raise ValueError(f"accion de voz desconocida: {done_item.action!r}")
    if done_item.denied:
        parts = [_egress_prefix(DENIED_LABEL, done_item.destination, icon)]
        if done_item.reason and done_item.reason != DENIED_LABEL:
            parts.append(as_literal_text(visible(done_item.reason)))
        return SEPARATOR.join(parts)
    measure = (
        f"{done_item.seconds:.1f} s".replace(".", ",")
        if done_item.action == TRANSCRIBE_ACTION
        else f"{done_item.characters} caracteres"
    )
    parts = [_egress_prefix(EGRESS_LABEL, done_item.destination, icon), measure]
    cost = _format_cost(done_item.usd_cost) if done_item.usd_cost is not None else "sin tarifa"
    parts.append(cost)
    if session_spending is not None:
        parts.append(f"sesión {_format_cost(session_spending)}")
    if done_item.reason:
        parts.append(f"nota: {as_literal_text(visible(done_item.reason))}")
    return SEPARATOR.join(parts)


def consultation_block_markdown(parts: Sequence[ContentPart], expanded: bool, message_index: int) -> str:
    pair = _consultation_pair(parts)
    if pair is None:
        return ""
    use, yielded = pair
    data = _data(yielded.content)
    line = consultation_line(
        _text(data, "destino"),
        _figure(data, "tokens_entrada"),
        _figure(data, "tokens_salida"),
        _cost(data, "coste_usd"),
        data.get("denegada") is True,
        _text(data, "motivo"),
        data.get("salio") is True,
        neutralize=True,
    )
    label = COLLAPSE_TEXT if expanded else EXPAND_TEXT
    head = f"{line}  [{label}]({EXPAND_SCHEME}:{message_index})"
    if not expanded:
        return head
    question = use.input.get("pregunta")
    citation = _citation(question if isinstance(question, str) else "", _text(data, "respuesta"))
    return f"{head}\n\n{citation}"


def _pairs_by_name(parts: Sequence[ContentPart], names: tuple[str, ...]) -> list[tuple[ToolUsePart, ToolResultPart]]:
    pairs = []
    for part in parts:
        if isinstance(part, ToolUsePart) and part.name in names:
            for another in parts:
                if isinstance(another, ToolResultPart) and another.tool_use_id == part.id:
                    pairs.append((part, another))
                    break
    return pairs


def _consultation_pair(
    parts: Sequence[ContentPart],
) -> tuple[ToolUsePart, ToolResultPart] | None:
    pairs = _pairs_by_name(parts, (CONSULT_NAME,))
    return pairs[0] if pairs else None


def _data(content: str) -> dict[str, Any]:
    try:
        data = json.loads(content)
    except (TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _text(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    return value if isinstance(value, str) else ""


def _figure(data: dict[str, Any], key: str) -> int | None:
    value = data.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _cost(data: dict[str, Any], key: str) -> float | None:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _citation(question: str, response: str) -> str:
    lines = [
        *f"{OUTGOING_ARROW} {question or SCRIPT}".splitlines(),
        "",
        *f"{RETURN_ARROW} {_trims(response) or SCRIPT}".splitlines(),
    ]
    return "\n".join(f"> {line}" if line else ">" for line in lines)


def _trims(text: str) -> str:
    lines = text.splitlines()
    if len(lines) <= RESPONSE_LINES_LIMIT:
        return text
    hidden_items = len(lines) - 2 * EXTREME_LINES
    return "\n".join(
        [
            *lines[:EXTREME_LINES],
            f"… {hidden_items} líneas sin mostrar …",
            *lines[-EXTREME_LINES:],
        ]
    )


READ_NAME = "leer_fichero"
LIST_NAME = "listar_carpeta"
FILES_NAMES = (READ_NAME, LIST_NAME)

READ_ICON = "📄"
LISTED_ICON = "📁"
DENIED_ICON = "🚫"
HEARD_ICON = "🎤"
SPOKEN_ICON = "🔊"

_VOICE_ICON: dict[str, str] = {TRANSCRIBE_ACTION: HEARD_ICON, SPEAK_ACTION: SPOKEN_ICON}

_VERB: dict[str, str] = {READ_NAME: "Leyó", LIST_NAME: "Listó"}
_NEGATED_VERB: dict[str, str] = {READ_NAME: "No leyó", LIST_NAME: "No listó"}
_ICON: dict[str, str] = {READ_NAME: READ_ICON, LIST_NAME: LISTED_ICON}


def files_block_markdown(parts: Sequence[ContentPart], expanded: bool, message_index: int) -> str:
    pairs = _file_pairs(parts)
    if not pairs:
        return ""
    return "\n\n".join(_file_line(use.name, _data(yielded.content), expanded, message_index) for use, yielded in pairs)


_MARKDOWN_CHARACTERS = (
    "\\",
    "[",
    "]",
    "(",
    ")",
    "*",
    "_",
    "`",
    "#",
    ">",
    "-",
    "+",
    ".",
    "=",
    "~",
    "<",
    "&",
)


def as_literal_text(text: str) -> str:
    for character in _MARKDOWN_CHARACTERS:
        text = text.replace(character, f"\\{character}")
    return text


def action_line(name: str, path: str, detail: str, reason: str) -> str:
    if reason:
        return f"{DENIED_ICON} {_NEGATED_VERB[name]} {path}{SEPARATOR}{reason}"
    return f"{_ICON[name]} {_VERB[name]} {path}{SEPARATOR}{detail}"


def _file_line(name: str, data: dict[str, Any], expanded: bool, message_index: int) -> str:
    path = as_literal_text(visible(_text(data, "ruta") or SCRIPT))
    raw_reason = visible(_text(data, "motivo"))
    if raw_reason:
        reason = as_literal_text(raw_reason)
        text_prefix = action_line(name, path, "", reason)
    else:
        detail = visible(_text(data, "detalle") or SCRIPT)
        text_prefix = action_line(name, path, detail, "")
    label = COLLAPSE_TEXT if expanded else EXPAND_TEXT
    head = f"{text_prefix}  [{label}]({EXPAND_SCHEME}:{message_index})"
    if not expanded:
        return head
    return f"{head}\n\n{_action_citation(_text(data, 'texto'))}"


def _file_pairs(
    parts: Sequence[ContentPart],
) -> list[tuple[ToolUsePart, ToolResultPart]]:
    return _pairs_by_name(parts, FILES_NAMES)


def _action_citation(text: str) -> str:
    return _whole_citation(_trims(text))


HARD_BREAK = "  "


def _whole_citation(text: str, *, hard_breaks: bool = False) -> str:
    lines = text.splitlines() or [SCRIPT]
    end = HARD_BREAK if hard_breaks else ""
    return "\n".join(f"> {line}{end}" if line else ">" for line in lines)


HARD_SPACE = "\u00a0"


def _hard_indent(text: str) -> str:
    output = []
    for line in text.splitlines(keepends=True):
        body = line.lstrip(" \t")
        indent = line[: len(line) - len(body)].expandtabs(4)
        output.append(HARD_SPACE * len(indent) + body)
    return "".join(output)


def _literal_citation(text: str) -> str:
    clean_text = as_literal_text(_hard_indent(visible_in_block(text)))
    return _whole_citation(clean_text, hard_breaks=True)


SCHEDULE_NAME = "programar_recordatorio"
WATCH_NAME = "vigilar"
LIST_EVENTS_NAME = "listar_eventos"
CANCEL_NAME = "cancelar_evento"
EVENTS_NAMES = (
    SCHEDULE_NAME,
    WATCH_NAME,
    LIST_EVENTS_NAME,
    CANCEL_NAME,
)

EVENT_TEXT_LIMIT = 200

REMINDER_ICON = "⏰"
WATCH_ICON = "👁"
READY_ICON = "📋"
CANCELLED_ICON = "🗑"
GENERIC_EVENT_ICON = "•"

_EVENT_VERB: dict[str, str] = {
    SCHEDULE_NAME: "Programó",
    WATCH_NAME: "Vigila",
    LIST_EVENTS_NAME: "Listó",
    CANCEL_NAME: "Canceló",
}
_NEGATED_EVENT_VERB: dict[str, str] = {
    SCHEDULE_NAME: "No programó",
    WATCH_NAME: "No vigila",
    LIST_EVENTS_NAME: "No listó",
    CANCEL_NAME: "No canceló",
}
_EVENT_ICON: dict[str, str] = {
    SCHEDULE_NAME: REMINDER_ICON,
    WATCH_NAME: WATCH_ICON,
    LIST_EVENTS_NAME: READY_ICON,
    CANCEL_NAME: CANCELLED_ICON,
}


def event_line(name: str, description: str, detail: str, reason: str) -> str:
    if reason:
        verb = _NEGATED_EVENT_VERB.get(name, f"No {name}")
        head, queue = f"{DENIED_ICON} {verb}", reason
    else:
        icon = _EVENT_ICON.get(name, GENERIC_EVENT_ICON)
        verb = _EVENT_VERB.get(name, name)
        head, queue = f"{icon} {verb}", detail
    parts = [f"{head} {description}"]
    if queue:
        parts.append(queue)
    return SEPARATOR.join(parts)


def events_block_markdown(parts: Sequence[ContentPart], expanded: bool, message_index: int) -> str:
    pairs = _pairs_by_name(parts, EVENTS_NAMES)
    if not pairs:
        return ""
    return "\n\n".join(
        _persisted_event_line(use.name, _data(yielded.content), expanded, message_index) for use, yielded in pairs
    )


def _persisted_event_line(name: str, data: dict[str, Any], expanded: bool, message_index: int) -> str:
    description = as_literal_text(neutralize(_text(data, "descripcion"), EVENT_TEXT_LIMIT) or SCRIPT)
    raw_reason = neutralize(_text(data, "motivo"), EVENT_TEXT_LIMIT)
    if raw_reason:
        text_prefix = event_line(name, description, "", as_literal_text(raw_reason))
    else:
        text_prefix = event_line(name, description, as_literal_text(_text(data, "detalle")), "")
    label = COLLAPSE_TEXT if expanded else EXPAND_TEXT
    head = f"{text_prefix}  [{label}]({EXPAND_SCHEME}:{message_index})"
    if not expanded:
        return head
    return f"{head}\n\n{_action_citation(_text(data, 'texto'))}"


USB_ICON = "🔌"
ENERGY_ICON = "🔋"
_TYPE_ICON: dict[str, str] = {
    "recordatorio": REMINDER_ICON,
    "carpeta": WATCH_ICON,
    "usb": USB_ICON,
    "energia": ENERGY_ICON,
}

WHO_FIRED = ROLE_NAMES[Role.SYSTEM]


def type_icon_of(kind: str) -> str:
    return _TYPE_ICON.get(kind, GENERIC_EVENT_ICON)


def fired_event_line(kind: str, text: str, detail: str) -> str:
    icon = type_icon_of(kind)
    parts = [part for part in (text, detail) if part]
    return f"{icon} {SEPARATOR.join(parts)}" if parts else icon


def firing_block_markdown(parts: Sequence[ContentPart]) -> str:
    lines = [
        fired_event_line(
            part.kind,
            as_literal_text(neutralize(part.text, EVENT_TEXT_LIMIT)),
            as_literal_text(neutralize(part.detail, EVENT_TEXT_LIMIT)),
        )
        for part in parts
        if isinstance(part, EventPart)
    ]
    return "\n\n".join(lines)


def is_firing(message: Message) -> bool:
    return any(isinstance(part, EventPart) for part in message.content)


def is_missed_firing(message: Message) -> bool:
    return any(isinstance(part, EventPart) and part.lost for part in message.content)


def firing_message(firing: FiredEvent) -> Message:
    return Message(
        role=Role.USER,
        content=(
            EventPart(
                kind=firing.kind,
                text=firing.text,
                detail=firing.detail,
                moment=firing.moment,
                for_model="",
                lost=firing.lost,
            ),
        ),
        created_at=firing.moment,
        status=MessageStatus.COMPLETE,
    )


REMEMBER_NAME = "recordar"
FORGET_NAME = "olvidar"
MEMORY_NAMES = (REMEMBER_NAME, FORGET_NAME)

UNDO_SCHEME = "deshacer"

MEMORY_ICON = "🧠"
UNDO_TEXT = "deshacer"
UNDONE_TEXT = "(deshecho)"


def _plural(n: int, singular: str, plural: str) -> str:
    return f"{n} {singular if n == 1 else plural}"


def memory_line(
    memories: int,
    fragments: int,
    documents: int = 0,
    *,
    no_vectors: bool = False,
    trimmed_items: int = 0,
) -> str:
    parts: list[str] = []
    if memories or fragments or documents:
        parts += [
            _plural(memories, "recuerdo", "recuerdos"),
            _plural(fragments, "fragmento", "fragmentos"),
        ]
        if documents:
            parts.append(_plural(documents, "documento", "documentos"))
    if no_vectors:
        parts.append("sin vectores este turno")
    if trimmed_items:
        parts.append(f"{trimmed_items} más no caben")
    if not parts:
        return ""
    return f"{MEMORY_ICON} {SEPARATOR.join(parts)}"


def anchored_memory(part: MemoryPart) -> bool:
    return bool(part.memories or part.fragments or part.documents)


def _memory_detail_markdown(part: MemoryPart) -> str:
    chunks = [
        "\n".join(
            f"- #{r.number} ({'tú' if r.origin == USER_ORIGIN else 'asistente'}, {r.date}) {as_literal_text(r.text)}"
            for r in part.memories
        )
    ]
    for f in part.fragments:
        frame = f"— «{as_literal_text(f.title)}», {f.date}"
        chunks.append(f"{frame}\n\n{_action_citation(f.excerpt)}")
    for t in part.documents:
        excerpt = as_literal_text(_hard_indent(visible_in_block(t.excerpt)))
        chunks.append(f"{_chunk_frame(t)}\n\n{_action_citation(excerpt)}")
    return "\n\n".join(t for t in chunks if t)


def memory_action_line(operation: str, number: int | None, text: str, reason: str, *, neutralize: bool = False) -> str:
    if neutralize:
        text = as_literal_text(visible(text))
        reason = as_literal_text(visible(reason))
    if operation == REMEMBER_NAME:
        verb, negated = "Recordado", "No recordado"
    elif operation == FORGET_NAME:
        verb, negated = "Olvidado", "No olvidado"
    else:
        verb, negated = "Hecho", "No hecho"
    if reason:
        return f"{MEMORY_ICON} {negated}{SEPARATOR}{reason}"
    return f"{MEMORY_ICON} {verb} #{SCRIPT if number is None else number}: «{text}»"


def anchored_memory_action(number: int | None, reason: str) -> bool:
    return not reason and number is not None and number >= 1


def memory_actions_block_markdown(parts: Sequence[ContentPart], undone: frozenset[tuple[str, int]]) -> str:
    lines = []
    for use, yielded in _pairs_by_name(parts, MEMORY_NAMES):
        data = _data(yielded.content)
        number = _memory_number(data)
        reason = as_literal_text(visible(_text(data, "motivo")))
        line = memory_action_line(use.name, number, as_literal_text(visible(_text(data, "texto"))), reason)
        if not anchored_memory_action(number, reason):
            lines.append(line)
        elif (use.name, number) in undone:
            lines.append(f"{line}{SEPARATOR}{UNDONE_TEXT}")
        else:
            lines.append(f"{line}{SEPARATOR}[{UNDO_TEXT}]({UNDO_SCHEME}:{use.name}:{number})")
    return "\n\n".join(lines)


def _memory_number(data: dict[str, Any]) -> int | None:
    number = _figure(data, "numero")
    return number if number is not None and number >= 1 else None


def memory_actions(messages: Sequence[Message]) -> frozenset[tuple[str, int]]:
    done_items: set[tuple[str, int]] = set()
    for message in messages:
        for use, yielded in _pairs_by_name(message.content, MEMORY_NAMES):
            data = _data(yielded.content)
            number = _memory_number(data)
            if number is None or _text(data, "motivo"):
                continue
            done_items.add((use.name, number))
    return frozenset(done_items)


OPEN_SCHEME = "abrir"

OPEN_TEXT = "abrir"

DOCUMENTS_ICON = "📚"
SECTION_SEPARATOR = " › "

SEARCH_DOCUMENTS_NAME = "buscar_documentos"
READ_DOCUMENT_NAME = "leer_documento"
DOCUMENTS_NAMES = (SEARCH_DOCUMENTS_NAME, READ_DOCUMENT_NAME)

_TOOL_OPERATION: dict[str, str] = {
    SEARCH_DOCUMENTS_NAME: SEARCH_OPERATION,
    READ_DOCUMENT_NAME: READ_OPERATION,
}

_DOCUMENT_VERB: dict[str, tuple[str, str]] = {
    SEARCH_OPERATION: ("Buscó", "No buscó"),
    READ_OPERATION: ("Leyó", "No leyó"),
}
_GENERIC_DOCUMENT_VERB = ("Usó", "No usó")

FILE_IN_CHUNK = 80

PLACE_IN_CHUNK = 40

SECTION_IN_CHUNK = 60

_FRAME_QUOTES = {0xAB: "'", 0xBB: "'", 0x203A: "'"}


def _chunk_frame(chunk: SeenChunk) -> str:
    file = _chunk_text(chunk.file, FILE_IN_CHUNK)
    where = _chunk_text(chunk.where, PLACE_IN_CHUNK)
    section = _chunk_text(chunk.section, SECTION_IN_CHUNK)
    frame = f"— «{file or SCRIPT}», {where or SCRIPT}"
    if section:
        frame += f"{SECTION_SEPARATOR}{section}"
    if not document_with_anchor(chunk.document_id):
        return frame
    return f"{frame}  [{OPEN_TEXT}]({OPEN_SCHEME}:{chunk.document_id})"


def _chunk_text(text: str, limit: int) -> str:
    clean_text = visible(text).translate(_FRAME_QUOTES).strip()
    return as_literal_text(bound(clean_text, limit))


def distinct_documents(part: MemoryPart) -> int:
    return len({chunk.document_id for chunk in part.documents})


def document_with_anchor(document_id: int) -> bool:
    return document_id >= 1


def document_actions(messages: Sequence[Message]) -> frozenset[int]:
    openable = {
        chunk.document_id
        for message in messages
        for part in message.content
        if isinstance(part, MemoryPart)
        for chunk in part.documents
        if document_with_anchor(chunk.document_id)
    }
    return frozenset(openable)


def document_action_line(
    operation: str,
    consultation: str,
    file: str,
    where: str,
    how_many: int | None,
    reason: str,
    *,
    neutralize: bool = False,
) -> str:
    if neutralize:
        consultation = as_literal_text(visible(consultation))
        file = as_literal_text(visible(file))
        where = as_literal_text(visible(where))
        reason = as_literal_text(visible(reason))
    verb, negated = _DOCUMENT_VERB.get(operation, _GENERIC_DOCUMENT_VERB)
    if operation == SEARCH_OPERATION:
        what = f"«{consultation or SCRIPT}»"
        queue = "" if how_many is None else f": {_plural(how_many, 'trozo', 'trozos')}"
    else:
        what = file or SCRIPT
        queue = f" {where}" if where else ""
    if reason:
        return f"{DOCUMENTS_ICON} {negated} {what}{SEPARATOR}{reason}"
    return f"{DOCUMENTS_ICON} {verb} {what}{queue}"


def document_actions_block_markdown(parts: Sequence[ContentPart]) -> str:
    lines = []
    for use, yielded in _pairs_by_name(parts, DOCUMENTS_NAMES):
        data = _data(yielded.content)
        lines.append(
            document_action_line(
                _TOOL_OPERATION[use.name],
                as_literal_text(visible(_text(data, "consulta"))),
                as_literal_text(visible(_text(data, "fichero"))),
                as_literal_text(visible(_text(data, "donde"))),
                _found_chunks(data),
                as_literal_text(visible(_text(data, "motivo"))),
            )
        )
    return "\n\n".join(lines)


def _found_chunks(data: dict[str, Any]) -> int | None:
    how_many = _figure(data, "cuantos")
    return how_many if how_many is not None and how_many >= 0 else None


COLLAPSIBLE_SCHEME = "plegar"

OWN_SCHEMES = frozenset({EXPAND_SCHEME, COLLAPSIBLE_SCHEME, UNDO_SCHEME, OPEN_SCHEME})

REASONING_ICON = "💭"
COLLAPSED_ARROW = "▸"
EXPANDED_ARROW = "▾"
REASONING_TITLE = "Razonamiento"
MEMORY_TITLE = "Memoria y documentos"
CUT_MARK = "(cortado)"


def seconds_text(seconds: float) -> str:
    return "menos de 1 s" if seconds < 1 else f"{int(seconds)} s"


def thinking_line(seconds: float) -> str:
    return f"{REASONING_ICON} Pensando… {seconds_text(seconds)}"


def reasoning_line(part: ReasoningPart) -> str:
    line = f"{REASONING_ICON} Pensó {seconds_text(part.seconds)}"
    return line if part.is_finished else f"{line} {CUT_MARK}"


def collapsible_line(reasoning: ReasoningPart | None, memory: MemoryPart | None) -> str:
    parts = [] if reasoning is None else [reasoning_line(reasoning)]
    if memory is not None:
        line = memory_line(
            len(memory.memories),
            len(memory.fragments),
            distinct_documents(memory),
            no_vectors=memory.no_vectors,
            trimmed_items=memory.trimmed_items,
        )
        if line:
            parts.append(line)
    return SEPARATOR.join(parts)


def collapsible_with_detail(reasoning: ReasoningPart | None, memory: MemoryPart | None) -> bool:
    return reasoning is not None or (memory is not None and anchored_memory(memory))


def collapsible_block_markdown(parts: Sequence[ContentPart], open_it: bool, message_index: int) -> str:
    reasoning = next((p for p in parts if isinstance(p, ReasoningPart)), None)
    memory = next((p for p in parts if isinstance(p, MemoryPart)), None)
    line = collapsible_line(reasoning, memory)
    if not line or not collapsible_with_detail(reasoning, memory):
        return line
    arrow = EXPANDED_ARROW if open_it else COLLAPSED_ARROW
    head = f"[{arrow} {line}]({COLLAPSIBLE_SCHEME}:{message_index})"
    if not open_it:
        return head
    sections = [head]
    if reasoning is not None:
        sections.append(f"**{REASONING_TITLE}**\n\n{_literal_citation(reasoning.text)}")
    if memory is not None and anchored_memory(memory):
        sections.append(f"**{MEMORY_TITLE}**\n\n{_memory_detail_markdown(memory)}")
    return "\n\n".join(sections)


def system_note(text: str, now: datetime | None = None) -> Message:
    return Message(
        role=Role.SYSTEM,
        content=(TextPart(f"*{text}*"),),
        created_at=now or datetime.now(UTC),
    )


def error_body_markdown(error: ProviderError) -> str:
    explanation = error.user_message()
    if isinstance(error, InternalFailure):
        explanation = as_literal_text(explanation)
    return f"{explanation}\n\n*{error.suggested_action()}*"


def title_from(text: str) -> str:
    clean_text = " ".join(text.split())
    if not clean_text:
        return PROVISIONAL_TITLE
    if len(clean_text) <= TITLE_LIMIT:
        return clean_text
    return clean_text[: TITLE_LIMIT - 1].rstrip() + "…"
