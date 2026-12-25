"""Guarda y lee mensajes en JSON."""

import base64
import json
import math
from datetime import UTC, datetime
from typing import Any

from proyecto_y.domain.messages import (
    ContentPart,
    EventPart,
    ImagePart,
    MemoryPart,
    ReasoningPart,
    SeenChunk,
    SeenFragment,
    SeenMemory,
    TextPart,
    ToolResultPart,
    ToolUsePart,
)


def _part_to_dict(part: ContentPart) -> dict[str, Any]:
    match part:
        case TextPart():
            return {"tipo": "texto", "text": part.text}
        case ImagePart():
            return {
                "tipo": "imagen",
                "data": base64.b64encode(part.data).decode("ascii"),
                "media_type": part.media_type,
            }
        case ToolUsePart():
            return {
                "tipo": "uso_herramienta",
                "id": part.id,
                "name": part.name,
                "input": part.input,
            }
        case ToolResultPart():
            return {
                "tipo": "resultado_herramienta",
                "tool_use_id": part.tool_use_id,
                "content": part.content,
                "is_error": part.is_error,
            }
        case MemoryPart():
            raw_value: dict[str, Any] = {
                "tipo": "memoria",
                "recuerdos": [
                    {
                        "numero": r.number,
                        "origen": r.origin,
                        "fecha": r.date,
                        "texto": r.text,
                    }
                    for r in part.memories
                ],
                "fragmentos": [{"titulo": f.title, "fecha": f.date, "extracto": f.excerpt} for f in part.fragments],
                "sin_vectores": part.no_vectors,
                "recortados": part.trimmed_items,
            }
            if part.documents:
                raw_value["documentos"] = [
                    {
                        "documento_id": d.document_id,
                        "fichero": d.file,
                        "donde": d.where,
                        "extracto": d.excerpt,
                        "seccion": d.section,
                    }
                    for d in part.documents
                ]
            return raw_value
        case EventPart():
            if part.moment.tzinfo is None:
                raise ValueError("EventPart.momento tiene que traer zona horaria; llego un datetime naive")
            return {
                "tipo": "evento",
                "tipo_evento": part.kind,
                "texto": part.text,
                "detalle": part.detail,
                "momento": part.moment.astimezone(UTC).isoformat(),
                "para_modelo": part.for_model,
                "perdido": part.lost,
            }
        case ReasoningPart():
            return {
                "tipo": "razonamiento",
                "texto": part.text,
                "segundos": part.seconds,
                "terminado": part.is_finished,
            }


def _part_from_dict(raw: dict[str, Any]) -> ContentPart:
    kind = raw.get("tipo")
    try:
        match kind:
            case "texto":
                return TextPart(text=raw["text"])
            case "imagen":
                return ImagePart(
                    data=base64.b64decode(raw["data"], validate=True),
                    media_type=raw["media_type"],
                )
            case "uso_herramienta":
                return ToolUsePart(id=raw["id"], name=raw["name"], input=raw["input"])
            case "resultado_herramienta":
                return ToolResultPart(
                    tool_use_id=raw["tool_use_id"],
                    content=raw["content"],
                    is_error=raw.get("is_error", False),
                )
            case "memoria":
                return MemoryPart(
                    memories=tuple(
                        SeenMemory(
                            number=r["numero"],
                            origin=r["origen"],
                            date=r["fecha"],
                            text=r["texto"],
                        )
                        for r in raw["recuerdos"]
                    ),
                    fragments=tuple(
                        SeenFragment(title=f["titulo"], date=f["fecha"], excerpt=f["extracto"])
                        for f in raw["fragmentos"]
                    ),
                    documents=tuple(
                        SeenChunk(
                            document_id=d["documento_id"],
                            file=d["fichero"],
                            where=d["donde"],
                            excerpt=d["extracto"],
                            section=d.get("seccion", ""),
                        )
                        for d in raw.get("documentos", ())
                    ),
                    no_vectors=raw.get("sin_vectores", False),
                    trimmed_items=raw.get("recortados", 0),
                )
            case "evento":
                return EventPart(
                    kind=raw["tipo_evento"],
                    text=raw["texto"],
                    detail=raw["detalle"],
                    moment=datetime.fromisoformat(raw["momento"]),
                    for_model=raw["para_modelo"],
                    lost=raw.get("perdido", False),
                )
            case "razonamiento":
                text = raw["texto"]
                if not isinstance(text, str):
                    raise TypeError(f"texto no es str sino {type(text).__name__}")
                raw_value = raw["segundos"]
                if isinstance(raw_value, bool) or not isinstance(raw_value, int | float):
                    raise TypeError(f"segundos no es un numero sino {type(raw_value).__name__}")
                seconds = float(raw_value)
                if not (math.isfinite(seconds) and seconds >= 0):
                    raise ValueError(f"segundos fuera de rango: {seconds!r}")
                is_finished = raw["terminado"]
                if not isinstance(is_finished, bool):
                    raise TypeError(f"terminado no es bool sino {type(is_finished).__name__}")
                return ReasoningPart(text=text, seconds=seconds, is_finished=is_finished)
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Parte de tipo {kind!r} ilegible: {error!r}") from error
    raise ValueError(f"Tipo de parte desconocido: {kind!r}")


def parts_to_json(parts: tuple[ContentPart, ...]) -> str:
    return json.dumps([_part_to_dict(p) for p in parts], ensure_ascii=False)


def parts_from_json(text: str) -> tuple[ContentPart, ...]:
    return tuple(_part_from_dict(raw) for raw in json.loads(text))
