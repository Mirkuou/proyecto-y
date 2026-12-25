"""Leer y listar archivos, siempre con permiso."""

import codecs
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from proyecto_y.domain.streaming import CancelToken, ToolSpec
from proyecto_y.permissions.guardian import Guardian, Result, Verdict
from proyecto_y.storage.repositories import ActionsRepository
from proyecto_y.tools.events import EVENTS_TOOLS_OF

READ_NAME = "leer_fichero"
LIST_NAME = "listar_carpeta"

LOCAL_ONLY_TOOLS: frozenset[str] = frozenset({READ_NAME, LIST_NAME, *EVENTS_TOOLS_OF})

READ_DESCRIPTION = "Lee un fichero de texto del equipo. La ruta debe ser absoluta."
LIST_DESCRIPTION = (
    "Lista lo que hay en una carpeta del equipo, sin entrar en las subcarpetas. La ruta debe ser absoluta."
)

PATH_DESCRIPTION = "La ruta absoluta, tal cual está en el equipo."

BYTES_LIMIT = 256 * 1024
LINES_LIMIT = 2000

BINARY_SAMPLE = 8 * 1024

ENTRIES_LIMIT = 100

ENCODINGS = ("utf-8", "cp1252")

LINES_MARKER = "[... se omitieron {lines} líneas / {kb} KB — pide un rango si necesitas más ...]"
LINE_MARKER = "[... se omitió 1 línea / {kb} KB — pide un rango si necesitas más ...]"

BYTES_MARKER = "[... se cortó por tamaño: quedan {kb} KB sin leer — pide un rango si necesitas más ...]"

NO_PATH_RESULT = "falta el argumento «ruta»: escríbela absoluta y completa"

_RESULT_BY_VERDICT: dict[Result, str] = {
    Result.ONE_TIME: "una_vez",
    Result.REMEMBERED: "recordado",
    Result.DENIED: "denegado",
    Result.HARD_DENIED: "denegado_duro",
    Result.PROTECTED_DENIED: "denegado_protegido",
    Result.REJECTED: "rechazado",
    Result.TIMEOUT: "timeout",
}


@dataclass(frozen=True, slots=True)
class DoneAction:
    path: str
    detail: str
    reason: str


class _FilesTool:
    _SUCCESS = ""
    _NEGATED = ""

    def __init__(
        self,
        guardian: Guardian,
        conversation_actions: ActionsRepository | None = None,
        conv_id: int = 0,
    ) -> None:
        self._guardian = guardian
        self._actions = conversation_actions
        self._conv_id = conv_id
        self.last: DoneAction | None = None

    def for_(self, conv_id: int) -> Self:
        self._guardian.new_turn(conv_id)
        return type(self)(self._guardian, self._actions, conv_id)

    def spec(self) -> ToolSpec:
        raise NotImplementedError

    async def run(self, arguments: dict[str, object], cancel: CancelToken) -> str:
        self.last = None
        raw_text = arguments.get("ruta")
        if not isinstance(raw_text, str) or not raw_text.strip():
            return NO_PATH_RESULT
        verdict = await self._authorize(raw_text.strip(), cancel)
        if not verdict.granted:
            self._register(verdict, verdict.reason)
            self.last = DoneAction(path=verdict.requested, detail="", reason=verdict.reason)
            return f"{self._NEGATED} «{verdict.requested}»: {verdict.reason}"
        text, detail, failure_reason = self._act(Path(verdict.resolved))
        self._register(verdict, detail)
        self.last = DoneAction(
            path=verdict.resolved,
            detail="" if failure_reason else detail,
            reason=failure_reason,
        )
        return text

    async def _authorize(self, raw_text: str, cancel: CancelToken) -> Verdict:
        return await self._guardian.authorize(
            raw_text,
            conv_id=self._conv_id,
            tool=self.spec().name,
            cancel=cancel,
        )

    def _register(self, verdict: Verdict, detail: str) -> None:
        if self._actions is None:
            return
        self._actions.record(
            self._conv_id or None,
            tool=self.spec().name,
            requested_path=verdict.requested,
            resolved_path=verdict.resolved,
            result=_RESULT_BY_VERDICT.get(verdict.result, self._SUCCESS),
            source=verdict.result.value,
            detail=detail,
        )

    def _act(self, resolved: Path) -> tuple[str, str, str]:
        raise NotImplementedError

    def _schema(self) -> dict[str, object]:
        return {
            "type": "object",
            "properties": {"ruta": {"type": "string", "description": PATH_DESCRIPTION}},
            "required": ["ruta"],
        }


class ReadFile(_FilesTool):
    _SUCCESS = "leido"
    _NEGATED = "no se leyó"

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=READ_NAME,
            description=READ_DESCRIPTION,
            input_schema=self._schema(),
        )

    def _act(self, resolved: Path) -> tuple[str, str, str]:
        try:
            with open(resolved, "rb") as file:
                measure = os.fstat(file.fileno())
                data = file.read(BYTES_LIMIT + 1)
        except OSError as error:
            reason = _reason(error)
            notice = f"no se pudo leer «{resolved}»: {reason}"
            return notice, notice, reason
        size = measure.st_size
        truncated = len(data) > BYTES_LIMIT
        data = data[:BYTES_LIMIT]

        if b"\x00" in data[:BINARY_SAMPLE]:
            return _card(resolved, size), f"binario, {size} bytes", ""
        decrypted = _decode(data, complete=not truncated)
        if decrypted is None:
            return _card(resolved, size), f"ilegible, {size} bytes", ""
        text, encoding = decrypted

        body, trimmed = _trim(text, encoding, size=size, truncated=truncated)
        header = "\n".join(
            (
                f"ruta: {resolved}",
                f"tamaño: {size} bytes",
                f"codificación: {encoding}",
                f"recortado: {'sí' if trimmed else 'no'}",
                "---",
            )
        )
        detail = f"{size} bytes" + (", recortado" if trimmed else "")
        return f"{header}\n{body}", detail, ""


class ListFolder(_FilesTool):
    _SUCCESS = "listado"
    _NEGATED = "no se listó"

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=LIST_NAME,
            description=LIST_DESCRIPTION,
            input_schema=self._schema(),
        )

    def _act(self, resolved: Path) -> tuple[str, str, str]:
        try:
            with os.scandir(resolved) as entries:
                raw_items = sorted(entries, key=lambda e: (e.name.lower(), e.name))
        except OSError as error:
            reason = _reason(error)
            notice = f"no se pudo listar «{resolved}»: {reason}"
            return notice, notice, reason

        rows: list[str] = []
        protected = 0
        for entry in raw_items:
            if self._guardian.protected_name(entry.name):
                protected += 1
                continue
            rows.append(_row(entry))

        body = rows[:ENTRIES_LIMIT]
        left_over = len(rows) - len(body)
        if left_over:
            body.append(f"... y {left_over} {'entrada más' if left_over == 1 else 'entradas más'}")
        if protected:
            body.append(
                f"{protected} "
                + ("entrada protegida no listada" if protected == 1 else "entradas protegidas no listadas")
            )
        header = "\n".join((f"carpeta: {resolved}", f"entradas: {len(rows)}", "---"))
        detail = f"{len(rows)} entradas" + (f", {protected} protegidas" if protected else "")
        return f"{header}\n" + "\n".join(body), detail, ""


def _decode(data: bytes, *, complete: bool) -> tuple[str, str] | None:
    order = ("utf-8-sig", *ENCODINGS) if data.startswith(codecs.BOM_UTF8) else ENCODINGS
    for encoding in order:
        decoder = codecs.getincrementaldecoder(encoding)()
        try:
            text = decoder.decode(data, complete)
        except UnicodeDecodeError:
            continue
        return text, encoding
    return None


def _trim(text: str, encoding: str, *, size: int, truncated: bool) -> tuple[str, bool]:
    lines = text.splitlines()
    if truncated:
        head = lines[:LINES_LIMIT]
        displayed = "\n".join(head)
        omitted = size - len(displayed.encode(encoding, errors="replace"))
        return f"{displayed}\n{BYTES_MARKER.format(kb=_kb(omitted))}", True
    if len(lines) <= LINES_LIMIT:
        return text, False
    half = LINES_LIMIT // 2
    middle = lines[half:-half]
    kilobytes = _kb(len("\n".join(middle).encode(encoding, errors="replace")))
    marker = (
        LINE_MARKER.format(kb=kilobytes) if len(middle) == 1 else LINES_MARKER.format(lines=len(middle), kb=kilobytes)
    )
    return "\n".join((*lines[:half], marker, *lines[-half:])), True


def _kb(octets: int) -> str:
    if 0 < octets < 102.4:
        return "menos de 0.1"
    return f"{octets / 1024:.1f}"


def _card(resolved: Path, size: int) -> str:
    return "\n".join(
        (
            f"ruta: {resolved}",
            f"nombre: {resolved.name}",
            f"tamaño: {size} bytes",
            "binario: no se muestran bytes",
        )
    )


def _row(entry: os.DirEntry[str]) -> str:
    try:
        is_folder = entry.is_dir(follow_symlinks=False)
    except OSError:
        is_folder = False
    parts = ["carpeta" if is_folder else "fichero", entry.name]
    try:
        measure = entry.stat(follow_symlinks=False)
    except OSError:
        return "  ".join((*parts, "(sin datos)"))
    if not is_folder:
        parts.append(f"{measure.st_size} bytes")
    return "  ".join((*parts, *_labels(measure.st_file_attributes)))


def _labels(attributes: int) -> tuple[str, ...]:
    labels = []
    if attributes & stat.FILE_ATTRIBUTE_HIDDEN:
        labels.append("[oculto]")
    if attributes & stat.FILE_ATTRIBUTE_SYSTEM:
        labels.append("[sistema]")
    return tuple(labels)


def _reason(error: OSError) -> str:
    return error.strerror or str(error)
