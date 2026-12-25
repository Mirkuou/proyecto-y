"""Parte un texto en trozos para el índice."""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from proyecto_y.documents.extraction import MAX_REASON, Extracted, Failure
from proyecto_y.domain.documents import DocumentState
from proyecto_y.mcp.text import bound, visible

MAX_CHUNK = 1000

CHUNKS_PER_DOCUMENT = 2000

MAX_SECTION = 120

_UNION = "\n\n"

_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)[ \t]*#*[ \t]*$")

_END_OF_SENTENCE = re.compile(r"(?<=[.!?…])\s+")


class NewChunk(NamedTuple):
    order: int
    where: str
    section: str
    text: str


def chunk_text_of(extracted: Extracted, file_name: str) -> list[NewChunk] | Failure:
    pieces = _pieces(extracted)
    chunks: list[NewChunk] = []
    for group in _group_items(pieces):
        if len(chunks) >= CHUNKS_PER_DOCUMENT:
            return Failure(DocumentState.TOO_LARGE, _limit_reason(file_name))
        chunks.append(_chunk(len(chunks), group))
    return chunks


def _limit_reason(file_name: str) -> str:
    name = bound(visible(file_name), MAX_REASON // 2)
    return bound(
        f"«{name}» daría más de {CHUNKS_PER_DOCUMENT} trozos: es demasiado largo para indexarlo entero",
        MAX_REASON,
    )


@dataclass(frozen=True, slots=True)
class _Piece:
    text: str
    section: str
    page: int | None
    line_start_at: int
    line_end: int
    open_section: bool
    continues_paragraph: bool = False


def _pieces(extracted: Extracted) -> list[_Piece]:
    if extracted.pages is None:
        whole = extracted.text_per_block[0] if extracted.text_per_block else ""
        return list(_block_pieces(whole, page=None, headings=True))
    return [
        piece
        for number, block in enumerate(extracted.text_per_block, 1)
        for piece in _block_pieces(block, page=number, headings=False)
    ]


def _block_pieces(block: str, *, page: int | None, headings: bool) -> Iterator[_Piece]:
    lines = block.split("\n")
    section = ""
    index = 0
    previous = -1
    while index < len(lines):
        if index <= previous:
            raise AssertionError(f"el troceado no avanzo en la linea {index + 1}: {bound(visible(lines[index]), 60)!r}")
        previous = index
        title = _heading(lines[index]) if headings else None
        if title is not None:
            section = title
            yield _Piece(
                text=lines[index].strip(),
                section=section,
                page=page,
                line_start_at=index + 1,
                line_end=index + 1,
                open_section=True,
            )
            index += 1
            continue
        if _in_blank(lines[index]):
            index += 1
            continue
        first = index
        while (
            index < len(lines) and not _in_blank(lines[index]) and not (headings and _heading(lines[index]) is not None)
        ):
            index += 1
        paragraph = "\n".join(lines[first:index]).strip()
        yield from _split(paragraph, first + 1, section, page)


def _in_blank(line: str) -> bool:
    return not line.strip()


def _heading(line: str) -> str | None:
    home = _HEADING.match(line)
    if home is None:
        return None
    title = " ".join(home.group(2).split())
    if not title or len(line.strip()) > MAX_SECTION:
        return None
    return title


def _split(paragraph: str, first_line: int, section: str, page: int | None) -> Iterator[_Piece]:
    for number, (beginning, end) in enumerate(_stretches(paragraph)):
        yield _Piece(
            text=paragraph[beginning:end],
            section=section,
            page=page,
            line_start_at=first_line + paragraph.count("\n", 0, beginning),
            line_end=first_line + paragraph.count("\n", 0, max(beginning, end - 1)),
            open_section=False,
            continues_paragraph=number > 0,
        )


def _stretches(paragraph: str) -> Iterator[tuple[int, int]]:
    beginning: int | None = None
    end = 0
    for sentence_start, sentence_end in _sentences(paragraph):
        if beginning is None:
            beginning, end = sentence_start, sentence_end
        elif sentence_end - beginning <= MAX_CHUNK:
            end = sentence_end
        else:
            yield from _cut_off(paragraph, beginning, end)
            beginning, end = sentence_start, sentence_end
    if beginning is not None:
        yield from _cut_off(paragraph, beginning, end)


def _sentences(paragraph: str) -> Iterator[tuple[int, int]]:
    beginning = 0
    for cut in _END_OF_SENTENCE.finditer(paragraph):
        if cut.start() > beginning:
            yield beginning, cut.start()
        beginning = cut.end()
    if beginning < len(paragraph):
        yield beginning, len(paragraph)


def _cut_off(paragraph: str, beginning: int, end: int) -> Iterator[tuple[int, int]]:
    while end - beginning > MAX_CHUNK:
        boundary_limit = beginning + MAX_CHUNK
        cut = max(paragraph.rfind(" ", beginning, boundary_limit), paragraph.rfind("\n", beginning, boundary_limit))
        if cut <= beginning:
            cut = boundary_limit
        if cut <= beginning:
            raise AssertionError(f"TROZO_MAX = {MAX_CHUNK} no deja avanzar el corte")
        yield beginning, cut
        beginning = cut
        while beginning < end and paragraph[beginning].isspace():
            beginning += 1
    if beginning < end:
        yield beginning, end


def _group_items(pieces: Sequence[_Piece]) -> Iterator[list[_Piece]]:
    group: list[_Piece] = []
    length = 0
    for piece in pieces:
        fits = length + len(_UNION) + len(piece.text) <= MAX_CHUNK
        short = piece.open_section or piece.continues_paragraph
        if group and (short or piece.page != group[0].page or not fits):
            yield group
            group, length = [], 0
        length += (len(_UNION) if group else 0) + len(piece.text)
        group.append(piece)
    if group:
        yield group


def _chunk(order: int, group: list[_Piece]) -> NewChunk:
    return NewChunk(
        order=order,
        where=_where(group),
        section=group[0].section,
        text=_UNION.join(piece.text for piece in group),
    )


def _where(group: list[_Piece]) -> str:
    if group[0].page is not None:
        return f"p. {group[0].page}"
    beginning, end = group[0].line_start_at, group[-1].line_end
    return f"l. {beginning}" if beginning == end else f"l. {beginning}-{end}"
