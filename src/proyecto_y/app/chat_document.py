"""Da formato a cada mensaje del chat."""

import hashlib
import re
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, lru_cache
from typing import Any

from PySide6.QtCore import QUrl
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontInfo,
    QFontMetricsF,
    QTextBlock,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
    QTextDocumentFragment,
    QTextFormat,
    QTextFrame,
    QTextFrameFormat,
    QTextLength,
    QTextTable,
    QTextTableCell,
)

from proyecto_y.app import render
from proyecto_y.app.highlighter import EXCLUDED, Highlighter

MARKDOWN = QTextDocument.MarkdownFeature.MarkdownDialectGitHub | QTextDocument.MarkdownFeature.MarkdownNoHTML

ALLOWED_SCHEMES = frozenset({"http", "https", "mailto"})

PROP_DECOR = int(QTextFormat.Property.UserProperty) + 1
PROP_LANGUAGE = int(QTextFormat.Property.UserProperty) + 2
USER_DECOR = 1
CODE_DECOR = 2

LH = QTextBlockFormat.LineHeightTypes
LINE_SPACING = 5
CITATION_INDENT = 20
HEADER_MARGIN = 20
TURNS_SEPARATION = HEADER_MARGIN + LINE_SPACING
USER_PADDING = 12
CODE_PADDING = 10
PLAIN_FAILED_MARK = render.FAILED_MARK.strip("*").replace("\\", "")
TITLE_INCREASE = {1: 4.0, 2: 2.5, 3: 1.0}
MINOR_TITLE_INCREASE = 0.5
MAX_HIGHLIGHT = 16 * 1024
HIGHLIGHT_DEADLINE = 0.1
REMEMBERED_DEADLINE = 1.0
MAX_CARDS = 10_000
MAX_SPANS_PER_LINE = 500
HIGHLIGHT_BUDGET = 0.3
DECISIONS_LIMIT = 4096


clock: Callable[[], float] = time.perf_counter

_highlighter: Highlighter | None = None

_decisions: OrderedDict[tuple[str, bytes], tuple[bool, float]] = OrderedDict()


def highlighter() -> Highlighter:
    global _highlighter
    if _highlighter is None:
        _highlighter = Highlighter()
    return _highlighter


def prepare_highlighting() -> None:
    highlighter().start_up()


def close_highlighting() -> None:
    if _highlighter is not None:
        _highlighter.close()


@dataclass(frozen=True, slots=True)
class Style:
    source: QFont
    dimmed: QColor
    link: QColor
    inline_code_background: QColor
    table_border: QColor
    table_header_background: QColor
    error_color: QColor
    code_fonts: tuple[str, ...]
    highlighting: str

    def points(self) -> float:
        points = self.source.pointSizeF()
        return points if points > 0 else QFontInfo(self.source).pointSizeF()


def header_format() -> QTextBlockFormat:
    fmt = QTextBlockFormat()
    fmt.setTopMargin(HEADER_MARGIN)
    fmt.setBottomMargin(3)
    return fmt


def meta_line_format() -> QTextBlockFormat:
    fmt = QTextBlockFormat()
    fmt.setTopMargin(1)
    fmt.setBottomMargin(3)
    return fmt


def meta_format(style: Style, *, bold: bool = False) -> QTextCharFormat:
    fmt = QTextCharFormat()
    fmt.setForeground(style.dimmed)
    fmt.setFontPointSize(max(7.5, style.points() - 1.5))
    if bold:
        fmt.setFontWeight(QFont.Weight.DemiBold)
    return fmt


def reasoning_format(style: Style) -> QTextCharFormat:
    fmt = QTextCharFormat()
    fmt.setForeground(style.dimmed)
    fmt.setFontItalic(True)
    return fmt


def _fixed_zero(cursor: QTextCursor) -> None:
    fmt = QTextBlockFormat()
    fmt.setLineHeight(0, LH.FixedHeight.value)
    cursor.setBlockFormat(fmt)


def _in_child_frame(block: QTextBlock) -> bool:
    frame = QTextCursor(block).currentFrame()
    return frame is not None and frame.parentFrame() is not None


def open_block(cursor: QTextCursor) -> None:
    document = cursor.document()
    cursor.movePosition(QTextCursor.MoveOperation.End)
    last = document.lastBlock()
    previous = last.previous()
    reusable = document.isEmpty() or (
        last.length() == 1 and previous.isValid() and _in_child_frame(previous) and not _in_child_frame(last)
    )
    if reusable:
        cursor.setBlockFormat(header_format())
        cursor.setBlockCharFormat(QTextCharFormat())
        return
    cursor.insertBlock(header_format(), QTextCharFormat())


def insert(cursor: QTextCursor, temporary_path: QTextDocument) -> None:
    open_block(cursor)
    cursor.insertFragment(QTextDocumentFragment(temporary_path))


def _document() -> QTextDocument:
    document = QTextDocument()
    document.setUndoRedoEnabled(False)
    return document


def _new(style: Style) -> QTextDocument:
    temporary_path = _document()
    temporary_path.setDefaultFont(style.source)
    return temporary_path


def markdown(text: str, style: Style, *, highlight: bool, own_one: str = "") -> QTextDocument:
    temporary_path = _new(style)
    temporary_path.setMarkdown(text, MARKDOWN)
    _no_images(temporary_path)
    _no_foreign_schemes(temporary_path, _blocks_of(own_one))
    polish(temporary_path, style, highlight=highlight)
    return temporary_path


def _blocks_of(own_one: str) -> int:
    if not own_one.strip():
        return 0
    document = _document()
    document.setMarkdown(own_one, MARKDOWN)
    return document.blockCount()


def _own_scheme(href: str) -> bool:
    return QUrl(href).scheme() in render.OWN_SCHEMES


def _allowed_scheme(href: str) -> bool:
    return QUrl(href).scheme() in ALLOWED_SCHEMES


def _no_foreign_schemes(document: QTextDocument, own_items: int) -> None:
    changes: list[tuple[int, int, QTextCharFormat]] = []
    block = document.begin()
    while block.isValid():
        block_format = block.blockFormat()
        cited = (
            block_format.intProperty(QTextFormat.Property.BlockQuoteLevel) > 0
            or block_format.headingLevel() > 0
            or QTextCursor(block).currentTable() is not None
        )
        foreign = block.blockNumber() >= own_items or cited
        iterator = block.begin()
        while not iterator.atEnd():
            fragment = iterator.fragment()
            clean_text = _sanitized(fragment.charFormat(), foreign=foreign)
            if clean_text is not None:
                changes.append((fragment.position(), fragment.length(), clean_text))
            iterator += 1
        block = block.next()
    cursor = QTextCursor(document)
    cursor.beginEditBlock()
    for position, length, fmt in changes:
        cursor.setPosition(position)
        cursor.setPosition(position + length, QTextCursor.MoveMode.KeepAnchor)
        cursor.setCharFormat(fmt)
    cursor.endEditBlock()


def _sanitized(fmt: QTextCharFormat, *, foreign: bool) -> QTextCharFormat | None:
    href = fmt.anchorHref()
    link = fmt.isAnchor() or bool(href)
    is_valid = not link or _allowed_scheme(href) or (not foreign and _own_scheme(href))
    tooltip = fmt.hasProperty(QTextFormat.Property.TextToolTip)
    if is_valid and not tooltip:
        return None
    text = QTextCharFormat(fmt)
    text.clearProperty(QTextFormat.Property.TextToolTip)
    if not is_valid:
        for property_ in (
            QTextFormat.Property.IsAnchor,
            QTextFormat.Property.AnchorHref,
            QTextFormat.Property.AnchorName,
            QTextFormat.Property.ForegroundBrush,
        ):
            text.clearProperty(property_)
    return text


def _no_images(document: QTextDocument) -> None:
    images: list[tuple[int, str, str]] = []
    block = document.begin()
    while block.isValid():
        iterator = block.begin()
        while not iterator.atEnd():
            fragment = iterator.fragment()
            fmt = fragment.charFormat()
            if fmt.isImageFormat():
                address = fmt.toImageFormat().name()
                alternative = str(fmt.property(QTextFormat.Property.ImageAltText) or "")
                for offset in range(fragment.length()):
                    images.append((fragment.position() + offset, alternative, address))
            iterator += 1
        block = block.next()
    edition = QTextCursor(document)
    edition.beginEditBlock()
    for position, alternative, address in reversed(images):
        cursor = QTextCursor(document)
        cursor.setPosition(position)
        cursor.setPosition(position + 1, QTextCursor.MoveMode.KeepAnchor)
        cursor.insertText(f"![{alternative}]({address})", QTextCharFormat())
    edition.endEditBlock()


def _chunks(meta: str) -> list[tuple[str, str]]:
    document = _document()
    document.setMarkdown(meta, MARKDOWN)
    chunks: list[tuple[str, str]] = []
    block = document.begin()
    while block.isValid():
        iterator = block.begin()
        while not iterator.atEnd():
            fragment = iterator.fragment()
            fmt = fragment.charFormat()
            chunks.append((fragment.text(), fmt.anchorHref() if fmt.isAnchor() else ""))
            iterator += 1
        block = block.next()
    return chunks


def _prepend(temporary_path: QTextDocument, header: tuple[str, str], meta: str, style: Style) -> None:
    who, detail = header
    cursor = QTextCursor(temporary_path)
    first = temporary_path.begin()
    if first.length() > 1 or first.textList() is not None or first.blockFormat().headingLevel():
        cursor.insertBlock(first.blockFormat(), first.charFormat())
        cursor.movePosition(QTextCursor.MoveOperation.Start)
    cursor.setBlockFormat(header_format())
    cursor.setBlockCharFormat(QTextCharFormat())
    cursor.insertText(who, meta_format(style, bold=True))
    if detail:
        cursor.insertText(f" · {detail}", meta_format(style))
    if not meta:
        return
    cursor.insertBlock(meta_line_format(), QTextCharFormat())
    for text, href in _chunks(meta):
        fmt = meta_format(style)
        if href:
            fmt.setAnchor(True)
            fmt.setAnchorHref(href)
        cursor.insertText(text, fmt)


def _wrap_user(temporary_path: QTextDocument) -> None:
    first = QTextBlockFormat(temporary_path.begin().blockFormat())
    cursor = QTextCursor(temporary_path)
    cursor.select(QTextCursor.SelectionType.Document)
    fmt = QTextFrameFormat()
    fmt.setPadding(USER_PADDING)
    fmt.setTopMargin(2)
    fmt.setBottomMargin(2)
    fmt.setBorder(0)
    fmt.setProperty(PROP_DECOR, USER_DECOR)
    frame = cursor.insertFrame(fmt)
    QTextCursor(frame.firstCursorPosition().block()).setBlockFormat(first)
    QTextCursor(temporary_path.begin()).setBlockFormat(QTextBlockFormat())
    final = QTextCursor(temporary_path)
    final.movePosition(QTextCursor.MoveOperation.End)
    _fixed_zero(final)


def message(
    header: tuple[str, str],
    meta: str,
    body: str,
    style: Style,
    *,
    user: bool,
    dimmed: bool = False,
    highlight: bool = True,
    foreign: str | None = None,
) -> QTextDocument:
    own_one = body[: len(body) - len(foreign)] if foreign is not None and body.endswith(foreign) else ""
    temporary_path = markdown(body, style, highlight=highlight, own_one=own_one)
    if dimmed:
        cursor = QTextCursor(temporary_path)
        cursor.select(QTextCursor.SelectionType.Document)
        fmt = QTextCharFormat()
        fmt.setForeground(style.dimmed)
        cursor.mergeCharFormat(fmt)
    if user:
        _wrap_user(temporary_path)
    _prepend(temporary_path, header, meta, style)
    _separate_from_next(temporary_path)
    return temporary_path


def _separate_from_next(temporary_path: QTextDocument) -> None:
    final = temporary_path.lastBlock()
    previous = final.previous()
    if final.length() != 1 or not previous.isValid() or not _in_child_frame(previous) or _in_child_frame(final):
        return
    root = temporary_path.rootFrame()
    frame = QTextCursor(previous).currentFrame()
    while frame.parentFrame() != root:
        frame = frame.parentFrame()
    if isinstance(frame, QTextTable):
        table = frame.format()
        table.setBottomMargin(TURNS_SEPARATION)
        frame.setFormat(table)
        return
    fmt = frame.frameFormat()
    fmt.setBottomMargin(TURNS_SEPARATION)
    frame.setFrameFormat(fmt)


def lone_header(header: tuple[str, str], style: Style) -> QTextDocument:
    temporary_path = _new(style)
    _prepend(temporary_path, header, "", style)
    return temporary_path


def chunk(text: str, style: Style) -> QTextDocument:
    temporary_path = markdown(text, style, highlight=False)
    QTextCursor(temporary_path).insertBlock(temporary_path.begin().blockFormat(), temporary_path.begin().charFormat())
    return temporary_path


def insert_plain(cursor: QTextCursor, text: str) -> None:
    fmt = QTextBlockFormat()
    fmt.setLineHeight(LINE_SPACING, LH.LineDistanceHeight.value)
    cursor.insertBlock(fmt, QTextCharFormat())
    cursor.insertText(text, QTextCharFormat())


def polish(document: QTextDocument, style: Style, *, highlight: bool) -> None:
    stretches = _code_spans(document)
    cards = _message_tokens(document, stretches) if highlight else [None] * len(stretches)
    for (beginning, end, language_name), its_rows in reversed(list(zip(stretches, cards, strict=True))):
        _wrap_code(document, beginning, end, language_name, style, cards=its_rows)
    _polish_blocks(document, style)
    for frame in document.rootFrame().childFrames():
        if isinstance(frame, QTextTable):
            _polish_table(frame, style)


def _is_code(block: QTextBlock) -> bool:
    fmt = block.blockFormat()
    return block.textList() is None and (
        fmt.hasProperty(QTextFormat.Property.BlockCodeLanguage)
        or fmt.hasProperty(QTextFormat.Property.BlockCodeFence)
        or (fmt.nonBreakableLines() and QTextCursor(block).currentTable() is None)
    )


def _code_key(block: QTextBlock) -> tuple[str, str, int, int]:
    fmt = block.blockFormat()
    return (
        fmt.stringProperty(QTextFormat.Property.BlockCodeLanguage),
        str(fmt.property(QTextFormat.Property.BlockCodeFence) or ""),
        fmt.intProperty(QTextFormat.Property.BlockQuoteLevel),
        fmt.indent(),
    )


def _code_spans(document: QTextDocument) -> list[tuple[int, int, str]]:
    stretches: list[tuple[int, int, str]] = []
    beginning: int | None = None
    end = 0
    language_name = ""
    key: tuple[str, str, int, int] | None = None
    block = document.begin()
    while block.isValid():
        code = _is_code(block)
        if beginning is not None and (not code or _code_key(block) != key):
            stretches.append((beginning, end, language_name))
            beginning = None
        if code:
            if beginning is None:
                beginning = block.position()
                key = _code_key(block)
                language_name = key[0]
            end = block.position() + block.length() - 1
        block = block.next()
    if beginning is not None:
        stretches.append((beginning, end, language_name))
    return stretches


def _wrap_code(
    document: QTextDocument,
    beginning: int,
    end: int,
    language_name: str,
    style: Style,
    *,
    cards: list[tuple[Any, str]] | None,
) -> None:
    first = document.findBlock(beginning).blockFormat()
    level = first.intProperty(QTextFormat.Property.BlockQuoteLevel)
    indent = first.indent()
    cursor = QTextCursor(document)
    cursor.setPosition(beginning)
    cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
    letter = QTextCharFormat()
    letter.setFontFamilies(list(style.code_fonts))
    letter.setFontFixedPitch(True)
    letter.setFontPointSize(max(7.5, style.points() - 1))
    cursor.setCharFormat(letter)
    fmt = QTextFrameFormat()
    fmt.setPadding(CODE_PADDING)
    fmt.setTopMargin(4)
    fmt.setBottomMargin(6)
    fmt.setBorder(0)
    fmt.setProperty(PROP_DECOR, CODE_DECOR)
    fmt.setProperty(PROP_LANGUAGE, language_name)
    fmt.setLeftMargin(CITATION_INDENT * level + document.indentWidth() * indent)
    frame = cursor.insertFrame(fmt)
    blocks = QTextBlockFormat()
    blocks.setLineHeight(125, LH.ProportionalHeight.value)
    if level:
        blocks.setProperty(QTextFormat.Property.BlockQuoteLevel, level)
    inside = QTextCursor(document)
    inside.setPosition(frame.firstPosition())
    inside.setPosition(frame.lastPosition(), QTextCursor.MoveMode.KeepAnchor)
    inside.setBlockFormat(blocks)
    if cards is not None:
        _highlight_code(document, frame, cards, style.highlighting)


def code_text(frame: QTextFrame) -> str:
    return _text_between(frame.document(), frame.firstPosition(), frame.lastPosition())


def _text_between(document: QTextDocument, beginning: int, end: int) -> str:
    cursor = QTextCursor(document)
    cursor.setPosition(beginning)
    cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
    return cursor.selectedText().replace("\u2029", "\n")


def code_frame(cursor: QTextCursor) -> QTextFrame | None:
    frame: QTextFrame | None = cursor.currentFrame()
    while frame is not None:
        if frame.frameFormat().intProperty(PROP_DECOR) == CODE_DECOR:
            return frame
        frame = frame.parentFrame()
    return None


def _length(text: str) -> int:
    return len(text) if text.isascii() else len(text.encode("utf-16-le")) // 2


@cache
def _classes_by_alias() -> dict[str, str]:
    from pygments.lexers import LEXERS

    table: dict[str, str] = {}
    for category, (_module, _name, alias, *_rest) in LEXERS.items():
        for one in alias:
            table.setdefault(one.lower(), category)
    return table


@lru_cache(maxsize=256)
def _lexer(language_name: str) -> str | None:
    words = language_name.split()
    if not words:
        return None
    category = _classes_by_alias().get(words[0].lower())
    return None if category is None or category in EXCLUDED else category


@lru_cache(maxsize=16)
def _pygments_style(name: str) -> Any:
    from pygments.styles import get_style_by_name
    from pygments.util import ClassNotFound

    try:
        return get_style_by_name(name)
    except ClassNotFound:
        return get_style_by_name("default")


@cache
def _styles() -> frozenset[str]:
    from pygments.styles import get_all_styles

    return frozenset(get_all_styles())


def style_exists(name: str) -> bool:
    return name in _styles()


def _message_tokens(
    document: QTextDocument, stretches: list[tuple[int, int, str]]
) -> list[list[tuple[Any, str]] | None]:
    remainder = HIGHLIGHT_BUDGET
    boundary_limit = clock() + HIGHLIGHT_BUDGET + HIGHLIGHT_DEADLINE
    all_items: list[list[tuple[Any, str]] | None] = []
    for beginning, end, language_name in stretches:
        cards, cost = _cards(document, beginning, end, language_name, remainder, boundary_limit)
        remainder -= cost
        all_items.append(cards)
    return all_items


def _cards(
    document: QTextDocument,
    beginning: int,
    end: int,
    language_name: str,
    remainder: float,
    boundary_limit: float,
) -> tuple[list[tuple[Any, str]] | None, float]:
    if end - beginning > MAX_HIGHLIGHT:
        return None, 0.0
    category = _lexer(language_name)
    if category is None:
        return None, 0.0
    text = _text_between(document, beginning, end)
    fingerprint = hashlib.blake2b(text.encode("utf-8", "surrogatepass"), digest_size=16).digest()
    key = (category, fingerprint)
    if key in _decisions:
        _decisions.move_to_end(key)
        quota, cost = _decisions[key]
        if not quota or remainder <= 0:
            return None, cost
        response = highlighter().cards(
            category, text, limit=MAX_CARDS, deadline=REMEMBERED_DEADLINE, wait_time=boundary_limit - clock()
        )
        return response.cards, cost
    deadline = min(HIGHLIGHT_DEADLINE, remainder)
    wait_time = boundary_limit - clock() - deadline
    if remainder <= 0 or wait_time < 0:
        _note(key, quota=False, cost=0.0)
        return None, 0.0
    response = highlighter().cards(category, text, limit=MAX_CARDS, deadline=deadline, wait_time=wait_time)
    if response.state == "no_intentado":
        return None, 0.0
    _note(key, quota=response.state == "ok", cost=response.cost)
    return response.cards, response.cost


def _note(key: tuple[str, bytes], *, quota: bool, cost: float) -> None:
    _decisions[key] = (quota, cost)
    while len(_decisions) > DECISIONS_LIMIT:
        _decisions.popitem(last=False)


def _highlight_code(document: QTextDocument, frame: QTextFrame, cards: list[tuple[Any, str]], style: str) -> bool:
    text = code_text(frame)
    if "".join(value for _kind, value in cards) != text:
        return False
    rules = _pygments_style(style)
    formats: dict[Any, QTextCharFormat | None] = {}
    stretches: list[tuple[int, int, QTextCharFormat]] = []
    position = frame.firstPosition()
    on_the_line = 0
    for kind, value in cards:
        length = _length(value)
        if kind not in formats:
            formats[kind] = _token_format(rules.style_for_token(_named(rules, kind)))
        fmt = formats[kind]
        if fmt is not None:
            if stretches and stretches[-1][2] is fmt and stretches[-1][1] == position:
                stretches[-1] = (stretches[-1][0], position + length, fmt)
            else:
                stretches.append((position, position + length, fmt))
                on_the_line += 1
                if on_the_line > MAX_SPANS_PER_LINE:
                    return False
        if "\n" in value:
            on_the_line = 0
        position += length
    cursor = QTextCursor(document)
    cursor.beginEditBlock()
    for span in stretches:
        _mix(cursor, *span)
    cursor.endEditBlock()
    return True


def _named(rules: Any, kind: Any) -> Any:
    while not rules.styles_token(kind) and kind.parent is not None:
        kind = kind.parent
    return kind


def _token_format(rule: dict[str, Any]) -> QTextCharFormat | None:
    if not (rule["color"] or rule["bold"] or rule["italic"]):
        return None
    fmt = QTextCharFormat()
    if rule["color"]:
        fmt.setForeground(QColor(f"#{rule['color']}"))
    if rule["bold"]:
        fmt.setFontWeight(QFont.Weight.Bold)
    if rule["italic"]:
        fmt.setFontItalic(True)
    return fmt


def _mix(cursor: QTextCursor, beginning: int, end: int, fmt: QTextCharFormat) -> None:
    cursor.setPosition(beginning)
    cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
    cursor.mergeCharFormat(fmt)


def _polish_blocks(document: QTextDocument, style: Style) -> None:
    points = style.points()
    inline = QTextCharFormat()
    inline.setFontFamilies(list(style.code_fonts))
    inline.setFontFixedPitch(True)
    inline.setFontPointSize(max(7.5, points - 1))
    inline.setBackground(style.inline_code_background)
    cursor = QTextCursor(document)
    cursor.beginEditBlock()
    try:
        _polish_each_block(document, style, cursor, inline, points)
    finally:
        cursor.endEditBlock()


def _polish_each_block(
    document: QTextDocument,
    style: Style,
    cursor: QTextCursor,
    inline: QTextCharFormat,
    points: float,
) -> None:
    block = document.begin()
    while block.isValid():
        here = QTextCursor(block)
        frame = here.currentFrame()
        if frame is not None and frame.frameFormat().intProperty(PROP_DECOR) == CODE_DECOR:
            block = block.next()
            continue
        table: QTextTable | None = here.currentTable()
        fmt = block.blockFormat()
        if block.length() == 1 and block.textList() is None and not fmt.headingLevel():
            neighbor = (block.next().isValid() and QTextCursor(block.next()).currentFrame() != frame) or (
                block.previous().isValid() and QTextCursor(block.previous()).currentFrame() != frame
            )
            if neighbor and table is None:
                _fixed_zero(here)
            block = block.next()
            continue
        here.setBlockFormat(_format_of_block(block, in_table=table is not None))
        for position, length, put, new_format in _character_changes(block, style, inline, points):
            cursor.setPosition(position)
            cursor.setPosition(position + length, QTextCursor.MoveMode.KeepAnchor)
            if put:
                cursor.setCharFormat(new_format)
            else:
                cursor.mergeCharFormat(new_format)
        block = block.next()


def _format_of_block(block: QTextBlock, *, in_table: bool) -> QTextBlockFormat:
    fmt = block.blockFormat()
    new = QTextBlockFormat(fmt)
    if in_table:
        new.setTopMargin(0)
        new.setBottomMargin(0)
        return new
    new.setLineHeight(LINE_SPACING, LH.LineDistanceHeight.value)
    level = fmt.intProperty(QTextFormat.Property.BlockQuoteLevel)
    if level:
        new.setLeftMargin(CITATION_INDENT * level)
        new.setRightMargin(0)
    if fmt.headingLevel():
        new.setTopMargin(10)
        new.setBottomMargin(2)
    if block.textList() is not None:
        new.setTopMargin(1)
        new.setBottomMargin(1)
    return new


def _character_changes(
    block: QTextBlock, style: Style, inline: QTextCharFormat, points: float
) -> list[tuple[int, int, bool, QTextCharFormat]]:
    title = block.blockFormat().headingLevel()
    changes: list[tuple[int, int, bool, QTextCharFormat]] = []
    iterator = block.begin()
    while not iterator.atEnd():
        fragment = iterator.fragment()
        current = fragment.charFormat()
        if current.fontFixedPitch() or "monospace" in (current.fontFamilies() or []):
            code = QTextCharFormat(inline)
            code.setFontWeight(current.fontWeight())
            code.setFontItalic(current.fontItalic())
            if current.isAnchor():
                code.setAnchor(True)
                code.setAnchorHref(current.anchorHref())
                code.setForeground(style.link)
            changes.append((fragment.position(), fragment.length(), True, code))
        elif current.isAnchor():
            link = QTextCharFormat()
            link.setForeground(style.link)
            changes.append((fragment.position(), fragment.length(), False, link))
        if title:
            large = QTextCharFormat()
            large.setFontPointSize(points + TITLE_INCREASE.get(title, MINOR_TITLE_INCREASE))
            large.setFontWeight(QFont.Weight.DemiBold)
            large.setProperty(QTextFormat.Property.FontSizeAdjustment, 0)
            changes.append((fragment.position(), fragment.length(), False, large))
        iterator += 1
    if block.text() == PLAIN_FAILED_MARK:
        error = QTextCharFormat()
        error.setForeground(style.error_color)
        changes.append((block.position(), block.length() - 1, False, error))
    return changes


def _polish_table(table: QTextTable, style: Style) -> None:
    fmt = table.format()
    fmt.setBorder(0)
    fmt.setBorderCollapse(True)
    fmt.setCellSpacing(0)
    fmt.setCellPadding(6)
    fmt.setTopMargin(4)
    fmt.setBottomMargin(8)
    fmt.setWidth(QTextLength(QTextLength.Type.VariableLength, 0))
    table.setFormat(fmt)
    border = QBrush(style.table_border)
    for row in range(table.rows()):
        for column in range(table.columns()):
            cell = table.cellAt(row, column)
            first = cell.firstCursorPosition().block()
            if first.length() == 1 and first.next().isValid() and first.next().position() < cell.lastPosition():
                _fixed_zero(QTextCursor(first))
            cell_format = cell.format().toTableCellFormat()
            cell_format.setTopBorder(1 if row == 0 else 0)
            cell_format.setBottomBorder(1)
            cell_format.setLeftBorder(0)
            cell_format.setRightBorder(0)
            cell_format.setTopBorderBrush(border)
            cell_format.setBottomBorderBrush(border)
            cell_format.setTopBorderStyle(QTextFrameFormat.BorderStyle.BorderStyle_Solid)
            cell_format.setBottomBorderStyle(QTextFrameFormat.BorderStyle.BorderStyle_Solid)
            cell_format.setLeftPadding(10)
            cell_format.setRightPadding(16)
            missing_part = _missing_upload(cell, style)
            if missing_part > 0:
                cell_format.setTopPadding(fmt.cellPadding() + missing_part)
            if row == 0:
                cell_format.setBackground(style.table_header_background)
            cell.setFormat(cell_format)
            if row == 0:
                head = cell.firstCursorPosition()
                head.setPosition(cell.lastCursorPosition().position(), QTextCursor.MoveMode.KeepAnchor)
                bold = QTextCharFormat()
                bold.setFontWeight(QFont.Weight.DemiBold)
                head.mergeCharFormat(bold)


def _missing_upload(cell: QTextTableCell, style: Style) -> float:
    block = cell.firstCursorPosition().block()
    end = cell.lastCursorPosition().position()
    while block.isValid() and block.length() == 1 and block.position() < end:
        block = block.next()
    upload = 0.0
    iterator = block.begin()
    while not iterator.atEnd():
        letter = iterator.fragment().charFormat().font().resolve(style.source)
        upload = max(upload, QFontMetricsF(letter).ascent())
        iterator += 1
    return QFontMetricsF(style.source).ascent() - upload if upload else 0.0


_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")

_CONTINUES = re.compile(
    r"""^(
        \s                  # sangrado: codigo, o lo que sigue dentro de un punto
      | [-*+]\s             # vineta
      | \d+[.)]\s           # numero de lista
      | \d+[.)]?\s*$        # un numero que aun puede ser de lista
      | >                   # cita
      | \|                  # tabla
    )""",
    re.VERBOSE,
)

NEXT_MINIMUM = 4

_WHITE = " \t\r"


def without_text(markdown: str) -> bool:
    return not markdown.strip(_WHITE + "\n")


def safe_boundary(text: str) -> int:
    fence: str | None = None
    last = 0
    position = 0
    lines = text.split("\n")
    for number, line in enumerate(lines):
        mark = _FENCE.match(line)
        if mark is not None:
            symbols = mark.group(1)
            rest = line[mark.end() :]
            if fence is None:
                if symbols[0] != "`" or "`" not in rest:
                    fence = symbols
            elif symbols[0] == fence[0] and len(symbols) >= len(fence) and not rest.strip(_WHITE):
                fence = None
        position += len(line) + 1
        if fence is None and not line.strip(_WHITE) and number < len(lines) - 1:
            following = lines[number + 1]
            if len(following) >= NEXT_MINIMUM and not _CONTINUES.match(following):
                last = position
    return last
