import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from pygments.lexers import get_lexer_by_name
from pygments.styles import get_style_by_name
from pygments.token import Token
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QTextBlock,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
    QTextDocumentFragment,
    QTextFormat,
    QTextFragment,
    QTextFrame,
    QTextTable,
)

from proyecto_y.app import chat_document, highlighter, render
from proyecto_y.app.chat_document import (
    CITATION_INDENT,
    CODE_DECOR,
    HEADER_MARGIN,
    MARKDOWN,
    PROP_DECOR,
    PROP_LANGUAGE,
    USER_DECOR,
    USER_PADDING,
    Style,
    chunk,
    code_frame,
    code_text,
    insert,
    lone_header,
    markdown,
    message,
    polish,
    safe_boundary,
    style_exists,
)
from proyecto_y.app.highlighter import Highlighter, Response
from unit.app.chat_helpers import inherited
from unit.app.highlighting_helpers import (
    SLOW_MARKING,
    FakeHighlighter,
    asterisk_and_dots,
    chain_of_inverted_bars,
    false_order,
    heredoc_unclosed,
    highlighters,
)
from unit.app.process_helpers import descendants, wait_dead_people


@pytest.fixture(autouse=True)
def _application(qapp: object) -> None:
    pass


def _style(**changes: object) -> Style:
    source = QFont("Segoe UI")
    source.setPointSizeF(10.5)
    values: dict[str, object] = {
        "source": source,
        "dimmed": QColor("#5f6873"),
        "link": QColor("#2f6bdc"),
        "inline_code_background": QColor("#eff1f4"),
        "table_border": QColor("#dde1e6"),
        "table_header_background": QColor("#f6f8fa"),
        "error_color": QColor("#cf222e"),
        "code_fonts": ("Cascadia Mono", "Consolas"),
        "highlighting": "default",
    }
    values.update(changes)
    return Style(**values)  # type: ignore[arg-type]


ASSISTANT = ("Asistente", "local · 10:02")
YOUR = ("Tú", "10:02")
POINTS = 10.5
TARGET_POINTS = POINTS - 1.5


def _load(document: QTextDocument, *messages: tuple[tuple[str, str], str, str, bool]) -> None:
    cursor = QTextCursor(document)
    for header, meta, body, user in messages:
        insert(cursor, message(header, meta, body, _style(), user=user))


def _loaded(*messages: tuple[tuple[str, str], str, str, bool]) -> QTextDocument:
    document = QTextDocument()
    _load(document, *messages)
    return document


def _blocks(document: QTextDocument) -> list[QTextBlock]:
    blocks, block = [], document.begin()
    while block.isValid():
        blocks.append(block)
        block = block.next()
    return blocks


def _fragments(document: QTextDocument) -> Iterator[QTextFragment]:
    for block in _blocks(document):
        iterator = block.begin()
        while not iterator.atEnd():
            yield iterator.fragment()
            iterator += 1


def _format_in(document: QTextDocument, position: int) -> QTextCharFormat:
    cursor = QTextCursor(document)
    cursor.setPosition(position + 1)
    return cursor.charFormat()


def _where(document: QTextDocument, needle: str) -> int:
    found = document.find(needle)
    assert not found.isNull(), needle
    return found.selectionStart()


def _format_of(document: QTextDocument, needle: str) -> QTextCharFormat:
    return _format_in(document, _where(document, needle))


def _frames(document: QTextDocument) -> list[QTextFrame]:
    return list(document.rootFrame().childFrames())


def _code_frame(document: QTextDocument) -> QTextFrame:
    frames = [m for m in _frames(document) if m.frameFormat().intProperty(PROP_DECOR) == CODE_DECOR]
    assert len(frames) == 1
    return frames[0]


def _no_color(fmt: QTextCharFormat) -> bool:
    return fmt.foreground().style() == Qt.BrushStyle.NoBrush


def test_header_is_first_block() -> None:
    document = _loaded((ASSISTANT, "", "hola", False))
    first = document.begin()
    assert first.text() == "Asistente · local · 10:02"
    assert first.blockFormat().topMargin() == HEADER_MARGIN
    iterator = first.begin()
    who = iterator.fragment()
    assert who.text() == "Asistente"
    assert who.charFormat().fontWeight() == QFont.Weight.DemiBold
    iterator += 1
    detail = iterator.fragment()
    assert detail.text() == " · local · 10:02"
    assert detail.charFormat().fontWeight() != QFont.Weight.DemiBold
    for fragment in (who, detail):
        fmt = fragment.charFormat()
        assert fmt.foreground().color() == QColor("#5f6873")
        assert fmt.fontPointSize() == TARGET_POINTS


def _is_title(block: QTextBlock) -> bool:
    return block.blockFormat().headingLevel() == 2


def _is_list(block: QTextBlock) -> bool:
    return block.textList() is not None


def _code_format(block: QTextBlock) -> bool:
    fmt = block.blockFormat()
    return (
        fmt.lineHeightType() == chat_document.LH.ProportionalHeight.value
        and fmt.lineHeight() == 125
        and not fmt.nonBreakableLines()
    )


def _in_code_frame(block: QTextBlock) -> bool:
    frame = QTextCursor(block).currentFrame()
    return frame.frameFormat().intProperty(PROP_DECOR) == CODE_DECOR and _code_format(block)


def _is_citation(block: QTextBlock) -> bool:
    return block.blockFormat().intProperty(QTextFormat.Property.BlockQuoteLevel) == 1


def _is_table(block: QTextBlock) -> bool:
    return isinstance(QTextCursor(block).currentTable(), QTextTable)


def _in_user_frame(block: QTextBlock) -> bool:
    frame: QTextFrame | None = QTextCursor(block).currentFrame()
    while frame is not None:
        if frame.frameFormat().intProperty(PROP_DECOR) == USER_DECOR:
            return True
        frame = frame.parentFrame()
    return False


@pytest.mark.parametrize("user", [False, True], ids=["asistente", "usuario"])
@pytest.mark.parametrize(
    ("body", "check"),
    [
        ("## Título\n\ntexto", _is_title),
        ("- uno\n- dos", _is_list),
        ("```python\nx = 1\n```", _in_code_frame),
        ("> cita", _is_citation),
        ("| a | b |\n|---|---|\n| 1 | 2 |", _is_table),
    ],
    ids=["titulo", "lista", "codigo", "cita", "tabla"],
)
def test_the_first_block_of_the_message_keeps_its_format(
    body: str, check: Callable[[QTextBlock], bool], user: bool
) -> None:
    document = _loaded((YOUR if user else ASSISTANT, "", body, user))
    first, second, *rest = _blocks(document)
    assert first.text() == ("Tú · 10:02" if user else "Asistente · local · 10:02")
    if not user:
        assert check(second)
        return
    assert _in_user_frame(second)
    assert check(next(b for b in (second, *rest) if b.length() > 1))


@pytest.mark.parametrize(
    "body",
    [
        "texto\n\n- uno\n- dos",
        "texto\n\n> cita",
        "texto\n\n```python\nx = 1\n```",
        "texto\n\n## Título",
        "texto\n\n> ```python\n> x = 1\n> ```",
    ],
    ids=["lista", "cita", "codigo", "titulo", "codigo-en-cita"],
)
def test_no_block_inherits_previous_message_format(body: str) -> None:
    document = _loaded((ASSISTANT, "", body, False), (YOUR, "", "hola", True), (ASSISTANT, "", "adiós", False))
    nexts = [block for block in _blocks(document)[1:] if block.text().startswith(("Tú", "hola", "Asistente", "adiós"))]
    assert len(nexts) == 4
    assert not [block.text() for block in nexts if inherited(block)]


def test_no_ghost_lines_between_messages() -> None:
    document = _loaded((YOUR, "", "pregunta", True), (ASSISTANT, "", "respuesta", False))
    assert document.toPlainText() == "Tú · 10:02\npregunta\nAsistente · local · 10:02\nrespuesta"


def test_the_header_goes_immediately_after_a_code_block() -> None:
    document = _loaded((ASSISTANT, "", "```python\nx = 1\n```", False), (ASSISTANT, "", "otra", False))
    assert document.toPlainText() == ("Asistente · local · 10:02\nx = 1\nAsistente · local · 10:02\notra")


def test_only_the_empty_space_behind_a_frame_is_reused() -> None:
    document = QTextDocument()
    cursor = QTextCursor(document)
    cursor.insertText("antes")
    cursor.insertBlock(QTextBlockFormat(), QTextCharFormat())
    before = document.blockCount()
    temporary_path = message(ASSISTANT, "", "hola", _style(), user=False)
    brought_back = temporary_path.blockCount()

    insert(QTextCursor(document), temporary_path)

    assert document.blockCount() == before + brought_back
    assert document.toPlainText() == "antes\n\nAsistente · local · 10:02\nhola"


def test_the_user_turn_goes_in_a_frame_with_its_decorations() -> None:
    document = _loaded((YOUR, "", "hola", True))
    frames = _frames(document)
    assert len(frames) == 1
    frame = frames[0]
    fmt = frame.frameFormat()
    assert fmt.intProperty(PROP_DECOR) == USER_DECOR
    assert fmt.padding() == USER_PADDING
    assert fmt.border() == 0
    header, body = _blocks(document)[:2]
    assert header.text() == "Tú · 10:02"
    assert QTextCursor(header).currentFrame() == document.rootFrame()
    assert body.text() == "hola"
    assert QTextCursor(body).currentFrame() == frame
    behind = document.lastBlock()
    assert QTextCursor(behind).currentFrame() == document.rootFrame()
    assert behind.blockFormat().lineHeightType() == QTextBlockFormat.LineHeightTypes.FixedHeight.value
    assert behind.blockFormat().lineHeight() == 0


def test_the_turn_data_line_is_attenuated_under_the_header() -> None:
    document = _loaded((ASSISTANT, "[▸ 💭 Pensó 3 s](plegar:0)", "la respuesta", False))
    header, line, body = _blocks(document)[:3]
    assert header.text() == "Asistente · local · 10:02"
    assert line.text() == "▸ 💭 Pensó 3 s"
    fmt = line.begin().fragment().charFormat()
    assert fmt.anchorHref() == "plegar:0"
    assert fmt.foreground().color() == QColor("#5f6873")
    assert fmt.fontPointSize() == TARGET_POINTS
    assert body.text() == "la respuesta"


CODE = "```python\na = 1\nb = 2\n```"


def test_code_block_goes_in_a_frame_with_its_language() -> None:
    document = _loaded((ASSISTANT, "", CODE, False))
    frame = _code_frame(document)
    fmt = frame.frameFormat()
    assert fmt.intProperty(PROP_DECOR) == CODE_DECOR
    assert fmt.stringProperty(PROP_LANGUAGE) == "python"
    inside = [b for b in _blocks(document) if QTextCursor(b).currentFrame() == frame]
    assert [b.text() for b in inside] == ["a = 1", "b = 2"]
    for block in inside:
        assert _code_format(block)
        assert block.begin().fragment().charFormat().fontFamilies() == [
            "Cascadia Mono",
            "Consolas",
        ]
    assert code_text(frame) == "a = 1\nb = 2"
    in_the_code = QTextCursor(document)
    in_the_code.setPosition(_where(document, "b = 2"))
    assert code_frame(in_the_code) == frame
    assert code_frame(QTextCursor(document.begin())) is None


def _color_of(card_name: object) -> QColor:
    rule = get_style_by_name("default").style_for_token(card_name)
    return QColor(f"#{rule['color']}")


def test_with_language_code_highlighted_with_pygments() -> None:
    document = _loaded((ASSISTANT, "", "```python\ndef f(x):\n    return x\n```", False))
    fmt = _format_of(document, "def")
    assert fmt.foreground().color() == _color_of(Token.Keyword)
    assert code_text(_code_frame(document)) == "def f(x):\n    return x"


def test_highlighting_counts_utf_16_positions() -> None:
    document = _loaded((ASSISTANT, "", "```python\ns = '😀'  # comentario\nx = 1\n```", False))
    comment = get_style_by_name("default").style_for_token(Token.Comment.Single)
    beginning = _where(document, "# comentario")
    for position in range(beginning, beginning + len("# comentario")):
        fmt = _format_in(document, position)
        assert fmt.foreground().color() == QColor(f"#{comment['color']}"), position
        assert fmt.fontItalic() is bool(comment["italic"]), position
    in_front = _format_in(document, beginning - 1)
    assert in_front.foreground().color() != QColor(f"#{comment['color']}")
    assert not in_front.fontItalic()


@pytest.mark.parametrize(
    ("body", "text"),
    [
        ("```python\n\ndef f():\n    pass\n```", "def f():\n    pass"),
        ("```python\ndef f():\n    pass\n\n```", "def f():\n    pass\n"),
    ],
    ids=["delante", "detras"],
)
def test_a_code_with_a_blank_line_at_one_end_is_highlighted_equally(body: str, text: str) -> None:
    document = _loaded((ASSISTANT, "", body, False))
    assert code_text(_code_frame(document)) == text
    assert _format_of(document, "def").foreground().color() == _color_of(Token.Keyword)


@pytest.mark.parametrize("fence", ["```noexiste", "```"], ids=["desconocido", "sin-lenguaje"])
def test_without_known_language_code_goes_without_colors(fence: str) -> None:
    document = _loaded((ASSISTANT, "", f"{fence}\nx = 1 + 2\n```", False))
    frame = _code_frame(document)
    assert code_text(frame) == "x = 1 + 2"
    for position in range(frame.firstPosition(), frame.lastPosition()):
        assert _no_color(_format_in(document, position)), position


def test_without_highlighting_code_stays_colorless() -> None:
    temporary_path = message(
        ASSISTANT,
        "",
        "```python\ndef f(x):\n    return x\n```",
        _style(),
        user=False,
        highlight=False,
    )
    frame = _code_frame(temporary_path)
    for position in range(frame.firstPosition(), frame.lastPosition()):
        assert _no_color(_format_in(temporary_path, position)), position


CODE_WITH_EMOJI = "```python\ns = '😀'\n```"


@pytest.mark.parametrize(("limit", "highlighting"), [(8, True), (7, False)], ids=["justo", "uno-mas"])
def test_beyond_the_limit_code_exits_without_colors(
    monkeypatch: pytest.MonkeyPatch, limit: int, highlighting: bool
) -> None:
    monkeypatch.setattr(chat_document, "MAX_HIGHLIGHT", limit)
    document = _loaded((ASSISTANT, "", CODE_WITH_EMOJI, False))
    frame = _code_frame(document)
    assert code_text(frame) == "s = '😀'"
    colors = [
        not _no_color(_format_in(document, position)) for position in range(frame.firstPosition(), frame.lastPosition())
    ]
    assert any(colors) is highlighting


def test_highlighting_limit_is_about_16_kb() -> None:
    assert chat_document.MAX_HIGHLIGHT == 16 * 1024


def test_the_temporary_document_does_not_save_undo() -> None:
    temporary_path = message(ASSISTANT, "", "## T\n\n```python\ndef f(): pass\n```", _style(), user=True)
    assert not temporary_path.isUndoRedoEnabled()
    assert temporary_path.availableUndoSteps() == 0


def _codes(document: QTextDocument) -> list[tuple[str, str]]:
    return [
        (frame.frameFormat().stringProperty(PROP_LANGUAGE), code_text(frame))
        for frame in _frames(document)
        if frame.frameFormat().intProperty(PROP_DECOR) == CODE_DECOR
    ]


def test_two_following_fences_of_different_language_go_in_two_frames() -> None:
    document = _loaded((ASSISTANT, "", "```python\na = 1\n```\n```bash\necho hola\n```", False))
    assert _codes(document) == [("python", "a = 1"), ("bash", "echo hola")]
    echo = next(iter(get_lexer_by_name("bash").get_tokens("echo hola")))[0]
    assert _format_of(document, "echo").foreground().color() == _color_of(echo)


def test_a_fence_without_language_does_not_remove_colors_from_the_next() -> None:
    document = _loaded((ASSISTANT, "", "```\nx\n```\n```python\ndef f(): pass\n```", False))
    assert _codes(document) == [("", "x"), ("python", "def f(): pass")]
    assert _format_of(document, "def").foreground().color() == _color_of(Token.Keyword)


@pytest.mark.parametrize(
    "body",
    [
        "```python\na = 1\n```\n~~~python\nb = 2\n~~~",
        "> ```python\n> a = 1\n> ```\n```python\nb = 2\n```",
        "- uno\n\n  ```python\n  a = 1\n  ```\n```python\nb = 2\n```",
    ],
    ids=["otra-valla", "otra-cita", "otra-sangria-de-lista"],
)
def test_the_same_language_in_another_fence_or_in_another_place_also_cuts(body: str) -> None:
    document = _loaded((ASSISTANT, "", body, False))
    assert _codes(document) == [("python", "a = 1"), ("python", "b = 2")]


def test_two_following_fences_of_same_language_stay_in_one_frame() -> None:
    document = _loaded((ASSISTANT, "", "```python\na = 1\n```\n```python\nb = 2\n```", False))
    assert _codes(document) == [("python", "a = 1\nb = 2")]


def test_an_indented_block_goes_in_a_code_frame() -> None:
    document = _loaded((ASSISTANT, "", "texto\n\n    x = 1\n\n    y = 2\n\nfin", False))
    assert _codes(document) == [("", "x = 1\n\ny = 2")]
    for text in ("texto", "fin"):
        block = document.findBlock(_where(document, text))
        assert QTextCursor(block).currentFrame() == document.rootFrame(), text


def test_paragraph_of_only_inline_code_gets_no_frame() -> None:
    document = _loaded((ASSISTANT, "", "`npm install`", False))
    assert _codes(document) == []
    assert _format_of(document, "npm install").background().color() == QColor("#eff1f4")


@pytest.mark.parametrize("body", ["- uno\n\n  sigue\n\n- dos", "- uno\n\n    sigue"], ids=["dos", "cuatro"])
def test_the_continuation_of_a_list_point_does_not_go_in_a_frame(body: str) -> None:
    document = _loaded((ASSISTANT, "", body, False))
    assert _codes(document) == []
    assert "sigue" in document.toPlainText()


@pytest.mark.parametrize(("prefix", "level"), [("> ", 1), (">> ", 2)], ids=["uno", "dos"])
def test_code_inside_citation_keeps_its_level(prefix: str, level: int) -> None:
    body = "\n".join(f"{prefix}{line}" for line in ("antes", "", "```python", "x = 1", "```", "", "despues"))
    document = _loaded((ASSISTANT, "", body, False))
    frame = _code_frame(document)
    assert code_text(frame) == "x = 1"
    assert frame.frameFormat().leftMargin() == CITATION_INDENT * level
    code = document.findBlock(_where(document, "x = 1")).blockFormat()
    assert code.intProperty(QTextFormat.Property.BlockQuoteLevel) == level
    assert not code.nonBreakableLines()
    assert code.lineHeight() == 125
    for text in ("antes", "despues"):
        fmt = document.findBlock(_where(document, text)).blockFormat()
        assert fmt.intProperty(QTextFormat.Property.BlockQuoteLevel) == level, text
        assert fmt.leftMargin() == CITATION_INDENT * level, text


@pytest.mark.parametrize(
    ("body", "margin"),
    [
        ("1. Instala:\n\n   ```bash\n   pip install x\n   ```", 40),
        ("- uno\n  - dos\n\n    ```bash\n    pip install x\n    ```", 80),
        ("> - uno\n>\n>   ```bash\n>   pip install x\n>   ```", 60),
        ("```bash\npip install x\n```", 0),
    ],
    ids=["punto", "punto-anidado", "cita-con-lista", "fuera"],
)
def test_list_item_code_goes_below_its_text(body: str, margin: int) -> None:
    document = _loaded((ASSISTANT, "", body, False))
    frame = _code_frame(document)
    assert code_text(frame) == "pip install x"
    assert frame.frameFormat().leftMargin() == margin
    code = document.findBlock(_where(document, "pip install x")).blockFormat()
    assert code.indent() == 0
    assert code.leftMargin() == 0


DANGEROUS = (
    '```html\n<script>alert(1)</script><img src=x><a href="file:///c:/x">y</a>\n```\n\n'
    'texto <img src=x onerror=1> y [ok](https://ejemplo.org) y <a href="toggle:0">no</a>'
)


def _anchors(document: QTextDocument) -> list[str]:
    return [
        fragment.charFormat().anchorHref() for fragment in _fragments(document) if fragment.charFormat().anchorHref()
    ]


def _images(document: QTextDocument) -> list[QTextFragment]:
    return [f for f in _fragments(document) if f.charFormat().isImageFormat()]


def test_message_html_outputs_literally() -> None:
    document = _loaded((ASSISTANT, "", DANGEROUS, False))
    text = document.toPlainText()
    assert "<script>alert(1)</script>" in text
    assert "<img src=x>" in text
    assert '<a href="file:///c:/x">y</a>' in text
    assert "<img src=x onerror=1>" in text
    assert '<a href="toggle:0">no</a>' in text
    assert not _images(document)
    assert _anchors(document) == ["https://ejemplo.org"]


def test_inline_code_has_background_and_machine_font() -> None:
    document = _loaded((ASSISTANT, "", "usa `x` aquí", False))
    fmt = _format_of(document, "x aquí")
    assert fmt.background().color() == QColor("#eff1f4")
    assert fmt.fontFixedPitch()
    assert fmt.fontPointSize() == POINTS - 1


def test_links_take_the_theme_color() -> None:
    document = _loaded((ASSISTANT, "", "mira [ok](https://ejemplo.org) ya", False))
    fmt = _format_of(document, "ok")
    assert fmt.anchorHref() == "https://ejemplo.org"
    assert fmt.foreground().color() == QColor("#2f6bdc")


def test_citations_bleed_by_level() -> None:
    document = _loaded((ASSISTANT, "", "> uno\n>\n>> dos", False))
    by_text = {b.text(): b.blockFormat() for b in _blocks(document)}
    assert by_text["uno"].leftMargin() == CITATION_INDENT
    assert by_text["dos"].leftMargin() == 2 * CITATION_INDENT


def test_tables_go_without_grid_with_row_line_and_header_with_background() -> None:
    document = _loaded((ASSISTANT, "", "| a | b |\n|---|---|\n| 1 | 2 |", False))
    tables = [m for m in _frames(document) if isinstance(m, QTextTable)]
    assert len(tables) == 1
    table = tables[0]
    fmt = table.format()
    assert fmt.border() == 0
    assert fmt.cellSpacing() == 0
    for row in range(table.rows()):
        for column in range(table.columns()):
            cell = table.cellAt(row, column)
            cell_format = cell.format().toTableCellFormat()
            assert cell_format.bottomBorder() == 1
            assert cell_format.bottomBorderBrush().color() == QColor("#dde1e6")
            assert cell_format.leftBorder() == 0
            assert cell_format.rightBorder() == 0
            if row == 0:
                assert cell_format.background().color() == QColor("#f6f8fa")
    for text in ("a", "b"):
        cell = table.cellAt(0, 0 if text == "a" else 1)
        beginning = cell.firstCursorPosition().position()
        end = cell.lastCursorPosition().position()
        position = document.toPlainText().index(text, beginning, end)
        assert _format_in(document, position).fontWeight() == QFont.Weight.DemiBold


def _table_laid_out(document: QTextDocument) -> Callable[[int, int], float]:
    document.setTextWidth(700)
    (table,) = [m for m in document.rootFrame().childFrames() if isinstance(m, QTextTable)]

    def base(row: int, column: int) -> float:
        cell = table.cellAt(row, column)
        block = cell.firstCursorPosition().block()
        while block.length() == 1 and block.position() < cell.lastPosition():
            block = block.next()
        rectangle = document.documentLayout().blockBoundingRect(block)
        line = block.layout().lineAt(0)
        return rectangle.top() + line.y() + line.ascent()

    return base


def test_in_a_row_inline_code_goes_in_the_base_line_of_other_cells() -> None:
    table_md = "| `clave` | Coste |\n|---|---|\n| `sorted()` | O(n log n) |\n| ver `x()` | texto |\n| texto | O(n) |"
    base = _table_laid_out(markdown(table_md, _style(), highlight=False))

    def height(row: int) -> float:
        return base(row + 1, 1) - base(row, 1)

    for row in range(4):
        assert base(row, 0) == pytest.approx(base(row, 1), abs=0.5), row
    assert height(0) == pytest.approx(height(2), abs=0.5)
    assert height(1) == pytest.approx(height(2), abs=0.5)


def test_with_an_empty_prefix_the_code_cell_also_collapses() -> None:
    style = _style()
    document = QTextDocument()
    document.setDefaultFont(style.source)
    document.setMarkdown("| `clave` | Coste |\n|---|---|\n| a | b |", MARKDOWN)
    (table,) = [m for m in document.rootFrame().childFrames() if isinstance(m, QTextTable)]
    table.cellAt(0, 0).firstCursorPosition().insertBlock()
    first = table.cellAt(0, 0).firstCursorPosition().block()
    assert first.length() == 1
    assert first.next().text() == "clave"

    polish(document, style, highlight=False)

    base = _table_laid_out(document)
    assert base(0, 0) == pytest.approx(base(0, 1), abs=0.5)


@pytest.mark.parametrize(
    ("body", "user"),
    [
        ("hola", True),
        ("```python\nx = 1\n```", False),
        ("| a |\n|---|\n| 1 |", False),
    ],
    ids=["usuario", "codigo", "tabla"],
)
def test_the_frame_that_ends_a_message_carries_separation(body: str, user: bool) -> None:
    temporary_path = message(YOUR if user else ASSISTANT, "", body, _style(), user=user)
    (frame,) = _frames(temporary_path)
    below = frame.format().bottomMargin() if isinstance(frame, QTextTable) else None
    below = frame.frameFormat().bottomMargin() if below is None else below
    assert below == chat_document.TURNS_SEPARATION


def test_a_frame_that_does_not_end_the_message_keeps_its_margin() -> None:
    temporary_path = message(ASSISTANT, "", "```python\nx = 1\n```\n\nfin", _style(), user=False)
    assert _code_frame(temporary_path).frameFormat().bottomMargin() == 6


def test_failed_turn_mark_is_in_error_color() -> None:
    document = _loaded((ASSISTANT, "", f"a medias\n\n{render.FAILED_MARK}", False))
    flat = chat_document.PLAIN_FAILED_MARK
    assert _format_of(document, flat).foreground().color() == QColor("#cf222e")
    assert _no_color(_format_of(document, "a medias"))


def test_a_dampened_message_renders_the_dampened_body_and_leaves_the_header() -> None:
    normal = message(ASSISTANT, "", "hola", _style(), user=False)
    dimmed = message(ASSISTANT, "", "hola", _style(), user=False, dimmed=True)
    assert _format_of(dimmed, "hola").foreground().color() == QColor("#5f6873")
    assert _no_color(_format_of(normal, "hola"))
    for position in range(len("Asistente · local · 10:02")):
        assert _format_in(dimmed, position) == _format_in(normal, position)


def test_header_alone_and_chunk() -> None:
    assert lone_header(ASSISTANT, _style()).toPlainText() == "Asistente · local · 10:02"
    temporary_path = chunk("## T", _style())
    first, second = _blocks(temporary_path)[:2]
    assert first.length() == 1
    assert second.text() == "T"
    assert second.blockFormat().headingLevel() == 2


def test_exists_style_looks_at_pygments_once_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pygments.styles

    original = pygments.styles.get_all_styles
    calls: list[int] = []

    def spy() -> Iterator[str]:
        calls.append(1)
        return original()  # type: ignore[no-any-return]

    chat_document._styles.cache_clear()
    monkeypatch.setattr(pygments.styles, "get_all_styles", spy)
    try:
        for name in ("default", "github-dark", "bw"):
            assert style_exists(name)
        assert not style_exists("noexiste")
        assert len(calls) == 1
    finally:
        chat_document._styles.cache_clear()


IMAGE_FROM_NETWORK = "hola ![x](file://host/rec/y.png) adios"


def test_a_network_image_returns_as_its_text() -> None:
    temporary_path = markdown(IMAGE_FROM_NETWORK, _style(), highlight=True)
    assert not _images(temporary_path)
    assert temporary_path.toPlainText() == IMAGE_FROM_NETWORK


@pytest.mark.parametrize(
    "address",
    ["//host/r/y.png", "http://ejemplo.org/y.png", "y.png", "C:/x/y.png"],
    ids=["red", "remota", "relativa", "absoluta"],
)
@pytest.mark.parametrize(
    "wrapper",
    ["{}", "| a |\n|---|\n| {} |", "> {}", "- {}"],
    ids=["parrafo", "tabla", "cita", "lista"],
)
def test_no_image_stays_as_image(address: str, wrapper: str) -> None:
    image = f"![x]({address})"
    temporary_path = markdown(wrapper.format(image), _style(), highlight=True)
    assert not _images(temporary_path)
    assert image in temporary_path.toPlainText()


@pytest.mark.parametrize(
    "text",
    ["![a](x.png)![b](x.png)", "![a](x.png)![a](x.png)"],
    ids=["distintas", "iguales"],
)
def test_two_consecutive_images_with_same_direction_are_two(text: str) -> None:
    temporary_path = markdown(text, _style(), highlight=True)
    assert not _images(temporary_path)
    assert temporary_path.toPlainText() == text


def test_an_image_emphasizing_alternative_starts_as_part() -> None:
    temporary_path = markdown('![alt con *nada*](//host/r/y.png "t")', _style(), highlight=True)
    assert not _images(temporary_path)
    assert temporary_path.toPlainText() == "![alt con ](//host/r/y.png)![nada](//host/r/y.png)"


def test_two_images_in_one_paragraph_print_whole_and_in_order() -> None:
    text = "![a](//h/1.png) y ![b](//h/2.png)"
    temporary_path = markdown(text, _style(), highlight=True)
    assert not _images(temporary_path)
    assert temporary_path.toPlainText() == text


def test_an_image_with_empty_alternative_does_not_remain_as_image() -> None:
    temporary_path = markdown("![](file://host/rec/y.png)", _style(), highlight=True)
    assert not _images(temporary_path)


@pytest.mark.parametrize("path_taken", ["usuario", "asistente", "trozo"])
def test_by_the_three_paths_image_exits_as_text(path_taken: str) -> None:
    if path_taken == "usuario":
        temporary_path = message(YOUR, "", IMAGE_FROM_NETWORK, _style(), user=True)
    elif path_taken == "asistente":
        temporary_path = message(ASSISTANT, "", IMAGE_FROM_NETWORK, _style(), user=False)
    else:
        temporary_path = chunk(IMAGE_FROM_NETWORK, _style())
    assert not _images(temporary_path)
    assert IMAGE_FROM_NETWORK in temporary_path.toPlainText()


class _Spy(QTextDocument):
    def __init__(self, requested_items: list[str]) -> None:
        super().__init__()
        self._requested_items = requested_items

    def loadResource(self, kind: int, name: QUrl | str, /) -> object:
        self._requested_items.append(name.toString() if isinstance(name, QUrl) else name)
        return QImage()


def test_layout_message_does_not_request_any_image(monkeypatch: pytest.MonkeyPatch) -> None:
    requested_items: list[str] = []

    def spy(style: Style) -> QTextDocument:
        temporary_path = _Spy(requested_items)
        temporary_path.setDefaultFont(style.source)
        return temporary_path

    monkeypatch.setattr(chat_document, "_new", spy)
    temporary_path = message(ASSISTANT, "", IMAGE_FROM_NETWORK, _style(), user=False)
    assert isinstance(temporary_path, _Spy)

    temporary_path.size()

    assert requested_items == []


CUTS = [
    ("", 0, "vacio"),
    ("hola", 0, "sin-salto"),
    ("uno\n\n", 0, "nada-detras"),
    ("uno\n\ndosx", 5, "corta"),
    ("uno\n  \ndosx", 7, "blanca-con-espacios"),
    ("uno\n\t\ndosx", 6, "blanca-con-tabulador"),
    ("uno\r\n\r\ndosx", 7, "blanca-con-crlf"),
    ("Texto uno\n\u00a0\nsigue el párrafo", 0, "espacio-duro-no-es-blanca"),
    ("Texto uno\n\u3000\nsigue el párrafo", 0, "espacio-ideografico-no-es-blanca"),
    ("uno\n\ndos", 0, "siguiente-corta"),
    ("1. a\n\n2. bb", 0, "numerada"),
    ("1) a\n\n2) bb", 0, "numerada-parentesis"),
    ("99. a\n\n100. b", 0, "numerada-de-tres-cifras"),
    ("1. a\n\n2.\tbb", 0, "numerada-tabulador"),
    ("texto\n\n2024", 0, "numero-que-aun-puede-ser-lista"),
    ("texto\n\n2024 fue", 7, "numero-que-ya-no"),
    ("- a\n\n- bb", 0, "guion"),
    ("* a\n\n* bb", 0, "asterisco"),
    ("+ a\n\n+ bb", 0, "mas"),
    ("- a\n\n-\tbb", 0, "guion-tabulador"),
    ("texto\n\n*énfasis* aquí", 7, "enfasis-no-es-vineta"),
    ("> a\n\n> bb", 0, "cita"),
    ("| a |\n\n| bb |", 0, "tabla"),
    ("texto\n\n    sangrado", 0, "sangrado"),
    ("texto\n\n\tsangrado", 0, "sangrado-tabulador"),
    ("```\ncodigo\n\nmas codigo\n```", 0, "dentro-de-la-valla"),
    ("   ```\nx\n\ncodigo", 0, "valla-con-tres-espacios"),
    ("~~~a`b\nx\n\ncodigo", 0, "valla-de-virgulillas-con-comilla"),
    ("```\nx\n```\n\nfin del", 11, "tras-la-valla"),
    ("~~~\nx\n~~~\n\nfin del", 11, "tras-la-valla-de-virgulillas"),
    ("```\nx\n````\n\nfin del", 12, "la-cierra-una-mas-larga"),
    ("```\nx\n```  \n\nfin del", 13, "la-cierra-con-espacios-detras"),
    ("```\nx\n  ```\n\nfin del", 13, "la-cierra-sangrada"),
    ("~~~\nx\n```\n\nfin del", 0, "no-la-cierra-otro-caracter"),
    ("````\nx\n```\n\nfin del", 0, "no-la-cierra-una-mas-corta"),
    ("```\nx\n```python\n\nfin del", 0, "no-la-cierra-una-con-texto"),
    ("```\nx\n```\u00a0\n\nfin del", 0, "no-la-cierra-una-con-espacio-duro"),
    ("``\nx\n\ncodigo", 6, "dos-comillas"),
    ("texto\n\n    ```\n\nfin del", 16, "cuatro-espacios"),
    ("```a`b\n```\n\ncodigo largo", 0, "comilla-en-la-informacion"),
    ("a\n\nbbbb\n\ncccc", 9, "el-ultimo"),
]


@pytest.mark.parametrize(
    ("text", "expected"),
    [(text, expected) for text, expected, _id in CUTS],
    ids=[ident for _text, _expected, ident in CUTS],
)
def test_safe_boundary(text: str, expected: int) -> None:
    assert safe_boundary(text) == expected


def _in_chunks(*chunks: str) -> QTextDocument:
    document = QTextDocument()
    cursor = QTextCursor(document)
    for text in chunks:
        cursor.insertFragment(QTextDocumentFragment(chunk(text, _style())))
    return document


def test_the_frozen_is_read_same_as_in_the_full_message() -> None:
    text = "## Título\n\n1. a\n\n2. b\n\n```python\nx = 1\n\ny = 2\n```\n\n> cita\n\nfin del texto"
    cut = safe_boundary(text)
    assert text[cut:] == "fin del texto"

    assert _in_chunks(text[:cut], text[cut:]).toHtml() == _in_chunks(text).toHtml()


OWN_SCHEMES = sorted(render.OWN_SCHEMES)


def _written_outside(schema: str) -> str:
    return f"mira [esto]({schema}:0), <{schema}:1>, [aquello][r] y [lo otro]({schema.upper()}:2)\n\n[r]: {schema}:3"


@pytest.mark.parametrize("user", [False, True], ids=["modelo", "usuario"])
@pytest.mark.parametrize("schema", OWN_SCHEMES)
def test_own_schema_written_by_model_or_user_remains_text(schema: str, user: bool) -> None:
    document = _loaded((YOUR if user else ASSISTANT, "", _written_outside(schema), user))

    assert _anchors(document) == []
    for text in ("esto", "aquello", "lo otro", f"{schema}:1"):
        fmt = _format_of(document, text)
        assert not fmt.isAnchor(), text
        assert _no_color(fmt), text


@pytest.mark.parametrize("href", ["https://ejemplo.org/x", "http://ejemplo.org/x", "mailto:a@b.c"])
def test_model_web_and_email_links_remain_as_before(href: str) -> None:
    document = _loaded((ASSISTANT, "", f"mira [esto]({href}) ya", False))

    assert _anchors(document) == [href]
    assert _format_of(document, "esto").foreground().color() == QColor("#2f6bdc")


OWN = (
    "⇗ Salió del equipo  [ver detalle](toggle:0)\n\n"
    "🧠 Recordado #14 · [deshacer](deshacer:recordar:14)\n\n"
    "— «a.pdf», p. 1  [abrir](abrir:3)"
)

FOREIGN = "y el modelo: [x](toggle:1), [y](plegar:1), [z](deshacer:olvidar:14) y [w](abrir:4)"


def test_application_links_keep_their_anchor() -> None:
    document = message(ASSISTANT, "", f"{OWN}\n\n{FOREIGN}", _style(), user=False, foreign=FOREIGN)

    assert _anchors(document) == ["toggle:0", "deshacer:recordar:14", "abrir:3"]
    assert "[x](toggle:1)" not in document.toPlainText()
    assert "y el modelo: x, y, z y w" in document.toPlainText()


def test_a_message_without_model_specific_text_preserves_app_texts() -> None:
    document = message(ASSISTANT, "", OWN, _style(), user=False, foreign="")

    assert _anchors(document) == ["toggle:0", "deshacer:recordar:14", "abrir:3"]


@pytest.mark.parametrize(
    ("citation", "behind"),
    [
        ("> la ronda: [pulsa](deshacer:olvidar:9)", ""),
        ("> la ronda: [pulsa]", "\n\n[pulsa]: deshacer:olvidar:9"),
        ("> | ver |\n> |---|\n> | [pulsa](deshacer:olvidar:9) |", ""),
        ("> ver | nota\n> --|--\n> [pulsa](deshacer:olvidar:9) | x", ""),
        ("> # Informe [pulsa](deshacer:olvidar:9)", ""),
        ("> Informe [pulsa](deshacer:olvidar:9)\n> ===", ""),
    ],
    ids=[
        "en-la-cita",
        "por-referencia-desde-el-texto",
        "tabla",
        "tabla-sin-barra",
        "titulo-atx",
        "titulo-setext",
    ],
)
def test_a_citation_within_the_app_is_foreign_text(citation: str, behind: str) -> None:
    foreign = f"la respuesta{behind}"
    document = message(
        ASSISTANT,
        "",
        f"{OWN}\n\n{citation}\n\n{foreign}",
        _style(),
        user=False,
        foreign=foreign,
    )

    assert _anchors(document) == ["toggle:0", "deshacer:recordar:14", "abrir:3"]


def test_a_model_list_pasted_to_the_app_list_remains_foreign() -> None:
    own_one = "[ver detalle](toggle:0)\n\n- uno\n- dos"
    foreign = "- [tres](toggle:1)"
    document = message(ASSISTANT, "", f"{own_one}\n\n{foreign}", _style(), user=False, foreign=foreign)

    assert _anchors(document) == ["toggle:0"]


def test_if_body_does_not_end_in_foreign_everything_is_foreign() -> None:
    document = message(ASSISTANT, "", f"{OWN}\n\notra cosa", _style(), user=False, foreign="no está")

    assert _anchors(document) == []


def test_a_chunk_of_the_streaming_does_not_leave_any_own_schema() -> None:
    temporary_path = chunk("[x](toggle:0), <plegar:0> y [web](https://ejemplo.org)", _style())

    assert _anchors(temporary_path) == ["https://ejemplo.org"]


IMAGE_IN_THE_TITLE = "<img src='file:///no-existe/grande.png'>"

TITLED = {
    "web": f'[pulsa](https://ejemplo.com "{IMAGE_IN_THE_TITLE}") ya',
    "esquema-propio": f'[pulsa](toggle:0 "{IMAGE_IN_THE_TITLE}") ya',
    "sin-esquema": f'[pulsa](sin-esquema "{IMAGE_IN_THE_TITLE}") ya',
    "por-referencia": f'[pulsa][r] ya\n\n[r]: https://ejemplo.com "{IMAGE_IN_THE_TITLE}"',
    "correo": f"[pulsa](mailto:a@b.c ({IMAGE_IN_THE_TITLE})) ya",
}


def _with_tooltip(document: QTextDocument) -> list[str]:
    return [
        fragment.text()
        for fragment in _fragments(document)
        if fragment.charFormat().hasProperty(QTextFormat.Property.TextToolTip)
    ]


@pytest.mark.parametrize("text", TITLED.values(), ids=TITLED.keys())
@pytest.mark.parametrize("user", [False, True], ids=["modelo", "usuario"])
def test_no_message_fragment_carries_tooltip(text: str, user: bool) -> None:
    document = _loaded((YOUR if user else ASSISTANT, "", f"mira {text}", user))

    assert "mira pulsa ya" in document.toPlainText()
    assert _with_tooltip(document) == []


@pytest.mark.parametrize("text", TITLED.values(), ids=TITLED.keys())
def test_neither_what_application_cites_nor_live_chunk_have_tooltip(text: str) -> None:
    foreign = f"y el modelo: {text}"
    cited = message(
        ASSISTANT,
        "",
        f"{OWN}\n\n> citado: {text}\n\n{foreign}",
        _style(),
        user=False,
        foreign=foreign,
    )
    live = chunk(f"en vivo: {text}", _style())

    assert _with_tooltip(cited) == []
    assert _with_tooltip(live) == []
    assert _anchors(cited)[:3] == ["toggle:0", "deshacer:recordar:14", "abrir:3"]


FOREIGN_NOT_ALLOWED = {
    "javascript": "javascript:alert(1)",
    "red": "file://evil/share/x",
    "fichero": "file:///C:/Windows/win.ini",
    "datos": "data:text/html,hola",
    "ftp": "ftp://ejemplo.org/x",
    "sin-esquema": "sin-esquema",
    "ruta-de-red": "//host/share/x",
    "vacio": "",
}


@pytest.mark.parametrize("href", FOREIGN_NOT_ALLOWED.values(), ids=FOREIGN_NOT_ALLOWED.keys())
@pytest.mark.parametrize("user", [False, True], ids=["modelo", "usuario"])
def test_an_unauthorized_link_with_a_disallowed_schema_remains_as_text(href: str, user: bool) -> None:
    document = _loaded((YOUR if user else ASSISTANT, "", f"mira [esto]({href}) y <{href or 'x'}> ya", user))

    assert _anchors(document) == []
    fmt = _format_of(document, "esto")
    assert not fmt.isAnchor()
    assert _no_color(fmt)


def test_inline_code_in_disallowed_link_loses_link_and_color() -> None:
    document = _loaded((ASSISTANT, "", "mira [`esto`](javascript:alert(1)) ya", False))

    assert _anchors(document) == []
    fmt = _format_of(document, "esto")
    assert not fmt.isAnchor()
    assert fmt.foreground().color() != QColor("#2f6bdc")


def test_in_app_schema_is_read_as_view_reads_it() -> None:
    own_one = f"[ver](TOGGLE:0)\n\n{OWN}"
    document = message(ASSISTANT, "", f"{own_one}\n\n{FOREIGN}", _style(), user=False, foreign=FOREIGN)

    assert _anchors(document) == ["TOGGLE:0", "toggle:0", "deshacer:recordar:14", "abrir:3"]


def test_an_unauthorized_link_in_the_app_also_remains_as_text() -> None:
    own_one = f"[raro](javascript:alert(1))\n\n{OWN}"
    document = message(ASSISTANT, "", f"{own_one}\n\n{FOREIGN}", _style(), user=False, foreign=FOREIGN)

    assert _anchors(document) == ["toggle:0", "deshacer:recordar:14", "abrir:3"]


@pytest.mark.parametrize(
    ("text", "past"),
    [
        (
            " ".join(f"![a{i}](x{i}.png)" for i in range(50)),
            lambda document: chat_document._no_images(document),
        ),
        (
            " ".join(f"[a{i}](toggle:{i})" for i in range(50)),
            lambda document: chat_document._no_foreign_schemes(document, 0),
        ),
        (
            " ".join(f"[a{i}](https://e.org/{i}) `c{i}`" for i in range(50)),
            lambda document: chat_document._polish_blocks(document, _style()),
        ),
    ],
    ids=["imagenes", "anclas", "pulido"],
)
def test_the_sanitized_and_the_polished_finish_their_changes_once_only(
    text: str, past: Callable[[QTextDocument], None]
) -> None:
    document = chat_document._new(_style())
    document.setMarkdown(text, MARKDOWN)
    finished: list[None] = []
    document.contentsChanged.connect(lambda: finished.append(None))

    past(document)

    assert len(finished) == 1


@pytest.mark.parametrize(
    "one",
    ["![a{i}](x{i}.png)", "[a{i}](toggle:{i})", "[a{i}](https://e.org/{i})", "`a{i}`"],
    ids=["imagenes", "anclas-propias", "enlaces-web", "codigo-en-linea"],
)
def test_twenty_thousand_images_or_anchors_in_a_paragraph_do_not_hang(one: str) -> None:
    text = " ".join(one.format(i=i) for i in range(20_000))

    begun = time.perf_counter()
    document = message(ASSISTANT, "", text, _style(), user=False)
    took = time.perf_counter() - begun

    assert took < 2.0
    assert not _images(document)
    assert "a19999" in document.toPlainText()


@pytest.fixture
def decisions(monkeypatch: pytest.MonkeyPatch) -> dict[object, object]:
    new_items: OrderedDict[object, object] = OrderedDict()
    monkeypatch.setattr(chat_document, "_decisions", new_items)
    return new_items


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeHighlighter:
    one = FakeHighlighter()
    monkeypatch.setattr(chat_document, "_highlighter", one)
    return one


@pytest.fixture
def own_one(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Highlighter]]:
    with highlighters() as create:

        def put(order: list[str] | None = None, **options: object) -> Highlighter:
            one = create(order, **options)
            monkeypatch.setattr(chat_document, "_highlighter", one)
            return one

        yield put


def _colored(document: QTextDocument) -> list[bool]:
    return [
        any(
            not _no_color(_format_in(document, position))
            for position in range(frame.firstPosition(), frame.lastPosition())
        )
        for frame in _frames(document)
        if frame.frameFormat().intProperty(PROP_DECOR) == CODE_DECOR
    ]


def _fence(lines: int, value: int = 1) -> str:
    return "```python\n" + f"x = {value}\n" * lines + "```"


def _slow(value: int = 1) -> str:
    return f"```python\nx = '{SLOW_MARKING}{value}'\n```"


def _message(body: str) -> QTextDocument:
    return message(ASSISTANT, "", body, _style(), user=False)


CODES = {
    "python": "def f(x):\n    return x + 1  # uno\n\nclass A: pass",
    "bash": 'for f in *.txt; do\n  echo "$f" | wc -l\ndone',
    "c": '#include <stdio.h>\nint main(void) { return printf("%d", 1); }',
    "yaml": "clave: valor\nlista:\n  - uno\n  - 2",
}


@pytest.mark.parametrize("language_name", list(CODES))
def test_child_provides_same_document_as_pygments_in_thread(
    language_name: str, fake: FakeHighlighter, decisions: dict[object, object], own_one: Any
) -> None:
    body = f"```{language_name}\n{CODES[language_name]}\n```"
    in_thread = _message(body)
    decisions.clear()
    own_one()

    with_the_child = _message(body)

    assert _colored(with_the_child) == [True]
    assert with_the_child.toHtml() == in_thread.toHtml()


@pytest.mark.parametrize("mode", ["duerme", "gira"])
def test_an_overdue_block_exits_without_colors(mode: str, own_one: Any, decisions: dict[object, object]) -> None:
    one = own_one(false_order(mode))
    assert one.ready(5.0)
    old = one.process()
    assert old is not None
    tree = {old.pid} | descendants(old.pid)

    begun = time.perf_counter()
    document = _message(f"{_fence(4)}\n\ntexto\n\n{_slow()}")
    took = time.perf_counter() - begun

    assert _colored(document) == [True, False]
    assert took < 0.5
    assert wait_dead_people(tree) == set()


def test_after_skipping_block_next_waits_for_new_child(own_one: Any, decisions: dict[object, object]) -> None:
    one = own_one(false_order("gira"))
    assert one.ready(5.0)
    body = f"{_slow()}\n\ntexto\n\n{_fence(4)}"

    closed = _message(body)
    loaded = _message(body)

    assert _colored(closed) == [False, True]
    assert loaded.toHtml() == closed.toHtml()
    assert one.launched_items == 2


def test_a_past_due_block_is_remembered_and_does_not_kill_the_child_again(
    own_one: Any, decisions: dict[object, object]
) -> None:
    one = own_one(false_order("gira"))
    assert one.ready(5.0)
    first = _message(_slow())
    assert one.ready(5.0)
    process = one.process()

    begun = time.perf_counter()
    second = _message(_slow())
    took = time.perf_counter() - begun

    assert _colored(second) == [False]
    assert second.toHtml() == first.toHtml()
    assert took < 0.1
    assert one.launched_items == 2
    assert one.process() is process


def test_after_killing_child_next_message_returns_to_have_colors(own_one: Any, decisions: dict[object, object]) -> None:
    one = own_one(false_order("duerme"))
    assert _colored(_message(_slow())) == [False]
    assert one.ready(5.0)

    assert _colored(_message(_fence(2))) == [True]


@pytest.mark.parametrize(
    ("language_name", "text"),
    [
        ("scala", chain_of_inverted_bars(40)),
        ("scala", chain_of_inverted_bars(60)),
        ("scala", chain_of_inverted_bars(200)),
        ("common-lisp", asterisk_and_dots(40)),
        ("bash", heredoc_unclosed(16 * 1024 - 8)),
        ("docker", heredoc_unclosed(16 * 1024 - 8)),
    ],
    ids=["scala-40", "scala-60", "scala-200", "common-lisp-40", "bash-16k", "docker-16k"],
)
def test_smoke_a_catastrophic_block_exits_without_colors_in_less_than_half_a_second(
    language_name: str, text: str, decisions: dict[object, object], own_one: Any
) -> None:
    one = own_one()
    assert one.ready(5.0)
    body = f"~~~~{language_name}\n{text}\n~~~~"

    begun = time.perf_counter()
    document = _message(body)
    took = time.perf_counter() - begun

    assert _colored(document) == [False]
    assert took < 0.5
    assert one.launched_items == 2


def test_smoke_a_pathological_csharp_does_not_hang_the_thread(decisions: dict[object, object]) -> None:
    body = "```csharp\n" + "a\n" * 4096 + "```"

    begun = time.perf_counter()
    message(ASSISTANT, "", body, _style(), user=False)

    assert time.perf_counter() - begun < 1.0


def test_too_many_cards_block_exits_without_colors(
    monkeypatch: pytest.MonkeyPatch, decisions: dict[object, object]
) -> None:
    monkeypatch.setattr(chat_document, "MAX_CARDS", 10)

    document = _loaded((ASSISTANT, "", f"{_fence(1)}\n\ntexto\n\n{_fence(2, 2)}", False))

    assert _colored(document) == [True, False]


def test_the_card_limit_allows_current_code_through() -> None:
    assert chat_document.MAX_CARDS == 10_000


def test_deadline_and_budget_are_wall_clock_based() -> None:
    assert chat_document.HIGHLIGHT_DEADLINE == 0.1
    assert chat_document.HIGHLIGHT_BUDGET == 0.3
    assert chat_document.clock is time.perf_counter


def test_after_message_budget_blocks_following_are_rendered_without_colors(
    fake: FakeHighlighter, decisions: dict[object, object]
) -> None:
    fake.cost = 0.07
    body = "\n\ntexto\n\n".join(_fence(5, value) for value in range(10))

    colored = _colored(_loaded((ASSISTANT, "", body, False)))

    assert colored == [True] * 4 + [False] * 6
    deadlines = [deadline for _category, deadline in fake.requested_items]
    assert deadlines == pytest.approx([0.1, 0.1, 0.1, 0.09, 0.02])


@pytest.mark.parametrize(("first", "after"), [(0.2, 0.0), (0.0, 0.5)], ids=["lento", "rapido"])
def test_the_decision_to_highlight_is_remembered_and_close_is_load(
    fake: FakeHighlighter,
    decisions: dict[object, object],
    first: float,
    after: float,
) -> None:
    body = f"mira:\n\n{_fence(10)}"
    fake.cost = first
    before = _message(body)
    fake.cost = after

    now = _message(body)

    assert _colored(before) == [first == 0.0]
    assert now.toHtml() == before.toHtml()


def test_block_never_attempted_is_not_remembered(fake: FakeHighlighter, decisions: dict[object, object]) -> None:
    fake.ready = False
    assert _colored(_message(_fence(2))) == [False]
    assert decisions == {}

    fake.ready = True

    assert _colored(_message(_fence(2))) == [True]


def test_no_wall_time_does_not_attempt_and_remembers_without_colors(
    monkeypatch: pytest.MonkeyPatch, fake: FakeHighlighter, decisions: dict[object, object]
) -> None:
    now = [0.0]

    def clock() -> float:
        now[0] += 0.15
        return now[0]

    monkeypatch.setattr(chat_document, "clock", clock)
    body = "\n\ntexto\n\n".join(_fence(1, value) for value in range(4))

    colored = _colored(_message(body))

    assert colored[0] is True
    assert False in colored
    assert [quota for quota, _cost in decisions.values()] == colored


class _FakeWithClock(FakeHighlighter):
    def __init__(self, relaunch: float) -> None:
        super().__init__()
        self.relaunch = relaunch
        self.now = 0.0

    def cards(self, category: str, text: str, *, limit: int, deadline: float, wait_time: float) -> Response:
        if not self.ready or SLOW_MARKING not in text:
            return super().cards(category, text, limit=limit, deadline=deadline, wait_time=wait_time)
        self.requested_items.append((category, deadline))
        self.now += deadline + self.relaunch
        return Response("sin", None, deadline)


@pytest.mark.parametrize(("relaunch", "slows"), [(0.08, 2), (0.0, 3)], ids=["tope-de-pared", "presupuesto"])
def test_what_remains_out_of_budget_is_memorized_and_does_not_kill_child_again(
    monkeypatch: pytest.MonkeyPatch,
    decisions: dict[object, object],
    relaunch: float,
    slows: int,
) -> None:
    fake = _FakeWithClock(relaunch)
    monkeypatch.setattr(chat_document, "_highlighter", fake)
    monkeypatch.setattr(chat_document, "clock", lambda: fake.now)
    blocks = [_slow(value) for value in range(slows)]
    blocks += [_fence(2, value) for value in range(3)]
    body = "\n\ntexto\n\n".join(blocks)

    closed = _message(body)
    requested_items = list(fake.requested_items)
    loaded = _message(body)
    remade = _message(body)

    assert _colored(closed) == [False] * (slows + 3)
    assert len(requested_items) == slows
    assert fake.requested_items == requested_items
    assert loaded.toHtml() == closed.toHtml()
    assert remade.toHtml() == closed.toHtml()
    assert [quota for quota, _cost in decisions.values()] == [False] * (slows + 3)
    costs = [round(cost, 6) for _quota, cost in decisions.values()]
    assert costs == [0.1] * slows + [0.0] * 3


def test_a_remembered_block_that_was_quotaed_does_not_ask_after_the_budget(
    monkeypatch: pytest.MonkeyPatch, decisions: dict[object, object]
) -> None:
    fake = _FakeWithClock(0.0)
    monkeypatch.setattr(chat_document, "_highlighter", fake)
    monkeypatch.setattr(chat_document, "clock", lambda: fake.now)
    assert _colored(_message(_fence(2))) == [True]
    body = "\n\ntexto\n\n".join([*(_slow(value) for value in range(3)), _fence(2)])

    colored = _colored(_message(body))

    assert colored == [False] * 4
    assert len(fake.requested_items) == 1 + 3
    assert _colored(_message(_fence(2))) == [True]


def test_remembered_has_limit(monkeypatch: pytest.MonkeyPatch, decisions: dict[object, object]) -> None:
    monkeypatch.setattr(chat_document, "DECISIONS_LIMIT", 3)

    for value in range(5):
        message(ASSISTANT, "", _fence(1, value), _style(), user=False)

    assert len(decisions) == 3


def test_without_possible_child_no_colors_exist_and_nothing_runs_in_the_thread(
    monkeypatch: pytest.MonkeyPatch, own_one: Any, tmp_path: Path, decisions: dict[object, object]
) -> None:
    from pygments.lexer import Lexer

    def forbidden(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("Pygments ha lexeado en el hilo de la interfaz")

    monkeypatch.setattr(Lexer, "get_tokens", forbidden)
    monkeypatch.setattr(highlighter, "tokenize", forbidden)
    one = own_one([str(tmp_path / "no-existe.exe"), "-I", "-m", highlighter.MODULE])

    document = _message(f"{_fence(2)}\n\ntexto\n\n{_fence(3)}")

    assert _colored(document) == [False, False]
    assert "x = 1" in document.toPlainText()
    assert one.is_off
    assert decisions == {}


def test_child_fake_response_emits_without_colors_without_breaking_message(
    own_one: Any, decisions: dict[object, object]
) -> None:
    own_one(false_order("no-reconstruye"))

    document = _message(f"antes\n\n{_fence(2)}\n\ndespues")

    assert _colored(document) == [False]
    assert code_text(_code_frame(document)) == "x = 1\nx = 1"
    assert "despues" in document.toPlainText()
    assert list(decisions.values()) == [(False, pytest.approx(0.0, abs=0.1))]


EXCLUDED_LEXERS = ["http", "mime", "notmuch", "postgresql", "plpgsql", "psql", "wikitext"]
BEFORE_SLOW = {
    "easytrieve": "MOVE A TO B\n",
    "matlab": "x = 1; % uno\n",
    "ocaml": "let x = 1 in x\n",
    "reasonml": "let x = 1;\n",
    "ini": "[seccion]\nclave = 1\n",
    "scala": "val x = 1\n",
    "common-lisp": "(defun f (x) x)\n",
    "csharp": "var x = 1;\n",
}
ALWAYS_LANGUAGES = [
    "python", "py", "js", "ts", "tsx", "sh", "bash", "zsh", "powershell", "c", "c++", "cs",
    "java", "go", "rust", "json", "yaml", "toml", "sql", "html", "css", "xml", "markdown",
    "diff", "docker", "make",
]  # fmt: skip


@pytest.mark.parametrize("language_name", EXCLUDED_LEXERS)
def test_excluded_lexer_exits_without_colors(language_name: str, decisions: dict[object, object]) -> None:
    document = _loaded((ASSISTANT, "", f"```{language_name}\nGET / HTTP/1.1\n```", False))

    assert chat_document._lexer(language_name) is None
    assert _colored(document) == [False]


@pytest.mark.parametrize("language_name", list(BEFORE_SLOW))
def test_the_hanging_chips_highlight_again(language_name: str, decisions: dict[object, object]) -> None:
    document = _loaded((ASSISTANT, "", f"```{language_name}\n{BEFORE_SLOW[language_name]}```", False))

    assert _colored(document) == [True]


@pytest.mark.parametrize("language_name", ["console", "pycon", "erl", "sqlite3", "doscon", "lhs"])
def test_console_session_block_exits_with_colors_without_replacing_child(
    language_name: str, own_one: Any, decisions: dict[object, object]
) -> None:
    one = own_one()
    body = f"```{language_name}\n$ ls\n>>> x = 1\n> f x = x\nfichero\n```"

    document = _message(body)

    assert _colored(document) == [True]
    assert one.launched_items == 1


@pytest.mark.parametrize("language_name", ALWAYS_LANGUAGES)
def test_languages_always_have_lexer(language_name: str) -> None:
    assert chat_document._lexer(language_name) is not None


@pytest.mark.parametrize(
    ("language_name", "code", "card"),
    [
        ("yaml", "clave: valor\nlista:\n  - uno", "valor"),
        ("prolog", "padre(juan, maria).", "juan"),
        ("mysql", "SELECT `a` FROM t;", "SELECT"),
        ("nix", "x = ''\n  hola\n'';", "hola"),
    ],
    ids=["yaml", "prolog", "mysql", "nix"],
)
def test_a_card_where_style_does_not_name_takes_parent_rule(
    language_name: str, code: str, card: str, decisions: dict[object, object]
) -> None:
    document = _loaded((ASSISTANT, "", f"```{language_name}\n{code}\n```", False))

    assert _colored(document) == [True]
    assert card in document.toPlainText()


def test_smoke_thousands_of_alternate_tiles_paint_quickly(
    fake: FakeHighlighter, decisions: dict[object, object]
) -> None:
    body = "```python\n" + ("1+" * 200 + "1\n") * 20 + "```"

    begun = time.perf_counter()
    document = message(ASSISTANT, "", body, _style(), user=False)

    assert time.perf_counter() - begun < 1.0
    assert _colored(document) == [True]


def test_renders_finalizing_changes_only_once(fake: FakeHighlighter) -> None:
    document = chat_document._new(_style())
    document.setMarkdown("```python\nx = 1\ny = [2, 3]\n```", MARKDOWN)
    polish(document, _style(), highlight=False)
    frame = _code_frame(document)
    cards = list(highlighter.instance("PythonLexer").get_tokens(code_text(frame)))
    finished: list[None] = []
    document.contentsChanged.connect(lambda: finished.append(None))

    assert chat_document._highlight_code(document, frame, cards, "default")

    assert len(finished) == 1


def test_a_line_with_too_many_color_spans_leaves_the_block_without_colors(
    monkeypatch: pytest.MonkeyPatch, fake: FakeHighlighter, decisions: dict[object, object]
) -> None:
    monkeypatch.setattr(chat_document, "MAX_SPANS_PER_LINE", 3)
    body = "```python\nx = 1 + 2 + 3\n```\n\ntexto\n\n```python\nx = 1\ny = 2\nz = 3\n```"

    document = _message(body)

    assert _colored(document) == [False, True]


def test_line_span_top_is_500() -> None:
    assert chat_document.MAX_SPANS_PER_LINE == 500
