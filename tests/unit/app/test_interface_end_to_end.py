from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pygments.styles import get_style_by_name
from PySide6.QtCore import QCoreApplication, QEvent, Qt, QUrl
from PySide6.QtGui import QTextBlock, QTextCursor, QTextDocument, QTextFormat, QTextFrame
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from proyecto_y.app import chat_document, render
from proyecto_y.app.bridge import Engine
from proyecto_y.app.chat_view import LETTER_WAIT
from proyecto_y.app.composer import ComposerState
from proyecto_y.app.main_window import MainWindow
from proyecto_y.app.theme import ThemeManager, builtin_themes
from proyecto_y.appearance import Mode, Variant, read_qss
from proyecto_y.domain.messages import (
    Message,
    ReasoningPart,
    Role,
    TextPart,
    ToolResultPart,
    ToolUsePart,
)
from proyecto_y.providers.fake import FakeProvider
from unit.app.chat_helpers import inherited
from unit.app.test_builtin_themes import rules
from unit.app.theme_helpers import document_colors, sample_manager, write_theme
from unit.app.window_helpers import choose_provider, install_catalog, with_conversation
from unit.voice.doubles import ONLY_LOCAL

DEADLINE = 10000

NO_MEMORY = ONLY_LOCAL + "\n[memoria]\nactiva = false\n"

MARKDOWN = (
    "## Resumen\n\n"
    "Un párrafo con `código en línea` y un [enlace](https://example.org/doc).\n\n"
    "- uno\n- dos\n\n"
    "```python\ndef doble(x):\n    return 2 * x\n```\n\n"
    "| Clave | Valor |\n|---|---|\n| a | 1 |\n| b | 2 |\n\n"
    "> Una cita del final.\n\n"
    "Y para acabar:\n\n"
    "- tres\n- cuatro\n"
)

RESPONSE = tuple(MARKDOWN[i : i + 7] for i in range(0, len(MARKDOWN), 7))

SECRET = "ZZZ-RAZONADO"
REASONING = ("Pienso en ", f"{SECRET} ", "y sigo.")

TABLE_WITH_ORDER = "Mira esto:\n\n| Qué | Dónde |\n|---|---|\n| pulsa | [x](deshacer:recordar:1) |\n\nY ya está.\n"

HOUR = re.compile(r"\d\d:\d\d")


@contextmanager
def _engine(qtbot: QtBot, folder: Path) -> Iterator[Engine]:
    folder.mkdir(parents=True, exist_ok=True)
    config = folder / "proveedores.toml"
    config.write_text(NO_MEMORY, encoding="utf-8")
    created = Engine(folder / "t.db", config)
    try:
        with qtbot.waitSignal(created.reasoning_checked, timeout=DEADLINE):
            created.start_up()
        yield created
    finally:
        created.shut_down()


@pytest.fixture
def engine(tmp_path: Path, qtbot: QtBot) -> Iterator[Engine]:
    with _engine(qtbot, tmp_path) as created:
        yield created


@pytest.fixture
def registry() -> list[str]:
    return []


@pytest.fixture
def with_stylesheets(
    monkeypatch: pytest.MonkeyPatch, qapp: QApplication, registry: list[str], clean_stylesheet: None
) -> None:
    original = qapp.setStyleSheet

    def spy(stylesheet: str) -> None:
        registry.append("hoja")
        original(stylesheet)

    monkeypatch.setattr(qapp, "setStyleSheet", spy)


def _local(**settings: object) -> FakeProvider:
    data: dict[str, object] = {
        "name": "local",
        "reasons": True,
        "reasoning": REASONING,
        "deltas": RESPONSE,
        "delta_delay": 0.02,
    }
    data.update(settings)
    return FakeProvider(**data)  # type: ignore[arg-type]


def _start(qtbot: QtBot, engine: Engine, manager: ThemeManager, provider: FakeProvider) -> MainWindow:
    install_catalog(engine, {"local": provider})
    window = MainWindow(engine, theme=manager)
    qtbot.addWidget(window)
    manager.start_up()
    window.open_conversations()
    choose_provider(window, "local")
    return window


def _turn(qtbot: QtBot, engine: Engine, window: MainWindow, question: str) -> None:
    assert question.isascii()
    box = window.composer.box
    box.setFocus()
    qtbot.keyClicks(box, question)
    with qtbot.waitSignal(engine.is_finished, timeout=DEADLINE):
        qtbot.keyClick(box, Qt.Key.Key_Return)
        assert window.composer.state() is ComposerState.SENDING
    qtbot.waitUntil(lambda: window.composer.state() is ComposerState.READY, timeout=DEADLINE)


def _chat(theme: str, variant: Variant) -> dict[str, str]:
    return rules(read_qss(builtin_themes() / theme / f"{variant}.qss"))["ChatView"]


def _color(theme: str, variant: Variant, property_: str) -> str:
    return _chat(theme, variant)[f"qproperty-{property_}"].lower()


def _pygments_colors(chat: dict[str, str]) -> set[str]:
    colors: set[str] = set()
    for _card, style in get_style_by_name(chat["qproperty-highlightStyle"]):
        for key in ("color", "bgcolor"):
            if style[key]:
                colors.add(f"#{style[key]}".lower())
    return colors


def _blocks(document: QTextDocument) -> list[QTextBlock]:
    blocks, block = [], document.begin()
    while block.isValid():
        blocks.append(block)
        block = block.next()
    return blocks


def _frames(document: QTextDocument, decoration: int) -> list[QTextFrame]:
    frames: list[QTextFrame] = []
    for frame in document.rootFrame().childFrames():
        for candidate in (frame, *frame.childFrames()):
            if candidate.frameFormat().intProperty(chat_document.PROP_DECOR) == decoration:
                frames.append(candidate)
    return frames


def _links(document: QTextDocument) -> dict[str, set[str]]:
    links: dict[str, set[str]] = {}
    for block in _blocks(document):
        iterator = block.begin()
        while not iterator.atEnd():
            fmt = iterator.fragment().charFormat()
            if fmt.anchorHref():
                links.setdefault(fmt.anchorHref(), set()).add(fmt.foreground().color().name())
            iterator += 1
    return links


def _orders(document: QTextDocument) -> list[str]:
    return [href for href in _links(document) if QUrl(href).scheme() in render.OWN_SCHEMES]


def _starting_block(document: QTextDocument, beginning: str) -> list[QTextBlock]:
    return [b for b in _blocks(document) if b.text().startswith(beginning)]


def _without_times(text: str) -> str:
    return HOUR.sub("HH:MM", text)


def _reasoning(message: Message) -> ReasoningPart:
    (part,) = [p for p in message.content if isinstance(p, ReasoningPart)]
    return part


def _startup_see_window(qtbot: QtBot, tmp_path: Path) -> None:
    other = tmp_path / "otro"
    sobrio = read_qss(builtin_themes() / "sobrio" / "claro.qss")
    write_theme(
        other / "usuario",
        "mio",
        sobrio + "\nConversationListView { qproperty-userBackground: #123456; }\n",
    )
    (other / "interfaz.toml").write_text('tema = "mio"\nmodo = "claro"\n', encoding="utf-8")
    with _engine(qtbot, other) as engine:
        manager = sample_manager(other)
        window = MainWindow(engine, theme=manager)
        try:
            manager.start_up()
            assert getattr(manager.active(), "id", None) == "mio"
            assert [a for a in manager.notices() if "userBackground" in a], manager.notices()
        finally:
            manager.close()
            window.deleteLater()
            manager.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_each_series_variant_applies_without_notices_with_the_truth_window(
    qtbot: QtBot,
    engine: Engine,
    tmp_path: Path,
    managers: list[ThemeManager],
) -> None:
    manager = sample_manager(tmp_path)
    managers.append(manager)
    window = _start(qtbot, engine, manager, _local())
    assert manager.notices() == []

    for theme in ("sobrio", "alto-contraste"):
        for mode in (Mode.LIGHT, Mode.DARK):
            manager.use(theme, mode)

            variant = Variant(mode.value)
            assert manager.notices() == [], (theme, mode)
            assert getattr(manager.active(), "id", None) == theme
            assert manager.variant() is variant
            link = window.chat.property("link").name()
            assert link == _color(theme, variant, "link"), (theme, mode)


def test_end_to_end_startup_turn_and_theme_change_while_hot(
    qtbot: QtBot,
    engine: Engine,
    tmp_path: Path,
    managers: list[ThemeManager],
    registry: list[str],
    with_stylesheets: None,
) -> None:
    _startup_see_window(qtbot, tmp_path)

    manager = sample_manager(tmp_path, registry=registry)
    managers.append(manager)
    window = _start(qtbot, engine, manager, _local())
    assert getattr(manager.active(), "id", None) == "sobrio"
    assert manager.notices() == []
    assert window.chat.property("userBackground").name() == "#f1f3f5"
    conv = with_conversation(window)

    _turn(qtbot, engine, window, "Me lo resumes?")
    document = window.chat.document()

    assert len(_frames(document, chat_document.USER_DECOR)) == 1
    (code,) = _frames(document, chat_document.CODE_DECOR)
    assert code.frameFormat().stringProperty(chat_document.PROP_LANGUAGE) == "python"
    assert "return 2 * x" in chat_document.code_text(code)
    (citation,) = [
        b for b in _blocks(document) if b.blockFormat().intProperty(QTextFormat.Property.BlockQuoteLevel) > 0
    ]
    assert citation.text() == "Una cita del final."
    (table,) = {t for b in _blocks(document) if (t := QTextCursor(b).currentTable()) is not None}
    assert table.format().border() == 0
    border = _color("sobrio", Variant.LIGHT, "tableBorder")
    for row in range(table.rows()):
        for column in range(table.columns()):
            cell = table.cellAt(row, column).format().toTableCellFormat()
            assert cell.bottomBorderBrush().color().name() == border
    assert _links(document) == {"https://example.org/doc": {_color("sobrio", Variant.LIGHT, "link")}}

    (assistant,) = _starting_block(document, "Asistente · local")
    assert not inherited(assistant)
    assert assistant.next().text() == "Resumen"
    assert assistant.next().blockFormat().headingLevel() == 2
    assert _blocks(document)[-1].text() == "cuatro"
    assert _blocks(document)[-1].textList() is not None
    dimmed = _color("sobrio", Variant.LIGHT, "dimmedText")
    assert assistant.begin().fragment().charFormat().foreground().color().name() == dimmed

    assert window.items.headers() == ["Hoy"]
    assert window.items.ids()[0] == conv

    closed = window.chat.toPlainText()
    window.chat.load(engine.history(conv))
    assert _without_times(window.chat.toPlainText()) == _without_times(closed)

    button = window.composer.think_button
    assert button.isEnabled(), button.toolTip()
    button.setChecked(True)
    _turn(qtbot, engine, window, "Y con mas detalle?")
    document = window.chat.document()

    your = _starting_block(document, "Tú · ")
    assert len(your) == 2
    for header in (*your, *_starting_block(document, "Asistente · local")):
        assert not inherited(header), header.text()
    assert window.items.headers() == ["Hoy"]
    assert window.items.ids()[0] == conv

    index = len(window.chat._messages) - 1
    part = _reasoning(engine.history(conv)[-1])
    assert SECRET not in window.chat.toPlainText()
    window.chat.anchorClicked.emit(QUrl(f"{render.COLLAPSIBLE_SCHEME}:{index}"))
    assert SECRET in window.chat.toPlainText()
    open_it = f"{render.EXPANDED_ARROW} {render.reasoning_line(part)}"
    assert open_it in window.chat.toPlainText()

    before = document_colors(window.chat.document())
    of_sober = {
        _color("sobrio", Variant.LIGHT, property_)
        for property_ in (
            "dimmedText",
            "link",
            "inlineCodeBackground",
            "tableBorder",
            "tableHeaderBackground",
        )
    }
    assert of_sober <= before, "sin ellos, que no queden no diria nada"
    sober_highlighting = (before & _pygments_colors(_chat("sobrio", Variant.LIGHT))) - (
        _pygments_colors(_chat("alto-contraste", Variant.DARK))
    )
    assert sober_highlighting, "el bloque de Python tenia que salir resaltado"
    old = of_sober | sober_highlighting | {_color("sobrio", Variant.LIGHT, "errorColor")}
    remades: list[int] = []
    original = window.chat._render_history

    def count() -> None:
        remades.append(1)
        original()

    window.chat._render_history = count  # type: ignore[method-assign]
    registry.clear()

    manager.use("alto-contraste", Mode.DARK)
    qtbot.waitUntil(lambda: bool(remades) and not window.chat._redo_theme.isActive())
    qtbot.wait(LETTER_WAIT + 100)

    assert registry == ["pedir:oscuro", "hoja"]
    assert manager.notices() == []
    assert remades == [1]
    after = document_colors(window.chat.document())
    assert not old & after, old & after
    dark = Variant.DARK
    assert window.chat.property("userBackground").name() == _color("alto-contraste", dark, "userBackground")
    assert _links(window.chat.document())["https://example.org/doc"] == {_color("alto-contraste", dark, "link")}
    assert index in window.chat._open_collapsibles
    assert SECRET in window.chat.toPlainText()
    assert open_it in window.chat.toPlainText()


def test_a_model_order_in_a_table_does_not_create_link_on_close(
    qtbot: QtBot,
    engine: Engine,
    managers: list[ThemeManager],
    tmp_path: Path,
    clean_stylesheet: None,
) -> None:
    manager = sample_manager(tmp_path)
    managers.append(manager)
    chunks = tuple(TABLE_WITH_ORDER[i : i + 7] for i in range(0, len(TABLE_WITH_ORDER), 7))
    window = _start(qtbot, engine, manager, _local(deltas=chunks))
    conv = with_conversation(window)
    live: list[list[str]] = []

    def look() -> None:
        live.append(_orders(window.chat.document()))

    window.chat.document().contentsChanged.connect(look)
    _turn(qtbot, engine, window, "Que hago?")
    window.chat.document().contentsChanged.disconnect(look)

    assert live, "el documento cambio mientras llegaba la respuesta"
    assert not [orders for orders in live if orders]
    assert _orders(window.chat.document()) == []
    assert "pulsa" in window.chat.toPlainText()
    (cell,) = [b for b in _blocks(window.chat.document()) if b.text() == "x"]
    assert QTextCursor(cell).currentTable() is not None

    window.chat.load(engine.history(conv))
    assert _orders(window.chat.document()) == []


def _reading_with(text: str) -> Message:
    data = {"ruta": "c:/informe.md", "detalle": "1 KB", "texto": text, "motivo": ""}
    return Message(
        role=Role.ASSISTANT,
        content=(
            ToolUsePart(id="f1", name="leer_fichero", input={"ruta": "c:/informe.md"}),
            ToolResultPart(tool_use_id="f1", content=json.dumps(data, ensure_ascii=False)),
            TextPart("Ya lo he leido."),
        ),
        created_at=datetime.now(UTC),
        provider="local",
    )


def test_an_order_in_the_table_of_a_read_file_does_not_remain_alive_when_expanded(
    qtbot: QtBot,
    engine: Engine,
    managers: list[ThemeManager],
    tmp_path: Path,
    clean_stylesheet: None,
) -> None:
    conv = engine.create_conversation("lectura")
    reading = _reading_with(TABLE_WITH_ORDER)
    engine._on_engine(lambda: engine.services._messages.append(conv, reading))
    manager = sample_manager(tmp_path)
    managers.append(manager)
    window = _start(qtbot, engine, manager, _local())
    assert window.items.active_conversation() == conv
    expand = f"{render.EXPAND_SCHEME}:{len(window.chat._messages) - 1}"
    assert _orders(window.chat.document()) == [expand]

    window.chat.anchorClicked.emit(QUrl(expand))

    document = window.chat.document()
    (cell,) = [b for b in _blocks(document) if b.text() == "x"]
    assert QTextCursor(cell).currentTable() is not None
    assert _orders(document) == [expand]
